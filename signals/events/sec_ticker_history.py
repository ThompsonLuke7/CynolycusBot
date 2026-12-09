"""Map every point-in-time security (including delisted names) to its SEC filer (CIK) and SIC industry.

    .venv/bin/python -m signals.events.sec_ticker_history --map       # current tickers + full-text search
    .venv/bin/python -m signals.events.sec_ticker_history --resolve   # submissions, candidate check, SIC

SEC's company_tickers.json lists TODAY's tickers only, so dead names (TWTR, CELG, ATVI) and earlier
lives of reused tickers (CBIO~1) were unmapped (~1% of the 5,603 dead PIT stocks). For each dead
security, this queries EDGAR full-text search for the quoted symbol in 10-K/10-Q/20-F filings made
while it traded; 10-K text names the trading symbol ("under the symbol TWTR").

--resolve decides among the top TOP_K entities by document count (each needing >= MIN_DOCS and
>= MIN_SHARE of the top count). A candidate is accepted, in document order, when either
  * it STOPPED FILING around the time the stock stopped trading: its last 10-K/10-Q/20-F/40-F is
    between STOP_BEFORE days before and STOP_AFTER days after the last bar, and it filed one on or
    before the last bar; or
  * SEC submissions still list the symbol among the filer's tickers (non-reused symbols only); or
  * it is a RENAME: the same CIK is today's filer for an alive PIT security whose first bar is within
    RENAME_DAYS of this security's last bar (FB -> META, SQ -> XYZ).
Two guards (added after a name audit of the first resolution, still before any panel result): a stock
that stopped within STOP_AFTER days of the data end cannot show its filer stopping, so only the top
candidate may pass, and only if it has DOMINANCE x the runner-up's documents or has visibly gone quiet
(no periodic filing for QUIET_DAYS before the submissions snapshot); and when the security has a reliable
(non-reused) name, the filer's current or former SEC names must share a word with it. Measured error
before the guards: 6% of named older stops and 21% of named recent stops disagreed on name.
Rule fixed 2026-12-01 after an audit of 1,119 cached searches (before any panel result): the raw
top entity was wrong for common-word symbols (AUTO -> an auto-loan trust, EA, APHA) and the old 2x
dominance rule rejected CELG (9 vs 7 documents) and AGN (143 vs 142, two Allergan filers). Companies
that kept filing long after delisting (moved to OTC) are left unmapped; that loses some distressed names.

Raw responses are cached immutably: Data/raw/sec_efts_ticker_search/, Data/raw/sec_submissions/.
Out: Data/research/fundamentals/pit_security_cik_map.parquet.

SIC is the filer's CURRENT SEC code, not point-in-time; SEC reassigns codes rarely. Treat it as a
fixed industry label and do not use it to infer when a business changed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import urllib.parse
from pathlib import Path

import pandas as pd

from signals.events.forward_guidance.data.sec_client import SecClient
from signals.events.sec_fundamentals import RAW_DIR as FACTS_DIR

REPO = Path(__file__).resolve().parents[2]
SECURITIES = REPO / "Data" / "research" / "pit_universe" / "securities.parquet"
SYMBOLS = REPO / "Data" / "research" / "pit_universe" / "symbols.parquet"
EFTS_DIR = REPO / "Data" / "raw" / "sec_efts_ticker_search"
SUBMISSIONS_DIR = REPO / "Data" / "raw" / "sec_submissions"
OUT = REPO / "Data" / "research" / "fundamentals" / "pit_security_cik_map.parquet"
TICKERS_META = FACTS_DIR / "_meta"

MIN_PEAK_DV = 5e6        # dead names below $5M/day peak liquidity cannot enter a top-1000 universe
ALIVE_GAP_DAYS = 10      # last bar within this many days of the universe end = still trading
MIN_DOCS = 3
DOMINANCE = 2.0          # used only by pick_entity's diagnostic first pass
TOP_K, MIN_SHARE = 3, 0.25
STOP_BEFORE, STOP_AFTER, RENAME_DAYS, QUIET_DAYS = 270, 400, 30, 100
PERIODIC = {"10-K", "10-Q", "20-F", "40-F", "10-K/A", "10-Q/A", "10-KT", "20-F/A", "40-F/A"}
CIK_RE = re.compile(r"\(CIK (\d{10})\)")

logger = logging.getLogger("sec_ticker_history")


def _gz_read(p: Path) -> dict | None:
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _gz_write(p: Path, payload: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    tmp.replace(p)


def pit_stocks() -> pd.DataFrame:
    """Stock securities of the PIT universe with an alive flag and their symbol's peak liquidity."""
    sec = pd.read_parquet(SECURITIES)
    sec = sec[sec["kind"] == "stock"].copy()
    sym = pd.read_parquet(SYMBOLS)[["symbol", "peak_dv", "name"]]
    sec = sec.merge(sym, on="symbol", how="left")
    end = sec["last_bar"].max()
    sec["alive"] = (end - sec["last_bar"]).dt.days <= ALIVE_GAP_DAYS
    # An alive security keeps today's ticker; earlier lives of a reused ticker carry a ~n suffix.
    sec.loc[sec["sec_id"].str.contains("~"), "alive"] = False
    return sec


def pick_entity(buckets: list[dict]) -> dict:
    """The dominant filer among full-text-search entity buckets, or why none was accepted."""
    rows = []
    for b in buckets:
        m = CIK_RE.search(b.get("key", ""))
        if m:
            rows.append((m.group(1), b["key"], int(b["doc_count"])))
    if not rows:
        return {"cik": None, "reason": "no_hits", "top_docs": 0, "second_docs": 0, "entity": None}
    rows.sort(key=lambda r: -r[2])
    top, second = rows[0], (rows[1][2] if len(rows) > 1 else 0)
    ok = top[2] >= MIN_DOCS and top[2] >= DOMINANCE * second
    return {"cik": top[0] if ok else None, "reason": "ok" if ok else "ambiguous",
            "top_docs": top[2], "second_docs": second, "entity": top[1]}


def efts_buckets(client: SecClient, sec_id: str, symbol: str, first_bar: pd.Timestamp,
                 last_bar: pd.Timestamp) -> list[dict]:
    p = EFTS_DIR / f"{sec_id.replace('~', '__')}.json.gz"
    cached = _gz_read(p)
    if cached is None:
        start = max(first_bar - pd.Timedelta(days=365), pd.Timestamp("2001-01-01", tz="UTC"))
        end = last_bar + pd.Timedelta(days=120)
        q = urllib.parse.urlencode({
            "q": f'"{symbol}"', "forms": "10-K,10-Q,20-F", "dateRange": "custom",
            "startdt": start.strftime("%Y-%m-%d"), "enddt": end.strftime("%Y-%m-%d")})
        cached = client._request_json(f"https://efts.sec.gov/LATEST/search-index?{q}")
        cached = {"aggregations": cached.get("aggregations", {}), "total": cached.get("hits", {}).get("total"),
                  "query": q}
        _gz_write(p, cached)
    return cached.get("aggregations", {}).get("entity_filter", {}).get("buckets", [])


def build_map(client: SecClient) -> pd.DataFrame:
    sec = pit_stocks()
    ct = SecClient(cache_dir=TICKERS_META).company_tickers()
    cur = dict(zip(ct["ticker"].str.upper(), ct["cik_str"]))
    rows = []
    dead = sec[~sec["alive"] & (sec["peak_dv"].fillna(0) >= MIN_PEAK_DV)]
    logger.info("PIT stocks %d: alive %d, dead %d (dead with peak dv >= %.0e: %d)", len(sec),
                sec["alive"].sum(), (~sec["alive"]).sum(), MIN_PEAK_DV, len(dead))
    for r in sec[sec["alive"]].itertuples(index=False):
        rows.append({"sec_id": r.sec_id, "cik": cur.get(r.symbol.upper()), "method": "current_ticker",
                     "reason": "ok" if r.symbol.upper() in cur else "not_in_sec_tickers"})
    for i, r in enumerate(dead.itertuples(index=False), 1):
        try:
            pick = pick_entity(efts_buckets(client, r.sec_id, r.symbol, r.first_bar, r.last_bar))
        except Exception as exc:  # noqa: BLE001 - one failed query must not stop the map
            pick = {"cik": None, "reason": f"error:{type(exc).__name__}"}
        rows.append({"sec_id": r.sec_id, "method": "fulltext", **pick})
        if i % 250 == 0:
            logger.info("full-text search %d/%d", i, len(dead))
    m = pd.DataFrame(rows)
    out = sec[["sec_id", "symbol", "first_bar", "last_bar", "alive", "peak_dv", "name"]].merge(m, on="sec_id", how="left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    logger.info("mapped %d of %d securities (alive %d/%d, dead fulltext %d/%d)", out["cik"].notna().sum(),
                len(out), out[out["alive"]]["cik"].notna().sum(), out["alive"].sum(),
                out[out["method"] == "fulltext"]["cik"].notna().sum(), (out["method"] == "fulltext").sum())
    return out


def fetch_submissions(client: SecClient, ciks: list[str]) -> None:
    todo = [c for c in sorted(set(ciks)) if not (SUBMISSIONS_DIR / f"CIK{c}.json.gz").exists()]
    logger.info("submissions to fetch: %d", len(todo))
    for i, cik in enumerate(todo, 1):
        try:
            payload = client._request_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
        except Exception as exc:  # noqa: BLE001
            logger.debug("submissions %s: %s", cik, exc)
            continue
        _gz_write(SUBMISSIONS_DIR / f"CIK{cik}.json.gz", payload)
        if i % 500 == 0:
            logger.info("submissions %d/%d", i, len(todo))


def add_sic(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cik in m["cik"].dropna().unique():
        s = _gz_read(SUBMISSIONS_DIR / f"CIK{cik}.json.gz") or {}
        rows.append({"cik": cik, "sic": s.get("sic") or None, "sic_description": s.get("sicDescription"),
                     "sec_name": s.get("name"), "entity_type": s.get("entityType")})
    sic = pd.DataFrame(rows)
    m = m.drop(columns=[c for c in ("sic", "sic_description", "sec_name", "entity_type") if c in m]).merge(
        sic, on="cik", how="left")
    return m


def candidates(sec_id: str) -> list[tuple[str, int]]:
    """Top full-text-search entities (cik, documents) from the cached response."""
    data = _gz_read(EFTS_DIR / f"{sec_id.replace('~', '__')}.json.gz") or {}
    rows = []
    for b in data.get("aggregations", {}).get("entity_filter", {}).get("buckets", []):
        m = CIK_RE.search(b.get("key", ""))
        if m:
            rows.append((m.group(1), int(b["doc_count"])))
    rows.sort(key=lambda r: -r[1])
    return [r for r in rows[:TOP_K] if r[1] >= max(MIN_DOCS, MIN_SHARE * rows[0][1])] if rows else []


def periodic_span(cik: str) -> tuple | None:
    """(first, last periodic filing in the recent list, older filings in archives?, snapshot date)."""
    path = SUBMISSIONS_DIR / f"CIK{cik}.json.gz"
    s = _gz_read(path)
    if not s:
        return None
    seen = pd.Timestamp(path.stat().st_mtime, unit="s").normalize()
    rec = s.get("filings", {}).get("recent", {})
    dates = [pd.Timestamp(d) for f, d in zip(rec.get("form", []), rec.get("filingDate", [])) if f in PERIODIC]
    truncated = bool(s.get("filings", {}).get("files"))
    if not dates:
        return (None, None, truncated, seen)
    return (min(dates), max(dates), truncated, seen)


NAME_STOP = {"inc", "corp", "corporation", "co", "ltd", "plc", "the", "holdings", "holding", "common", "stock",
             "class", "company", "group", "shares", "ordinary", "new", "com", "hldgs", "international",
             "technologies", "technology", "sa", "nv", "llc", "lp", "de", "american", "depositary",
             "representing", "one", "each", "units", "trust", "incorporated", "limited"}


def name_tokens(s: str | None) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower()).split()
            if w not in NAME_STOP and len(w) > 2}


def resolve_candidates(cands: list[tuple[str, int]], last_bar: pd.Timestamp, spans: dict,
                       renames: set[str], recent: bool = False,
                       names: dict[str, set[str]] | None = None,
                       want: set[str] | None = None,
                       ticker_ok: set[str] | None = None) -> tuple[str | None, str]:
    """recent: the stock stopped too close to the data end to see its filer stop, so only the top,
    dominant candidate may pass. want/names: when the security has a reliable name, the filer's current
    or former names must share a word with it. ticker_ok: filers whose SEC submissions still list this
    symbol among their tickers (only passed for non-reused symbols) are accepted directly."""
    second = cands[1][1] if len(cands) > 1 else 0
    for k, (cik, docs) in enumerate(cands):
        if want and names is not None and not (want & names.get(cik, set())):
            continue
        if cik in renames:
            return cik, "rename"
        if ticker_ok and cik in ticker_ok:
            return cik, "sec_ticker"
        sp = spans.get(cik)
        if recent:
            # top candidate only; dominant, or visibly quiet: no periodic filing for QUIET_DAYS before
            # the submissions snapshot, with its last one near the last bar
            quiet = bool(sp and len(sp) > 3 and sp[1] is not None and sp[3] is not None
                         and (sp[3] - sp[1]).days >= QUIET_DAYS
                         and sp[1] <= last_bar + pd.Timedelta(days=QUIET_DAYS))
            if k > 0 or not (docs >= DOMINANCE * second or quiet):
                continue
        if not sp or sp[1] is None:
            continue
        first, last, truncated = sp[:3]
        stopped = last_bar - pd.Timedelta(days=STOP_BEFORE) <= last <= last_bar + pd.Timedelta(days=STOP_AFTER)
        began = first <= last_bar or truncated
        if stopped and began:
            return cik, "stopped_filing"
    return None, "no_candidate_fits" if cands else "no_candidates"


def resolve(client: SecClient, m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    lb = m["last_bar"].dt.tz_localize(None)
    fb = m["first_bar"].dt.tz_localize(None)
    fx = m["method"] == "fulltext"
    cands = {sid: candidates(sid) for sid in m.loc[fx, "sec_id"]}
    need = {c for v in cands.values() for c, _ in v} | set(m.loc[~fx, "cik"].dropna())
    fetch_submissions(client, sorted(need))
    spans = {c: periodic_span(c) for c in {c for v in cands.values() for c, _ in v}}
    names, tickers = {}, {}
    for c in spans:
        sub = _gz_read(SUBMISSIONS_DIR / f"CIK{c}.json.gz") or {}
        tickers[c] = {str(t).upper() for t in sub.get("tickers", []) or []}
        names[c] = name_tokens(sub.get("name")) | set().union(
            *[name_tokens(f.get("name")) for f in sub.get("formerNames", [])])
    data_end = lb.max()
    alive = m[m["alive"] & m["cik"].notna()]
    a_first, a_cik = fb[alive.index].values, alive["cik"].values
    out_cik, out_how = [], []
    for i in m.index[fx]:
        lo, hi = lb[i] - pd.Timedelta(days=5), lb[i] + pd.Timedelta(days=RENAME_DAYS)
        renames = set(a_cik[(a_first >= lo.to_datetime64()) & (a_first <= hi.to_datetime64())])
        sid = m.at[i, "sec_id"]
        # Alpaca names on reused tickers describe today's holder, so only non-reused names are trusted.
        want = name_tokens(m.at[i, "name"]) if "~" not in sid else set()
        recent = lb[i] > data_end - pd.Timedelta(days=STOP_AFTER)
        sym = str(m.at[i, "symbol"]).upper()
        t_ok = {c for c, _ in cands[sid] if sym in tickers.get(c, set())} if "~" not in sid else set()
        cik, how = resolve_candidates(cands[sid], lb[i], spans, renames, recent, names, want, t_ok)
        out_cik.append(cik)
        out_how.append(how)
    m.loc[fx, "cik"] = out_cik
    m.loc[fx, "reason"] = out_how
    m["valid"] = m["cik"].notna()
    m = add_sic(m)
    f = m[fx]
    logger.info("full-text securities %d: %s", len(f), f["reason"].value_counts().to_dict())
    logger.info("alive mapped %d/%d; SIC known for %.0f%% of mapped", m.loc[m["alive"], "valid"].sum(),
                m["alive"].sum(), 100 * m.loc[m["valid"], "sic"].notna().mean())
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="PIT security -> SEC CIK + SIC map")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--resolve", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from dotenv import load_dotenv

    load_dotenv(REPO / ".env")  # SEC_USER_AGENT
    client = SecClient()
    m = build_map(client) if args.map else pd.read_parquet(OUT)
    if args.resolve:
        m = resolve(client, m)
    m.to_parquet(OUT, index=False)


if __name__ == "__main__":
    main()
