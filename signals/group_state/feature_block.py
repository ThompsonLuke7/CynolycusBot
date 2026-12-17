"""Context feature block ``context-block@3``: stock, sector and market state as candidate model inputs.

Built for the per-module retrains (research/retraining_plan_2026-11-30.md, "Context block arm"). Each
module tests it as an ablation arm on its OWN label: base vs base + block, same folds, plus the
permuted-label twin. It is never baked into a base model, and nothing here is a trading rule.

Scales:
  stock   (one row per security and session) the name's own group-state@1 components vs SPY, and its
          trend vs its sector ETF
  sector  group-state@1 components of the name's identity sector (what the company does, as of each
          month). Members are the month's liquid names in that sector, frozen per month. Also the
          sector code.
  market  (one row per session) the share of liquid names above their 20-session average, the share of
          sectors with >= 2 / >= 3 flags, and the 7-vote regime count (signals/market_regime/regime_vote.py)

Young names: a stock enters (its own rows, a month's liquid list, sector membership, market breadth) only
from its MIN_BARS-th bar on, counted as of each date. @1 kept a stock when it had MIN_BARS bars by the END
of the cache, so a name that had just listed could join a sector before it had the history
(research/training_leak_audit_2026-12-10: <= 0.04 sd, one test date in four).

Time rule: a value at session t uses daily bars up to and including t. It is stamped ``available_at``
= t 20:00 ET; market rows use the later of that and the regime row's own stamp. The join helpers match a
decision at time T to the latest row with available_at <= T. So any decision made during session t sees
session t-1, as the nightly live path would. A row older than ``MAX_STALE_DAYS`` is not joined: the
value is NaN, never carried forward.

Research inputs:
  Data/research/bars_1d_sip_adj_pit (PIT, delisted names included, 2016-01-04 .. 2026-09-24)
  Data/research/sector_identity/sector_identity_pit.parquet (signals/group_state/identity_sectors.py:
      SEC SIC as of each filing, monthly from 2016-01)
  Data/research/market_regime_training/daily_regime_training.parquet (signals.market_regime.training_panel:
      the live panel's formulas on SIP history from 2016 with 2015 warm-up; votes from 2016-03)

@2 (2026-12-14): starts 2017-01 (was 2019-06; momentum's rows start 2017-01), regime votes from the
training panel (the live panel starts mid-2021), and the as-of young-name rule above.

@3 (2026-12-15, checklist #51; user: a sector is a business identity, not a monthly price guess): sectors
come from identity_sectors.py instead of the monthly best-correlation assignment
(sector_history_pit, @1/@2). Under @2 a name counted only when its correlation margin was >= 0.05, so
after the 2020 crash (everything moved with the market) the confident share halved and the sector
columns were blank for 108 sessions. Every assigned liquid name now counts; ``ctx_sector_margin`` is
gone (an identity has no margin). research/sector_identity_2026-12-15.

    PYTHONPATH=. .venv/bin/python -m signals.group_state.feature_block
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state.mechanical import SECTOR_ETFS
from signals.group_state.state import build_panel, group_components, load_bars, stock_components

logger = logging.getLogger("group_state.feature_block")

BLOCK_VERSION = "context-block@3"
REPO = Path(__file__).resolve().parents[2]
BARS = REPO / "Data/research/bars_1d_sip_adj_pit"
SECURITIES = REPO / "Data/research/pit_universe/securities.parquet"
SECTORS = REPO / "Data/research/sector_identity/sector_identity_pit.parquet"     # identity_sectors.OUT
REGIME = REPO / "Data/research/market_regime_training/daily_regime_training.parquet"
OUT = REPO / "Data/research/context_block"
_TAG = BLOCK_VERSION.replace("@", "_v").replace("-", "_")
STOCK_FILE = OUT / f"{_TAG}_stock.parquet"       # what the exporters join (one place for the version)
MARKET_FILE = OUT / f"{_TAG}_market.parquet"
DEFAULT_START = "2017-01-01"

AVAILABLE_HOUR_ET = 20
MAX_STALE_DAYS = 5
LOOKBACK_SESSIONS = 150     # history before the first output session (SMA50, 60-session highs, slack)
LIQUID_N, MIN_PX = 1500, 5.0
MIN_BARS = 60               # bars a stock needs, as of the date, before it counts anywhere
SECTOR_MIN_MEMBERS = 20
MKT_MIN_NAMES, MKT_MIN_SECTORS = 200, 8
SECTOR_CODE = {etf: float(i) for i, etf in enumerate(SECTOR_ETFS)}

STOCK_COLS = {"rel_vs_sma50": "ctx_stk_rel_vs_sma50", "rel_slope20": "ctx_stk_rel_slope20",
              "rel_ret_60": "ctx_stk_rel_ret_60", "breadth20": "ctx_stk_above_sma20",
              "capture_asym20": "ctx_stk_capture_asym20", "lower_high_share": "ctx_stk_lower_high",
              "n_flags": "ctx_stk_n_flags"}
SECTOR_COLS = {"rel_vs_sma50": "ctx_sec_rel_vs_sma50", "rel_slope20": "ctx_sec_rel_slope20",
               "breadth20": "ctx_sec_breadth20", "capture_asym20": "ctx_sec_capture_asym20",
               "lower_high_share": "ctx_sec_lower_high_share", "n_flags": "ctx_sec_n_flags"}
VS_SECTOR_COLS = ["ctx_stk_vs_sec_slope20", "ctx_stk_vs_sec_vs_sma50"]
ID_COLS = ["ctx_sector_code"]
STOCK_FEATURES = list(STOCK_COLS.values()) + VS_SECTOR_COLS + list(SECTOR_COLS.values()) + ID_COLS
MARKET_FEATURES = ["ctx_mkt_breadth20", "ctx_mkt_sectors_weak", "ctx_mkt_sectors_breakdown",
                   "ctx_mkt_regime_votes"]


# ------------------------------------------------------------------ inputs
def available_at(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive NY session dates -> UTC stamps at AVAILABLE_HOUR_ET on that date."""
    local = (pd.DatetimeIndex(sessions) + pd.Timedelta(hours=AVAILABLE_HOUR_ET)).tz_localize("America/New_York")
    return local.tz_convert("UTC")


def load_research_bars(start: str) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    """(stock bars by sec_id, ETF bars incl. SPY, securities table) from the PIT research cache."""
    sec = pd.read_parquet(SECURITIES)
    sec = sec[(sec["kind"] == "stock") & sec["alias_of"].isna()]
    bars = {}
    for sid in sec["sec_id"]:
        p = BARS / f"{sid}.parquet"
        if p.exists():
            d = load_bars(p, start=start)
            if len(d):
                bars[sid] = d          # MIN_BARS is applied per date in build_block, not on the whole cache
    etfs = {e: load_bars(BARS / f"{e}.parquet", start=start) for e in ("SPY", *SECTOR_ETFS)}
    return bars, etfs, sec


def monthly_liquid(close: pd.DataFrame, dvol: pd.DataFrame, months,
                   seasoned: pd.DataFrame | None = None) -> dict[pd.Timestamp, list[str]]:
    """Per month start: the top LIQUID_N by median dollar volume over the 60 sessions before it, with
    >= 40 of those sessions traded and the last close >= MIN_PX (the rule in
    research/group_state_2026-11-30/03_historical_test.py), and (@2) MIN_BARS bars by the prior session."""
    sessions = close.index
    out = {}
    for m in months:
        prior = sessions[sessions < m]
        if len(prior) < 60:
            continue
        w = prior[-60:]
        med, cnt, px = dvol.loc[w].median(), dvol.loc[w].notna().sum(), close.loc[prior[-1]]
        ok = (cnt >= 40) & (px >= MIN_PX)
        if seasoned is not None:
            ok &= seasoned.loc[prior[-1]]
        out[m] = med[ok].sort_values(ascending=False).head(LIQUID_N).index.tolist()
    return out


def sector_frames(sectors: pd.DataFrame, sessions: pd.DatetimeIndex, names: pd.Index) -> pd.DataFrame:
    """Sector code per (session, name) from the month's identity sector; NaN = no sector (e.g. a shell)."""
    if "correlation" in sectors.columns:
        raise ValueError(f"{BLOCK_VERSION} takes identity sectors (signals/group_state/identity_sectors.py), "
                         "not the monthly correlation assignment")
    missing = {"sec_id", "snapshot_month", "sector_etf"} - set(sectors.columns)
    if missing:
        raise KeyError(f"sector table lacks {sorted(missing)}")
    s = sectors[sectors["sec_id"].isin(set(names))].copy()
    if s.duplicated(["sec_id", "snapshot_month"]).any():
        raise ValueError("sector table has more than one row per (sec_id, snapshot_month)")
    unknown = set(s["sector_etf"].dropna()) - set(SECTOR_CODE)
    if unknown:
        raise ValueError(f"unknown sector ETFs {sorted(unknown)}")
    s["month"] = pd.to_datetime(s["snapshot_month"])
    s["code"] = s["sector_etf"].map(SECTOR_CODE)
    month_of = pd.DatetimeIndex(sessions.to_period("M").to_timestamp())
    code = s.pivot_table(index="month", columns="sec_id", values="code", aggfunc="first")
    code = code.reindex(index=month_of, columns=names)
    code.index = sessions
    return code


# ------------------------------------------------------------------ scales
def sector_states(panel, spy_ret, code, liquid, sessions_out) -> dict[str, pd.DataFrame]:
    """group-state@1 components per sector ETF for ``sessions_out``: each month's members are its
    liquid names in that sector, frozen for the month and applied over the lookback (past prices only)."""
    ret = panel["ret"]
    sessions = ret.index
    frames: dict[str, list[pd.DataFrame]] = {etf: [] for etf in SECTOR_ETFS}
    for m, names in liquid.items():
        in_m = sessions_out[(sessions_out >= m) & (sessions_out < m + pd.offsets.MonthBegin(1))]
        if not len(in_m):
            continue
        first = in_m[0]
        lo = max(0, sessions.get_loc(first) - LOOKBACK_SESSIONS)
        span = sessions[lo: sessions.get_loc(in_m[-1]) + 1]
        cols = pd.Index([t for t in names if t in ret.columns])
        row_code = code.loc[first, cols]
        for etf in SECTOR_ETFS:
            mem = cols[(row_code == SECTOR_CODE[etf]).to_numpy()]
            if len(mem) < SECTOR_MIN_MEMBERS:
                continue
            sub = {k: v.loc[span, mem] for k, v in panel.items()}
            c = group_components(sub, list(mem), spy_ret.loc[span], min_members=SECTOR_MIN_MEMBERS)
            # coverage (as the stock scale): a session with < 20 members trading counts as a flat day
            # in group_components; mask windows where that is more than 10% of the window
            has = c["group_ret"].notna().astype(float)
            ok50 = has.rolling(50, min_periods=1).sum() >= 45
            ok20 = has.rolling(20, min_periods=1).sum() >= 18
            c["rel_vs_sma50"] = c["rel_vs_sma50"].where(ok50)
            for col in ("rel_slope20", "capture_asym20"):
                c[col] = c[col].where(ok20)
            c["n_flags"] = c["n_flags"].where(ok50 & ok20)
            frames[etf].append(c.loc[in_m, list(SECTOR_COLS)])
    return {etf: pd.concat(f).sort_index() for etf, f in frames.items() if f}


def vs_sector_trend(panel, etf_lvl: pd.DataFrame, code: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stock's 20-session slope and distance from its 50-session average, relative to the ETF of
    its sector that month (NaN before the ETF has history, e.g. XLC before 2018-06-19)."""
    lvl = panel["lvl"]
    slope = pd.DataFrame(np.nan, index=lvl.index, columns=lvl.columns)
    vs50 = slope.copy()
    for etf in SECTOR_ETFS:
        mask = code.eq(SECTOR_CODE[etf])
        if not mask.to_numpy().any():
            continue
        rel = lvl.div(etf_lvl[etf], axis=0)
        slope = slope.where(~mask, rel / rel.shift(20) - 1.0)
        vs50 = vs50.where(~mask, rel / rel.rolling(50, min_periods=50).mean() - 1.0)
    return slope, vs50


def build_block(bars: dict[str, pd.DataFrame], etfs: dict[str, pd.DataFrame], sectors: pd.DataFrame,
                regime: pd.DataFrame | None, *, start: str, end: str | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(stock_block keyed by (sec_id, session), market_block keyed by session)."""
    spy = etfs["SPY"]
    sessions = spy.index
    if end:
        sessions = sessions[sessions <= pd.Timestamp(end)]
    sessions_out = sessions[sessions >= pd.Timestamp(start)]
    if not len(sessions_out):
        raise ValueError(f"no sessions between {start} and {end}")
    if sessions.get_loc(sessions_out[0]) < LOOKBACK_SESSIONS:
        raise ValueError(f"bars start too late: need {LOOKBACK_SESSIONS} sessions before {start}")

    panel = {k: v.reindex(sessions) for k, v in build_panel(bars).items()}
    epanel = {k: v.reindex(sessions) for k, v in build_panel(etfs).items()}
    spy_ret = epanel["ret"]["SPY"]
    names = panel["ret"].columns
    close = pd.DataFrame({t: b["close"] for t, b in bars.items()}).reindex(index=sessions, columns=names)
    dvol = pd.DataFrame({t: b["close"] * b["volume"] for t, b in bars.items()}).reindex(index=sessions, columns=names)
    months = pd.date_range(sessions_out[0].to_period("M").to_timestamp(), sessions_out[-1], freq="MS")
    seasoned = close.notna().cumsum() >= MIN_BARS           # as of each session: no future bar counts
    liquid = monthly_liquid(close, dvol, months, seasoned)
    code = sector_frames(sectors, sessions, names)

    logger.info("stock components: %d names x %d sessions", len(names), len(sessions))
    stk = stock_components(panel, spy_ret)
    vs_slope, vs_50 = vs_sector_trend(panel, epanel["lvl"], code)
    logger.info("sector states: %d months", len(liquid))
    sec_state = sector_states(panel, spy_ret, code, liquid, sessions_out)

    # --- stock rows: every (security, session) with a bar in the output window
    present = (close.loc[sessions_out].notna() & seasoned.loc[sessions_out]).to_numpy()
    r_idx, c_idx = np.nonzero(present)
    pos = sessions.get_indexer(sessions_out)[r_idx]
    out = {"sec_id": names.to_numpy()[c_idx], "session": sessions_out.to_numpy()[r_idx]}
    for src, dst in STOCK_COLS.items():
        out[dst] = stk[src].to_numpy()[pos, c_idx]
    out["ctx_stk_vs_sec_slope20"] = vs_slope.to_numpy()[pos, c_idx]
    out["ctx_stk_vs_sec_vs_sma50"] = vs_50.to_numpy()[pos, c_idx]
    codes = code.to_numpy()[pos, c_idx]
    out["ctx_sector_code"] = codes
    for src, dst in SECTOR_COLS.items():
        vals = np.full(len(r_idx), np.nan)
        for etf, f in sec_state.items():
            sel = codes == SECTOR_CODE[etf]
            if sel.any():
                col = f[src].reindex(sessions_out).to_numpy()
                vals[sel] = col[r_idx[sel]]
        out[dst] = vals
    stock_block = pd.DataFrame(out)
    for c in STOCK_FEATURES:
        stock_block[c] = stock_block[c].astype("float32")
    stock_block["available_at"] = available_at(pd.DatetimeIndex(stock_block["session"]))

    # --- market rows
    above = stk["breadth20"].loc[sessions_out]
    liq_mask = pd.DataFrame(False, index=sessions_out, columns=names)
    for m, ns in liquid.items():
        rows = (sessions_out >= m) & (sessions_out < m + pd.offsets.MonthBegin(1))
        liq_mask.loc[rows, [t for t in ns if t in names]] = True
    valid = above.notna() & liq_mask
    n_valid = valid.sum(axis=1)
    mkt = pd.DataFrame(index=sessions_out)
    mkt["ctx_mkt_breadth20"] = (above.where(valid).sum(axis=1) / n_valid).where(n_valid >= MKT_MIN_NAMES)
    flags = pd.DataFrame({etf: f["n_flags"].reindex(sessions_out) for etf, f in sec_state.items()})
    known = flags.notna().sum(axis=1)
    mkt["ctx_mkt_sectors_weak"] = ((flags >= 2).sum(axis=1) / known).where(known >= MKT_MIN_SECTORS)
    mkt["ctx_mkt_sectors_breakdown"] = ((flags >= 3).sum(axis=1) / known).where(known >= MKT_MIN_SECTORS)
    stamp = pd.Series(available_at(sessions_out), index=sessions_out)
    if regime is not None and len(regime):
        from signals.market_regime.regime_vote import classify_frame
        r = regime.copy()
        r.index = pd.DatetimeIndex(pd.to_datetime(r["date"])).normalize()
        r = r[~r.index.duplicated(keep="last")]
        votes = classify_frame(r)["regime_vote_count"].reindex(sessions_out)
        mkt["ctx_mkt_regime_votes"] = votes
        r_at = pd.to_datetime(r["available_at"], utc=True).reindex(sessions_out)
        stamp = stamp.where(~(r_at.notna() & (r_at > stamp)), r_at)
    else:
        mkt["ctx_mkt_regime_votes"] = np.nan
    mkt = mkt.astype("float32")
    mkt["available_at"] = stamp
    market_block = mkt.rename_axis("session").reset_index()
    return stock_block, market_block


def attach_symbols(stock_block: pd.DataFrame, securities: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add the traded symbol. A (symbol, session) claimed by two securities (a reused ticker whose
    histories overlap) is dropped from both, and the count is returned for the manifest."""
    sym = securities.set_index("sec_id")["symbol"].str.upper()
    out = stock_block.assign(symbol=stock_block["sec_id"].map(sym))
    if out["symbol"].isna().any():
        raise ValueError(f"{int(out['symbol'].isna().sum())} rows have no symbol in the securities table")
    dup = out.duplicated(["symbol", "session"], keep=False)
    return out.loc[~dup].reset_index(drop=True), int(dup.sum())


# ------------------------------------------------------------------ joins
def _decision_ts(rows: pd.DataFrame, ts_col: str) -> pd.Series:
    ts = pd.to_datetime(rows[ts_col], utc=True)
    if ts.isna().any():
        raise ValueError(f"{int(ts.isna().sum())} rows have no decision time in {ts_col!r}")
    return ts


def join_stock_block(rows: pd.DataFrame, block: pd.DataFrame, *, ticker_col: str = "ticker",
                     ts_col: str = "timestamp") -> pd.DataFrame:
    """Left-join the stock block onto decision rows: per ticker, the latest block row with
    available_at <= the decision time and no older than MAX_STALE_DAYS. Adds ``ctx_block_session``."""
    left = rows.assign(_ts=_decision_ts(rows, ts_col), _sym=rows[ticker_col].astype(str).str.upper(),
                       _ord=np.arange(len(rows))).sort_values("_ts", kind="stable")
    right = (block[["symbol", "session", "available_at", *STOCK_FEATURES]]
             .rename(columns={"symbol": "_sym", "session": "ctx_block_session"})
             .assign(available_at=lambda d: pd.to_datetime(d["available_at"], utc=True))
             .sort_values("available_at", kind="stable"))
    m = pd.merge_asof(left, right, left_on="_ts", right_on="available_at", by="_sym",
                      direction="backward", tolerance=pd.Timedelta(days=MAX_STALE_DAYS))
    m = m.sort_values("_ord").drop(columns=["_ts", "_sym", "_ord", "available_at"])
    m.index = rows.index
    return m


def join_market_block(rows: pd.DataFrame, block: pd.DataFrame, *, ts_col: str = "timestamp") -> pd.DataFrame:
    """Left-join the market block: the latest session with available_at <= the decision time."""
    left = rows.assign(_ts=_decision_ts(rows, ts_col), _ord=np.arange(len(rows))).sort_values("_ts", kind="stable")
    right = (block[["session", "available_at", *MARKET_FEATURES]]
             .rename(columns={"session": "ctx_mkt_session"})
             .assign(available_at=lambda d: pd.to_datetime(d["available_at"], utc=True))
             .sort_values("available_at", kind="stable"))
    m = pd.merge_asof(left, right, left_on="_ts", right_on="available_at", direction="backward",
                      tolerance=pd.Timedelta(days=MAX_STALE_DAYS))
    m = m.sort_values("_ord").drop(columns=["_ts", "_ord", "available_at"])
    m.index = rows.index
    return m


# ------------------------------------------------------------------ CLI
def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default=DEFAULT_START, help="first output session")
    ap.add_argument("--end", default=None, help="last output session (default: end of the bars)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    from signals.group_state.identity_sectors import VERSION as SECTORS_VERSION
    if not SECTORS.exists():
        raise FileNotFoundError(f"{SECTORS} missing: build it with research/sector_identity_2026-12-15/"
                                "02_build_and_validate.py")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    load_from = (pd.Timestamp(args.start) - pd.Timedelta(days=330)).strftime("%Y-%m-%d")
    bars, etfs, sec = load_research_bars(load_from)
    sectors = pd.read_parquet(SECTORS)
    if not REGIME.exists():
        raise FileNotFoundError(f"{REGIME} missing: build it with python -m signals.market_regime.training_panel "
                                "--fetch --build (the regime votes come from it)")
    regime = pd.read_parquet(REGIME)
    logger.info("loaded %d stocks from %s", len(bars), load_from)
    stock_block, market_block = build_block(bars, etfs, sectors, regime, start=args.start, end=args.end)
    stock_block, n_dup = attach_symbols(stock_block, sec)

    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("stock", stock_block), ("market", market_block)):
        tmp = out / f"{_TAG}_{name}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(out / f"{_TAG}_{name}.parquet")
    manifest = {
        "version": BLOCK_VERSION, "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": _git_head(), "start": args.start, "end": str(stock_block["session"].max().date()),
        "inputs": {"bars": str(BARS.relative_to(REPO)), "sectors": str(SECTORS.relative_to(REPO)),
                   "sectors_version": SECTORS_VERSION,
                   "sectors_sha256": hashlib.sha256(SECTORS.read_bytes()).hexdigest()[:16],
                   "regime": str(REGIME.relative_to(REPO))},
        "rows": {"stock": len(stock_block), "market": len(market_block)},
        "dropped_duplicate_symbol_session_rows": n_dup,
        "available_at_rule": f"session {AVAILABLE_HOUR_ET}:00 ET (market: later of that and the regime stamp)",
        "max_stale_days": MAX_STALE_DAYS, "min_bars_as_of_date": MIN_BARS,
        "null_rate": {c: round(float(stock_block[c].isna().mean()), 4) for c in STOCK_FEATURES}
                     | {c: round(float(market_block[c].isna().mean()), 4) for c in MARKET_FEATURES},
    }
    (out / f"{_TAG}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
