"""Weekly Theme Explorer archive: one map per week plus a rules-based week summary.

Each archived week is the explorer payload exactly as it was built (nodes,
links, ticker_index) plus a ``week`` block. No model writes the summary; the
same rules produce every week, so weeks can be compared:

* **Cutoff**: min(generated_at, data_available_at). The second is when the
  theme run published the memberships the map shows, so a later rebuild
  keeps its week. A naive timestamp is America/New_York, the clock of the
  host that builds the page. Older payloads have only generated_at.
* **Window**: the 5 sessions ending at the last session completed by the
  cutoff (a session counts as complete from 16:15 ET). Sessions come from the
  SPY daily bars. The ISO week of that last session is the archive key, and
  the latest map in a week replaces earlier ones.
* **Theme move**: median close-to-close return over the window for the
  theme's listed members. The payload keeps up to 80 top-scored primary
  members per theme. Members with a non-organic corporate-action gap in the
  window are left out (`core.corporate_actions`). A theme needs at least
  5 priced members to be ranked.
* **News flow**: distinct Finnhub headlines that name a member directly
  (relation_type ``direct_mention`` and ``is_direct_catalyst``). Event time
  must fall between the reference close and the last close of the window
  (7 calendar days, one weekend), and the record must have been stored by
  the cutoff. Storage time was not recorded before 2026-08-10, so those rows
  are admitted on event time alone. Attention is the per-day rate against
  the 28 days before the window (four weekends), shrunk toward 1 with
  5 pseudo-headlines so a theme going from 0 to 3 headlines is not a "surge". Attention is used only when coverage is comparable: at least
  200 headlines market-wide in the window, and a market-wide rate within
  0.5-2x of the baseline's. Finnhub coverage starts 2026-08-10 and ramps up
  ~10x through September, so earlier weeks fall back to moves alone.
* **Node colours**: ``theme_moves`` holds every theme's median move, share
  of names up and priced-name count, ranked or not, for the page to colour by.
* **Dominant narrative**: the ranked theme with the highest mean of
  |z(move)| and z(log attention), i.e. a large move, up or down, that the
  news also covered. Without usable attention: the largest |z(move)|.

Usage:
    python -m themes.dynamic_theme.viz.weekly_archive backfill --pages-repo <clone>
    python -m themes.dynamic_theme.viz.weekly_archive manifest
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from core.corporate_actions import suspect_sessions

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_ARCHIVE_DIR = _REPO / "themes" / "dynamic_theme" / "outputs" / "explorer_weeks"
DAILY_BARS_DIR = _REPO / "Data" / "shared" / "bars" / "1d"
NEWS_PATH = _REPO / "signals" / "news" / "data" / "processed" / "news_records.parquet"

MANIFEST_NAME = "index.json"
WEEK_FILE_RE = re.compile(r"^(\d{4}-W\d{2})\.json$")
METHOD_VERSION = "rules-v1"

ET = "America/New_York"
SESSION_COMPLETE_ET = pd.Timedelta(hours=16, minutes=15)
WINDOW_SESSIONS = 5
MIN_PRICED_MEMBERS = 5
ATTENTION_BASELINE_DAYS = 28
ATTENTION_PSEUDO_HEADLINES = 5  # added to the window, at the same rate to the baseline
CA_LOOKBACK_SESSIONS = 30  # history fed to the corporate-action volume baseline
STALE_PRICE_DAYS = 4       # cutoff more than this many days after window end
MIN_MARKET_HEADLINES = 200
MARKET_RATE_BAND = (0.5, 2.0)  # window vs baseline market-wide headlines per day
TOP_N = 3
MAX_CHANGE_NAMES = 12
MARKET_TICKERS = ("SPY", "QQQ")
NEWS_SOURCE = "finnhub"
_NEWS_COLUMNS = ["ticker", "headline", "source", "timestamp", "available_at",
                 "relation_type", "is_direct_catalyst", "catalyst_family", "url"]


# --------------------------------------------------------------------------- time

def to_et(value) -> pd.Timestamp:
    """Timestamp in America/New_York; a naive value is taken as already ET."""
    ts = pd.Timestamp(value)
    return ts.tz_localize(ET) if ts.tzinfo is None else ts.tz_convert(ET)


def map_cutoff(payload: dict) -> pd.Timestamp:
    generated = to_et(payload["generated_at"])
    available = payload.get("data_available_at")
    return min(generated, to_et(available)) if available else generated


def last_completed_session(cutoff: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp:
    """Latest session date whose regular session had closed by `cutoff`."""
    cutoff = to_et(cutoff)
    day = pd.Timestamp(cutoff.date())
    done = sessions[sessions < day]
    if day in sessions and cutoff - to_et(day) >= SESSION_COMPLETE_ET:
        return day
    if done.empty:
        raise ValueError(f"no completed session on or before {cutoff}")
    return done[-1]


def week_key(session: pd.Timestamp) -> str:
    iso = pd.Timestamp(session).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


# --------------------------------------------------------------------------- inputs

def _session_dates(timestamps: pd.Series) -> pd.DatetimeIndex:
    ts = pd.to_datetime(timestamps, utc=True).dt.tz_convert(ET)
    return pd.DatetimeIndex(ts.dt.tz_localize(None).dt.normalize())


def load_daily_frame(ticker: str, bars_dir: Path, since: pd.Timestamp) -> pd.DataFrame | None:
    path = bars_dir / f"{ticker}.parquet"
    if not path.is_file():
        return None
    df = pd.read_parquet(path, columns=["timestamp", "open", "close", "volume"])
    if df.empty:
        return None
    df.index = _session_dates(df["timestamp"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.loc[df.index >= since, ["open", "close", "volume"]]


def load_news(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Finnhub direct-mention headlines with event time in [start, end], one row
    per (ticker, headline). Times are UTC."""
    import pyarrow.dataset as ds

    dataset = ds.dataset(str(path))
    # timestamp is an ISO-8601 string: a coarse string filter, then an exact one.
    lo = (start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hi = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    flt = ((ds.field("timestamp") >= lo) & (ds.field("timestamp") <= hi)
           & (ds.field("source") == NEWS_SOURCE)
           & (ds.field("relation_type") == "direct_mention"))
    df = dataset.to_table(columns=_NEWS_COLUMNS, filter=flt).to_pandas()
    df = df[df["is_direct_catalyst"].fillna(0).astype(float) > 0]
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601", errors="coerce")
    available = df["available_at"].where(df["available_at"].ne("NaT"))
    df["av"] = pd.to_datetime(available, utc=True, format="ISO8601", errors="coerce")
    df = df.dropna(subset=["ts", "ticker", "headline"])
    df = df[(df["ts"] >= start.tz_convert("UTC")) & (df["ts"] <= end.tz_convert("UTC"))]
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df.sort_values("ts").drop_duplicates(["ticker", "headline"], keep="first")
    return df[["ticker", "headline", "ts", "av", "catalyst_family", "url"]].reset_index(drop=True)


@dataclass
class WeekInputs:
    """Prices and news for one or more weeks, loaded once."""

    sessions: pd.DatetimeIndex
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    news: pd.DataFrame | None = None
    news_error: str | None = None


def payload_tickers(payload: dict) -> set[str]:
    return {str(m["ticker"]) for n in payload.get("nodes", []) for m in n.get("members", [])}


def load_inputs(
    payloads: list[dict],
    *,
    bars_dir: Path = DAILY_BARS_DIR,
    news_path: Path = NEWS_PATH,
) -> WeekInputs:
    spy = load_daily_frame("SPY", bars_dir, pd.Timestamp("1990-01-01"))
    if spy is None or spy.empty:
        raise FileNotFoundError(f"SPY daily bars missing under {bars_dir}; they define the session calendar")
    sessions = pd.DatetimeIndex(spy.index)
    cutoffs = [map_cutoff(p) for p in payloads]
    first_end = min(last_completed_session(c, sessions) for c in cutoffs)
    pos = max(0, sessions.get_loc(first_end) - WINDOW_SESSIONS - CA_LOOKBACK_SESSIONS)
    since = sessions[pos]

    tickers = set(MARKET_TICKERS)
    for p in payloads:
        tickers |= payload_tickers(p)
    frames = {}
    for t in sorted(tickers):
        df = load_daily_frame(t, bars_dir, since)
        if df is not None and not df.empty:
            frames[t] = df
    inputs = WeekInputs(sessions=sessions, frames=frames)

    news_start = to_et(since) - pd.Timedelta(days=ATTENTION_BASELINE_DAYS + 7)
    news_end = max(cutoffs)
    try:
        inputs.news = load_news(news_path, news_start, news_end)
    except Exception as exc:  # the map is still worth publishing without news
        inputs.news_error = f"news unavailable: {type(exc).__name__}: {exc}"
        logger.warning("Theme Explorer week summary: %s", inputs.news_error)
    logger.info("week inputs: %d sessions, %d/%d tickers priced, %s headlines",
                len(sessions), len(frames), len(tickers),
                "no" if inputs.news is None else f"{len(inputs.news):,}")
    return inputs


# --------------------------------------------------------------------------- stats

def window_returns(frames: dict[str, pd.DataFrame], tickers: set[str], start_ref: pd.Timestamp,
                   end: pd.Timestamp) -> tuple[dict[str, float], int]:
    """{ticker: close(end)/close(start_ref)-1} and the count dropped for a
    non-organic corporate-action gap inside (start_ref, end]."""
    out, dropped = {}, 0
    for ticker in sorted(tickers):
        df = frames.get(ticker)
        if df is None or start_ref not in df.index or end not in df.index:
            continue
        seg = df.loc[:end].tail(CA_LOOKBACK_SESSIONS + WINDOW_SESSIONS + 1)
        flags = suspect_sessions(seg)
        if not flags.empty:
            flags = flags[~flags["organic"].astype(bool)]
            if any(start_ref < pd.Timestamp(i) <= end for i in flags["idx"]):
                dropped += 1
                continue
        c0, c1 = float(df.at[start_ref, "close"]), float(df.at[end, "close"])
        if c0 > 0 and np.isfinite(c0) and np.isfinite(c1):
            out[ticker] = c1 / c0 - 1.0
    return out, dropped


def pretty(name: str) -> str:
    text = str(name).removeprefix("emerging::").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _zscores(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    sd = arr.std()
    return [0.0] * len(arr) if not np.isfinite(sd) or sd == 0 else list((arr - arr.mean()) / sd)


def _theme_stat(node: dict, rets: dict[str, float]) -> dict:
    members = [str(m["ticker"]) for m in node.get("members", [])]
    vals = [rets[t] for t in members if t in rets]
    stat = {"id": node["id"], "label": pretty(node.get("label") or node["id"]),
            "parent": node.get("parent", ""), "status": node.get("status", "established"),
            "n": len(vals), "n_listed": len(members), "move": None, "breadth": None}
    if vals:
        stat["move"] = round(float(np.median(vals)), 4)
        stat["breadth"] = round(float(np.mean([v > 0 for v in vals])), 3)
    return stat


def _attention(news: pd.DataFrame, members: set[str], start: pd.Timestamp,
               end: pd.Timestamp) -> dict:
    rows = news[news["ticker"].isin(members)]
    base_start = start - pd.Timedelta(days=ATTENTION_BASELINE_DAYS)
    cur = rows[(rows["ts"] > start) & (rows["ts"] <= end)]
    base = rows[(rows["ts"] > base_start) & (rows["ts"] <= start)]
    n_cur, n_base = int(cur["headline"].nunique()), int(base["headline"].nunique())
    cur_days = max((end - start) / pd.Timedelta(days=1), 1.0)
    k = ATTENTION_PSEUDO_HEADLINES
    ratio = ((n_cur + k) / cur_days) / ((n_base + k * ATTENTION_BASELINE_DAYS / cur_days) / ATTENTION_BASELINE_DAYS)
    return {"headlines": n_cur, "baseline": n_base, "attention": round(float(ratio), 2)}


def _headlines(news: pd.DataFrame, members: set[str], start: pd.Timestamp,
               end: pd.Timestamp, limit: int = TOP_N) -> list[dict]:
    rows = news[news["ticker"].isin(members) & (news["ts"] > start) & (news["ts"] <= end)]
    if rows.empty:
        return []
    grouped = (rows.groupby("headline")
               .agg(tickers=("ticker", lambda s: sorted(set(s))), ts=("ts", "max"), url=("url", "first"))
               .reset_index())
    grouped["n"] = grouped["tickers"].map(len)
    grouped = grouped.sort_values(["n", "ts"], ascending=[False, False]).head(limit)
    out = []
    for r in grouped.itertuples():
        url = str(r.url) if isinstance(r.url, str) and r.url.startswith(("https://", "http://")) else ""
        out.append({"headline": r.headline, "tickers": r.tickers[:6],
                    "date": r.ts.tz_convert(ET).strftime("%Y-%m-%d"), "url": url})
    return out


def _fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def compose_summary(dominant: dict | None, market: dict, up_share: float | None,
                    best_family: dict | None, worst_family: dict | None) -> str:
    parts = []
    tape = [f"{k} {_fmt_pct(v)}" for k, v in market.items() if v is not None]
    if up_share is not None:
        tape.append(f"{up_share:.0%} of themes rose")
        spy_move = market.get("SPY")
        if up_share <= 0.25:
            mood = "Broad selloff" if spy_move is not None and spy_move <= -0.01 else "Weak breadth"
        elif up_share >= 0.75:
            mood = "Broad rally" if spy_move is not None and spy_move >= 0.01 else "Strong breadth"
        else:
            mood = "Mixed week"
        parts.append(f"{mood}: " + ", ".join(tape) + ".")
    elif tape:
        parts.append("Tape: " + ", ".join(tape) + ".")
    if dominant and dominant.get("move") is not None:
        verb = "rallied" if dominant["move"] >= 0 else "fell"
        spy = market.get("SPY")
        against = (spy is not None and abs(spy) >= 0.01 and (spy > 0) != (dominant["move"] > 0))
        text = (f"Dominant story: {dominant['label']} {verb} {_fmt_pct(dominant['move'])}"
                f"{' against the tape' if against else ''} (median of {dominant['n']} names, "
                f"{dominant['breadth']:.0%} up)")
        if dominant.get("attention") is not None:
            text += f", news flow {dominant['attention']:.1f}x its 4-week pace"
        parts.append(text + ".")
    if best_family and worst_family and best_family["id"] != worst_family["id"]:
        parts.append(f"Strongest family {best_family['label']} ({_fmt_pct(best_family['move'])}), "
                     f"weakest {worst_family['label']} ({_fmt_pct(worst_family['move'])}).")
    return " ".join(parts)


def _changes(payload: dict, prev: dict | None) -> dict:
    cur = {n["id"] for n in payload["nodes"] if n.get("status", "established") == "established"}
    emerging = sorted(n["id"] for n in payload["nodes"] if n.get("status") == "provisional")
    out = {"vs": None, "new": [], "dropped": [], "n_new": 0, "n_dropped": 0,
           "emerging": emerging[:MAX_CHANGE_NAMES], "n_emerging": len(emerging)}
    if prev is None:
        return out
    old = {n["id"] for n in prev["nodes"] if n.get("status", "established") == "established"}
    new, dropped = sorted(cur - old), sorted(old - cur)
    out.update({"vs": (prev.get("week") or {}).get("key"), "new": new[:MAX_CHANGE_NAMES],
                "dropped": dropped[:MAX_CHANGE_NAMES], "n_new": len(new), "n_dropped": len(dropped)})
    return out


def summarize_week(payload: dict, prev: dict | None, inputs: WeekInputs) -> dict:
    """The ``week`` block for one payload: window, theme moves, news, changes."""
    sessions = inputs.sessions
    cutoff = map_cutoff(payload)
    end = last_completed_session(cutoff, sessions)
    end_pos = sessions.get_loc(end)
    if end_pos < WINDOW_SESSIONS:
        raise ValueError(f"not enough sessions before {end.date()} for a {WINDOW_SESSIONS}-session window")
    start_ref = sessions[end_pos - WINDOW_SESSIONS]
    window_first = sessions[end_pos - WINDOW_SESSIONS + 1]
    start_ts = to_et(start_ref) + pd.Timedelta(hours=16)  # news after the reference close
    end_ts = to_et(end) + pd.Timedelta(hours=16)          # ... up to the window's last close

    week = {"key": week_key(end), "method": METHOD_VERSION, "cutoff": cutoff.isoformat(),
            "window_start": window_first.strftime("%Y-%m-%d"), "window_end": end.strftime("%Y-%m-%d"),
            "label": f"Week ending {end.strftime('%a %b')} {end.day}, {end.year}", "notes": []}
    if (cutoff.normalize().tz_localize(None) - end).days > STALE_PRICE_DAYS:
        week["notes"].append(f"Price data ends {end.date()}, {(cutoff.tz_localize(None) - end).days} days "
                             "before the map was built.")

    rets, dropped = window_returns(inputs.frames, payload_tickers(payload) | set(MARKET_TICKERS),
                                   start_ref, end)
    if dropped:
        week["notes"].append(f"{dropped} members with a corporate-action gap left out of moves.")
    market = {t: (round(rets[t], 4) if t in rets else None) for t in MARKET_TICKERS}

    stats = [_theme_stat(n, rets) for n in payload["nodes"]]
    ranked = [s for s in stats if s["status"] == "established" and s["n"] >= MIN_PRICED_MEMBERS]
    members_by_id = {n["id"]: {str(m["ticker"]) for m in n.get("members", [])} for n in payload["nodes"]}

    news, use_attention = inputs.news, False
    if news is not None:
        visible = news[news["av"].isna() | (news["av"] <= cutoff.tz_convert("UTC"))]
        utc_start, utc_end = start_ts.tz_convert("UTC"), end_ts.tz_convert("UTC")
        all_news = _attention(visible, set(visible["ticker"]), utc_start, utc_end)
        rate = ((all_news["headlines"] / max((utc_end - utc_start) / pd.Timedelta(days=1), 1.0))
                / max(all_news["baseline"] / ATTENTION_BASELINE_DAYS, 1e-9))
        week["news_coverage"] = {"window": all_news["headlines"], "baseline": all_news["baseline"],
                                 "rate_vs_baseline": round(float(min(rate, 1e6)), 2)}
        use_attention = (all_news["headlines"] >= MIN_MARKET_HEADLINES
                         and MARKET_RATE_BAND[0] <= rate <= MARKET_RATE_BAND[1])
        if use_attention:
            for s in ranked:
                s.update(_attention(visible, members_by_id[s["id"]], utc_start, utc_end))
        else:
            week["notes"].append(
                f"News coverage not comparable with the 4 weeks before ({all_news['headlines']} vs "
                f"{all_news['baseline']} headlines market-wide), so news flow is not used this week.")
    elif inputs.news_error:
        week["notes"].append(inputs.news_error)

    dominant = None
    if ranked:
        z_move = [abs(z) for z in _zscores([s["move"] for s in ranked])]
        if use_attention:
            z_att = _zscores([math.log(s["attention"]) for s in ranked])
            scores = [(a + b) / 2 for a, b in zip(z_move, z_att)]
        else:
            scores = z_move
        dominant = dict(ranked[int(np.argmax(scores))])
        if news is not None:
            dominant["headlines_list"] = _headlines(visible, members_by_id[dominant["id"]], utc_start, utc_end)

    by_move = sorted(ranked, key=lambda s: s["move"], reverse=True)
    families = []
    for parent in sorted({s["parent"] for s in stats if s["status"] == "established"}):
        tickers = set().union(*(members_by_id[n["id"]] for n in payload["nodes"]
                                if n.get("parent") == parent and n.get("status", "established") == "established"))
        vals = [rets[t] for t in tickers if t in rets]
        if len(vals) >= 2 * MIN_PRICED_MEMBERS:
            families.append({"id": parent, "label": pretty(parent), "n": len(vals),
                             "move": round(float(np.median(vals)), 4),
                             "breadth": round(float(np.mean([v > 0 for v in vals])), 3)})
    families.sort(key=lambda f: f["move"], reverse=True)
    up_share = round(float(np.mean([s["move"] > 0 for s in ranked])), 3) if ranked else None

    def slim(s):
        return {k: s[k] for k in ("id", "label", "parent", "n", "move", "breadth", "attention", "headlines") if k in s}

    week.update({
        "market": market,
        "themes_ranked": len(ranked),
        "themes_up_share": up_share,
        "dominant": None if dominant is None else {**slim(dominant), "headlines_list": dominant.get("headlines_list", [])},
        "leaders": [slim(s) for s in by_move[:TOP_N]],
        "laggards": [slim(s) for s in by_move[::-1][:TOP_N]],
        "attention": ([slim(s) for s in sorted(ranked, key=lambda s: s["attention"], reverse=True)
                       if s["headlines"] >= 5][:TOP_N] if use_attention else []),
        "families": {"best": families[0] if families else None,
                     "worst": families[-1] if len(families) > 1 else None},
        "changes": _changes(payload, prev),
        # every theme with a priced member: [median move, share up, priced names]; the
        # page colours nodes by it and decides itself how many names are enough
        "theme_moves": {s["id"]: [s["move"], s["breadth"], s["n"]] for s in stats if s["n"] > 0},
    })
    week["summary"] = compose_summary(week["dominant"], market, up_share,
                                      week["families"]["best"], week["families"]["worst"])
    return week


# --------------------------------------------------------------------------- archive

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def list_weeks(archive_dir: Path) -> list[str]:
    if not archive_dir.is_dir():
        return []
    return sorted(m.group(1) for p in archive_dir.iterdir() if (m := WEEK_FILE_RE.match(p.name)))


def read_week(archive_dir: Path, key: str) -> dict:
    return json.loads((archive_dir / f"{key}.json").read_text(encoding="utf-8"))


def previous_week(archive_dir: Path, key: str) -> dict | None:
    earlier = [k for k in list_weeks(archive_dir) if k < key]
    return read_week(archive_dir, earlier[-1]) if earlier else None


def write_week(archive_dir: Path, payload: dict) -> Path:
    key = payload["week"]["key"]
    path = archive_dir / f"{key}.json"
    _atomic_write(path, json.dumps(payload, separators=(",", ":")))
    return path


def rebuild_manifest(archive_dir: Path) -> dict:
    """Write index.json from the week files present, newest first."""
    weeks = []
    for key in reversed(list_weeks(archive_dir)):
        doc = read_week(archive_dir, key)
        wk = doc.get("week") or {}
        dom = wk.get("dominant") or {}
        weeks.append({"key": key, "label": wk.get("label", key), "window_end": wk.get("window_end"),
                      "generated_at": doc.get("generated_at"), "as_of": doc.get("as_of"),
                      "n_themes": doc.get("n_themes"), "n_tickers": doc.get("n_tickers"),
                      "dominant": dom.get("label"), "dominant_move": dom.get("move"),
                      "summary": wk.get("summary", "")})
    manifest = {"method": METHOD_VERSION, "weeks": weeks}
    _atomic_write(archive_dir / MANIFEST_NAME, json.dumps(manifest, separators=(",", ":")))
    return manifest


def attach_week(payload: dict, archive_dir: Path = DEFAULT_ARCHIVE_DIR,
                inputs: WeekInputs | None = None) -> dict:
    """Return the payload with its ``week`` block, diffed against the archived
    week before it. A failed summary is recorded, not raised: the map is still
    published and the page shows why the summary is missing."""
    out = dict(payload)
    try:
        inputs = inputs or load_inputs([payload])
        key = week_key(last_completed_session(map_cutoff(payload), inputs.sessions))
        out["week"] = summarize_week(payload, previous_week(archive_dir, key), inputs)
    except Exception as exc:
        logger.warning("Theme Explorer week summary failed: %s: %s", type(exc).__name__, exc)
        out.setdefault("week", None)
        out["week_error"] = f"{type(exc).__name__}: {exc}"
    return out


def archive_current(payload: dict, archive_dir: Path = DEFAULT_ARCHIVE_DIR) -> Path | None:
    """Store a payload that has a week block and refresh the manifest."""
    if not payload.get("week"):
        return None
    path = write_week(archive_dir, payload)
    rebuild_manifest(archive_dir)
    return path


# --------------------------------------------------------------------------- backfill

_DATA_PREFIX = "const DATA = "
_PAGE_PATHS = ("docs/index.html", "theme-explorer/index.html")


def payload_from_html(html: str) -> dict:
    i = html.index(_DATA_PREFIX) + len(_DATA_PREFIX)
    j = html.index("\n", i)
    return json.loads(html[i:j].rstrip().rstrip(";"))


def published_payloads(pages_repo: Path) -> list[dict]:
    """Every explorer payload in the Pages repository's history, oldest first."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(pages_repo), *args], check=True,
                              capture_output=True, text=True).stdout
    out = []
    for line in git("log", "--reverse", "--format=%H", "--", *_PAGE_PATHS).split():
        changed = git("show", "--pretty=", "--name-only", line).split()
        for path in _PAGE_PATHS:
            if path in changed:
                out.append(payload_from_html(git("show", f"{line}:{path}")))
                break
    return out


def backfill(pages_repo: Path, archive_dir: Path = DEFAULT_ARCHIVE_DIR, *,
             force: bool = False) -> list[str]:
    """Archive the latest published map of every week in the Pages history.
    Existing week files are kept unless `force`. Returns the keys written."""
    payloads = published_payloads(pages_repo)
    if not payloads:
        raise ValueError(f"no Theme Explorer pages found in {pages_repo}")
    inputs = load_inputs(payloads)
    latest: dict[str, dict] = {}
    for p in payloads:
        key = week_key(last_completed_session(map_cutoff(p), inputs.sessions))
        if key not in latest or map_cutoff(p) >= map_cutoff(latest[key]):
            latest[key] = p

    existing = set(list_weeks(archive_dir))
    written = []
    for key in sorted(latest):
        if key in existing and not force:
            continue
        payload = {k: v for k, v in latest[key].items() if k not in ("week", "week_error")}
        payload["week"] = summarize_week(payload, previous_week(archive_dir, key), inputs)
        payload["week"]["backfilled"] = True
        write_week(archive_dir, payload)
        written.append(key)
        logger.info("%s: %s", key, payload["week"]["summary"])
    rebuild_manifest(archive_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill", help="archive past weeks from the Pages repo history")
    b.add_argument("--pages-repo", type=Path, required=True, help="local clone of the Pages repository")
    b.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    b.add_argument("--force", action="store_true", help="rewrite weeks already archived")
    m = sub.add_parser("manifest", help="rebuild index.json from the archived week files")
    m.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    args = ap.parse_args(argv)
    if args.cmd == "backfill":
        keys = backfill(args.pages_repo, args.archive_dir, force=args.force)
        print(f"archived {len(keys)} weeks into {args.archive_dir}: {', '.join(keys) or 'none'}")
    else:
        manifest = rebuild_manifest(args.archive_dir)
        print(f"manifest lists {len(manifest['weeks'])} weeks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
