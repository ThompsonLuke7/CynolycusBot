"""Nightly group-state shadow log (FORWARD evidence; nothing trades on it).

research/group_state_2026-11-30/PREREG.md, "Forward evaluation". Per completed session it appends:
  group_state_log.parquet  one row per (session, group): components + flags + label vs SPY (the
                           pre-registered label) and the QQQ-relative label (description only)
  context_log.parquet      one row per session: news flow of the AI core (available by the cutoff),
                           market regime, credit/banks, rotation leaders/laggards
  rotation_log.parquet     every v4 theme / sector ETF's relative slope + breadth per session
  membership/<YYYY-MM>.parquet  the month's frozen members (narrative + exposure), written once
  membership_sectors/<YYYY-MM>.parquet  the month's confident correlation sectors (PREREG Family A
                           rule), written once; each with >= 20 members is logged as group sector:<ETF>
  stock_state_log.parquet  one row per (session, liquid stock): the stock's own group-state@1
                           (multi-scale: market = regime, sector, AI group, stock)
Append-only: a (session, group) already logged is never rewritten. Sessions missed while the server
was down are filled on the next run from bars that existed then, flagged ``logged_late`` (news
uses the cutoff of the next open, so a late row never sees later news).

    PYTHONPATH=. .venv/bin/python -m signals.group_state.shadow_log
    PYTHONPATH=. .venv/bin/python -m signals.group_state.shadow_log --reconstruct 2024-06-01
      (writes reconstructed_history.parquet: DESCRIPTION, never forward evidence)
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
from datetime import datetime, time, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state import context as C
from signals.group_state.baskets import build_ai_trade_v1
from signals.group_state.mechanical import SECTOR_ETFS, correlation_sectors
from signals.group_state.state import (STATE_CODES, STATE_RULE_VERSION, build_panel, exposure_loadings,
                                       group_components, load_bars, stock_components)

logger = logging.getLogger("group_state.shadow")
REPO = Path(__file__).resolve().parents[2]
BARS = REPO / "Data/shared/bars/1d"
OUT = REPO / "Data/research/group_state_shadow"
V4_MAP = REPO / "themes/theme_expansion_legacy/data/theme_map_v4.csv"
PIT_SECURITIES = REPO / "Data/research/pit_universe/securities.parquet"
SHARED_UNIVERSE = REPO / "Data/shared/universe/shared_universe.csv"
ETFS = ("SPY", "QQQ", "HYG", "IEI", *C.SECTOR_ETFS)
LIQUID_N = 1500
FRESH_DAYS = 10          # liquid_stocks: last bar at most this many calendar days before the month
EXPOSURE_MIN_LOADING, EXPOSURE_MIN_T = 0.5, 3.0
HISTORY_DAYS = 760
NEWS_SESSIONS = 5
KEY_COLS = ["rel_vs_sma50", "rel_slope20", "breadth20", "capture_asym20", "lower_high_share", "n_flags", "state"]


def expected_session(now: datetime | None = None):
    """The latest session whose close (+30 min) has passed."""
    from core.calendar import is_trading_day, prev_trading_day
    from core.calendar.us_market_calendar import session_close_time
    import zoneinfo

    et = (now or datetime.now(timezone.utc)).astimezone(zoneinfo.ZoneInfo("America/New_York"))
    d = et.date()
    if is_trading_day(d):
        close = session_close_time(d)
        if et.time() >= time(close.hour, min(59, close.minute + 30)):
            return d
    return prev_trading_day(d)


def stock_tickers() -> set[str]:
    """Stocks only: PIT `stock` + shared-universe `stock`, minus anything either marks a fund/ETF."""
    s = pd.read_parquet(PIT_SECURITIES, columns=["symbol", "kind"])
    u = pd.read_csv(SHARED_UNIVERSE, usecols=["ticker", "asset_type", "type"])
    funds = set(s.loc[s["kind"] == "fund", "symbol"]) | set(u.loc[u["asset_type"].eq("etf") | u["type"].eq("ETF"), "ticker"])
    stocks = set(s.loc[s["kind"] == "stock", "symbol"]) | set(u.loc[u["asset_type"].eq("stock") | u["type"].eq("Stock"), "ticker"])
    return {t.upper() for t in stocks - funds}


def load_universe(start: pd.Timestamp) -> dict[str, pd.DataFrame]:
    out = {}
    for p in glob.glob(str(BARS / "*.parquet")):
        try:
            d = load_bars(Path(p), start=str(start.date()))
        except Exception:  # noqa: BLE001 - one unreadable file must not stop the log
            continue
        if len(d):
            out[Path(p).stem.upper()] = d
    return out


def liquid_stocks(bars: dict[str, pd.DataFrame], stocks: set[str], before: pd.Timestamp, n: int = LIQUID_N) -> list[str]:
    """Top ``n`` by median dollar volume of the last 60 bars before ``before``. The last bar must fall
    within FRESH_DAYS of ``before`` (fix 2026-12-01): a name whose cache stopped (acquired, renamed,
    delisted) otherwise stayed "liquid" on its old bars and was logged with components built on empty days."""
    rows = []
    for t, d in bars.items():
        if t not in stocks:
            continue
        w = d.loc[:before - pd.Timedelta(days=1)].tail(60)
        if len(w) < 40 or w["close"].iloc[-1] < 5 or w.index[-1] < before - pd.Timedelta(days=FRESH_DAYS):
            continue
        rows.append((t, float((w["close"] * w["volume"]).median())))
    return [t for t, _ in sorted(rows, key=lambda x: -x[1])[:n]]


def month_membership(month_start: pd.Timestamp, sessions: pd.DatetimeIndex, panel, basket, liquid, spy_ret,
                     *, write: bool = True) -> pd.DataFrame:
    """The month's frozen members: narrative core/subgroups/adjacent + exposure members, from data
    before the month's first session. Written once per month; later runs reuse the file.
    ``write=False`` (reconstruction) neither reads nor writes the forward files."""
    path = OUT / "membership" / f"{month_start:%Y-%m}.parquet"
    if write and path.exists():
        return pd.read_parquet(path)
    first = sessions[sessions >= month_start][0]
    core = [t for t in basket["core"] if t in panel["ret"].columns]
    core_ret = panel["ret"][core].loc[:first - pd.Timedelta(days=1)].mean(axis=1)
    univ = [t for t in liquid if t in panel["ret"].columns]
    load = exposure_loadings(panel["ret"][univ], core_ret, spy_ret, end=first)
    rows = [{"ticker": t, "group": g} for g, ms in basket["subgroups"].items() for t in ms]
    rows += [{"ticker": t, "group": g} for g, ms in basket["adjacent"].items() for t in ms]
    rows += [{"ticker": t, "group": "ai_core"} for t in basket["core"]]
    exp = load[(load["ai_loading"] >= EXPOSURE_MIN_LOADING) & (load["ai_tstat"] >= EXPOSURE_MIN_T)]
    rows += [{"ticker": t, "group": "ai_exposure"} for t in sorted(set(basket["core"]) | set(exp.index))]
    m = pd.DataFrame(rows)
    m = m.merge(load[["ai_loading", "ai_tstat"]], left_on="ticker", right_index=True, how="left")
    m["month"] = f"{month_start:%Y-%m}"
    m["basket_version"] = basket["version"]
    m["basket_sources"] = json.dumps(basket["sources"])
    m["exposure_from_session"] = str(first.date())
    m["written_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        m.to_parquet(tmp, index=False)
        tmp.replace(path)
    return m


def sector_membership(month_start: pd.Timestamp, sessions: pd.DatetimeIndex, panel, liquid,
                      *, write: bool = True) -> pd.DataFrame:
    """The month's confident correlation sectors (same rule as the historical test), written once."""
    path = OUT / "membership_sectors" / f"{month_start:%Y-%m}.parquet"
    if write and path.exists():
        return pd.read_parquet(path)
    first = sessions[sessions >= month_start][0]
    etfs = [e for e in SECTOR_ETFS if e in panel["ret"].columns]
    names = [t for t in liquid if t in panel["ret"].columns]
    cs = correlation_sectors(panel["ret"][names], panel["ret"][etfs], first)
    m = cs[cs["confident"]].reset_index()
    m["group"] = "sector:" + m["sector_etf"]
    m["month"] = f"{month_start:%Y-%m}"
    m["from_sessions_before"] = str(first.date())
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        m.to_parquet(tmp, index=False)
        tmp.replace(path)
    return m


def _min_members(n: int) -> int:
    return max(5, min(20, math.ceil(0.7 * n)))


def compute_rows(panel, members_by_month, groups, spy_ret, qqq_ret, sessions) -> pd.DataFrame:
    """Rows for ``sessions``. A session in month m uses month m's frozen members, applied over the
    whole lookback (a basket index rebuilt from its current constituents: past prices only)."""
    frames = []
    for month, m in members_by_month.items():
        sess_m = sessions[sessions.strftime("%Y-%m") == month]
        if not len(sess_m):
            continue
        for g in groups:
            members = [t for t in m.loc[m["group"] == g, "ticker"] if t in panel["ret"].columns]
            if not members:
                continue
            mm = _min_members(len(members))
            c = group_components(panel, members, spy_ret, min_members=mm)
            q = group_components(panel, members, qqq_ret, min_members=mm)[KEY_COLS].add_suffix("_qqq")
            f = c.join(q).loc[c.index.isin(sess_m)].copy()
            f.insert(0, "group", g)
            f["min_members"] = mm
            f["members_listed"] = len(members)
            frames.append(f)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    out.index.name = "session"
    return out.reset_index()


def _append(path: Path, new: pd.DataFrame, keys: list[str]) -> int:
    if new.empty:
        return 0
    old = pd.read_parquet(path) if path.exists() else None
    if old is not None:
        seen = set(map(tuple, old[keys].astype(str).to_numpy()))
        new = new[[tuple(r) not in seen for r in new[keys].astype(str).to_numpy()]]
        if new.empty:
            return 0
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(path)
    return int(len(new) - (0 if old is None else len(old)))


def _next_open_utc(session: pd.Timestamp) -> pd.Timestamp:
    from core.calendar import next_trading_day

    d = next_trading_day(session.date())
    return pd.Timestamp(datetime.combine(d, time(9, 30)), tz="America/New_York").tz_convert("UTC")


def run(*, reconstruct_from: str | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    basket = build_ai_trade_v1()
    expected = pd.Timestamp(expected_session(now))
    start = (pd.Timestamp(reconstruct_from) if reconstruct_from else expected) - pd.Timedelta(days=HISTORY_DAYS)
    bars = load_universe(start)
    if "SPY" not in bars or "QQQ" not in bars:
        raise RuntimeError("SPY/QQQ daily bars missing from the shared cache")
    last = bars["SPY"].index.max()
    stocks = stock_tickers()
    v4 = pd.read_csv(V4_MAP)
    log_path = OUT / "group_state_log.parquet"
    spy_sessions = bars["SPY"].index
    # Only COMPLETED sessions: a run during market hours (the server's startup catch-up) sees a
    # partial daily bar for today, and an append-only row must never be computed from one
    # (11-30 10:50 ET logged 11-30 from a partial bar; quarantined).
    spy_sessions = spy_sessions[spy_sessions <= expected]
    if reconstruct_from:
        todo = list(spy_sessions[spy_sessions >= pd.Timestamp(reconstruct_from)])
    else:
        done = set(pd.read_parquet(log_path, columns=["session"])["session"].astype(str)) if log_path.exists() else set()
        if done:
            latest_done = max(pd.Timestamp(x) for x in done)
            todo = [x for x in spy_sessions if x > latest_done]
        else:
            todo = [last]                   # the log starts at the first run's latest session
    if not todo:
        return {"sessions_logged": [], "cache_last_session": str(last.date()),
                "expected_session": str(expected.date()), "stale_cache": bool(last < expected)}
    month_starts = pd.date_range(min(todo).replace(day=1), last, freq="MS")
    liquid_by_month = {ms: liquid_stocks(bars, stocks, ms) for ms in month_starts}
    need = set(basket["core"]) | {t for v in basket["adjacent"].values() for t in v} \
        | set().union(*liquid_by_month.values()) | set(v4["ticker"].str.upper()) | set(ETFS)
    panel = build_panel({t: bars[t] for t in need if t in bars})
    spy_ret, qqq_ret = panel["ret"]["SPY"], panel["ret"]["QQQ"]
    sessions_all = panel["ret"].index
    members_by_month, sectors_by_month = {}, {}
    for ms in month_starts:
        key = f"{ms:%Y-%m}"
        ai = month_membership(ms, sessions_all, panel, basket, liquid_by_month[ms], spy_ret, write=not reconstruct_from)
        sec = sector_membership(ms, sessions_all, panel, liquid_by_month[ms], write=not reconstruct_from)
        sectors_by_month[key] = sec
        big = sec.groupby("group")["ticker"].count()
        sec_rows = sec[sec["group"].isin(big[big >= 20].index)][["ticker", "group"]]
        members_by_month[key] = pd.concat([ai[["ticker", "group"]], sec_rows], ignore_index=True)
    groups = ["ai_core", "ai_exposure", *basket["subgroups"], *basket["adjacent"],
              *sorted({g for m in members_by_month.values() for g in m["group"] if g.startswith("sector:")})]
    if reconstruct_from:
        rows = compute_rows(panel, members_by_month, groups, spy_ret, qqq_ret, pd.DatetimeIndex(todo))
        rows["reconstructed"] = True
        rows["state_rule"] = STATE_RULE_VERSION
        OUT.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(OUT / "reconstructed_history.parquet", index=False)
        return {"reconstructed_rows": int(len(rows)), "from": reconstruct_from, "to": str(last.date())}

    rows = compute_rows(panel, members_by_month, groups, spy_ret, qqq_ret, pd.DatetimeIndex(todo))
    stamp = now.isoformat(timespec="seconds")
    ctx_rows, rot_rows = [], []
    themes = {th: g["ticker"].str.upper().tolist() for th, g in v4.groupby("theme_1")}
    boards = C.rotation_board(panel, themes, spy_ret, pd.DatetimeIndex(todo))
    for s in todo:
        cutoff = min(pd.Timestamp(now), _next_open_utc(s))
        sess_idx = sessions_all[sessions_all <= s][-NEWS_SESSIONS:]
        pub_from = pd.Timestamp(datetime.combine(sess_idx[0].date(), time(0, 0)), tz="America/New_York").tz_convert("UTC")
        row = {"session": s, "logged_at_utc": stamp, "news_cutoff_utc": cutoff.isoformat(),
               "logged_late": bool(pd.Timestamp(now) > _next_open_utc(s)), "expected_session": str(expected.date()),
               "cache_last_session": str(last.date()), "stale_cache": bool(last < expected)}
        try:
            row.update(C.news_context(basket["core"], published_from=pub_from, cutoff=cutoff))
        except Exception as exc:  # noqa: BLE001 - news is context; the state rows still write
            row["news_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row.update(C.regime_context(cutoff.to_pydatetime()))
        row.update(C.credit_context(panel["ret"], s))
        board = boards[boards["session"] == s].sort_values("rel_slope20", ascending=False) if len(boards) else boards
        if not board.empty:
            row["rotation_leaders"] = json.dumps(board.head(5)[["group", "rel_slope20"]].round(4).values.tolist())
            row["rotation_laggards"] = json.dumps(board.tail(5)[["group", "rel_slope20"]].round(4).values.tolist())
            rot_rows.append(board.assign(logged_at_utc=stamp))
        ctx_rows.append(row)
    if len(rows):
        rows["logged_at_utc"] = stamp
        rows["state_rule"] = STATE_RULE_VERSION
        rows["basket_version"] = basket["version"]
        rows["logged_late"] = rows["session"].map(lambda s: bool(pd.Timestamp(now) > _next_open_utc(s)))
        rows["stale_cache"] = bool(last < expected)
    # stock scale: every liquid stock's own state (and its sector / AI groups) on the logged sessions
    stock_rows = []
    sc = stock_components(panel, spy_ret)
    inv_codes = {v: k for k, v in STATE_CODES.items()}
    for s in todo:
        key = f"{s:%Y-%m}"
        names = [t for t in set(liquid_by_month[pd.Timestamp(s).replace(day=1)]) | set(basket["core"])
                 if t in panel["ret"].columns]
        sec = sectors_by_month[key].set_index("ticker")
        ai = members_by_month[key]
        ai_groups = ai[~ai["group"].str.startswith("sector:")].groupby("ticker")["group"].apply(lambda g: ",".join(sorted(g)))
        f = pd.DataFrame({c: sc[c].loc[s, names] for c in ["rel_vs_sma50", "rel_slope20", "breadth20", "capture_asym20",
                                                            "lower_high_share", "n_flags", "state_code"]})
        f["state"] = f["state_code"].map(inv_codes)
        f["sector"] = sec["sector_etf"].reindex(f.index)
        f["sector_confident"] = sec["confident"].reindex(f.index)
        f["ai_groups"] = ai_groups.reindex(f.index)
        f["session"] = s
        f["logged_at_utc"] = stamp
        f["state_rule"] = STATE_RULE_VERSION
        stock_rows.append(f.rename_axis("ticker").reset_index())
    n_stock = _append(OUT / "stock_state_log.parquet", pd.concat(stock_rows), ["session", "ticker"]) if stock_rows else 0
    n_state = _append(log_path, rows, ["session", "group"]) if len(rows) else 0
    n_ctx = _append(OUT / "context_log.parquet", pd.DataFrame(ctx_rows), ["session"]) if ctx_rows else 0
    n_rot = _append(OUT / "rotation_log.parquet", pd.concat(rot_rows), ["session", "group"]) if rot_rows else 0
    summary = {"sessions_logged": [str(s.date()) for s in todo], "state_rows": n_state, "stock_rows": n_stock,
               "context_rows": n_ctx,
               "rotation_rows": n_rot, "cache_last_session": str(last.date()), "expected_session": str(expected.date()),
               "stale_cache": bool(last < expected)}
    if len(rows):
        latest = rows[rows["session"] == rows["session"].max()]
        summary["latest"] = latest[["group", "state", "n_flags", "rel_slope20", "breadth20", "state_qqq"]].round(3).to_dict(orient="records")
    if ctx_rows:
        summary["context"] = {k: v for k, v in ctx_rows[-1].items() if k.startswith(("news_net", "news_n", "regime", "xlf", "hyg", "rotation"))}
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reconstruct", default=None, help="YYYY-MM-DD: write reconstructed_history.parquet from this date")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(reconstruct_from=args.reconstruct)
    print(json.dumps(summary, indent=2, default=str))
    if summary.get("stale_cache"):
        logger.warning("daily bar cache ends %s but the latest completed session is %s: rows are for the cache's last session",
                       summary["cache_last_session"], summary["expected_session"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
