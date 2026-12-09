"""Nightly runner, backfill and report for the level-fade shadow trader (research only, no orders).

    # forward: every registered version, every completed session since its forward_from not yet logged
    PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --auto
    # development replay (sessions before forward_from; the sealed Oct-Nov window is skipped)
    PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --backfill 2026-06-17 2026-12-04
    PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --session 2026-12-04
    PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --report
"""
from __future__ import annotations

import argparse
import logging
import subprocess
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

from strategies.level_fade_shadow import config as C
from strategies.level_fade_shadow import ledger
from strategies.level_fade_shadow.data import CACHE_ROOT, PrintStore, alpaca_print_fetcher, check_complete, minute_bars, prior_atr
from strategies.level_fade_shadow.engine import run_session
from strategies.level_fade_shadow.levels import ET, ladder_index, minute_level_sets, session_levels
from strategies.level_fade_shadow.pricing import arm_contracts, price_arm, tracking_corr

logger = logging.getLogger("level_fade_shadow")
REPO = Path(__file__).resolve().parents[2]
MIN_LADDERS = 60          # fewer RTH ladder snapshots than this: the session is logged as no_levels


def _git_state() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "strategies/level_fade_shadow"], cwd=REPO,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": sha, "package_dirty": dirty}
    except Exception as exc:  # noqa: BLE001 - provenance only
        return {"commit": None, "error": str(exc)}


def latest_completed_session(now: datetime | None = None) -> date:
    """Newest session whose close plus 30 minutes has passed (option prints are 15 minutes late)."""
    from core.calendar.us_market_calendar import is_trading_day, prev_trading_day, session_close_time
    from zoneinfo import ZoneInfo
    et = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(ET))
    d = et.date()
    if is_trading_day(d):
        close = datetime.combine(d, session_close_time(d), tzinfo=et.tzinfo)
        if et >= close + timedelta(minutes=30):
            return d
    return prev_trading_day(d)


def run_one(session: date, cfg: C.RuleConfig, *, fetcher=None, cache_root: Path = CACHE_ROOT,
            ladder_root: Path | None = None, now: datetime | None = None) -> dict:
    """Replay one session; returns the ledger record (session info + trades). Writes nothing."""
    from core.calendar.us_market_calendar import is_trading_day, prev_trading_day, session_close_time
    if not is_trading_day(session):
        raise ValueError(f"{session} is not a trading day")
    ledger.phase(session, cfg)                       # raises on the sealed window
    if session > latest_completed_session(now):
        raise ValueError(f"{session} is not complete yet (needs close + 30 min)")
    prev = prev_trading_day(session)
    cache = cache_root / session.isoformat()
    ext = minute_bars(cfg.symbol, session, prev, cache)
    close_t = session_close_time(session)
    day = ext[ext.index.date == session]
    rth = day[(day.index.time >= time(9, 30)) & (day.index.time < close_t)]
    check_complete(rth, session)
    fixed = session_levels(ext, session, prev)
    atr = prior_atr(cfg.symbol, session, cfg.atr_days, cache)
    ladders = ladder_index(cfg.symbol, session, **({"root": ladder_root} if ladder_root else {}))
    rth_open = pd.Timestamp(datetime.combine(session, time(9, 30)), tz=ET).tz_convert("UTC")
    rth_close = pd.Timestamp(datetime.combine(session, close_t), tz=ET).tz_convert("UTC")
    in_rth = [s for s, _ in ladders if rth_open <= pd.Timestamp(s) <= rth_close]
    record = {"session": session.isoformat(), "rule_version": cfg.version, "phase": ledger.phase(session, cfg),
              "logged_at": datetime.now(timezone.utc).isoformat(), "code": _git_state(), "atr": atr,
              "session_levels": {lv.source: lv.price for lv in fixed}, "rth_bars": len(rth),
              "ladders_rth": len(in_rth),
              "first_ladder_et": pd.Timestamp(in_rth[0]).tz_convert(ET).strftime("%H:%M") if in_rth else None,
              "trades": [], "checks": {}}
    lat = latest_completed_session(now)
    record["logged_late"] = record["phase"] == "forward" and lat > session and (lat - session).days > 4
    if len(in_rth) < MIN_LADDERS:
        record["status"] = "no_levels"
        return record
    level_sets = minute_level_sets(rth.index, ladders, fixed, cfg)
    trades, diag = run_session(rth[["open", "high", "low", "close"]], level_sets, atr, cfg, session)
    record["engine"] = diag
    record["status"] = "ok"
    if not trades:
        return record
    letf = {}
    for root in {cfg.bull_letf, cfg.bear_letf}:
        b = minute_bars(root, session, prev, cache)
        letf[root] = b[b.index.date == session]["close"]
    store = PrintStore(session, cache, fetcher or alpaca_print_fetcher())
    seen: dict[str, dict] = {}
    for t in trades:
        root = cfg.bear_letf if t.side == "short" else cfg.bull_letf
        lp = letf[root].get(t.entry_bar)
        rec = t.to_record()
        rec["letf_price"] = None if lp is None or pd.isna(lp) else float(lp)
        contracts = arm_contracts(t, rec["letf_price"], store, cfg)
        rec["arms"] = {arm: price_arm(legs, t, store, cfg) for arm, legs in contracts.items()}
        for legs in contracts.values():
            for sym, _ in legs:
                if sym not in seen:
                    corr, n = tracking_corr(store.get(sym), rth["close"])   # always vs QQQ
                    seen[sym] = {"corr_1m": corr, "pairs": n, "prints": len(store.get(sym))}
        record["trades"].append(rec)
    record["checks"]["tracking"] = seen
    record["checks"]["prints_fetched"] = store.fetched
    record["checks"]["tracking_flags"] = [s for s, v in seen.items() if v["corr_1m"] is not None and
                                          (abs(v["corr_1m"]) < 0.2 or (v["corr_1m"] > 0) != _expect_positive(s))]
    return record


def _root_of(sym: str) -> str:
    return "".join(ch for ch in sym[:6] if ch.isalpha())


def _expect_positive(sym: str) -> bool:
    root, cp = _root_of(sym), sym[len(_root_of(sym)) + 6]
    return (cp == "C") != (root == "SQQQ")


def run_auto(now: datetime | None = None) -> list[str]:
    from core.calendar.us_market_calendar import is_trading_day, next_trading_day
    done = []
    last = latest_completed_session(now)
    for cfg in C.VERSIONS.values():
        d = cfg.forward_from
        while d <= last:
            if is_trading_day(d) and not C.is_sealed(d) and not ledger.exists(d, cfg):
                try:
                    rec = run_one(d, cfg, now=now)
                    ledger.write(d, cfg, rec)
                    done.append(f"{cfg.version} {d} {rec['status']} trades={len(rec['trades'])}")
                except Exception as exc:  # noqa: BLE001 - nothing written; retried on the next run
                    logger.exception("forward %s %s failed", cfg.version, d)
                    done.append(f"{cfg.version} {d} ERROR {exc}")
            d = next_trading_day(d)
    return done


def run_backfill(start: date, end: date, cfg: C.RuleConfig) -> list[str]:
    from core.calendar.us_market_calendar import is_trading_day, next_trading_day
    out = []
    d = start if is_trading_day(start) else next_trading_day(start)
    while d <= min(end, cfg.forward_from - timedelta(days=1)):
        if not C.is_sealed(d):
            try:
                rec = run_one(d, cfg)
                ledger.write(d, cfg, rec)
                out.append(f"{d} {rec['status']} trades={len(rec['trades'])}")
            except Exception as exc:  # noqa: BLE001 - one bad development day must not stop the replay
                logger.error("backfill %s failed: %s", d, exc)
                out.append(f"{d} ERROR {exc}")
        d = next_trading_day(d)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--session")
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--version", default="levelfade@1")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = C.get(a.version)
    failed = False
    if a.auto:
        for line in run_auto():
            print(line)
            failed |= " ERROR " in line
    if a.session:
        d = date.fromisoformat(a.session)
        rec = run_one(d, cfg)
        print(ledger.write(d, cfg, rec), rec["status"], len(rec["trades"]), "trades")
    if a.backfill:
        for line in run_backfill(date.fromisoformat(a.backfill[0]), date.fromisoformat(a.backfill[1]), cfg):
            print(line)
    if a.report or a.auto or a.backfill:
        from strategies.level_fade_shadow.report import write_report
        for version_cfg in (C.VERSIONS.values() if a.auto else [cfg]):
            print(write_report(version_cfg))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
