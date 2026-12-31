"""
Combined dashboard server.

Runs both the intraday SPY dashboard and the multi-ticker swing dashboard
from a single process, sharing one Alpaca WebSocket connection so neither
exceeds the IEX free-tier limit of one concurrent stream.

  Intraday SPY dashboard:  http://localhost:8765  (same URL as before)
  Swing dashboard:         http://localhost:8766  (same URL as before)
  Dealer positioning:      http://localhost:8768
  Dealer Ranker:           http://localhost:8773
  Library (news search):   http://localhost:8775

Usage:
  python -m UI.combined_server [--host 127.0.0.1] [--port-intraday 8765] [--port-swing 8766] [--env .env]

The stream starts immediately at process boot with the full symbol universe
(swing tickers + context tickers + intraday-specific tickers).  Both
dashboards become interactive once the stream is running; click "Run" in
either browser tab to start the respective trading session.

Standalone mode is preserved: you can still run each dashboard separately
with `python -m UI.live_dashboard` or `python -m UI.swing_dashboard`; they
fall back to creating their own individual AlpacaBarStreamer.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import ctypes.util
import gc
import logging
import os
import queue as queue_mod
import signal
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def _process_rss_mb() -> float | None:
    """Resident set size of this process in MB, read from /proc (no psutil dep)."""
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0  # kB -> MB
    except Exception:
        return None
    return None


def _start_memory_keeper(stop_event: threading.Event, *, interval: int = 300) -> None:
    """Background thread that fights long-run RSS growth in this pandas-heavy
    process and logs the footprint so OOM regressions are visible.

    The combined server churns per-scan DataFrames across ~900 tickers all day.
    glibc's allocator keeps freed arenas mapped (RSS never drops), which is what
    walked us into the 16GB WSL cap and the OOM-kill. Each tick we run a full GC
    and ask glibc to return free arenas to the OS via ``malloc_trim(0)``, then log
    VmRSS. This does not touch any feature/warmup data, so it cannot introduce NaNs.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        has_trim = hasattr(libc, "malloc_trim")
    except Exception:
        libc, has_trim = None, False

    def _loop() -> None:
        while not stop_event.wait(interval):
            try:
                gc.collect()
                if has_trim:
                    libc.malloc_trim(0)
                rss = _process_rss_mb()
                if rss is not None:
                    logger.info("Memory keeper: RSS=%.0f MB (gc+malloc_trim done)", rss)
            except Exception as exc:  # never let the keeper kill the server
                logger.warning("Memory keeper tick failed: %s", exc)

    threading.Thread(target=_loop, daemon=True, name="memory-keeper").start()
    rss0 = _process_rss_mb()
    logger.info(
        "Memory keeper started (every %ds, malloc_trim=%s, startup RSS=%s MB)",
        interval, has_trim, f"{rss0:.0f}" if rss0 is not None else "?",
    )

# Intraday dashboard needs SPY + these extra symbols beyond the swing universe
_INTRADAY_EXTRA_SYMBOLS = ["SPY", "VIXY", "QQQ", "IWM", "TLT", "UUP"]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT_HUB = 8764
DEFAULT_PORT_INTRADAY = 8765
DEFAULT_PORT_SWING = 8766
DEFAULT_PORT_DEALER = 8768
DEFAULT_PORT_META = 8769
DEFAULT_PORT_MOMENTUM = 8770
DEFAULT_PORT_HTF = 8771
DEFAULT_PORT_AMETHYST = 8772
DEFAULT_PORT_DEALER_RANKER = 8773
DEFAULT_PORT_INTRADAY_STRUCTURE = 8774
DEFAULT_PORT_LIBRARY = 8775
DEFAULT_PORT_TRADES = 8776
DEFAULT_PORT_UNIVERSE = 8777
DEFAULT_PORT_PERSONAL = 8778
DEFAULT_PORT_REPLAY = 8779
DEFAULT_PORT_LEVEL_REPLAY = 8780
DEFAULT_PORT_OPTIONS_FLOW = 8781
DEFAULT_PORT_SWING_WATCHLIST = 8782
# Single-origin gateway (UI/gateway.py): the one port a tunnel points at.
DEFAULT_PORT_GATEWAY = 8800

# State book used by the swing real-account (LIVE) policy.
_SWING_LIVE_BOOK = "Data/inference/multi_ticker_swing/real_account_book_live.json"
DEFAULT_AUDIT_ROOT = str(Path(__file__).resolve().parent / "swing_audit")


def _env_profile_exists(env_file: str, profile: str) -> bool:
    try:
        from core.API.Alpaca_API.core.config import _read_env_file, _split_env_file_profile

        env_path, _ = _split_env_file_profile(env_file)
        values = _read_env_file(env_path or ".env")
    except Exception:
        return False
    suffix = str(profile).strip().upper()
    return bool(
        values.get(f"APCA_API_KEY_ID_{suffix}")
        or values.get(f"ALPACA_API_KEY_{suffix}")
        or values.get(f"{suffix}_APCA_API_KEY_ID")
        or values.get(f"{suffix}_ALPACA_API_KEY")
    )


def _default_profile_env(env_file: str, profile: str) -> str:
    if "#" in str(env_file):
        return str(env_file)
    return f"{env_file}#{profile}"


def _run_nightly_jobs() -> None:
    """Invoke the nightly market-data + discovery pipeline (one source of truth).

    Reuses ``scripts/nightly_market_data.sh`` as the single post-close owner for
    bounded collection/enrichment (options, dealer, FINRA, discovery, priority
    news, themes, and earnings). The script logs to its historical cron log.
    """
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "nightly_market_data.sh"
    bash = shutil.which("bash")
    if bash is None:
        logger.error(
            "Nightly jobs: 'bash' not found on PATH — cannot run %s. "
            "Run the script manually after the close instead.",
            script,
        )
        return
    logger.info("Nightly jobs: launching %s", script)
    # Isolate the long-running child from the supervisor's terminal process
    # group.  A Ctrl-C/server shutdown should stop trading and dashboards, but
    # must not interrupt an already-running data pipeline halfway through.
    result = subprocess.run(
        [bash, str(script)],
        cwd=str(repo_root),
        start_new_session=True,
    )
    logger.info("Nightly jobs: finished (exit=%s)", result.returncode)


def _run_data_readiness(*, catch_up: bool = False) -> bool:
    """Refresh the shared bars + HTF features + Meta matrix so HTF Swing,
    Momentum, and Meta Ranker all wake up caught up to the same state.

    Reuses ``scripts/nightly_data_readiness.sh`` (one source of truth). The
    scheduled run is in the evening, after the nightly job, so it never collides
    with the live session or the 15:50 Meta MOC loop.

    ``catch_up=True`` is the startup repair path taken only when the stamp is
    already stale. It deliberately overrides the live-window block: with a stale
    stamp the readiness gate rejects every entry order, so the modules trade
    nothing at all, and a heavy job during the session is strictly better than
    another dark day. The memory guard still applies.

    Returns True when the script actually ran. False means a guard refused it —
    contention or memory — which is transient, so a catch-up caller should retry
    rather than accept a stale stamp for the whole session.
    """
    import os
    import shutil
    import subprocess
    from core.live_job_guard import heavy_job_guard

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "nightly_data_readiness.sh"
    bash = shutil.which("bash")
    if bash is None:
        logger.error("Data readiness: 'bash' not found on PATH — cannot run %s.", script)
        # Not transient: retrying will not conjure a shell.
        return True
    with heavy_job_guard(
        "combined-server-data-readiness",
        block_live_window=not catch_up,
        min_available_mb=6144,
        min_swap_free_mb=6144,
    ) as guard:
        if not guard.ok:
            logger.warning("Data readiness: skipped (%s)", guard.reason)
            return False
        env = dict(os.environ)
        if catch_up:
            # The script has the same live-window guard; lift it for the repair.
            env["ALLOW_LIVE_READINESS"] = "1"
        logger.info("Data readiness: launching %s%s", script, " (stale-stamp catch-up)" if catch_up else "")
        result = subprocess.run([bash, str(script)], cwd=str(repo_root), env=env)
        logger.info("Data readiness: finished (exit=%s)", result.returncode)
    # Outside the guard: the stamp the run just wrote is what gets published.
    _publish_readiness_state()
    return True


def _publish_readiness_state() -> str:
    """Publish the readiness observation the policy engine reads.

    Same gap as the portfolio state: ``adapt_readiness_status`` exists and is
    tested, and nothing ever called it, so ``SnapshotBuilder`` resolved
    ``readiness_state=None`` and ``policy.rule.readiness`` vetoed every Meta
    entry with ``READINESS_STATE_MISSING``. This does not decide anything —
    ``core.live_readiness.readiness_status`` remains the authority on whether
    entries are authorized — it only records that verdict where the policy
    engine can see it.

    Returns a short status string for logging. Never raises: a publication
    failure must not take down whatever called it.
    """

    from datetime import datetime as _dt, timezone as _tz

    try:
        from core.nervous_system.config.runtime import state_store_enabled

        if not state_store_enabled():
            logger.info("Readiness state: not published (nervous system off)")
            return "DISABLED"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Readiness state: NOT published (%s: %s)", type(exc).__name__, exc)
        return "FAILED"

    try:
        from core.live_readiness import DEFAULT_MAX_AGE_HOURS, readiness_status
        from core.nervous_system.config.runtime import NervousSystemSettings
        from core.nervous_system.context.readiness_adapter import adapt_readiness_status
        from core.nervous_system.persistence.database import (
            create_database_engine,
            create_session_factory,
        )
        from core.nervous_system.persistence.uow import UnitOfWork

        ok, reason, payload = readiness_status()
        state = adapt_readiness_status(
            ready=ok,
            reason=reason,
            payload=payload or {},
            checked_at=_dt.now(_tz.utc),
            max_age_hours=DEFAULT_MAX_AGE_HOURS,
        )
        # No argument, so .env backs any name the process does not export.
        settings = NervousSystemSettings.from_env()
        session_factory = create_session_factory(create_database_engine(settings))
        with UnitOfWork(session_factory) as uow:
            uow.states.insert_states_idempotently((state,))
            uow.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Readiness state: NOT published (%s: %s)", type(exc).__name__, exc)
        return "FAILED"
    logger.info("Readiness state: published (ready=%s, %s)", ok, reason)
    return "PUBLISHED"


def _run_startup_queue(*, env_file: str, account_label: str) -> None:
    """Drain actions queued for "next time the server is up".

    Runs after the readiness check so a queued readiness rebuild is a no-op when
    the startup check already handled it. Order entries stay pending while the
    market is closed and are retried at the next boot.
    """
    try:
        from core import startup_queue
        from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

        queued = startup_queue.pending()
        if not queued:
            return
        logger.info("Startup queue: %d pending entr%s", len(queued), "y" if len(queued) == 1 else "ies")
        summary = startup_queue.run_pending(
            # This process talks to exactly one account — the one it was started
            # with — so entries never pick their own credentials.
            client_factory=lambda _account: AlpacaOptionsClient(env_file=env_file),
            readiness_runner=lambda: _run_data_readiness(catch_up=True),
            # Live orders require an explicit opt-in inside run_pending; this
            # server process only ever drains the account it was started with.
            allow_live=(str(account_label).strip().lower() == "live"),
        )
        logger.info("Startup queue: %s", summary)
    except Exception as exc:  # noqa: BLE001
        logger.error("Startup queue: drain failed (%s)", exc)


NIGHTLY_STAMP_PATH = Path(__file__).resolve().parents[1] / "Data/readiness/nightly_market_data_latest.json"


# How long the nightly collection actually takes, end to end. Measured, not
# guessed: 2026-08-24 ran it twice, 09:00:45->14:24:36 (5h24m) and
# 16:45:00->21:42:28 (4h57m). The catch-up needs at least this much runway
# before the open or it finishes inside the session.
NIGHTLY_CATCH_UP_MIN_RUNWAY_H = 6.0


def _nightly_needs_catch_up(
    *,
    now_et: "datetime",
    nightly_time: str,
    within_hours: float,
    min_runway_hours: float = NIGHTLY_CATCH_UP_MIN_RUNWAY_H,
) -> tuple[bool, str]:
    """Should a starting server run the nightly it already missed?

    Three conditions, all required:

    1. The stamp does not prove a run after the most recent scheduled slot that
       has already passed. ``NightlyScheduler`` computes its next fire from
       "now", so a slot missed while the process was dead is simply skipped —
       it is never made up.
    2. No scheduled slot will fire before the next open. If one will, it fixes
       the staleness before it can be traded on, so catching up now is pure
       duplicated work — that is what keeps a mid-session restart from kicking
       off a heavy collection.

       This used to be an hours-to-open count (``within_hours``, default 14),
       which was a proxy for the same question and got the weekend wrong. The
       scheduler is ``weekdays_only``, so from Friday's close until Monday
       16:45 there IS no slot — yet a Sunday 19:00 start measured 14.5h to the
       open, failed a 14h bound, and deferred to a slot that would not run
       until seven hours AFTER Monday's open. The whole weekend refresh was
       unreachable this way: a Saturday start measured 45h and was refused
       outright. Asking the scheduler directly, via the same ``next_run_at``
       it arms itself with, makes the weekend fall out correctly instead of
       needing a bigger magic number.
    3. There is enough runway left before that open for the job to FINISH. This
       is the bound 2026-08-24 was missing: condition 2 is an upper bound only,
       so a 09:00 start saw "open in 0.5h", read that as urgent, and launched a
       five-hour collection that ran until 14:24 — through the whole session,
       holding the heavy-job lock that readiness needed and pushing momentum's
       feature panel from 425s to 2,237s. Catching up in the last hours before
       an open is not catching up; it is moving the outage into the session.

    When 3 fails the catch-up is skipped and the scheduled slot picks it up
    after the close. That trades one session of stale enrichment for a session
    that is not competing with a full-universe rebuild — the same call the
    scheduled slot already makes by running post-close.

    Returns ``(needed, reason)`` so the caller can log why either way.
    """

    import json as _json
    from datetime import datetime as _dt, time as _t, timedelta as _td

    from core.calendar import is_trading_day, next_trading_day
    from UI.nightly_scheduler import next_run_at, parse_hhmm

    try:
        hour, minute = parse_hhmm(nightly_time)
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid nightly time {nightly_time!r} ({exc})"

    slot_today = now_et.replace(hour=hour, minute=minute, second=0, microsecond=0)
    last_slot = slot_today if slot_today <= now_et else slot_today - _td(days=1)
    # The scheduler is weekdays_only, so Saturday and Sunday slots never
    # existed. Walking back to the most recent one that did is what stops a
    # weekend restart comparing a perfectly good Friday-night run against a
    # phantom Sunday slot and calling it missed — which would re-run the whole
    # collection on every weekend boot. Monday's open is *supposed* to trade on
    # Friday night's data; that is what the Friday slot is for.
    while last_slot.weekday() >= 5:  # 5 = Saturday, 6 = Sunday
        last_slot -= _td(days=1)

    try:
        payload = _json.loads(NIGHTLY_STAMP_PATH.read_text())
        completed = _dt.fromisoformat(
            str(payload.get("completed_at_utc")).replace("Z", "+00:00")
        ).astimezone(now_et.tzinfo)
        ok_status = payload.get("status") == "success"
    except Exception:
        completed, ok_status = None, False

    if completed is not None and ok_status and completed >= last_slot:
        return False, f"nightly already ran at {completed:%Y-%m-%d %H:%M} ET"

    # Before today's open on a trading day the relevant session is today's;
    # `next_trading_day` would skip to tomorrow and make a 06:00 restart look
    # 27 hours early. After the open it is genuinely the next session.
    open_time = _t(9, 30)
    if is_trading_day(now_et.date()) and now_et.time() < open_time:
        target_date = now_et.date()
    else:
        target_date = next_trading_day(now_et.date())
    target_open = _dt.combine(target_date, open_time, tzinfo=now_et.tzinfo)
    hours_to_open = (target_open - now_et).total_seconds() / 3600.0
    next_slot = next_run_at(now_et, hour, minute, weekdays_only=True)
    if next_slot < target_open:
        return False, (
            f"the {nightly_time} ET slot fires {next_slot:%a %H:%M} — before the "
            f"{target_open:%a %H:%M} open — so it is not a gap this session will "
            "trade on; leaving the nightly to its schedule"
        )
    # Outer sanity cap, not the working rule. Guards against a calendar that
    # returns a nonsense next_trading_day; the default spans a Friday-evening
    # start through to Monday's open (64.5h) so it never blocks a real weekend
    # catch-up, which is the job condition 2 above is actually for.
    if hours_to_open > within_hours:
        return False, (
            f"next open is {hours_to_open:.1f}h away (> {within_hours:.1f}h cap) — "
            "leaving the nightly to its schedule"
        )
    if hours_to_open < min_runway_hours:
        return False, (
            f"next open is only {hours_to_open:.1f}h away and the nightly needs "
            f"~{min_runway_hours:.1f}h — it would run inside the session, so "
            f"leaving it to the {nightly_time} ET slot"
        )
    stamp_desc = (
        "no completion stamp" if completed is None
        else f"last completed {completed:%Y-%m-%d %H:%M} ET"
        + ("" if ok_status else " (failed)")
    )
    return True, (
        f"{stamp_desc}, missed the {nightly_time} ET slot, "
        f"open in {hours_to_open:.1f}h (needs ~{min_runway_hours:.1f}h, fits)"
    )


def _nightly_startup_check(
    *,
    nightly_time: str,
    within_hours: float,
    min_runway_hours: float = NIGHTLY_CATCH_UP_MIN_RUNWAY_H,
) -> None:
    """Run the missed nightly at boot when the next session would trade on it.

    On 2026-08-19 the server died at 14:10 ET and stayed down. Nothing ran the
    16:45 nightly, and a restart that evening would have armed the scheduler for
    the *following* day — so 08-20 would have opened on news, catalyst, dealer
    and discovery data a full day stale, with nothing to notice.
    """

    from datetime import datetime as _dt
    from zoneinfo import ZoneInfo

    now_et = _dt.now(ZoneInfo("America/New_York"))
    try:
        needed, reason = _nightly_needs_catch_up(
            now_et=now_et, nightly_time=nightly_time, within_hours=within_hours,
            min_runway_hours=min_runway_hours,
        )
    except Exception as exc:  # noqa: BLE001 - never let this block boot
        logger.warning("Nightly startup check failed (%s) — not running catch-up", exc)
        return
    if not needed:
        logger.info("Nightly startup check: no catch-up needed (%s)", reason)
        return
    logger.warning("Nightly startup check: running catch-up now (%s)", reason)
    _run_nightly_jobs()


# Lower runs first. Readiness decides whether entries are authorized at all and
# takes ~40 minutes; nightly market data is enrichment its own log calls
# "non-critical to entry readiness" and takes ~5 hours. Anything unlisted sorts
# after both, so a step added later cannot silently displace readiness.
_STARTUP_CATCH_UP_PRIORITY = {"readiness": 0, "nightly": 1}


def order_startup_catch_ups(steps):
    """Sort startup catch-ups into the order they must run in.

    Split out from the runner so the priority is enforced here rather than
    depending on which section of ``main`` happened to append first.
    """
    return tuple(sorted(
        steps,
        key=lambda step: _STARTUP_CATCH_UP_PRIORITY.get(step[0], len(_STARTUP_CATCH_UP_PRIORITY)),
    ))


def _run_startup_catch_ups(steps) -> list[str]:
    """Run the startup catch-ups one at a time, in priority order.

    They all take the same heavy-job lock, so running them concurrently made the
    winner a coin flip. Sequencing them is the whole point of this function.

    Returns the names that ran, for tests. A step that raises is logged and the
    rest still run — one failure must not strand the work queued behind it.
    """
    ran = []
    for name, step in order_startup_catch_ups(steps):
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - never strand the queue
            logger.error("Startup catch-up (%s) failed: %s", name, exc, exc_info=True)
        ran.append(name)
    return ran


def _data_readiness_startup_check() -> None:
    """Run readiness at boot only when the stamp will not authorize entries.

    Without this, a server that starts after its scheduled readiness slot has
    passed (a crash-and-restart, exactly what happened on 2026-07-24) runs the
    whole session with a stale stamp and silently places no entry orders at all.
    """
    try:
        from datetime import datetime as _dt, time as _time
        from zoneinfo import ZoneInfo

        from core.live_readiness import readiness_status

        # A server booting outside the session is booting FOR the next session,
        # so ask the question that session will ask. Asking "is the stamp good
        # right now?" passes all evening — prev_trading_day is still today — and
        # then the stamp is stale at tomorrow's open with nothing left to
        # re-check it, because the 22:15 slot has already gone by. That is the
        # same gap `for_next_session` was added to close for the 22:15 job
        # (see core/live_readiness.py). It is what would have left 2026-08-20
        # trading on 08-18 bars after the 08-19 14:10 ET crash.
        now_et = _dt.now(ZoneInfo("America/New_York"))
        outside_session = not (_time(9, 30) <= now_et.time() <= _time(16, 0))
        ok, reason, _payload = readiness_status(for_next_session=outside_session)
        if outside_session:
            reason = f"{reason} [checked for next session]"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Data readiness: startup check failed (%s) — running catch-up", exc)
        ok, reason = False, str(exc)

    if ok:
        logger.info("Data readiness: stamp is current at startup (%s) — no catch-up needed", reason)
        # Current is still a verdict the policy engine needs on record.
        _publish_readiness_state()
        return
    logger.warning("Data readiness: stamp will NOT authorize entries (%s) — running catch-up now", reason)
    _run_data_readiness_with_retry(catch_up=True)


# A catch-up competes with the nightly job for the heavy-job lock, and losing
# that race is transient — the other job finishes. Giving up after one attempt
# is what cost 2026-08-21: the 08-20 22:15 readiness run was killed by the 23:45
# restart, the restart's own catch-up was refused with "another heavy data job is
# already running" (the 23:45 nightly rerun held the lock), nothing retried, and
# Meta's 14:20 ET run then skipped 5 live entries on a stale stamp.
_READINESS_RETRY_INTERVAL_S = 600.0
_READINESS_RETRY_DEADLINE_S = 6 * 3600.0


def _run_data_readiness_with_retry(
    *, catch_up: bool = False,
    interval_s: float = _READINESS_RETRY_INTERVAL_S,
    deadline_s: float = _READINESS_RETRY_DEADLINE_S,
    sleep_fn=None,
    runner=None,
    monotonic_fn=None,
) -> bool:
    """Run readiness, retrying while the only thing stopping it is contention.

    Returns True once a run actually executed. Bounded by ``deadline_s`` so a
    permanently-held lock cannot leave a thread spinning until the process dies.

    ``monotonic_fn`` travels with ``sleep_fn`` and is not decoration: the
    deadline is measured against the clock, so a caller that stubs sleeping
    without also advancing the clock gets an infinite loop. Injecting both keeps
    that pairing explicit instead of leaving it as a trap.
    """
    import time as _time

    sleep_fn = sleep_fn or _time.sleep
    monotonic_fn = monotonic_fn or _time.monotonic
    runner = runner or _run_data_readiness
    started = monotonic_fn()
    attempt = 0
    while True:
        attempt += 1
        if runner(catch_up=catch_up):
            return True
        elapsed = monotonic_fn() - started
        if elapsed + interval_s > deadline_s:
            logger.error(
                "Data readiness: catch-up never ran after %d attempt(s) over %.0f min — "
                "entries will be blocked until the next scheduled slot",
                attempt, elapsed / 60.0,
            )
            return False
        logger.warning(
            "Data readiness: catch-up blocked (attempt %d) — retrying in %.0f min",
            attempt, interval_s / 60.0,
        )
        sleep_fn(interval_s)


def _run_scheduled_data_readiness(**retry_kwargs) -> bool:
    """The evening readiness slot, retried while another heavy job holds the lock.

    It used to fire once and give up. The nightly runs from 16:45 to about 22:30,
    so the 22:15 run was skipped on 09-29, 10-01, 10-02, 10-13 (low memory) and
    10-26, and every readiness run on record since was a startup catch-up after a
    crash. Without one, Meta drops every entry the next day on a stale stamp.
    Still blocked in the live window, so retries stop mattering by 07:45 ET.
    """
    return _run_data_readiness_with_retry(catch_up=False, **retry_kwargs)


def _run_broker_equity_snapshot(*, env_file: str, account_label: str) -> None:
    """Capture read-only broker marks used by the daily briefing attribution."""
    from core.broker_equity_snapshot import capture_from_env

    try:
        result = capture_from_env(env_file=env_file, account_label=account_label)
    except Exception as exc:  # noqa: BLE001
        logger.error("Broker equity snapshot (%s) failed: %s", account_label, exc, exc_info=True)
        return
    status = result.get("publication_status", "NOT_ATTEMPTED")
    logger.info(
        "Broker equity snapshot (%s): positions=%d publication=%s -> %s",
        account_label, result["position_count"], status, result["path"],
    )
    if status not in ("PUBLISHED", "DISABLED"):
        # Only the nervous-system policy engine reads this state, and since
        # 2026-11-30 no module trades through it (Meta is back on the direct
        # path). The local snapshot file above is unaffected.
        logger.error(
            "Broker equity snapshot (%s): portfolio state NOT published (%s/%s) — "
            "the nervous-system state store is enabled but unreachable",
            account_label,
            result.get("publication_error", "unknown"),
            result.get("publication_exception_type", "-"),
        )


def _run_broker_fill_reconciliation(*, env_file: str, account_label: str) -> None:
    """Read-only execution-accounting gate for reports and operations."""
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
    from core.broker_fill_reconciliation import reconcile_account

    try:
        certificate = reconcile_account(
            AlpacaOptionsClient(env_file=env_file), account_label=account_label,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Broker fill reconciliation (%s) failed: %s", account_label, exc, exc_info=True)
        return
    logger.log(logging.INFO if certificate["status"] == "PASS" else logging.ERROR,
               "Broker fill reconciliation (%s): %s fills=%d unattributed=%d mismatches=%d",
               account_label, certificate["status"], certificate["fill_count"],
               len(certificate["unattributed_fills"]), len(certificate["ledger_mismatches"]))


def _run_shadow_tracker() -> None:
    """Two-sleeve (id4 tail-rider / g284 harvester) exit-policy shadow tracker for
    Momentum/HTF/Meta — paper-only observation, no submit_order path (see
    scripts/shadow/two_sleeve_shadow_tracker.py docstring). Subprocess-isolated
    like the other loops so a failure here can't take down the combined server;
    its own file-reads are already memory-bounded against the multi-GB feature
    matrices (see that script's 2026-07-21 WSL-crash postmortem in its header).
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/shadow/two_sleeve_shadow_tracker.py"
    argv = [sys.executable, str(script)]
    logger.info("Shadow tracker: launching %s", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    result = subprocess.run(argv, cwd=str(repo_root), env=env)
    logger.info("Shadow tracker: finished (exit=%s)", result.returncode)


def _run_premarket_plan() -> None:
    """Publish the pre-open trade plan (~09:00 ET) — triggers, stops, ladders, AVOID.

    Read-only: it reads stored bars, the prior session's dealer snapshot and the
    ranker audits, then writes one JSON. It submits nothing and touches no live
    state, so a failure here cannot affect trading. Subprocess-isolated like the
    other loops, and scheduled BEFORE the 09:35/09:37 flushes so the plan is on
    disk before anything acts.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    argv = [sys.executable, "-m", "scripts.build_premarket_plan", "--quiet"]
    logger.info("Pre-open plan: launching %s", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    result = subprocess.run(argv, cwd=str(repo_root), env=env)
    logger.info("Pre-open plan: finished (exit=%s)", result.returncode)


def _run_public_site_export() -> None:
    """Refresh research.cynolycus.net's performance and sources pages. This pushes to a public site."""
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    argv = [sys.executable, "-m", "scripts.public_site.export", "--publish"]
    env = {**os.environ, "PYTHONPATH": str(repo_root), "GIT_TERMINAL_PROMPT": "0"}
    try:
        result = subprocess.run(argv, cwd=str(repo_root), env=env, timeout=600, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        logger.error("Public site update timed out after 10 minutes")
        return
    if result.returncode:
        logger.error("Public site update failed (exit %s): %s", result.returncode, result.stderr.strip()[-600:])
    else:
        logger.info("Public site update: %s", result.stdout.strip().splitlines()[-1])


def _run_intraday_market_state() -> None:
    """Append the newest 30-minute intraday market state (SPY/QQQ range state).

    Read-only: fetches 5-minute SIP bars and appends rows to
    Data/shared/market_regime/intraday/<date>.jsonl, which
    signals.market_regime.client serves to any module. It submits nothing and no
    module acts on it yet. Subprocess-isolated; a timeout or failure only skips
    one clock, and the next run back-fills any clock it missed that session.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    argv = [sys.executable, "-m", "signals.market_regime.intraday_state", "publish"]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    try:
        result = subprocess.run(argv, cwd=str(repo_root), env=env, timeout=300)
        logger.info("Intraday market state: finished (exit=%s)", result.returncode)
    except subprocess.TimeoutExpired:
        logger.error("Intraday market state: timed out after 300 s")


def _build_symbol_union(env_file: str) -> list[str]:
    """Union of all symbols needed by both dashboards."""
    from strategies.multi_ticker_swing.config.pipeline_config import CONTEXT_TICKERS
    from strategies.multi_ticker_swing.live.universe import load_universe

    swing_universe = set(load_universe().keys())
    combined = swing_universe | set(CONTEXT_TICKERS) | set(_INTRADAY_EXTRA_SYMBOLS)
    return sorted(combined)


def _run_meta_ranker_loop(*, mode: str, submit: bool, live: bool = False, flush: bool = False) -> None:
    """Fire one Meta Ranker 4H pass — RUNNER ONLY (read matrix -> score -> trade).

    The shared bars + Meta matrix are kept fresh out-of-band by nightly/pre-open
    readiness plus the guarded afternoon SharedDataRefresher, so this pass skips
    bars/feeds/matrix and just runs the runner (~seconds). Runs as a
    subprocess so a failure can't take down the combined server.

    flush=True is the pre-open pass: it re-ranks and submits the entries that were
    queued after yesterday's close (the pm-bar signal is the latest bar, so
    --allow-stale is expected), then exits — it manages no positions.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if flush:
        script = repo_root / "signals/meta_context/meta_ranker/live_runner.py"
        argv = [sys.executable, str(script), "--mode", mode, "--flush-pending-open", "--allow-stale"]
    else:
        script = repo_root / "signals/meta_context/meta_ranker/run_4h_loop.py"
        argv = [sys.executable, str(script), "--mode", mode,
                "--skip-bars", "--skip-feeds", "--skip-matrix"]
    if submit:
        argv.append("--submit")
    if live:
        # The governed Meta path is paper-only. Rather than forwarding a flag
        # the runner now rejects, refuse here so the pass never launches.
        logger.error("Meta Ranker live mode is not supported; refusing to launch")
        return
    logger.info("Meta Ranker %s: launching %s", "pre-open flush" if flush else "loop", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    subprocess.run(argv, cwd=str(repo_root), env=env)


def _run_htf_loop(*, mode: str, submit: bool, live: bool, flush: bool = False) -> None:
    """Fire one standalone HTF Swing pass (reads htf_score off the shared matrix).

    Runs as a subprocess so a failure can't take down the combined server. The
    shared matrix is kept fresh by the data-readiness job + the Meta loop, so this
    just reads it; schedule it a few minutes AFTER the Meta times. flush=True is the
    pre-open pass that submits yesterday's after-close-queued entries (re-ranked).
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "strategies/multi_ticker_swing_htf/live/runner.py"
    argv = [sys.executable, str(script), "--mode", mode]
    if flush:
        argv += ["--flush-pending-open", "--allow-stale"]
    if submit:
        argv.append("--submit")
    if live:
        argv.append("--live")
    logger.info("HTF Swing %s: launching %s", "pre-open flush" if flush else "loop", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    subprocess.run(argv, cwd=str(repo_root), env=env)


def _run_momentum_loop(*, submit: bool, live: bool, flush: bool = False) -> None:
    """Fire one standalone Momentum Expansion pass (ExpansionRanker -> own policy).

    Subprocess-isolated. Reads 4H/1H bars off disk (kept fresh by data-readiness +
    the Meta loop's bar catchup), so schedule it a few minutes AFTER the Meta times.
    flush=True is the pre-open pass that submits yesterday's after-close-queued
    entries (re-ranked); the pm bar is the latest so we relax the signal-staleness
    guard (read at import via MOMENTUM_MAX_SIGNAL_STALENESS_DAYS) for that pass only.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "strategies/momentum_expansion/live/runner.py"
    argv = [sys.executable, str(script)]
    if flush:
        argv.append("--flush-pending-open")
    if submit:
        argv.append("--submit")
    if live:
        argv.append("--live")
    logger.info("Momentum %s: launching %s", "pre-open flush" if flush else "loop", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    if flush:
        env["MOMENTUM_MAX_SIGNAL_STALENESS_DAYS"] = "5"  # pm bar is the latest; not "stale"
    subprocess.run(argv, cwd=str(repo_root), env=env)


def _run_dealer_ranker_loop(*, submit: bool, live: bool, top_k: int, workers: int, target_notional: float) -> None:
    """Fire one near-close dealer-rank options pass.

    It refreshes option-chain snapshots, rebuilds dealer rankings, buys nearest
    ATM non-0DTE contracts for the top ranks, and then lets the shared execution
    policy manage exits. Subprocess-isolated so a Schwab/Alpaca hiccup cannot
    take down the combined server.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "strategies" / "dealer_positioning" / "live_ranked_options.py"
    argv = [
        sys.executable,
        str(script),
        "--refresh-chain",
        "--top-k",
        str(int(top_k)),
        "--workers",
        str(int(workers)),
        "--target-notional",
        str(float(target_notional)),
    ]
    if submit:
        argv.append("--submit")
    if live:
        argv.append("--live")
    logger.info("Dealer Ranker loop: launching %s", " ".join(argv))
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    subprocess.run(argv, cwd=str(repo_root), env=env)


def _run_risk_pass(*, submit: bool, live: bool, trailing_stop: bool = False,
                   take_profit_trim: bool = False) -> None:
    """Fire one between-bar risk pass across the 4H modules.

    The 4H runners decide on their model's bar; this evaluates only the rules
    that need no model — hard stop and expiry flatten — so a position cannot sit
    unmanaged for four hours. See core/live_risk_pass.py for why that preserves
    research/live parity, and why the trailing stop is opt-in.

    Subprocess-isolated for the same reason the other loops are: a broker hiccup
    must not take down the combined server.
    """
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "live_risk_pass.py"
    argv = [sys.executable, str(script)]
    if submit:
        argv.append("--submit")
    if live:
        argv.extend(["--live", "--i-understand-live"])
    if trailing_stop:
        argv.append("--trailing-stop")
    if take_profit_trim:
        argv.append("--take-profit-trim")
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    subprocess.run(argv, cwd=str(repo_root), env=env)


class RiskPassSupervisor(threading.Thread):
    """Daemon thread that runs the 4H risk pass on an interval during RTH.

    The window is core.calendar.is_market_open_now: trading days only, closing
    at 13:00 on half-days, so no exit is fired at a closed market on a holiday
    or after an early close. Waits in small chunks so shutdown stays immediate.
    """

    def __init__(self, *, interval: int = 300, stop_event: threading.Event,
                 submit: bool = True, live: bool = False,
                 trailing_stop: bool = False, take_profit_trim: bool = False,
                 tz: str = "America/New_York",
                 name: str = "risk-pass-supervisor") -> None:
        super().__init__(daemon=True, name=name)
        self._interval = max(60, int(interval))
        self._stop = stop_event
        self._submit = bool(submit)
        self._live = bool(live)
        self._trailing_stop = bool(trailing_stop)
        self._take_profit_trim = bool(take_profit_trim)
        self._tz_name = tz

    def run(self) -> None:
        from datetime import datetime

        from core.calendar import is_market_open_now
        from UI.intraday_poller import _tz

        tz = _tz(self._tz_name)
        while not self._stop.is_set():
            try:
                if is_market_open_now(datetime.now(tz)):
                    self._tick()
            except Exception:
                logger.exception("risk pass supervisor: tick failed; continuing")
            # Wait the interval in short slices so a stop is honoured promptly.
            waited = 0.0
            while waited < self._interval and not self._stop.is_set():
                self._stop.wait(min(5.0, self._interval - waited))
                waited += 5.0

    def _tick(self) -> None:
        _run_risk_pass(submit=self._submit, live=self._live,
                       trailing_stop=self._trailing_stop,
                       take_profit_trim=self._take_profit_trim)


# Exit code for "another combined_server owns the ports". Distinct from a
# generic failure (1) so scripts/run_live_server.sh can tell a crash it should
# restart from a conflict it can never win by retrying. 78 is sysexits.h
# EX_CONFIG. Kept in sync with _EX_PORT_CONFLICT in run_live_server.sh.
EX_PORT_CONFLICT = 78


def _assert_ports_free(host: str, ports: dict[str, int]) -> None:
    """Fail fast if any dashboard port is already bound.

    The HTTP servers are bound one-by-one *after* the 900+ symbol universe is
    built and the Alpaca WebSocket is opened, so without this check a second
    launch wastes that startup work and then dies with an opaque server_bind()
    traceback on the first conflicting port. Worse, a prior combined_server that
    is *stopped/frozen* (SIGSTOP -> state T) still holds its sockets in LISTEN,
    so it reads as "in use" and a fresh launch crash-loops forever against it.
    Probe every port up front and refuse with a clear, actionable message.

    Exits ``EX_PORT_CONFLICT``, not 1. The supervisor's backoff assumes a
    restart can eventually succeed; against a live owner it never can. On
    2026-08-24 a manual restart at 23:49 left the old server holding the
    sockets and the supervisor fast-failed nine times between 23:53 and 00:17
    before settling into a 300s retry it could not win. A distinct code lets it
    stop and say so instead.
    """
    import socket

    busy: list[str] = []
    for name, port in ports.items():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # Mirror ThreadingHTTPServer.allow_reuse_address so the probe sees
            # exactly what the real bind will (SO_REUSEADDR clears TIME_WAIT but
            # NOT an active LISTEN, so a live/frozen owner still trips this).
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                busy.append(f"{name}={port}")
    if busy:
        print(
            "[combined_server] refusing to start: dashboard port(s) already in "
            f"use: {', '.join(busy)}. Another combined_server is already running "
            "(possibly stopped/frozen but still holding the sockets). Find the "
            r"owner with:  ss -ltnp | grep -E ':(876[4-9]|877[0-4])'",
            file=sys.stderr,
        )
        raise SystemExit(EX_PORT_CONFLICT)


def _gateway_public_hosts(env_file: str, cli_hosts: tuple[str, ...]) -> frozenset[str]:
    """Public hostnames the gateway answers: CLI, then $CYNO_GATEWAY_HOSTS, else the .env file."""
    from UI.gateway import HOSTS_ENV, parse_hosts

    value = os.environ.get(HOSTS_ENV)
    if value is None:
        try:
            from core.API.Alpaca_API.core.config import _read_env_file, _split_env_file_profile

            env_path, _ = _split_env_file_profile(env_file)
            value = _read_env_file(env_path or ".env").get(HOSTS_ENV)
        except Exception as exc:  # noqa: BLE001 - a bad .env must not stop trading
            logger.warning("Gateway: could not read %s from %s: %s", HOSTS_ENV, env_file, exc)
    return parse_hosts(value) | parse_hosts(",".join(cli_hosts))


def run_combined(
    *,
    host: str = DEFAULT_HOST,
    port_hub: int = DEFAULT_PORT_HUB,
    port_intraday: int = DEFAULT_PORT_INTRADAY,
    port_swing: int = DEFAULT_PORT_SWING,
    port_dealer: int = DEFAULT_PORT_DEALER,
    env_file: str = ".env",
    paper_env_file: str | None = None,
    live_env_file: str | None = None,
    audit_root: Path | None = None,
    nightly_time: str | None = "16:45",
    data_readiness_time: str | None = None,
    data_readiness_on_start: bool = False,
    data_readiness_startup_check: bool = True,
    broker_snapshot_on_start: bool = True,
    # Hours before the next session open within which a starting server will run
    # a nightly it missed. ~14h covers any restart from the prior evening
    # through the open, while keeping a mid-session restart out of scope.
    nightly_catch_up_hours: float = 72.0,
    nightly_catch_up_min_runway_hours: float = NIGHTLY_CATCH_UP_MIN_RUNWAY_H,
    startup_queue_enabled: bool = True,
    startup_queue_account: str = "paper",
    # Market-hours re-drain slots (ET). The boot drain alone cannot fire a
    # `close_position` entry when the server is started outside 9:30-16:00.
    startup_queue_market_times: str = "09:35,13:00",
    data_refresher: bool = True,
    data_refresher_interval: int = 300,
    data_refresher_feeds: bool = False,
    catalyst_poll: bool = True,
    catalyst_poll_interval: int = 300,
    risk_pass: bool = True,
    risk_pass_interval: int = 300,
    risk_pass_trailing_stop: bool = False,
    risk_pass_take_profit_trim: bool = False,
    port_meta: int = DEFAULT_PORT_META,
    port_momentum: int = DEFAULT_PORT_MOMENTUM,
    port_htf: int = DEFAULT_PORT_HTF,
    port_amethyst: int = DEFAULT_PORT_AMETHYST,
    port_dealer_ranker: int = DEFAULT_PORT_DEALER_RANKER,
    port_intraday_structure: int = DEFAULT_PORT_INTRADAY_STRUCTURE,
    port_library: int = DEFAULT_PORT_LIBRARY,
    library_enabled: bool = True,
    port_trades: int = DEFAULT_PORT_TRADES,
    trades_enabled: bool = True,
    port_universe: int = DEFAULT_PORT_UNIVERSE,
    port_personal: int = DEFAULT_PORT_PERSONAL,
    personal_enabled: bool = True,
    port_replay: int = DEFAULT_PORT_REPLAY,
    replay_enabled: bool = True,
    port_level_replay: int = DEFAULT_PORT_LEVEL_REPLAY,
    level_replay_enabled: bool = True,
    port_options_flow: int = DEFAULT_PORT_OPTIONS_FLOW,
    options_flow_enabled: bool = True,
    port_swing_watchlist: int = DEFAULT_PORT_SWING_WATCHLIST,
    swing_watchlist_enabled: bool = True,
    port_gateway: int = DEFAULT_PORT_GATEWAY,
    gateway_enabled: bool = True,
    gateway_public_hosts: tuple[str, ...] = (),
    intraday_structure_enabled: bool = True,
    intraday_structure_config: str = "strategies/intraday_structure/config/intraday_structure_v1.json",
    meta_ranker_times: str = "14:20,16:20",
    meta_ranker_mode: str = "options",
    meta_ranker_live: bool = False,
    htf_times: str = "14:25,16:25",
    htf_mode: str = "options",
    htf_live: bool = False,
    momentum_times: str = "14:25,16:25",
    momentum_live: bool = False,
    dealer_ranker_time: str = "15:45",
    dealer_ranker_live: bool = False,
    dealer_ranker_workers: int = 8,
    dealer_ranker_top_k: int = 10,
    dealer_ranker_target_notional: float = 5000.0,
    start_all: bool = False,
) -> None:
    if audit_root is None:
        audit_root = Path(DEFAULT_AUDIT_ROOT)
    if paper_env_file is None and _env_profile_exists(env_file, "paper"):
        paper_env_file = _default_profile_env(env_file, "paper")
    if "#" not in str(env_file) and _env_profile_exists(env_file, "paper"):
        env_file = _default_profile_env(env_file, "paper")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    # Pre-flight: refuse to start (before the expensive universe build + Alpaca
    # WebSocket connect) if any dashboard port is already held by another — or a
    # stopped/frozen — combined_server instance.
    dashboard_ports = {
        "hub": port_hub,
        "intraday": port_intraday,
        "swing": port_swing,
        "dealer": port_dealer,
        "meta": port_meta,
        "momentum": port_momentum,
        "htf": port_htf,
        "amethyst": port_amethyst,
        "dealer_ranker": port_dealer_ranker,
    }
    if intraday_structure_enabled:
        dashboard_ports["intraday_structure"] = port_intraday_structure
    if library_enabled:
        dashboard_ports["library"] = port_library
    if trades_enabled:
        dashboard_ports["trades"] = port_trades
    dashboard_ports["universe"] = port_universe
    if personal_enabled:
        dashboard_ports["personal"] = port_personal
    if replay_enabled:
        dashboard_ports["replay"] = port_replay
    _assert_ports_free(host, dashboard_ports)

    # ------------------------------------------------------------------
    # 1. Build shared symbol universe and start the single WebSocket stream
    # ------------------------------------------------------------------
    logger.info("Building symbol universe...")
    all_symbols = _build_symbol_union(env_file)
    structure_config = None
    if intraday_structure_enabled:
        from strategies.intraday_structure.config import load_config as load_intraday_structure_config
        from strategies.intraday_structure.candidate_sources import (
            LiquidityCandidateFeed,
            OpeningMomentumCandidateFeed,
        )

        structure_config = load_intraday_structure_config(intraday_structure_config)
        from UI.shared_stream import SHARED_STREAM_FEED

        if (structure_config.opening_discovery.enabled
                and structure_config.opening_discovery.stream_feed != SHARED_STREAM_FEED):
            # Mixed feeds read every volume pace ~30x low (2026-11-25..12-09): refuse to run blind.
            logger.error(
                "intraday structure: opening_discovery.stream_feed=%r but the shared stream is %r; "
                "opening discovery DISABLED until they match",
                structure_config.opening_discovery.stream_feed, SHARED_STREAM_FEED,
            )
            structure_config = dataclasses.replace(
                structure_config,
                opening_discovery=dataclasses.replace(structure_config.opening_discovery, enabled=False),
            )
        liquidity_symbols = LiquidityCandidateFeed(
            structure_config.liquidity_universe.universe_path,
            top_n=structure_config.liquidity_universe.top_n,
        ).symbols() if structure_config.liquidity_universe.enabled else []
        opening_discovery_symbols = OpeningMomentumCandidateFeed(
            structure_config.opening_discovery
        ).symbols() if structure_config.opening_discovery.enabled else []
        all_symbols = sorted(
            set(all_symbols)
            | set(structure_config.manual_watchlist)
            | set(structure_config.context_symbols)
            | set(liquidity_symbols)
            | set(opening_discovery_symbols)
        )
    logger.info("Symbol universe: %d symbols", len(all_symbols))

    # Separate queues per dashboard. Subscriber filters keep SPY-only consumers
    # from receiving the full swing universe.
    intraday_queue: queue_mod.Queue = queue_mod.Queue(maxsize=10_000)
    swing_queue: queue_mod.Queue = queue_mod.Queue(maxsize=50_000)
    dealer_queue: queue_mod.Queue = queue_mod.Queue(maxsize=10_000)
    structure_queue: queue_mod.Queue | None = queue_mod.Queue(maxsize=50_000) if intraday_structure_enabled else None

    from UI.shared_stream import get_shared_bar_stream
    stream = get_shared_bar_stream()
    stream.register(
        intraday_queue,
        name="intraday",
        symbols=("SPY", "VIXY", "QQQ", "IWM", "TLT", "UUP"),
    )
    stream.register(swing_queue, name="swing")
    stream.register(dealer_queue, name="dealer-positioning", symbols=("SPY",))
    if structure_queue is not None:
        stream.register(structure_queue, name="intraday-structure")
    stream.start(all_symbols, env_file=env_file)
    logger.info("Shared bar stream started.")

    # ------------------------------------------------------------------
    # 2. Intraday SPY dashboard (port 8765)
    # ------------------------------------------------------------------
    from UI.live_dashboard import DashboardApp, DashboardHandler, DashboardHTTPServer

    intraday_app = DashboardApp(bar_queue=intraday_queue, live_env_file=live_env_file)
    intraday_server = DashboardHTTPServer((host, port_intraday), DashboardHandler)
    intraday_server.daemon_threads = True
    intraday_server.app = intraday_app

    intraday_thread = threading.Thread(
        target=intraday_server.serve_forever,
        daemon=True,
        name="intraday-http",
    )
    intraday_thread.start()
    logger.info("Intraday SPY dashboard:  http://%s:%d", host, port_intraday)

    # ------------------------------------------------------------------
    # 3. Multi-ticker swing dashboard (port 8766)
    # ------------------------------------------------------------------
    from UI.swing_dashboard import (
        SwingDashboardApp,
        SwingDashboardHandler,
        SwingDashboardHTTPServer,
    )

    paper_env_file = paper_env_file or env_file
    # One swing dashboard; orders submit to paper by default and route to the
    # real-money account only when the page's LIVE toggle is on (needs --live-env).
    swing_app = SwingDashboardApp(
        audit_root=audit_root,
        bar_queue=swing_queue,
        default_env_file=paper_env_file,
        live_env_file=live_env_file,
        live_real_account_policy_state_path=_SWING_LIVE_BOOK,
    )
    swing_server = SwingDashboardHTTPServer((host, port_swing), SwingDashboardHandler)
    swing_server.daemon_threads = True
    swing_server.app = swing_app

    swing_thread = threading.Thread(
        target=swing_server.serve_forever,
        daemon=True,
        name="swing-http",
    )
    swing_thread.start()
    logger.info("Swing dashboard:         http://%s:%d (LIVE toggle %s)",
                host, port_swing, "available" if live_env_file else "disabled")

    # ------------------------------------------------------------------
    # 4. Dealer positioning dashboard (port 8768)
    # ------------------------------------------------------------------
    from UI.dealer_positioning_dashboard import (
        DealerDashboardApp,
        DealerDashboardHandler,
        DealerDashboardHTTPServer,
    )

    dealer_app = DealerDashboardApp(bar_queue=dealer_queue)
    dealer_server = DealerDashboardHTTPServer((host, port_dealer), DealerDashboardHandler)
    dealer_server.daemon_threads = True
    dealer_server.app = dealer_app
    dealer_thread = threading.Thread(
        target=dealer_server.serve_forever,
        daemon=True,
        name="dealer-positioning-http",
    )
    dealer_thread.start()
    logger.info("Dealer positioning:      http://%s:%d", host, port_dealer)

    # ------------------------------------------------------------------
    # 4a. Momentum Expansion dashboard (port 8770) — read-only scan + manual run
    # ------------------------------------------------------------------
    from UI.momentum_dashboard import MomentumDashboardApp, make_server as _make_momentum_server

    momentum_app = MomentumDashboardApp(env_file=paper_env_file or env_file, live_env_file=live_env_file)
    momentum_server = _make_momentum_server(host, port_momentum, momentum_app)
    momentum_thread = threading.Thread(target=momentum_server.serve_forever, daemon=True, name="momentum-http")
    momentum_thread.start()
    logger.info("Momentum dashboard:      http://%s:%d", host, port_momentum)

    # ------------------------------------------------------------------
    # 4b. HTF Swing dashboard (port 8771) — read-only scores (no live trading)
    # ------------------------------------------------------------------
    from UI.htf_dashboard import HTFDashboardApp, make_server as _make_htf_server

    htf_app = HTFDashboardApp()
    htf_server = _make_htf_server(host, port_htf, htf_app)
    htf_thread = threading.Thread(target=htf_server.serve_forever, daemon=True, name="htf-http")
    htf_thread.start()
    logger.info("HTF Swing dashboard:     http://%s:%d", host, port_htf)

    # ------------------------------------------------------------------
    # 4c. Amethyst dealer-vision dashboard (port 8772) — read-only chart/grid
    # ------------------------------------------------------------------
    from UI.amethyst_dashboard import AmethystDashboardApp, make_server as _make_amethyst_server
    from UI.amethyst_daily_flow import DailyFlowView
    from UI.amethyst_live_flow import LiveOptionFlow

    # One reader of each option-flow source, shared with the Options Flow page (port 8781): the live
    # reader holds the whole day's recording in memory, so a second copy would double it.
    live_option_flow, daily_option_flow = LiveOptionFlow(background=True), DailyFlowView()
    amethyst_app = AmethystDashboardApp(live_flow=live_option_flow, daily_flow=daily_option_flow)
    amethyst_server = _make_amethyst_server(host, port_amethyst, amethyst_app)
    amethyst_thread = threading.Thread(target=amethyst_server.serve_forever, daemon=True, name="amethyst-http")
    amethyst_thread.start()
    logger.info("Amethyst dashboard:      http://%s:%d", host, port_amethyst)

    # ------------------------------------------------------------------
    # 4d. Dealer Ranker dashboard (port 8773) — near-close rank scan + options
    # ------------------------------------------------------------------
    from UI.dealer_ranker_dashboard import DealerRankerDashboardApp, make_server as _make_dealer_ranker_server

    dealer_ranker_app = DealerRankerDashboardApp(
        env_file=paper_env_file or env_file,
        live_env_file=live_env_file,
        top_k=dealer_ranker_top_k,
        workers=dealer_ranker_workers,
        target_notional=dealer_ranker_target_notional,
    )
    dealer_ranker_server = _make_dealer_ranker_server(host, port_dealer_ranker, dealer_ranker_app)
    dealer_ranker_thread = threading.Thread(
        target=dealer_ranker_server.serve_forever,
        daemon=True,
        name="dealer-ranker-http",
    )
    dealer_ranker_thread.start()
    logger.info("Dealer Ranker dashboard: http://%s:%d", host, port_dealer_ranker)

    # ------------------------------------------------------------------
    # 4e. Intraday Structure Engine — deterministic, paper-only.
    # ------------------------------------------------------------------
    structure_app = structure_server = None
    if structure_queue is not None and structure_config is not None:
        from UI.intraday_structure_dashboard import (
            IntradayStructureDashboardApp,
            make_server as _make_intraday_structure_server,
        )

        structure_app = IntradayStructureDashboardApp(structure_config, structure_queue)
        structure_server = _make_intraday_structure_server(host, port_intraday_structure, structure_app)
        threading.Thread(
            target=structure_server.serve_forever,
            daemon=True,
            name="intraday-structure-http",
        ).start()
        logger.info("Intraday Structure:      http://%s:%d (paper-only)", host, port_intraday_structure)

    # ------------------------------------------------------------------
    # 4f. Library (port 8775) — read-only searchable news/catalyst archive with
    #     a daily price overlay. Never touches a broker; its search index is
    #     built in a subprocess (see LibraryDashboardApp) so the browse page
    #     cannot add the build's ~650MB peak to this process's RSS.
    # ------------------------------------------------------------------
    library_server = None
    if library_enabled:
        from UI.library_dashboard import LibraryDashboardApp, make_server as _make_library_server

        library_app = LibraryDashboardApp()
        library_server = _make_library_server(host, port_library, library_app)
        threading.Thread(target=library_server.serve_forever, daemon=True,
                         name="library-http").start()
        logger.info("Library dashboard:       http://%s:%d", host, port_library)

    # Trade library (port 8776) — read-only review of the closed_trades ledgers
    # drawn on the underlying's own bars. No broker, no orders; it only reads
    # Data/inference/*/closed_trades.jsonl, the modules' live state, and the
    # shared bar cache, so it is safe to run beside a live session.
    trades_server = None
    if trades_enabled:
        from UI.trade_library_dashboard import make_server as _make_trades_server

        trades_server = _make_trades_server(host, port_trades)
        threading.Thread(target=trades_server.serve_forever, daemon=True,
                         name="trade-library-http").start()
        logger.info("Trade library:           http://%s:%d", host, port_trades)

    from UI.universe_dashboard import make_server as _make_universe_server

    universe_server = _make_universe_server(host, port_universe)
    threading.Thread(target=universe_server.serve_forever, daemon=True,
                     name="universe-http").start()
    logger.info("Tradable universe:        http://%s:%d", host, port_universe)

    # Personal portfolio (port 8778) — the user's own Schwab account, read-only
    # (GET endpoints only, no order code). It calls Schwab only while its page is
    # open, never on hub polls, and keeps its files under Data/personal/.
    if personal_enabled:
        from UI.personal_dashboard import make_server as _make_personal_server

        personal_server = _make_personal_server(host, port_personal)
        threading.Thread(target=personal_server.serve_forever, daemon=True,
                         name="personal-http").start()
        logger.info("Personal portfolio:      http://%s:%d", host, port_personal)

    # Decision replay (port 8779) — steps a position bar by bar beside the
    # module's archived decisions. Read-only: reads ledgers, bar caches and the
    # decision archive; never writes, never contacts a broker.
    replay_server = None
    if replay_enabled:
        from UI.decision_replay_dashboard import make_server as _make_replay_server

        replay_server = _make_replay_server(host, port_replay)
        threading.Thread(target=replay_server.serve_forever, daemon=True,
                         name="replay-http").start()
        logger.info("Decision replay:         http://%s:%d", host, port_replay)

    # Level replay (port 8780) - research replay of the ES book-levels study
    # (research/es_book_levels_2026-12-06). Reads frozen study outputs; its only
    # write is the reviewer's flag file. Deliberately outside _assert_ports_free:
    # a research page must never stop the trading server from starting.
    level_replay_server = None
    if level_replay_enabled:
        try:
            from UI.level_replay_dashboard import make_server as _make_level_replay_server

            level_replay_server = _make_level_replay_server(host, port_level_replay)
        except OSError as exc:
            logger.warning("Level replay not started on port %d: %s", port_level_replay, exc)
        else:
            threading.Thread(target=level_replay_server.serve_forever, daemon=True,
                             name="level-replay-http").start()
            logger.info("Level replay:            http://%s:%d", host, port_level_replay)

    # Options Flow (port 8781) - read-only overview of every recorded name's option activity, from the same
    # live and nightly readers as Amethyst. Outside _assert_ports_free like Level Replay: a research page
    # must never stop the trading server from starting.
    options_flow_server = None
    if options_flow_enabled:
        try:
            from UI.options_flow_dashboard import OptionsFlowApp, make_server as _make_options_flow_server

            options_flow_server = _make_options_flow_server(
                host, port_options_flow, OptionsFlowApp(live_flow=live_option_flow, daily_flow=daily_option_flow))
        except OSError as exc:
            logger.warning("Options Flow not started on port %d: %s", port_options_flow, exc)
        else:
            threading.Thread(target=options_flow_server.serve_forever, daemon=True,
                             name="options-flow-http").start()
            logger.info("Options Flow:            http://%s:%d", host, port_options_flow)

    # Swing Watchlist (port 8782) - the user's swing screen and watch notes over the shared daily cache and
    # the Schwab minute stream. Read-only toward brokers; loads its ~1,500-name panel in a background thread.
    # Outside _assert_ports_free like Options Flow.
    swing_watchlist_server = None
    if swing_watchlist_enabled:
        try:
            from UI.swing_watchlist_dashboard import make_server as _make_swing_watchlist_server

            swing_watchlist_server = _make_swing_watchlist_server(host, port_swing_watchlist)
        except OSError as exc:
            logger.warning("Swing Watchlist not started on port %d: %s", port_swing_watchlist, exc)
        else:
            threading.Thread(target=swing_watchlist_server.serve_forever, daemon=True,
                             name="swing-watchlist-http").start()
            logger.info("Swing Watchlist:         http://%s:%d", host, port_swing_watchlist)

    # ------------------------------------------------------------------
    # 4g. Hub / overview dashboard (port 8764) — links + status + start-all
    # ------------------------------------------------------------------
    from UI.hub_dashboard import HubDashboardApp, make_server as _make_hub_server

    hub_app = HubDashboardApp(
        host=host, port_spy=port_intraday, port_swing=port_swing,
        port_dealer=port_dealer, port_meta=port_meta,
        port_momentum=port_momentum, port_htf=port_htf,
        port_amethyst=port_amethyst,
        port_dealer_ranker=port_dealer_ranker,
        port_intraday_structure=port_intraday_structure if intraday_structure_enabled else None,
        port_library=port_library if library_enabled else None,
        port_trades=port_trades if trades_enabled else None,
        port_universe=port_universe,
        port_personal=port_personal if personal_enabled else None,
        port_replay=port_replay if replay_enabled else None,
    )
    hub_server = _make_hub_server(host, port_hub, hub_app)
    hub_thread = threading.Thread(target=hub_server.serve_forever, daemon=True, name="hub-http")
    hub_thread.start()
    logger.info("Hub overview:            http://%s:%d", host, port_hub)

    # 4h. Gateway (port 8800) - one origin for every page above, the single
    # target for a Cloudflare tunnel: /<nav key>/... -> that module's port, the
    # rest -> hub. Always loopback; outside _assert_ports_free like Level Replay,
    # since remote access must never stop the trading server from starting.
    gateway_server = None
    gateway_hosts: frozenset[str] = frozenset()
    if gateway_enabled:
        from UI.gateway import is_loopback, make_server as _make_gateway_server

        gateway_routes = {
            "spy": port_intraday, "swing": port_swing, "htf": port_htf, "momentum": port_momentum,
            "dealer": port_dealer, "dealer_ranker": port_dealer_ranker, "meta": port_meta,
            "amethyst": port_amethyst, "universe": port_universe,
        }
        for key, port, enabled in (
            ("options_flow", port_options_flow, options_flow_server is not None),
            ("watchlist", port_swing_watchlist, swing_watchlist_server is not None),
            ("intraday_structure", port_intraday_structure, intraday_structure_enabled),
            ("library", port_library, library_enabled), ("trades", port_trades, trades_enabled),
            ("personal", port_personal, personal_enabled), ("replay", port_replay, replay_enabled),
            ("levels", port_level_replay, level_replay_server is not None),
        ):
            if enabled:
                gateway_routes[key] = port
        gateway_hosts = _gateway_public_hosts(env_file, gateway_public_hosts)
        upstream = "127.0.0.1" if host in ("", "0.0.0.0", "::") or is_loopback(host) else host
        try:
            gateway_server = _make_gateway_server("127.0.0.1", port_gateway, routes=gateway_routes,
                                                  hub_port=port_hub, public_hosts=gateway_hosts,
                                                  upstream_host=upstream)
        except (OSError, ValueError) as exc:
            logger.warning("Gateway not started on port %d: %s", port_gateway, exc)
        else:
            threading.Thread(target=gateway_server.serve_forever, daemon=True,
                             name="gateway-http").start()
            logger.info("Gateway:                 http://127.0.0.1:%d (public hosts: %s)",
                        port_gateway, ", ".join(sorted(gateway_hosts)) or "none, loopback only")

    print()
    print("=" * 60)
    print(f"  Hub (overview):          http://{host}:{port_hub}")
    print(f"  Intraday SPY dashboard:  http://{host}:{port_intraday}")
    print(f"  Swing dashboard:         http://{host}:{port_swing}  "
          f"(real money {'available' if live_env_file else 'disabled'})")
    print(f"  HTF Swing (signals):     http://{host}:{port_htf}")
    print(f"  Momentum dashboard:      http://{host}:{port_momentum}")
    print(f"  Amethyst dashboard:      http://{host}:{port_amethyst}")
    print(f"  Dealer positioning:      http://{host}:{port_dealer}")
    print(f"  Dealer Ranker:           http://{host}:{port_dealer_ranker}")
    if intraday_structure_enabled:
        print(f"  Intraday Structure:      http://{host}:{port_intraday_structure}  (paper-only)")
    if library_enabled:
        print(f"  Library (news search):   http://{host}:{port_library}  (read-only)")
    if trades_enabled:
        print(f"  Trade library:           http://{host}:{port_trades}  (read-only)")
    print(f"  Tradable universe:       http://{host}:{port_universe}  (read-only)")
    if personal_enabled:
        print(f"  Personal portfolio:      http://{host}:{port_personal}  (Schwab, read-only)")
    if replay_enabled:
        print(f"  Decision replay:         http://{host}:{port_replay}  (read-only)")
    if level_replay_server is not None:
        print(f"  Level replay (research): http://{host}:{port_level_replay}")
    if options_flow_server is not None:
        print(f"  Options Flow:            http://{host}:{port_options_flow}  (read-only)")
    if swing_watchlist_server is not None:
        print(f"  Swing Watchlist:         http://{host}:{port_swing_watchlist}  (read-only, your notes)")
    if gateway_server is not None:
        print(f"  Gateway (one origin):    http://127.0.0.1:{port_gateway}  "
              f"(public: {', '.join(sorted(gateway_hosts)) or 'none, set CYNO_GATEWAY_HOSTS'})")
    print(f"  Shared stream:           {len(all_symbols)} symbols")
    print("  Orders default to the PAPER account; LIVE toggle is OFF by default.")
    print("  Press Ctrl+C to stop.")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 5. Block main thread; handle Ctrl-C / SIGTERM gracefully
    # ------------------------------------------------------------------
    stop_evt = threading.Event()

    def _shutdown(sig: int, frame: object) -> None:
        logger.info("Shutdown signal received — stopping...")
        stop_evt.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ------------------------------------------------------------------
    # 5a. Nightly jobs scheduler (collection/enrichment after the live refresher closes)
    # ------------------------------------------------------------------
    # Startup catch-ups, collected here and started as ONE sequenced thread at
    # 5a1 so they cannot race each other for the heavy-job lock. Collection
    # order does not matter: order_startup_catch_ups sorts them before they run.
    startup_catch_up_steps: list[tuple[str, object]] = []

    nightly_scheduler = None
    if nightly_time:
        from UI.nightly_scheduler import NightlyScheduler, parse_hhmm

        try:
            hour, minute = parse_hhmm(nightly_time)
        except ValueError as exc:
            logger.error("Invalid --nightly-time %r (%s) — nightly jobs disabled", nightly_time, exc)
        else:
            nightly_scheduler = NightlyScheduler(
                _run_nightly_jobs,
                hour=hour,
                minute=minute,
                stop_event=stop_evt,
            )
            nightly_scheduler.start()
            logger.info("Nightly jobs scheduled daily at %s America/New_York (weekdays)", nightly_time)
            print(f"  Nightly jobs:            daily {nightly_time} ET (bounded collection/enrichment)")
            # The scheduler only ever looks forward, so a slot missed while the
            # process was down is lost. Make it up when the next session would
            # otherwise trade on stale collection. Queued rather than started
            # here: see the startup catch-up sequencing note at 5a1.
            if nightly_catch_up_hours > 0:
                startup_catch_up_steps.append((
                    "nightly",
                    lambda: _nightly_startup_check(
                        nightly_time=nightly_time,
                        within_hours=nightly_catch_up_hours,
                        min_runway_hours=nightly_catch_up_min_runway_hours,
                    ),
                ))
                print(
                    "  Nightly catch-up:        on startup if missed, no slot "
                    "before the open, and "
                    f"> {nightly_catch_up_min_runway_hours:g}h runway to finish"
                )

    # ------------------------------------------------------------------
    # 5a1. Optional data-readiness on startup. Default is OFF: live startup should
    #      load the nightly/pre-open caches and start trading sessions, not launch
    #      a full-universe catchup/rebuild during the fragile morning window.
    # ------------------------------------------------------------------
    if data_readiness_on_start:
        startup_catch_up_steps.append(("readiness", _run_data_readiness))
        logger.info("Data readiness: running once on startup (background)")
        print("  Data readiness:          on startup (guarded, background)")
    elif data_readiness_startup_check:
        # Cheap stamp read; only launches the heavy job when entries would
        # otherwise be blocked all session.
        startup_catch_up_steps.append(("readiness", _data_readiness_startup_check))
        print("  Data readiness:          startup check (catch-up only if stamp is stale)")

    # Both catch-ups take the same heavy-job lock, so launching them as
    # independent threads made the winner a coin flip decided by microseconds.
    # On 2026-08-24 nightly won by 7ms at 09:00:45, held the lock until 14:24,
    # and readiness — which is what actually authorizes entries — was refused 35
    # consecutive times before finally running at 15:07 and finishing at 15:53,
    # seven minutes before the close. The whole session traded on a stamp the
    # server had already logged as "will NOT authorize entries".
    #
    # Readiness runs first now, and nightly waits for it rather than racing it.
    # That is the right priority both ways: readiness gates entry orders and
    # takes ~40 minutes, while nightly market data is enrichment its own log
    # calls "non-critical to entry readiness" and takes ~5 hours.
    if startup_catch_up_steps:
        threading.Thread(
            target=_run_startup_catch_ups,
            args=(order_startup_catch_ups(startup_catch_up_steps),),
            daemon=True,
            name="startup-catch-up",
        ).start()
        logger.info("Startup catch-ups: running sequentially in order %s",
                    [name for name, _ in order_startup_catch_ups(startup_catch_up_steps)])

    # ------------------------------------------------------------------
    # 5a1a. Schwab refresh-token expiry. Purely a file read — no network, no
    #       credentials, no mutation — but it is the only advance warning of an
    #       outage that nothing unattended can fix: renewal is an interactive
    #       browser login. On 2026-07-30 an overnight expiry produced 535
    #       consecutive invalid_grant failures and lost a full day of dealer
    #       chain capture, with the deadline knowable from the token file all
    #       along.
    # ------------------------------------------------------------------
    try:
        from core.schwab_token_status import banner_line, schwab_token_status

        _schwab = schwab_token_status()
        if _schwab.severity == "error":
            logger.error("Schwab auth: %s", _schwab.message)
        elif _schwab.severity == "warning":
            logger.warning("Schwab auth: %s", _schwab.message)
        else:
            logger.info("Schwab auth: %s", _schwab.message)
        print(banner_line(_schwab))
    except Exception as exc:  # noqa: BLE001 - never let a status read block boot
        logger.warning("Schwab auth: token status check failed (%s)", exc)

    # ------------------------------------------------------------------
    # 5a1b. Actions queued for the next startup (see core/startup_queue.py).
    # ------------------------------------------------------------------
    if startup_queue_enabled:
        threading.Thread(
            target=_run_startup_queue,
            kwargs={"env_file": env_file, "account_label": startup_queue_account},
            daemon=True,
            name="startup-queue",
        ).start()
        print(f"  Startup queue:           draining ({startup_queue_account})")

    # ------------------------------------------------------------------
    # 5a0. Continuous background data refresher — keeps shared bars + Meta matrix
    #      fresh OUT-OF-BAND near the 4H decision windows, so startup/the open
    #      remain trading-only. Daily enrichment stays in nightly_market_data.sh.
    # ------------------------------------------------------------------
    if data_refresher:
        from UI.shared_data_refresher import SharedDataRefresher

        refresher = SharedDataRefresher(
            interval=data_refresher_interval, feeds_enabled=data_refresher_feeds,
            stop_event=stop_evt,
        )
        refresher.start()
        logger.info(
            "Shared data refresher: started (every %ds during 13:45-16:40 ET, feeds=%s)",
            data_refresher_interval, data_refresher_feeds,
        )
        print(f"  Data refresher:          every {data_refresher_interval}s ET "
              f"(bars+matrix, guarded)")

    # ------------------------------------------------------------------
    # 5a2. Optional data-readiness scheduler — only useful if you leave the server
    #      running across days. Off by default (the startup run covers the common
    #      "start it each morning" workflow).
    # ------------------------------------------------------------------
    data_readiness_scheduler = None
    if data_readiness_time:
        from UI.nightly_scheduler import NightlyScheduler, parse_hhmm

        try:
            dr_hour, dr_minute = parse_hhmm(data_readiness_time)
        except ValueError as exc:
            logger.error("Invalid --data-readiness-time %r (%s) — readiness job disabled",
                         data_readiness_time, exc)
        else:
            data_readiness_scheduler = NightlyScheduler(
                _run_scheduled_data_readiness,
                hour=dr_hour,
                minute=dr_minute,
                stop_event=stop_evt,
                name="data-readiness-scheduler",
            )
            data_readiness_scheduler.start()
            logger.info("Data readiness scheduled daily at %s America/New_York (weekdays)",
                        data_readiness_time)
            print(f"  Data readiness:          daily {data_readiness_time} ET (bars+HTF+meta matrix)")

    # ------------------------------------------------------------------
    # 5b. Intraday catalyst poller (keeps the live news ledger fresh during RTH
    #     so the swing scanner can react to breaking news in real time)
    # ------------------------------------------------------------------
    poller_supervisor = None
    if catalyst_poll:
        from UI.intraday_poller import IntradayPollerSupervisor

        # From 07:00: pre-market releases (earnings, upgrades) are scored before
        # the open instead of being found at 09:30 already hours old.
        poller_supervisor = IntradayPollerSupervisor(
            interval=catalyst_poll_interval,
            open_hm=(7, 0),
            stop_event=stop_evt,
        )
        poller_supervisor.start()
        logger.info("Intraday catalyst poller scheduled 07:00–16:00 America/New_York (weekdays): "
                    "Alpaca news every 60s, Google/Fed every %ss", catalyst_poll_interval)
        print(f"  Catalyst poller:         07:00-16:00 ET, Alpaca 60s + Google/Fed {catalyst_poll_interval}s (live news ledger)")

    # ------------------------------------------------------------------
    # 5b-ii. Between-bar risk pass for the 4H modules. Their signals are 4H
    #     because that is the bar the models were trained on, but a stop is not
    #     a model output, so a position should not sit unmanaged between bars.
    #     2026-08-14: Dealer Ranker's HPE/ZM got ONE stop test in their entire
    #     life — 7 minutes before expiry, with no bid left — and expired for
    #     -$9,594. Only the model-free rules run here (see core/live_risk_pass).
    # ------------------------------------------------------------------
    risk_pass_supervisor = None
    if risk_pass:
        risk_pass_supervisor = RiskPassSupervisor(
            interval=risk_pass_interval,
            stop_event=stop_evt,
            submit=True,
            live=False,
            trailing_stop=risk_pass_trailing_stop,
            take_profit_trim=risk_pass_take_profit_trim,
        )
        risk_pass_supervisor.start()
        _rules = "stop+expiry"
        if risk_pass_trailing_stop:
            _rules += "+trail"
        if risk_pass_take_profit_trim:
            _rules += "+tp"
        logger.info("4H risk pass scheduled 09:30-16:00 America/New_York every %ds (%s)",
                    risk_pass_interval, _rules)
        print(f"  4H risk pass:            RTH every {risk_pass_interval}s ET "
              f"(paper/SUBMIT, {_rules})")

    # ------------------------------------------------------------------
    # 5c. Meta Ranker 4H loop (long-only swing; equity or options). The 4H bar
    #     generates the signal and we act on it, so the loop fires after EACH RTH
    #     4H bar CLOSES. The shared bars are SIP (~15-min delay), so a bar is only
    #     fully fetchable ~20 min after it closes — hence "close + 20 min":
    #       * 1st bar 10:00->14:00 ET (stamp 14:00 UTC) -> score 14:20 ET (same-day entry)
    #       * 2nd bar 14:00->16:00 ET (stamp 18:00 UTC) -> score 16:20 ET (post-close;
    #         equity entries fill at the next open — the known small "next-open" cost).
    #     To trade the 2nd bar AT the close instead, that pass would need the
    #     real-time IEX feed (the model trained on SIP, so validate first).
    #     Each pass: catch up the eligible bars -> rebuild matrix -> score + trade.
    #     Themes are refreshed weekly via `update_feeds.py --weekly` (separate).
    # ------------------------------------------------------------------
    # Meta Ranker dashboard (4th dashboard) — display + manual run trigger.
    # Always submits; account defaults to paper, LIVE toggle (off by default)
    # routes to the real-money env when one is configured.
    meta_server = meta_thread = None
    meta_env = paper_env_file or env_file
    from UI.meta_ranker_dashboard import MetaRankerDashboardApp, make_server as _make_meta_server

    meta_app = MetaRankerDashboardApp(
        env_file=meta_env, mode=meta_ranker_mode, submit=False,
    )
    meta_server = _make_meta_server(host, port_meta, meta_app)
    meta_thread = threading.Thread(target=meta_server.serve_forever, daemon=True, name="meta-ranker-http")
    meta_thread.start()
    logger.info("Meta Ranker dashboard at http://%s:%d", host, port_meta)
    print(f"  Meta Ranker dashboard:   http://{host}:{port_meta}/  "
          f"({meta_ranker_mode}/paper/read-only)")

    meta_schedulers: list = []
    if meta_ranker_times:
        from UI.nightly_scheduler import NightlyScheduler, parse_hhmm

        _tag = f"{meta_ranker_mode}/paper/SUBMIT"
        fired_times: list[str] = []
        for raw in str(meta_ranker_times).split(","):
            hhmm = raw.strip()
            if not hhmm:
                continue
            try:
                mh, mm = parse_hhmm(hhmm)
            except ValueError as exc:
                logger.error("Invalid Meta Ranker time %r (%s) — skipped", hhmm, exc)
                continue
            sched = NightlyScheduler(
                lambda: _run_meta_ranker_loop(
                    mode=meta_ranker_mode, submit=True, live=False),
                hour=mh, minute=mm, stop_event=stop_evt,
                name=f"meta-ranker-scheduler-{hhmm}",
                trading_days_only=True,
            )
            sched.start()
            meta_schedulers.append(sched)
            fired_times.append(hhmm)
        if fired_times:
            logger.info("Meta Ranker loop scheduled at %s ET (%s)", ", ".join(fired_times), _tag)
            print(f"  Meta Ranker loop:        {', '.join(fired_times)} ET per 4H bar ({_tag})")

    # ------------------------------------------------------------------
    # 5d. Standalone base-model harnesses (HTF Swing, Momentum) — each trades
    #     its own base score (the same one feeding Meta) via its own order policy,
    #     on the same multi-time 4H cadence. Scheduled a few minutes AFTER Meta so
    #     they read the bars/matrix Meta just refreshed.
    # ------------------------------------------------------------------
    def _schedule_loop(times: str, job, *, label: str, tag: str,
                       weekdays_only: bool = True, close_relative: bool = False,
                       trading_days_only: bool = False) -> list:
        scheds: list = []
        if not times:
            return scheds
        from UI.nightly_scheduler import NightlyScheduler, parse_hhmm

        fired: list[str] = []
        for raw in str(times).split(","):
            hhmm = raw.strip()
            if not hhmm:
                continue
            try:
                hh, mm = parse_hhmm(hhmm)
            except ValueError as exc:
                logger.error("Invalid %s time %r (%s) — skipped", label, hhmm, exc)
                continue
            sched = NightlyScheduler(job, hour=hh, minute=mm, stop_event=stop_evt,
                                     name=f"{label}-scheduler-{hhmm}",
                                     weekdays_only=weekdays_only,
                                     close_relative=close_relative,
                                     trading_days_only=trading_days_only)
            sched.start()
            scheds.append(sched)
            fired.append(hhmm)
        if fired:
            logger.info("%s loop scheduled at %s ET (%s)", label, ", ".join(fired), tag)
            print(f"  {label} loop:{' ' * max(1, 16 - len(label))}{', '.join(fired)} ET per 4H bar ({tag})")
        return scheds

    htf_tag = f"{htf_mode}/{'LIVE' if htf_live else 'paper'}/SUBMIT"
    htf_schedulers = _schedule_loop(
        htf_times,
        lambda: _run_htf_loop(mode=htf_mode, submit=True, live=htf_live),
        label="HTF Swing", tag=htf_tag, trading_days_only=True,
    )
    mom_tag = f"options/{'LIVE' if momentum_live else 'paper'}/SUBMIT"
    momentum_schedulers = _schedule_loop(
        momentum_times,
        lambda: _run_momentum_loop(submit=True, live=momentum_live),
        label="Momentum", tag=mom_tag, trading_days_only=True,
    )
    dealer_ranker_tag = f"options/{'LIVE' if dealer_ranker_live else 'paper'}/SUBMIT"
    dealer_ranker_schedulers = _schedule_loop(
        dealer_ranker_time,
        lambda: _run_dealer_ranker_loop(
            submit=True,
            live=dealer_ranker_live,
            top_k=dealer_ranker_top_k,
            workers=dealer_ranker_workers,
            target_notional=dealer_ranker_target_notional,
        ),
        label="Dealer Ranker",
        tag=dealer_ranker_tag,
        # Near-close entry pass: on a 13:00 half-day it fires 3h earlier
        # (15:15 -> 12:15) so it still trades into an open market.
        close_relative=True,
    )

    # ------------------------------------------------------------------
    # 5a1a0. Publish a portfolio state at boot.
    #
    #        Since 2026-11-30 no module trades through the policy engine (Meta
    #        is back on the direct path) and CYNOLYCUS_NERVOUS_SYSTEM_MODE=off
    #        skips the publication; the local snapshot file is still written.
    #        The history below is why it exists if the governed path returns.
    #
    #        The policy engine resolves portfolio state from the nervous-system
    #        store, and the only writer is the broker snapshot at 16:05/20:05 ET.
    #        A server that starts outside those slots therefore runs with
    #        portfolio_state=None, and `policy.rule.broker` — one of only two
    #        hard rules that still apply to risk-reducing orders — vetoes every
    #        Meta order with BROKER_PORTFOLIO_STATE_MISSING. Exits included.
    #
    #        That is what trapped AMLX and MRVL260821C00210000 across the
    #        2026-08-18 and 2026-08-19 pre-open flushes: the 09:35 flush runs
    #        long before the first snapshot slot of the day. Capturing here
    #        makes a restart self-healing, which matters most after a crash —
    #        exactly when the scheduled slots were missed.
    # ------------------------------------------------------------------
    if broker_snapshot_on_start:
        threading.Thread(
            target=_run_broker_equity_snapshot,
            kwargs={"env_file": meta_env, "account_label": "paper"},
            daemon=True,
            name="broker-snapshot-startup",
        ).start()
        threading.Thread(
            target=_run_broker_fill_reconciliation,
            kwargs={"env_file": meta_env, "account_label": "paper"},
            daemon=True,
            name="broker-fill-reconciliation-startup",
        ).start()
        print("  Portfolio state:         publishing at startup (read-only capture)")

    # Capture exact broker marks shortly after the regular and extended-session
    # closes.  This is read-only and deliberately independent of signal/order
    # paths, so reporting remains available even when entry readiness is stale.
    snapshot_schedulers: list = []
    snapshot_accounts = [("paper", meta_env)]
    if live_env_file:
        snapshot_accounts.append(("live", live_env_file))
    for account_label, snapshot_env in snapshot_accounts:
        snapshot_schedulers += _schedule_loop(
            "16:05,20:05",
            lambda env=snapshot_env, label=account_label: _run_broker_equity_snapshot(
                env_file=env, account_label=label,
            ),
            label=f"Broker snapshot {account_label}", tag="READ-ONLY",
            # Weekends included, unlike every trading loop. This is a read-only
            # broker capture, and PORTFOLIO state expires after one day while
            # `policy.rule.broker` is one of only two hard rules that still apply
            # to risk-reducing orders. Weekdays-only left Friday 20:05 ET as the
            # newest publication, ~61h stale by the Monday 09:35 pre-open flush,
            # so the snapshot rejects it, portfolio resolves to None and every
            # Meta order is vetoed BROKER_PORTFOLIO_STATE_MISSING -- exits
            # included, which is exactly the queue this flush exists to drain.
            weekdays_only=False,
        )
        snapshot_schedulers += _schedule_loop(
            "16:10,20:10",
            lambda env=snapshot_env, label=account_label: _run_broker_fill_reconciliation(
                env_file=env, account_label=label,
            ),
            label=f"Broker fill reconciliation {account_label}", tag="READ-ONLY",
            weekdays_only=False,
        )

    # Re-drain the startup queue during market hours.
    #
    # The boot-time drain (5a1b above) runs once, and `close_position` entries
    # need an open market -- so a server started overnight (the normal case)
    # defers the entry and then never looks at it again until the next restart.
    # That made a queued liquidate fire only if you happened to boot between
    # 9:30 and 16:00 ET. These slots close that hole: 09:35 (after the opening
    # auction settles) with a 13:00 backstop for a server started mid-morning.
    # `run_pending` skips anything not still `pending`, so re-running is a
    # no-op once an entry has completed -- it cannot double-submit an order.
    startup_queue_schedulers: list = []
    if startup_queue_enabled:
        startup_queue_schedulers = _schedule_loop(
            startup_queue_market_times,
            lambda: _run_startup_queue(
                env_file=env_file, account_label=startup_queue_account,
            ),
            label="Startup queue (market hours)", tag="ORDERS", trading_days_only=True,
        )

    # Shadow tracker: 10 min after each Momentum/HTF/Meta cycle (14:20/16:20 and
    # 14:25/16:25) so it reads live_state.json after that cycle's entries/exits
    # have landed. Read-only against those state files; never calls a broker.
    shadow_tracker_schedulers = _schedule_loop(
        "14:35,16:35",
        _run_shadow_tracker,
        label="Shadow tracker (2-sleeve)", tag="READ-ONLY",
    )

    # Pre-open plan at 09:00 ET: before the 09:35/09:37 flushes, so the plan is
    # published before anything acts on the session. Read-only.
    premarket_plan_schedulers = _schedule_loop(
        os.environ.get("PREMARKET_PLAN_TIMES", "09:00"),
        _run_premarket_plan,
        label="Pre-open plan", tag="READ-ONLY",
    )

    # Public site: once a trading day, before the open. Alpaca posts a session's
    # end-of-day value overnight. Set the env var to "" to disable.
    public_site_schedulers = _schedule_loop(
        os.environ.get("PUBLIC_SITE_TIMES", "08:30"),
        _run_public_site_export,
        label="Public site update", tag="PUBLISHES", trading_days_only=True,
    )

    # Intraday market state: 16 min after each 30-minute clock (SIP bars arrive
    # ~15 min late), 10:16..15:46 ET. Read-only; set the env var to "" to disable.
    intraday_state_schedulers = _schedule_loop(
        os.environ.get(
            "INTRADAY_MARKET_STATE_TIMES",
            "10:16,10:46,11:16,11:46,12:16,12:46,13:16,13:46,14:16,14:46,15:16,15:46",
        ),
        _run_intraday_market_state,
        label="Intraday market state", tag="READ-ONLY", trading_days_only=True,
    )

    # ------------------------------------------------------------------
    # 5e. Pre-open flush (~09:35 ET). The pm 4H bar (18:00 UTC = 2-6pm ET) only
    #     finishes AFTER the 16:00 equity close, so its entries can't fill same-day
    #     and are queued (see defer_entries_if_market_closed). Just after the 09:30
    #     open we re-rank each queue against today's fresh top-K and submit the
    #     survivors as normal day orders, then exit — matching the "next_open" fill
    #     that backtest_exits.py validated. Staggered so Meta re-scores first.
    # ------------------------------------------------------------------
    # Trading jobs below run on trading days only: on a full holiday the 4H
    # loops would re-score the previous session's bar (ageing every position
    # a phantom bar) and the flushes would send orders to a closed market.
    flush_schedulers: list = []
    if meta_ranker_times:
        flush_schedulers += _schedule_loop(
            "09:35",
            lambda: _run_meta_ranker_loop(mode=meta_ranker_mode, submit=True, live=False, flush=True),
            label="Meta pre-open flush", tag=_tag, trading_days_only=True,
        )
    if htf_times:
        flush_schedulers += _schedule_loop(
            "09:37",
            lambda: _run_htf_loop(mode=htf_mode, submit=True, live=htf_live, flush=True),
            label="HTF pre-open flush", tag=htf_tag, trading_days_only=True,
        )
    if momentum_times:
        flush_schedulers += _schedule_loop(
            "09:37",
            lambda: _run_momentum_loop(submit=True, live=momentum_live, flush=True),
            label="Momentum pre-open flush", tag=mom_tag, trading_days_only=True,
        )

    # Optional boot-time equivalent of clicking Hub -> Start All. Keep this
    # paper-default so launching the combined server never implies real-money
    # order routing without the existing explicit per-module LIVE controls.
    if start_all:
        def _auto_start_all() -> None:
            logger.info("Auto Start All requested; launching startable dashboards in paper mode.")
            results = hub_app.start_all({})
            failures = [r for r in results.get("results", []) if not r.get("ok")]
            if failures:
                logger.warning("Auto Start All completed with issues: %s", failures)
            else:
                logger.info("Auto Start All completed successfully.")

        threading.Thread(target=_auto_start_all, daemon=True, name="hub-auto-start-all").start()
        print("  Auto Start All:          enabled (paper-default, background)")

    # ------------------------------------------------------------------
    # 5e. Memory keeper — periodic gc + malloc_trim to cap long-run RSS growth
    #     (this process OOM-killed at the 16GB WSL cap on 2026-06-26). Logs RSS
    #     each tick so footprint regressions are visible in the server log.
    # ------------------------------------------------------------------
    _start_memory_keeper(stop_evt, interval=300)

    stop_evt.wait()

    logger.info("Stopping sessions...")
    try:
        intraday_app.stop()
    except Exception as exc:
        logger.warning("intraday_app.stop(): %s", exc)
    try:
        swing_app.stop()
    except Exception as exc:
        logger.warning("swing_app.stop(): %s", exc)
    try:
        dealer_app.stop()
    except Exception as exc:
        logger.warning("dealer_app.stop(): %s", exc)
    if structure_app is not None:
        try:
            structure_app.stop()
        except Exception as exc:
            logger.warning("structure_app.stop(): %s", exc)
    logger.info("Stopping HTTP servers...")
    hub_server.shutdown()
    intraday_server.shutdown()
    swing_server.shutdown()
    dealer_server.shutdown()
    momentum_server.shutdown()
    htf_server.shutdown()
    amethyst_server.shutdown()
    dealer_ranker_server.shutdown()
    if structure_server is not None:
        structure_server.shutdown()
    if library_server is not None:
        library_server.shutdown()
    if trades_server is not None:
        trades_server.shutdown()
    universe_server.shutdown()
    if replay_server is not None:
        replay_server.shutdown()
    if level_replay_server is not None:
        level_replay_server.shutdown()
    if options_flow_server is not None:
        options_flow_server.shutdown()
    if swing_watchlist_server is not None:
        swing_watchlist_server.app.stop()
        swing_watchlist_server.shutdown()
    if meta_server is not None:
        meta_server.shutdown()

    logger.info("Stopping shared bar stream...")
    stream.unregister(intraday_queue)
    stream.unregister(swing_queue)
    stream.unregister(dealer_queue)
    if structure_queue is not None:
        stream.unregister(structure_queue)
    stream.stop()

    logger.info("Combined server stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run intraday SPY + swing dashboards sharing one Alpaca WebSocket.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind address (default 127.0.0.1).")
    parser.add_argument("--port-intraday", type=int, default=DEFAULT_PORT_INTRADAY,
                        help="Port for intraday SPY dashboard (default 8765).")
    parser.add_argument("--port-swing", type=int, default=DEFAULT_PORT_SWING,
                        help="Port for the swing dashboard (default 8766).")
    parser.add_argument("--port-dealer", type=int, default=DEFAULT_PORT_DEALER,
                        help="Port for dealer positioning dashboard (default 8768).")
    parser.add_argument("--env", default=".env",
                        help="Path to env file for the shared market-data stream.")
    parser.add_argument("--paper-env", default=None,
                        help="Path to Alpaca paper env file for paper swing orders (default --env).")
    parser.add_argument("--live-env", default=None,
                        help="Path to Alpaca real-money env file. When set explicitly, starts a protected real-money swing dashboard.")
    parser.add_argument(
        "--audit-root",
        default=DEFAULT_AUDIT_ROOT,
        help="Directory for swing JSONL audit logs.",
    )
    parser.add_argument(
        "--nightly-time",
        default="16:45",
        help="Local (America/New_York) HH:MM to run the bounded nightly collection/enrichment job "
             "after the 16:40 shared-data refresher close (default 16:45).",
    )
    parser.add_argument(
        "--no-nightly-jobs",
        action="store_true",
        help="Disable the canonical in-process nightly scheduler (manual execution only).",
    )
    parser.add_argument(
        "--readiness-on-start",
        action="store_true",
        help="Run the guarded shared-bars/HTF/Meta-matrix readiness job at server startup. "
             "Default is off so live boot stays trading-only.",
    )
    parser.add_argument(
        "--no-readiness-on-start",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-startup-queue",
        action="store_true",
        help="Do not drain Data/runtime/startup_queue.json at boot. By default queued "
             "actions (position closes, forced readiness rebuilds) run once at startup; "
             "order entries stay pending while the market is closed.",
    )
    parser.add_argument(
        "--startup-queue-account",
        default="paper",
        choices=("paper", "live"),
        help="Account the startup queue may act on (default paper). Entries marked "
             "account=live are skipped unless this is 'live'.",
    )
    parser.add_argument(
        "--no-readiness-startup-check",
        action="store_true",
        help="Disable the boot-time readiness-stamp check. By default the server reads the "
             "stamp at startup and, ONLY if it would not authorize entries, runs the "
             "readiness job immediately (overriding the live-window guard, since a stale "
             "stamp means the 4H modules place no entry orders at all).",
    )
    parser.add_argument(
        "--data-readiness-time",
        default="",
        help="Optional local (America/New_York) HH:MM to ALSO refresh shared bars + HTF "
             "features + Meta matrix on a daily timer (only useful if the server runs "
             "across days; the on-startup refresh already covers a daily restart). "
             "Empty = timer disabled.",
    )
    parser.add_argument(
        "--no-data-refresher",
        action="store_true",
        help="Disable the continuous background shared-bars + Meta-matrix refresher. With it "
             "off, the matrix only refreshes on startup/nightly and the runner-only 4H loops "
             "will abort on staleness during a multi-day run.",
    )
    parser.add_argument(
        "--data-refresher-interval",
        type=int,
        default=300,
        help="Seconds to sleep between background refresh cycles during the session (default 300).",
    )
    parser.add_argument(
        "--data-refresher-feeds",
        action="store_true",
        help="Also run light feed refreshes from the afternoon data refresher. Default is off; "
             "post-close nightly collection owns daily enrichment.",
    )
    parser.add_argument(
        "--no-catalyst-poll",
        action="store_true",
        help="Disable the in-process intraday catalyst news poller.",
    )
    parser.add_argument(
        "--catalyst-poll-interval",
        type=int,
        default=300,
        help="Seconds between intraday catalyst polls during market hours (default 300).",
    )
    parser.add_argument(
        "--no-risk-pass",
        action="store_true",
        help="Disable the between-bar risk pass for the 4H modules. Leaves every 4H "
             "position unmanaged until its next scheduled run.",
    )
    parser.add_argument(
        "--risk-pass-interval",
        type=int,
        default=300,
        help="Seconds between 4H risk passes during market hours (default 300).",
    )
    parser.add_argument(
        "--risk-pass-trailing-stop",
        action="store_true",
        help="OPT-IN: also evaluate the trailing stop between bars. It ratchets off the "
             "observed peak, so a faster cadence triggers earlier than the 4H calibration "
             "— backtest at this cadence before enabling.",
    )
    parser.add_argument(
        "--risk-pass-take-profit-trim",
        action="store_true",
        help="OPT-IN: also evaluate the take-profit trim between bars. Same cadence caveat.",
    )
    parser.add_argument(
        "--meta-ranker-times",
        default="14:20,16:20",
        help="Comma-separated local ET HH:MM times to fire the Meta Ranker 4H loop — one per "
             "RTH 4H bar, set to each bar's close + the ~20-min SIP delay (default "
             "'14:20,16:20'). Each pass catches up bars, rebuilds the matrix, and scores+trades. "
             "Pass '' to disable.",
    )
    parser.add_argument("--meta-ranker-mode", choices=["equity", "options"], default="options",
                        help="Meta Ranker order type (default options).")
    parser.add_argument("--meta-ranker-live", action="store_true",
                        # Rejected at startup; kept so an old invocation is not
                        # silently ignored.
                        help="Run the scheduled Meta Ranker loop against the LIVE account (default paper).")
    parser.add_argument(
        "--htf-times", default="14:25,16:25",
        help="Comma-separated ET HH:MM to fire the standalone HTF Swing loop, a few min after "
             "the Meta times so it reads the refreshed matrix (default '14:25,16:25'). '' disables.")
    parser.add_argument("--htf-mode", choices=["equity", "options"], default="options",
                        help="HTF Swing order type (default options).")
    parser.add_argument("--htf-live", action="store_true",
                        help="Run the scheduled HTF Swing loop against the LIVE account (default paper).")
    parser.add_argument(
        "--momentum-times", default="14:25,16:25",
        help="Comma-separated ET HH:MM to fire the standalone Momentum loop (default '14:25,16:25'). "
             "'' disables.")
    parser.add_argument("--momentum-live", action="store_true",
                        help="Run the scheduled Momentum loop against the LIVE account (default paper).")
    parser.add_argument("--port-hub", type=int, default=DEFAULT_PORT_HUB,
                        help="Port for the hub / overview dashboard (default 8764).")
    parser.add_argument("--port-meta", type=int, default=DEFAULT_PORT_META,
                        help="Port for the Meta Ranker dashboard (default 8769).")
    parser.add_argument("--port-momentum", type=int, default=DEFAULT_PORT_MOMENTUM,
                        help="Port for the Momentum Expansion dashboard (default 8770).")
    parser.add_argument("--port-htf", type=int, default=DEFAULT_PORT_HTF,
                        help="Port for the HTF Swing signals dashboard (default 8771).")
    parser.add_argument("--port-amethyst", type=int, default=DEFAULT_PORT_AMETHYST,
                        help="Port for the Amethyst dealer-vision dashboard (default 8772).")
    parser.add_argument("--port-dealer-ranker", type=int, default=DEFAULT_PORT_DEALER_RANKER,
                        help="Port for the Dealer Ranker dashboard (default 8773).")
    parser.add_argument("--port-intraday-structure", type=int, default=DEFAULT_PORT_INTRADAY_STRUCTURE,
                        help="Port for the Intraday Structure dashboard (default 8774).")
    parser.add_argument("--port-universe", type=int, default=DEFAULT_PORT_UNIVERSE,
                        help="Port for the read-only tradable-universe dashboard (default 8777).")
    parser.add_argument("--port-personal", type=int, default=DEFAULT_PORT_PERSONAL,
                        help="Port for the read-only personal (Schwab) portfolio page (default 8778).")
    parser.add_argument(
        "--personal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve the read-only personal Schwab portfolio page (default; use --no-personal to disable).",
    )
    parser.add_argument("--port-replay", type=int, default=DEFAULT_PORT_REPLAY,
                        help="Port for the read-only decision replay page (default 8779).")
    parser.add_argument(
        "--replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve the read-only decision replay page (default; use --no-replay to disable).",
    )
    parser.add_argument("--port-level-replay", type=int, default=DEFAULT_PORT_LEVEL_REPLAY,
                        help="Port for the ES book-levels study replay page (default 8780).")
    parser.add_argument(
        "--level-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve the research level replay page (default; use --no-level-replay to disable).",
    )
    parser.add_argument("--port-options-flow", type=int, default=DEFAULT_PORT_OPTIONS_FLOW,
                        help="Port for the read-only Options Flow page (default 8781).")
    parser.add_argument(
        "--options-flow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve the Options Flow page (default; use --no-options-flow to disable).",
    )
    parser.add_argument("--port-swing-watchlist", type=int, default=DEFAULT_PORT_SWING_WATCHLIST,
                        help="Port for the Swing Watchlist page (default 8782).")
    parser.add_argument(
        "--swing-watchlist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve the Swing Watchlist page (default; use --no-swing-watchlist to disable).",
    )
    parser.add_argument("--port-gateway", type=int, default=DEFAULT_PORT_GATEWAY,
                        help="Loopback port of the single-origin gateway a tunnel points at (default 8800).")
    parser.add_argument(
        "--gateway",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Serve every dashboard under one origin at --port-gateway (default; use --no-gateway to disable).",
    )
    parser.add_argument("--gateway-public-host", action="append", default=[],
                        help="Public hostname the gateway answers, e.g. the tunnel hostname (repeatable; "
                             "adds to CYNO_GATEWAY_HOSTS from the environment or .env).")
    parser.add_argument("--port-trades", type=int, default=DEFAULT_PORT_TRADES,
                        help="Port for the read-only trade library dashboard.")
    parser.add_argument("--port-library", type=int, default=DEFAULT_PORT_LIBRARY,
                        help="Port for the Library news/catalyst search dashboard (default 8775).")
    parser.add_argument(
        "--library",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the read-only Library news/catalyst search dashboard (default; "
             "use --no-library to disable).",
    )
    parser.add_argument(
        "--intraday-structure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the deterministic, paper-only Intraday Structure engine (default; use --no-intraday-structure to disable).",
    )
    parser.add_argument(
        "--intraday-structure-config",
        default="strategies/intraday_structure/config/intraday_structure_v1.json",
        help="Versioned Intraday Structure config JSON path.",
    )
    parser.add_argument(
        "--dealer-ranker-time",
        default="15:45",
        help="ET HH:MM to run the near-close Dealer Ranker scan+options refresh pass (default 15:45). "
             "Pass '' to disable; manual dashboard runs remain available.",
    )
    parser.add_argument("--dealer-ranker-live", action="store_true",
                        help="Run the scheduled Dealer Ranker pass against the LIVE account (default paper).")
    parser.add_argument("--dealer-ranker-workers", type=int, default=8,
                        help="Parallel dealer-chain workers for the Dealer Ranker pass (default 8).")
    parser.add_argument("--dealer-ranker-top-k", type=int, default=10,
                        help="Number of dealer-ranked names to target (default 10).")
    parser.add_argument("--dealer-ranker-target-notional", type=float, default=5000.0,
                        help="Dollar size per Dealer Ranker entry; contracts computed from premium (default 5000).")
    parser.add_argument(
        "--start-all",
        action="store_true",
        help="Automatically start every startable dashboard after boot, matching the hub Start All "
             "button's paper-default account routing.",
    )
    args = parser.parse_args()

    if args.meta_ranker_live:
        # The Meta path is governed and paper-only. Failing at startup is
        # safer than booting with a flag the runner will refuse anyway.
        print(
            "ERROR: --meta-ranker-live is not supported; the Meta Ranker path "
            "is paper-only in this MVP.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    run_combined(
        host=args.host,
        port_hub=args.port_hub,
        port_intraday=args.port_intraday,
        port_swing=args.port_swing,
        port_dealer=args.port_dealer,
        env_file=args.env,
        paper_env_file=args.paper_env,
        live_env_file=args.live_env,
        audit_root=Path(args.audit_root),
        nightly_time=None if args.no_nightly_jobs else args.nightly_time,
        data_readiness_time=(args.data_readiness_time or None),
        data_readiness_on_start=bool(args.readiness_on_start),
        data_readiness_startup_check=not bool(args.no_readiness_startup_check),
        startup_queue_enabled=not bool(args.no_startup_queue),
        startup_queue_account=str(args.startup_queue_account),
        data_refresher=not args.no_data_refresher,
        data_refresher_interval=args.data_refresher_interval,
        data_refresher_feeds=bool(args.data_refresher_feeds),
        catalyst_poll=not args.no_catalyst_poll,
        catalyst_poll_interval=args.catalyst_poll_interval,
        risk_pass=not args.no_risk_pass,
        risk_pass_interval=args.risk_pass_interval,
        risk_pass_trailing_stop=args.risk_pass_trailing_stop,
        risk_pass_take_profit_trim=args.risk_pass_take_profit_trim,
        port_meta=args.port_meta,
        port_momentum=args.port_momentum,
        port_htf=args.port_htf,
        port_amethyst=args.port_amethyst,
        port_dealer_ranker=args.port_dealer_ranker,
        port_intraday_structure=args.port_intraday_structure,
        port_library=args.port_library,
        library_enabled=bool(args.library),
        port_trades=args.port_trades,
        port_universe=args.port_universe,
        port_personal=args.port_personal,
        personal_enabled=bool(args.personal),
        port_replay=args.port_replay,
        replay_enabled=bool(args.replay),
        port_level_replay=args.port_level_replay,
        level_replay_enabled=bool(args.level_replay),
        port_options_flow=args.port_options_flow,
        options_flow_enabled=bool(args.options_flow),
        port_swing_watchlist=args.port_swing_watchlist,
        swing_watchlist_enabled=bool(args.swing_watchlist),
        port_gateway=args.port_gateway,
        gateway_enabled=bool(args.gateway),
        gateway_public_hosts=tuple(args.gateway_public_host),
        intraday_structure_enabled=bool(args.intraday_structure),
        intraday_structure_config=args.intraday_structure_config,
        meta_ranker_times=args.meta_ranker_times,
        meta_ranker_mode=args.meta_ranker_mode,
        meta_ranker_live=args.meta_ranker_live,
        htf_times=args.htf_times,
        htf_mode=args.htf_mode,
        htf_live=args.htf_live,
        momentum_times=args.momentum_times,
        momentum_live=args.momentum_live,
        dealer_ranker_time=args.dealer_ranker_time,
        dealer_ranker_live=args.dealer_ranker_live,
        dealer_ranker_workers=args.dealer_ranker_workers,
        dealer_ranker_top_k=args.dealer_ranker_top_k,
        dealer_ranker_target_notional=args.dealer_ranker_target_notional,
        start_all=args.start_all,
    )


if __name__ == "__main__":
    main()
