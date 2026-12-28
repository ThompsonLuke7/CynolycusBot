"""Shared 4H execution + exit engine for the technical option/share modules.

Meta Ranker, HTF Swing, Momentum Expansion, and Dealer Ranker are siblings:
same 4H (or near-close, for Dealer Ranker) cadence, same option-or-share
routing, same hold-based exit/scale-out. They differ only in how they SCORE
names (their models/labels) and, optionally, entry gating.

This module is the single source of truth for what those three do AFTER they
have a ranked target list: route each name to options or shares, manage held
positions with one take-profit / horizon / grace machine, and emit the plan +
audit. Callers inject their own price source and routing function so the engine
has no per-module coupling.
"""
from __future__ import annotations

import json
import logging
import os
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from core.calendar import next_trading_day
from core.corporate_actions import recent_corporate_action
from core.live_state import append_once
from core.broker_fill_reconciliation import (account_label_for_client, current_decision, decision_scope,
                                             register_order_ownership, rejection_summary)
from core.symbol_changes import follow_symbol_changes
from core.order_reconciliation import (observe_order, owned_quantity, number,
    read_evidence, save_evidence, recover_pending_exits, settlement_activity, opening_order_id)

from core.live_signal_audit import build_equity_order_audit, build_option_order_audit
from core.live_readiness import filter_entry_orders_for_readiness
from core.paper_capacity_probe import option_budget

logger = logging.getLogger(__name__)

# Where realized-PnL ledgers and the pending-order queues live. A module-level
# constant rather than a literal default so the test suite can redirect ALL of
# them at once (see conftest.py). Before that, core/tests/test_live_4h_exec_*.py
# called execute_plan(module="dealer_ranker") without a ledger_root and every
# pytest run appended fake "AAA" fills to the REAL
# Data/inference/dealer_ranker/closed_trades.jsonl — 38 of its 41 rows were test
# fixtures by 2026-08-03, against 3 genuine trades.
DEFAULT_LEDGER_ROOT = "Data/inference"


@dataclass(frozen=True)
class ExecPolicy:
    """Hold-based exit + scale-out parameters (identical across the three modules).

    Rank rebalance-only exits (the pre-2026-07 baseline, grace<=3) were the
    WEAKEST across every module's OWN top-10 stream (~+1% mean/trade, ~2-bar
    hold) — dumped winners early and rode price losers that stayed top-ranked
    all the way down. A 2026-07-14 backtest (meta_ranker/backtest_exits.py)
    picked stop50/trail35/tp20-scale50/hz25 over that baseline. A follow-up
    2026-07-18 val-selected/test-frozen search (research/capstone/
    exit_policy_cross_module.csv), run independently against Momentum's, HTF
    Swing's, and Meta's own OOF top-10 streams, found a "tail-rider" shape —
    small early trim, no trail, longer horizon — beats that config's mean
    return per trade by 2-2.5x with comparable-or-better win rate in all three
    modules, at the cost of ~2x hold time. That's the current default; the
    trade-off is real (a "harvester" shape — full exit at a small target, no
    trim — wins on win-rate and capital efficiency instead, see the same CSV)
    and this hasn't been paper-validated live yet.
    """
    take_profit: float = 0.30         # scale out scale_frac at +this% gain, then ride the rest
    scale_frac: float = 0.16          # fraction sold at take-profit
    horizon_bars: int = 53            # full exit after this many managed bars (~21d)
    grace_bars: int | None = None     # None = ride to horizon (rank drop-out OFF); int N = exit after N bars out of top-K
    stop_loss: float | None = 0.39    # full exit if gain <= -this from ENTRY (premium for options); None disables
    trail_stop: float | None = None   # full exit if value falls this fraction from its PEAK (ratchet); None disables. "Tail-rider" (id4) config: 2026-07-18 val-selected/test-frozen search across Momentum/HTF/Meta's own OOF top-10 streams (research/capstone/exit_policy_cross_module.csv) found this shape (stop 39%, no trail, take-profit 30%/scale 16%, horizon 53) beats the prior stop50/trail35/tp20/scale50/hz25 default on mean return per trade (2-2.5x, ~10-12% vs ~4-5%) with comparable-or-better win rate in every module, at the cost of ~2x hold time (~52 vs ~25 bars). Prior config's own backtest note (mean +7.04%/61% win/ret-per-bar 0.0088 @ trail 0.35) is superseded by that search; kept here for history. Shares-only backtest — no option-premium path modeled, so real option stop/trail behavior may differ; not yet paper-validated live.
    target_notional: float = 5000.0   # target $ per new entry; shares/contracts sized from this
    roll_trading_days: int = 15       # option monthly-roll buffer
    # --- underlying-referenced option stop (2026-08-18) ---------------------
    # OPTIONS ONLY. When set, an option's hard stop is measured against the
    # UNDERLYING's price -- exit when it falls this many entry-ATRs below the
    # entry price -- instead of against the contract premium. `stop_loss` above
    # is then NOT applied to that option; it still governs equity, and still
    # governs options whose underlying basis is unavailable (fail-safe).
    #
    # Why: `stop_loss=0.39` was selected on a SHARES-ONLY backtest (see this
    # class's docstring) and then applied to premium, where a ~13% underlying
    # move is a -39% premium move. The live ledger shows what that costs --
    # across 42 option stops with resolvable 4H bars (2026-07-17..08-18), the
    # MEDIAN underlying move at the moment the premium stop fired was -3.1%,
    # and 18 of 42 fired while the underlying was down less than 2%. A 1.5xATR
    # underlying stop would not have fired at all on 18 of those 42 (-$43,944
    # realized); the underlying traded back above entry within 40 4H bars on 13
    # of the 18. Worst case LITE (2026-08-12): underlying +0.04%, premium -97%.
    # Full study: research/daily_live_reports/underlying_vs_premium_stop.md.
    #
    # NOT yet paper-validated -- this is the change under test from 2026-08-18.
    # Set to None to restore pure premium-stop behavior.
    underlying_stop_atr: float | None = 1.5
    # Removing the premium stop removes the only thing that used to close a
    # decaying option, so expiry must be handled explicitly or a call whose
    # underlying holds above its ATR stop can be ridden into worthless. Full
    # exit when the contract has this many calendar days to expiry or fewer.
    # None disables, which is the live setting: `core.live_risk_pass` already
    # flattens an option on its last tradable session
    # (`expiring_before_next_session`, after core.option_expiry's cutoff, which
    # is ahead of the broker's 15:30 sell-out), so the ride-to-expiry hole is covered
    # without a second calendar rail. A DTE floor here would also fight Dealer
    # Ranker, which deliberately buys near-dated weeklies and would enter and
    # exit them on consecutive runs. Set an int only with evidence that theta on
    # a held-through contract costs more than that churn.
    min_dte_exit: int | None = None
    # --- calendar horizon (2026-12-10) --------------------------------------
    # When set, the horizon exit counts TRADING SESSIONS since the entry
    # session (exchange calendar; the entry day is 0) instead of managed passes
    # (`runs_held`). A pass that never ran -- server down, failed job, aborted
    # scan, refused mark -- left the position un-aged: Dealer Ranker entries of
    # 10-08 exited on "25 runs" after ~42 sessions, and QXO (10-14) had 24 runs
    # after 39 sessions. `horizon_bars` stays the rule for a position with no
    # parseable entry_bar, so an unknown age can never ride forever.
    horizon_sessions: int | None = None


@dataclass
class MixedPlan:
    # plan tuples: (symbol, side, qty, reason, route) route in {option, equity}
    plan: list[tuple[str, str, int, str, str]] = field(default_factory=list)
    new_managed: dict[str, dict] = field(default_factory=dict)
    order_audits: dict[str, dict] = field(default_factory=dict)
    contract_selection: dict[str, dict] = field(default_factory=dict)
    limits: dict[str, float] = field(default_factory=dict)
    # Full-exit orders keyed by order symbol -> (ticker, pre-exit managed state).
    # If the exit order submission fails, execute_plan restores this state into
    # new_managed instead of leaving the position permanently unmanaged.
    exit_context: dict[str, tuple[str, dict]] = field(default_factory=dict)
    # Managed positions dropped this pass because broker qty read <= 0, keyed by
    # ticker -> {symbol, route, status}. status is "confirmed_flat" (broker
    # explicitly reports 0/short) or "not_found" (symbol absent from positions,
    # e.g. a transient read glitch or a never-filled entry).
    dropped: dict[str, dict] = field(default_factory=dict)
    # Positions whose mark moved so far in one bar that the move is not credibly
    # a price move (see _implausible_mark_move). Keyed by ticker -> diagnostic.
    # These are HELD and stay managed; no exit is evaluated for them this pass.
    anomalies: dict[str, dict] = field(default_factory=dict)
    # Positions the broker still reports AFTER an accepted exit order failed to
    # fill. Keyed by ticker -> the exit_pending record that went stale. These are
    # re-planned this pass; a name that keeps reappearing here is stuck and needs
    # a human, not another retry.
    stuck_exits: dict[str, dict] = field(default_factory=dict)


# --- corporate-action / bad-mark guard -----------------------------------------
# An equity mark that collapses ~10x between two 4H bars is not a price move. On
# 2026-08-10 Meta held TENX (100sh @ 15.99) and SION (105sh @ 48.00); both marks
# came back on Monday at roughly one tenth of Friday's close (13.30 -> 1.42 and
# 49.61 -> 4.46) with the broker's share counts UNCHANGED, which is the signature
# of a forward split whose cost basis was never adjusted. Both tripped
# `stop_-39%` and were liquidated for -$1,457 and -$4,572. The tell is that no
# other name in a 173-position equity book moved worse than -18.9% that session,
# and dividing Friday's close by exactly 10 turns both into ordinary days
# (+6.8% / -10.1%). See research/daily_live_reports/2026-08-10.md.
#
# Nothing local can separate "10:1 split we did not process" from "the company
# actually collapsed 90% overnight", and the correct action is the same for both:
# do not trade on it. AGENTS.md requires failing fast on misaligned data rather
# than continuing, so the position is held, left managed, and reported loudly for
# a human — never auto-liquidated at a price we cannot vouch for.
#
# Equity only. Option premia legitimately lose 80%+ in a single 4H bar (that is
# the leverage working as designed), so the same threshold there would fire on
# ordinary stops and block the exits that matter most.
IMPLAUSIBLE_EQUITY_BAR_MOVE = 0.70


def _implausible_mark_move(route: str, prev_mark, new_mark,
                           threshold: float = IMPLAUSIBLE_EQUITY_BAR_MOVE) -> dict | None:
    """Diagnostic when an equity mark jumps further in one bar than a price can.

    Returns None when the move is credible, the check does not apply (options,
    no prior mark, non-positive prices), or this is the first time we have seen
    the position.

    `ratio` is reported raw and deliberately NOT rounded to a "suspected N:1
    split". At the magnitudes that trip this guard the integers are only ~10%
    apart, so any tolerance loose enough to match a real split also matches
    everything else — TENX's 9.37 would be labelled a 9:1 split, which is not a
    corporate action anyone performed. A confident-looking wrong diagnosis is
    worse than the raw number, which an operator can check against a real
    corporate-action source.
    """
    if route == "option":
        return None
    try:
        prev, new = float(prev_mark), float(new_mark)
    except (TypeError, ValueError):
        return None
    if prev <= 0 or new <= 0:
        return None
    move = new / prev - 1.0
    if abs(move) < threshold:
        return None
    return {
        "prev_mark": prev,
        "new_mark": new,
        "bar_move": round(move, 6),
        "threshold": threshold,
        "ratio": round(prev / new if new < prev else new / prev, 4),
        "direction": "down" if new < prev else "up",
    }


# --- underlying basis for the option stop ---------------------------------------
# All four 4H modules read the same shared 4H bar cache, so the basis is resolved
# here once rather than threaded through four runners. `underlying_fn` on
# build_mixed_plan overrides this for tests and for any module with its own feed.
DEFAULT_BARS_4H_DIR = Path(__file__).resolve().parents[1] / "Data/shared/bars/4h"
UNDERLYING_ATR_LEN = 14


def _read_4h(ticker: str, bars_dir=None):
    """Shared 4H bars for `ticker`, tz-aware and sorted. None when unavailable."""
    path = Path(bars_dir or DEFAULT_BARS_4H_DIR) / f"{ticker}.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    if df.empty:
        return None
    if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df["timestamp"], utc=True, errors="coerce"))
    elif not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.columns = [c.lower() for c in df.columns]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if {"high", "low", "close"} <= set(df.columns) else None


def _mark_move_carried_by_bars(ticker: str, since, prev_mark, new_mark, *, bars_dir=None,
                               threshold: float = IMPLAUSIBLE_EQUITY_BAR_MOVE,
                               tolerance: float = 0.10) -> bool:
    """True when the shared 4H bars walk the price from the trusted mark to the new
    one with no single bar moving ``threshold`` or more.

    The mark guard compares against the last mark this module persisted, which
    after an outage is sessions old: HTF's BETR went 8.19 -> 17.68 between 10-14
    and 10-26 (largest 4H bar +27%) and was refused on every pass, its stop and
    take-profit with it. An unprocessed split is a single bar: the cache is
    unadjusted, so TENX's 13.30 -> 1.42 is one -89% bar here too and stays
    refused. Bars that are missing, too few, or do not start at the trusted mark
    and end at the new one are not evidence, and the refusal stands.
    """
    df = _read_4h(ticker, bars_dir)
    if df is None or since is None:
        return False
    try:
        start = pd.Timestamp(since)
        prev, new = float(prev_mark), float(new_mark)
    except (TypeError, ValueError):
        return False
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    i = df.index.searchsorted(start, side="right") - 1
    if i < 0:
        return False
    closes = df["close"].iloc[i:].astype(float)
    if len(closes) < 3 or not bool((closes > 0).all()) or prev <= 0 or new <= 0:
        return False
    if abs(prev / closes.iloc[0] - 1.0) > tolerance or abs(new / closes.iloc[-1] - 1.0) > tolerance:
        return False
    return bool(closes.pct_change().iloc[1:].abs().max() < threshold)


def _unexplained_mark_move(ticker: str, route: str, state: dict, current, *,
                           bars_dir=None) -> dict | None:
    """The mark guard for both the 4H plan and the risk pass: an implausible move
    that the shared bars do not carry. See _mark_move_carried_by_bars."""
    anomaly = _implausible_mark_move(route, state.get("last_mark_price"), current)
    if anomaly is not None and _mark_move_carried_by_bars(
            ticker, state.get("last_mark_bar"), state.get("last_mark_price"), current,
            bars_dir=bars_dir):
        logger.warning(
            "mark guard: %s moved %.1f%% since its last trusted mark (%s), carried by the "
            "4H bars with no single-bar break — treating it as price action",
            ticker, anomaly["bar_move"] * 100, state.get("last_mark_bar"))
        return None
    return anomaly


def underlying_basis(ticker: str, at=None, *, bars_dir=None,
                     atr_len: int = UNDERLYING_ATR_LEN) -> tuple[float | None, float | None]:
    """(close, ATR) for `ticker` from the shared 4H cache — at `at`, else latest.

    Returns (None, None) whenever the basis cannot be established: no cache, too
    short a history for the ATR window, a non-finite ATR, or a timestamp that
    predates the file. Callers MUST treat that as "no underlying stop" and fall
    back to the premium stop rather than trading on a half-known basis.

    `at` selects the last bar at or before that timestamp, so backfilling an
    already-open position reads the bar that existed at its entry — never a
    later one.
    """
    df = _read_4h(ticker, bars_dir)
    if df is None or len(df) < atr_len + 1:
        return None, None
    atr = (df["high"] - df["low"]).rolling(atr_len).mean()
    if at is None:
        i = len(df) - 1
    else:
        try:
            ts = pd.Timestamp(at)
        except Exception:
            return None, None
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        i = df.index.searchsorted(ts, side="right") - 1
        if i < 0:
            return None, None
    px, a = float(df["close"].iloc[i]), float(atr.iloc[i])
    if not (np.isfinite(px) and np.isfinite(a)) or px <= 0 or a <= 0:
        return None, None
    return px, a


def corporate_action_screen(ticker: str, *, bars_dir=None) -> dict | None:
    """Most recent non-organic corporate-action flag inside the entry lookback,
    read from the shared 4H cache. None means the name is clear to enter.

    The 4H cache, not the 1d one: all four 4H modules score on it, and the daily
    cache lags the live bar by a session, so a split that printed this morning
    would be invisible there. Both caches are raw (unadjusted) -- verified on
    TENX/SION/WOLF 2026-09-10. See core/corporate_actions.py for the rule.
    """
    return recent_corporate_action(_read_4h(ticker, bars_dir))


def underlying_stop_level(policy: ExecPolicy, u_entry, u_atr) -> float | None:
    """Price level below which a long-call position is stopped out, else None."""
    if not policy.underlying_stop_atr or not u_entry or not u_atr:
        return None
    if u_entry <= 0 or u_atr <= 0:
        return None
    return float(u_entry) - float(policy.underlying_stop_atr) * float(u_atr)


def stop_context(state, reason, policy, u_now, *, path, source, observation=None):
    """Copy the exact observation behind this exit. A retry must not inherit a prior trigger."""
    context = dict(state)
    context.pop("stop_evidence", None)
    if not str(reason).startswith("underlying_stop_"):
        return context
    try:
        entry, atr = state["u_entry"], state["u_atr"]
        context["stop_evidence"] = {
            "path": path, "decision_ts": now_utc_iso(), "source": source,
            "basis": float(entry), "atr": float(atr), "entry_bar": str(state.get("entry_bar") or ""),
            "basis_source": state.get("u_basis_source"), "threshold": underlying_stop_level(policy, entry, atr),
            "price": float(u_now), **(observation() if observation else {}),
        }
    except Exception:
        logger.exception("Stop observation unavailable, preserving exit")
    return context


def exit_action(gain, runs_held, bars_out, trimmed, policy: ExecPolicy,
                *, peak_gain=None, route: str = "equity",
                u_entry=None, u_now=None, u_atr=None, dte=None,
                sessions_held: int | None = None) -> tuple[str, str]:
    """Decide what to do with a held position. Returns (action, reason).

    Priority: (1) hard stop-loss (underlying-referenced for options with a basis,
    premium otherwise), (1b) option expiry guard, (2) trailing stop (ratchet from the
    peak — secures gains on the ride so a winner that rolls over exits before the
    full horizon; backtest: +ret/bar, same win rate), (3) take-profit scale-out,
    (4) time-horizon hard cap, (5) rank drop-out ONLY as an opt-in backstop (off by
    default). Replaced the old "exit the moment it drops out of the top-K" logic that
    both dumped winners and rode rank-sticky price losers to zero.

    `peak_gain` is the highest gain seen since entry (build_mixed_plan tracks it);
    when absent the trailing stop is skipped.

    `route`/`u_entry`/`u_now`/`u_atr`/`dte` carry the option's underlying basis.
    They all default to absent, which reproduces the pre-2026-08-18 premium-stop
    behavior exactly — so a caller that does not supply them is unaffected.

    `sessions_held` (trading sessions since entry) drives the horizon instead of
    `runs_held` when ``policy.horizon_sessions`` is set; absent, it falls back to
    the run count.
    """
    # 1) hard stop-loss. For an OPTION with a usable underlying basis this is
    #    measured on the UNDERLYING (entry price - N x entry-ATR), not on the
    #    contract premium — a -39% premium move is ~-13% of underlying and fires
    #    on noise (see ExecPolicy.underlying_stop_atr for the live evidence).
    #    Equity, and any option whose basis could not be established, keep the
    #    premium stop: a half-known basis must never widen a stop silently.
    u_stop = (underlying_stop_level(policy, u_entry, u_atr)
              if route == "option" else None)
    if u_stop is not None and u_now is not None:
        if float(u_now) <= u_stop:
            return "exit", f"underlying_stop_-{policy.underlying_stop_atr:g}atr"
    elif policy.stop_loss and gain is not None and gain <= -policy.stop_loss:
        return "exit", f"stop_-{int(policy.stop_loss * 100)}%"
    # 1b) expiry guard. The premium stop was also the only rule that closed a
    #     decaying contract; with it off for options, a call whose underlying
    #     holds above its ATR stop would otherwise be ridden into expiry.
    if (route == "option" and policy.min_dte_exit is not None
            and dte is not None and dte <= policy.min_dte_exit):
        return "exit", f"expiry_dte<={policy.min_dte_exit}"
    # 2) trailing stop — exit if value gives back trail_stop of its PEAK (ratchet)
    if (policy.trail_stop and gain is not None and peak_gain is not None
            and peak_gain > 0 and (1 + gain) <= (1 + peak_gain) * (1 - policy.trail_stop)):
        return "exit", f"trail_-{int(policy.trail_stop * 100)}%"
    # 3) take-profit scale-out — sell scale_frac, then ride the remainder
    if not trimmed and gain is not None and gain >= policy.take_profit:
        return "trim", f"take_profit_+{int(policy.take_profit * 100)}%"
    # 4) time-horizon hard cap on the hold
    if policy.horizon_sessions is not None and sessions_held is not None:
        if sessions_held >= policy.horizon_sessions:
            return "exit", "horizon"
    elif runs_held >= policy.horizon_bars:
        return "exit", "horizon"
    # 5) rank drop-out backstop — disabled by default (grace_bars=None => ride to horizon)
    if policy.grace_bars is not None and bars_out > policy.grace_bars:
        return "exit", "dropped_out"
    return "hold", ""


def shares_for_notional(px: float | None, target_notional: float) -> int:
    """Whole shares nearest ``target_notional`` dollars at price ``px``, floored at 1.

    Fixed 100-share entries meant wildly different risk per name (a $5 stock
    was $500 of exposure, a $200 stock was $20,000) and made %/$ gain figures
    incomparable across the book. Sizing off a fixed dollar target instead
    keeps exposure -- and therefore %/$ gain -- consistent name to name.
    """
    if not px or px <= 0:
        return 1
    return max(1, round(target_notional / px))


def contracts_for_notional(premium: float | None, target_notional: float) -> int:
    """Whole option contracts nearest ``target_notional`` dollars, floored at 1.

    One contract controls 100 shares, so notional per contract = premium*100
    (e.g. a $50 premium = $5,000/contract). Mirrors ``shares_for_notional`` so
    equity and option entries carry comparable dollar exposure.
    """
    if not premium or premium <= 0:
        return 1
    return max(1, round(target_notional / (premium * 100.0)))


def _positive_price(value: Any) -> float | None:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 0 else None


def capped_pending_entry(rec: dict, max_notional: float) -> dict | None:
    """A queued entry resized to at most ``max_notional`` dollars, or None.

    Sized at the price the entry was PLANNED at (the record's reference price
    for shares, its limit/premium for options), with the same rounding the plan
    used, so a flushed entry is the size the module would plan today. A record
    already at or under the cap comes back unchanged. None means the record
    carries no usable price; the caller skips it rather than guess a size.

    Exists because Meta's queue held entries sized at $5,000 when it left the
    governed path, whose policy had re-sized every entry to $1,875 at submit
    time (2026-11-30).
    """
    managed = rec.get("managed") if isinstance(rec.get("managed"), dict) else {}
    audit = managed.get("order_audit") if isinstance(managed.get("order_audit"), dict) else {}
    if str(rec.get("route", "option")) == "option":
        unit = _positive_price(rec.get("limit")) or _positive_price(audit.get("premium"))
        size_fn, size_key = contracts_for_notional, "contracts"
    else:
        unit = _positive_price(audit.get("reference_price")) or _positive_price(managed.get("u_entry"))
        size_fn, size_key = shares_for_notional, "shares"
    if unit is None:
        return None
    qty = int(rec.get("qty") or 0)
    capped = min(qty, size_fn(unit, max_notional))
    if capped == qty:
        return rec
    out = {**rec, "qty": capped}
    if managed:
        out["managed"] = {**managed, size_key: capped}
    return out


def _fmt_num(value, places: int = 2, missing: str = "n/a") -> str:
    """Format a number for a log line, tolerating None and non-numerics.

    Diagnostics run inside the order-building path, so they must degrade to a
    placeholder rather than raise — see the call site in build_mixed_plan.
    """
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return missing


# How far the broker's position mark may diverge from a live two-sided mid before
# the mark is treated as stale. Options legitimately move fast, so this is NOT a
# move threshold like IMPLAUSIBLE_EQUITY_BAR_MOVE — it compares two readings of
# the SAME instant and only fires when they disagree about the present.
STALE_OPTION_MARK_DIVERGENCE = 0.25
# Widest a book may be, as a fraction of its own midpoint, before that midpoint
# stops being evidence of anything. On a wide one-sided book the mid is an
# arithmetic artifact, not a price: 2026-08-18 flagged EW260821C00092500 as
# "broker 0.2 vs live mid 0.9950" and it filled at 0.20, and
# APTV260821C00052500 as "broker 0.05 vs live mid 0.0800" and it filled at 0.05.
# The broker mark was right both times, and 20 of the 21 APTV warnings had
# suppressed a stop on the inflated midpoint. Tight books (the AAOI case this
# guard was built for) are unaffected.
STALE_OPTION_MARK_MAX_SPREAD_PCT_MID = 0.25


def _corroborate_option_exit_mark(client, symbol: str, broker_mark, avg_entry):
    """Second opinion on an option mark that is about to trigger an exit.

    Broker `current_price` on an option is a last print or a one-sided quote, and
    after the close it can be neither current nor tradeable. 2026-08-13 is the
    worked example: momentum's AAOI260821C00140000 marked 4.70 against a 9.20
    basis at the 16:30 ET run, tripping `stop_-39%`. The contract traded at 9.90
    the next morning — the position was actually +7.6%, and the realized ledger
    recorded a *positive* `stop_overshoot` of 0.466. A stop fired on a stale
    quote.

    Only called for positions already deemed exit-worthy, so the extra quote
    request costs one call per position actually trading, not one per position
    held (Meta and HTF carry 60-80 managed names apiece).

    Returns ``(corrected_gain, corrected_mark)`` when a live two-sided quote
    materially disagrees with the broker mark, else None. Never returns a
    decision — the caller re-runs the exit policy so one code path owns the rule.
    """
    try:
        entry = float(avg_entry)
        mark = float(broker_mark)
    except (TypeError, ValueError):
        return None
    if entry <= 0 or mark <= 0:
        return None
    bid, mid = _option_quote(client, symbol)
    try:
        mid = float(mid)
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    # A midpoint is only a second opinion when there are two real sides to take
    # the middle of. Without a bid the "mid" fell back to a mark/last print,
    # which is the very thing being corroborated.
    try:
        bid = float(bid)
    except (TypeError, ValueError):
        return None
    if bid <= 0:
        return None
    # spread = ask - bid = 2*(mid - bid), because mid is their midpoint.
    spread_pct_mid = (2.0 * (mid - bid)) / mid
    if spread_pct_mid > STALE_OPTION_MARK_MAX_SPREAD_PCT_MID:
        logger.info(
            "stale-mark check skipped for %s: book is %.0f%% of mid wide "
            "(bid %.4f, mid %.4f) — the midpoint is not a tradeable price",
            symbol, spread_pct_mid * 100.0, bid, mid,
        )
        return None
    if abs(mark / mid - 1.0) <= STALE_OPTION_MARK_DIVERGENCE:
        return None
    return mid / entry - 1.0, mid


def _size_key(route: str) -> str:
    """Managed-state key holding the position size for this route."""
    return "contracts" if route == "option" else "shares"


def trim_quantity(scale_frac: float, held: int) -> int:
    """Whole units to sell on a take-profit scale-out. Never silently zero.

    ``int(scale_frac * held)`` floored is 0 for any option position smaller than
    ``1/scale_frac`` contracts, which meant a winner simply never booked. Live on
    2026-08-18: MRVL held 4 contracts against scale_frac 0.16, peaked at +131%,
    fell to -15%, and never sold a single contract. On shares the bug is
    invisible (0.16 x 100 = 16), which is why a shares-only backtest never saw it.

    Returns ``held`` when the position cannot be split — a 1-contract position,
    or a scale_frac of 1.0. The caller MUST treat that as a full take-profit exit
    rather than a partial trim: selling the whole position and still marking it
    ``trimmed`` would leave a phantom open position in state.
    """
    try:
        held = int(held)
    except (TypeError, ValueError):
        return 0
    if held <= 0:
        return 0
    return min(held, max(1, int(math.floor(float(scale_frac) * held))))


def take_profit_reason(policy: ExecPolicy, *, full: bool) -> str:
    """Ledger reason for a take-profit sell, distinguishing full from partial.

    The two must not share a string. Every downstream reader (the trade library,
    the daily report, the analysis scripts) infers "the position is still open"
    from a ``take_profit_`` row, so a FULL take-profit exit wearing the trim's
    reason would be counted as a still-open runner forever.
    """
    pct = int(policy.take_profit * 100)
    return f"take_profit_full_+{pct}%" if full else f"take_profit_+{pct}%"


def is_partial_trim(reason) -> bool:
    """True when a ledger exit_reason denotes a PARTIAL scale-out.

    Single source of truth for the distinction — see ``take_profit_reason``.
    """
    text = str(reason or "")
    return text.startswith("take_profit") and not text.startswith("take_profit_full")


def _apply_trim_to_size(st: dict, route: str, sold_qty) -> None:
    """Reduce the persisted size after a partial exit.

    Only attribution/reporting depends on this — `build_mixed_plan` re-reads the
    live quantity from the broker each run — so a missing or unparseable size is
    left alone rather than guessed at. Never goes below zero: a size that would
    go negative means state and broker had already diverged, and inventing a
    negative position would make the next report worse, not better.
    """
    key = _size_key(route)
    current = st.get(key)
    if current is None:
        return
    try:
        remaining = int(current) - int(sold_qty)
    except (TypeError, ValueError):
        return
    st[key] = max(0, remaining)


def sessions_since_entry(entry_bar, bar) -> int | None:
    """Trading sessions after the entry session, up to and including ``bar``'s.

    Both stamps are read as instants and converted to the exchange's date (a
    naive stamp is taken as UTC, which is how the runners write them). Entry day
    -> 0, next session -> 1. ``None`` when either stamp is missing or unparseable.
    """
    if not entry_bar or not bar:
        return None
    try:
        start, now = pd.Timestamp(entry_bar), pd.Timestamp(bar)
        start = start.tz_localize("UTC") if start.tzinfo is None else start
        now = now.tz_localize("UTC") if now.tzinfo is None else now
        start_d = start.tz_convert("America/New_York").date()
        now_d = now.tz_convert("America/New_York").date()
    except Exception:
        return None
    count, day = 0, start_d
    while True:
        day = next_trading_day(day)
        if day > now_d:
            return count
        count += 1


def _option_dte(expiry: str | None, bar) -> int | None:
    if not expiry:
        return None
    try:
        return max(0, int((pd.Timestamp(expiry).date() - pd.Timestamp(bar).date()).days))
    except Exception:
        return None


def build_mixed_plan(
    client,
    *,
    targets: list[str],
    managed: dict[str, dict],
    pos_info: dict[str, dict],
    bar,
    signal_audits: dict[str, dict],
    policy: ExecPolicy,
    route_fn: Callable,
    ref_price_fn: Callable[[str], float | None],
    entry_ok: dict[str, bool] | None = None,
    gate_reason: str = "gated",
    verbose: bool = True,
    module: str | None = None,
    ledger_root: str | None = None,
    underlying_fn: Callable[..., tuple] | None = None,
    corporate_action_fn: Callable[[str], dict | None] | None = None,
) -> MixedPlan:
    """Manage held positions + route new entries into one mixed option/share plan.

    `module`/`ledger_root` are only needed to settle exits that were accepted but
    never filled on a previous run (see mark_exit_unconfirmed). Without them the
    positions still resolve correctly; only the ledger row is skipped.

    `underlying_fn(ticker, at=None) -> (close, atr)` supplies the basis for the
    underlying-referenced option stop; it defaults to the shared 4H bar cache.

    `corporate_action_fn(ticker) -> dict | None` screens NEW entries only; it
    defaults to `corporate_action_screen`. Held positions are covered by the
    mark guard (`_implausible_mark_move`), not by this.
    """
    out = MixedPlan()
    sa = signal_audits or {}
    ufn = underlying_fn or underlying_basis
    cafn = corporate_action_fn or corporate_action_screen

    def _sell_audit(tkr, sym, qty, route):
        if route == "equity":
            return build_equity_order_audit(signal_audit=sa.get(tkr), symbol=sym, side="sell", qty=qty)
        return build_option_order_audit(signal_audit=sa.get(tkr), option_symbol=sym,
                                        route="call_option", side="sell", qty=qty)

    if module:
        recover_pending_exits(ledger_root or DEFAULT_LEDGER_ROOT, module, managed)
    # A renamed symbol reads below as a position that is gone. Move the claim
    # to the new symbol first, so it is managed rather than dropped.
    follow_symbol_changes(client, managed, pos_info, module=module or "unknown",
                          today=_now_et().date())

    # 1) manage existing positions (option OR share) with one exit machine.
    for tkr, st in managed.items():
        route = st.get("route", "option")
        sym = st.get("occ") if route == "option" else st.get("symbol", tkr)
        info_present = bool(sym) and sym in pos_info
        held = pos_info.get(sym, {}).get("qty", 0) if sym else 0
        if isinstance(st.get("exit_pending"), dict) and module:
            result, _ = reconcile_pending_exit(client, module=module, ticker=tkr,
                symbol=sym, state=st, bar=bar, held_qty=held, ledger_root=ledger_root)
            if result == "closed":
                out.dropped[tkr] = {"symbol": sym, "route": route, "status": "confirmed_flat", "exit_settled": True}
                continue
            if result in {"pending", "unresolved"}:
                out.new_managed[tkr] = st
                continue
            out.stuck_exits[tkr] = {"symbol": sym, "route": route}
        if held <= 0:
            # An entry can still fill after a position snapshot reports no holding.
            if st.get("pending_fill") and _order_is_working(client, st.get("entry_order_id")):
                out.new_managed[tkr] = st
                continue
            out.dropped[tkr] = {"symbol": sym, "route": route,
                "status": "confirmed_flat" if info_present else "not_found",
                "was_unconfirmed_entry": bool(st.get("pending_fill"))}
            expired = (route == "option" and module and not st.get("pending_fill")
                       and book_unexited_expiry(client, module=module, ticker=tkr, symbol=sym,
                                                state=st, bar=bar, ledger_root=ledger_root))
            if expired:
                out.dropped[tkr]["status"] = "expired_worthless"
                logger.warning(
                    "build_mixed_plan: %s %s (%s) expired with no exit sent; booked %s from "
                    "broker activity %s", module, tkr, sym, expired["realized_pnl"],
                    expired["activity_id"])
            elif not st.get("pending_fill"):
                # Not an unfilled entry: a position this module held is gone and
                # no exit of its own explains it. Nothing books its P&L.
                logger.error(
                    "build_mixed_plan: %s %s (%s) is no longer at the broker and no exit "
                    "of this module accounts for it — dropping the claim with NO ledger "
                    "row (recorded size %s, entry %s). Find where it went before trusting "
                    "this module's P&L.",
                    module or "unknown", tkr, sym, st.get(_size_key(route)), st.get("entry_bar"))
            continue
        # The broker confirms the position exists, so an entry flagged
        # unconfirmed by execute_plan has now settled. Its size is read from the
        # order first: `owned_quantity` below caps every sell at it.
        if st.get("pending_fill"):
            settle_entry_fill(client, st)
        else:
            _retain_opening_order(st)
        held = int(owned_quantity(st, route, held))
        info = pos_info.get(sym, {})
        # Validate the mark BEFORE it can drive an exit, and before the bar
        # counters advance. `last_mark_price` is the mark this loop persisted on
        # its previous pass, so this compares like with like (broker
        # current_price to broker current_price) and needs no extra data source.
        # A position that fails the check is left exactly as it was — still held,
        # still managed, runs_held/bars_out not advanced (a bar we refused to
        # evaluate must not age it toward the horizon exit) and last_mark_price
        # NOT overwritten, so the next pass re-tests against the same trusted
        # prior mark and either clears or keeps alerting.
        anomaly = _unexplained_mark_move(tkr, route, st, info.get("current"))
        if anomaly is not None:
            anomaly.update({"symbol": sym, "route": route,
                            "last_mark_bar": st.get("last_mark_bar"), "bar": str(bar)})
            out.anomalies[tkr] = anomaly
            st["mark_anomaly"] = anomaly
            logger.error(
                "build_mixed_plan: REFUSING to act on %s (%s) — mark moved %.1f%% in one bar "
                "(%.4f -> %.4f, ratio %.2fx %s). Held and left managed; no exit evaluated. "
                "Verify corporate actions for this name before trading it.",
                tkr, sym, anomaly["bar_move"] * 100, anomaly["prev_mark"], anomaly["new_mark"],
                anomaly["ratio"], anomaly["direction"],
            )
            if verbose:
                print(f"  !! {tkr:<6} {sym:<20} MARK ANOMALY {anomaly['prev_mark']} -> "
                      f"{anomaly['new_mark']} ({anomaly['bar_move']*100:+.1f}%) — held, not traded")
            out.new_managed[tkr] = st
            continue
        st.pop("mark_anomaly", None)
        in_tgt = tkr in targets
        st["runs_held"] = st.get("runs_held", 0) + 1
        st["bars_out"] = 0 if in_tgt else st.get("bars_out", 0) + 1
        gain = (info["current"] / info["avg_entry"] - 1) if info.get("avg_entry") else None
        # Persist the broker-authoritative basis and latest mark on every pass.
        # This is attribution-only state: exit decisions still use ``gain`` as
        # before, but the daily briefing can value an open 4H book after the
        # server has stopped without guessing from signal reference prices.
        if info.get("avg_entry"):
            st["entry_avg_price"] = float(info["avg_entry"])
        if info.get("current") is not None:
            st["last_mark_price"] = float(info["current"])
            st["last_mark_bar"] = str(bar)
        if gain is not None:
            st["unrealized_gain"] = float(gain)
        if gain is not None:  # ratchet the peak so the trailing stop has a reference
            st["peak_gain"] = max(st.get("peak_gain", gain), gain)
        # Underlying basis for the option stop. `u_entry`/`u_atr` are snapshotted
        # at entry and never re-read afterward — re-deriving them each pass would
        # let the stop drift with the price it is supposed to be anchored to.
        # Positions opened before this rule existed are backfilled ONCE from the
        # 4H bar at their own entry_bar, so the basis is still the one that was
        # true at entry rather than today's.
        u_entry = u_atr = u_now = None
        if route == "option" and policy.underlying_stop_atr:
            u_entry, u_atr = st.get("u_entry"), st.get("u_atr")
            if u_entry is None or u_atr is None:
                # Backfill ONLY against a recorded entry_bar. Falling through to
                # `at=None` here would anchor the stop at TODAY's price, quietly
                # re-basing a losing position to zero drawdown and creating a
                # stop that can never fire. No entry_bar => no basis => the
                # premium stop stands.
                entry_bar = st.get("entry_bar")
                u_entry, u_atr = ufn(tkr, entry_bar) if entry_bar else (None, None)
                if u_entry is not None:
                    st["u_entry"], st["u_atr"] = float(u_entry), float(u_atr)
                    st["u_basis_source"] = "backfilled_from_entry_bar"
                    logger.info("build_mixed_plan: backfilled underlying basis for %s "
                                "(entry %.4f, ATR %.4f from %s)", tkr, u_entry, u_atr,
                                st.get("entry_bar"))
                else:
                    logger.warning("build_mixed_plan: no underlying basis for %s (%s) — "
                                   "option keeps the premium stop this pass", tkr, sym)
            u_now, _ = ufn(tkr)
            if u_now is not None:
                st["u_last"] = float(u_now)
        sessions_held = None
        if policy.horizon_sessions is not None:
            sessions_held = sessions_since_entry(st.get("entry_bar"), bar)
            if sessions_held is not None:
                st["sessions_held"] = sessions_held
        action, reason = exit_action(gain, st["runs_held"], st["bars_out"], st.get("trimmed", False),
                                     policy, peak_gain=st.get("peak_gain"), route=route,
                                     u_entry=u_entry, u_now=u_now, u_atr=u_atr,
                                     dte=_option_dte(st.get("expiry"), bar),
                                     sessions_held=sessions_held)
        # An option exit is only as good as the mark that triggered it. Get a
        # second opinion before trading on it, and only for names already headed
        # for the door — see _corroborate_option_exit_mark for the AAOI case.
        if action != "hold" and route == "option":
            corrected = _corroborate_option_exit_mark(client, sym, info.get("current"),
                                                      info.get("avg_entry"))
            if corrected is not None:
                new_gain, new_mark = corrected
                new_action, new_reason = exit_action(
                    new_gain, st["runs_held"], st["bars_out"], st.get("trimmed", False),
                    policy, peak_gain=st.get("peak_gain"), route=route,
                    u_entry=u_entry, u_now=u_now, u_atr=u_atr,
                    dte=_option_dte(st.get("expiry"), bar),
                    sessions_held=sessions_held)
                stale = {"symbol": sym, "broker_mark": float(info["current"]),
                         "quote_mid": new_mark, "broker_gain": gain,
                         "quote_gain": new_gain, "was": reason or action,
                         "now": new_reason or new_action, "bar": str(bar)}
                out.anomalies[tkr] = stale
                logger.warning(
                    "build_mixed_plan: STALE option mark on %s (%s) — broker %.4f vs live mid "
                    "%.4f (gain %+.1f%% vs %+.1f%%). Exit decision '%s' -> '%s'; trading on "
                    "the live quote.",
                    tkr, sym, stale["broker_mark"], new_mark,
                    (gain or 0) * 100, new_gain * 100, stale["was"], stale["now"],
                )
                # Persist the corroborated mark, not the stale one, so the next
                # run's anomaly check compares against a number we trusted.
                gain = new_gain
                st["last_mark_price"] = new_mark
                st["unrealized_gain"] = float(new_gain)
                st["peak_gain"] = max(st.get("peak_gain", new_gain), new_gain)
                action, reason = new_action, new_reason
        if action == "exit":
            out.plan.append((sym, "sell", held, reason, route))
            out.order_audits[sym] = _sell_audit(tkr, sym, held, route)
            out.exit_context[sym] = (tkr, stop_context(
                st, reason, policy, u_now, path="scheduled",
                source="provided" if underlying_fn else "cached_4h_close"))
            continue
        if action == "trim":
            q = min(held, int(st.get("trim_remaining_qty") or trim_quantity(policy.scale_frac, held)))
            if q >= held:
                # Indivisible position (1 contract) or a scale_frac of 1.0: take
                # the profit in full rather than booking nothing. Emitted as a
                # real exit — distinct reason, exit_context set, dropped from
                # new_managed — so no phantom "still open" position survives.
                full_reason = take_profit_reason(policy, full=True)
                out.plan.append((sym, "sell", held, full_reason, route))
                out.order_audits[sym] = _sell_audit(tkr, sym, held, route)
                out.exit_context[sym] = (tkr, dict(st))
                continue
            if q >= 1:
                out.plan.append((sym, "sell", q, reason, route))
                out.order_audits[sym] = _sell_audit(tkr, sym, q, route)
        out.new_managed[tkr] = st

    # 2) entries: route each new top-K name to options or shares.
    if verbose:
        print("\n--- order routing (options if optionable, else shares; delta 0.35-0.60) ---")
    entry_ok = entry_ok or {}
    exited_today = _tickers_exited_this_session(module, bar, ledger_root=ledger_root)
    for t in targets:
        if t in out.new_managed:
            continue
        if entry_ok and not entry_ok.get(t, False):
            out.contract_selection[t] = {"action": "skip", "reason": gate_reason, "signal_audit": sa.get(t)}
            continue
        # A name this module exited earlier in the same session is not a fresh
        # idea. On 2026-08-21 the risk pass stopped HTF out of
        # CRDO260918C00250000 at 13:50 for underlying_stop_-1.5atr (-43%,
        # -$2,380) and the 14:25 4H run bought three contracts of the SAME
        # contract at 17.00 — 7.6% above the stop fill, 35 minutes later. The
        # stop rule and the ranking rule were not talking to each other. The
        # signal is still recorded; only the re-entry is refused, and only for
        # the rest of the session.
        if t in exited_today:
            out.contract_selection[t] = {
                "action": "skip",
                "reason": f"exited_this_session:{exited_today[t]}",
                "signal_audit": sa.get(t),
            }
            if verbose:
                print(f"  ! {t:<6} skip: exited this session ({exited_today[t]})")
            continue
        # An entry we just dropped as unconfirmed may still be resting at the
        # broker: the ladder deliberately leaves its last rung working, which is
        # how CDE260828C00022000 filled hours after its 2026-08-20 run reported
        # it unfilled. managed is keyed by TICKER, so routing a second contract
        # for the same name now would overwrite the first in state and leave the
        # earlier order to fill into a position nobody claims — the shape of the
        # 2026-07-23 IOT incident. momentum did exactly this on 08-21: ALM
        # 17.5C submitted at 09:43 and dropped not_found at 14:31, then ALM 20C
        # bought minutes later. It cost nothing only because the first never
        # filled. Skip the name for this pass; the next run re-decides with the
        # broker's answer in hand.
        dropped_unconfirmed = out.dropped.get(t, {})
        if dropped_unconfirmed.get("was_unconfirmed_entry"):
            out.contract_selection[t] = {
                "action": "skip",
                "reason": "unconfirmed_entry_may_still_fill",
                "prior_symbol": dropped_unconfirmed.get("symbol"),
                "signal_audit": sa.get(t),
            }
            logger.warning(
                "build_mixed_plan: not re-entering %s this pass — its previous entry "
                "%s was never confirmed and may still be resting at the broker",
                t, dropped_unconfirmed.get("symbol"),
            )
            continue
        # A split, reverse split or recapitalisation inside the lookback means the
        # features that ranked this name were computed on a price series with a
        # share-count jump in it. The ranker selects for exactly that shape: in
        # the 2022-2026 OOF study such names were 186x over-represented at rank 1
        # (WOLF's Chapter 11 emergence read as +2,189%). Organic moves -- a real
        # gap on real volume -- are not flagged here and still trade.
        ca = cafn(t)
        if ca is not None:
            out.contract_selection[t] = {
                "action": "skip",
                "reason": "corporate_action_suspect",
                "corporate_action": ca,
                "signal_audit": sa.get(t),
            }
            logger.warning(
                "build_mixed_plan: not entering %s -- %s-gap of %.2fx on %s (%d sessions "
                "ago, volume x%s) looks like a corporate action, not a price move",
                t, ca["direction"], ca["gap_ratio"], ca["session"], ca["sessions_ago"],
                ca["volume_ratio"],
            )
            if verbose:
                print(f"  ! {t:<6} skip: corporate action suspect ({ca['direction']} "
                      f"{ca['gap_ratio']}x on {ca['session']})")
            continue
        px = ref_price_fn(t)
        if not px or px <= 0:
            out.contract_selection[t] = {"action": "skip", "reason": "no_ref_price", "signal_audit": sa.get(t)}
            if verbose:
                print(f"  ! {t:<6} skip: no price")
            continue
        route, order, reason = route_fn(client, t, px, roll_trading_days=policy.roll_trading_days)
        if route == "skip":
            out.contract_selection[t] = {
                "action": "skip",
                "reason": reason,
                **(order or {}),
                "signal_audit": sa.get(t),
            }
            if verbose:
                print(f"  ! {t:<6} skip: {reason}")
            continue
        if route == "option":
            occ = order["occ"]
            if pos_info.get(occ, {}).get("qty", 0) > 0:
                out.contract_selection[t] = {"action": "skip", "reason": "already_held", "occ": occ,
                                             "signal_audit": sa.get(t)}
                continue
            premium = order.get("limit") or order.get("mid")
            contracts = contracts_for_notional(premium, policy.target_notional)
            out.contract_selection[t] = {
                "action": "option", "occ": occ, "ref_price": px,
                "delta": order.get("delta"), "mid": order.get("mid"), "limit": order.get("limit"),
                "strike": order.get("strike"), "expiry": order.get("expiry"),
                "open_interest": order.get("open_interest"), "volume": order.get("volume"),
                "spread": order.get("spread"), "dealer_gate": order.get("dealer_gate"),
                "contracts": contracts,
                # Decision-time implied vol / greeks. Observable only now.
                "iv": order.get("iv"), "greeks": order.get("greeks"),
                "signal_audit": sa.get(t),
                # The validated two-sided mark select_option observed. The
                # governed path builds the option leg from it; without it an
                # entry cannot be priced and is refused.
                "quote": order.get("quote"),
            }
            out.plan.append((occ, "buy", contracts, "entry", "option"))
            out.limits[occ] = order["limit"]
            out.order_audits[occ] = build_option_order_audit(
                signal_audit=sa.get(t), option_symbol=occ, route="call_option", side="buy",
                qty=contracts, underlying_price=px, strike=order.get("strike"),
                premium=order.get("limit") or order.get("mid"), limit_price=order.get("limit"),
                mid_price=order.get("mid"), delta=order.get("delta"),
                dte=_option_dte(order.get("expiry"), bar), expiration=order.get("expiry"),
                iv=order.get("iv"), greeks=order.get("greeks"),
            )
            # Anchor the underlying stop at entry. `px` is the same reference
            # price the contract was selected against, so the stop is measured
            # from the price the decision was actually made at.
            u_px, u_atr_new = ufn(t)
            out.new_managed[t] = {"route": "option", "occ": occ, "contracts": contracts,
                                  "runs_held": 0, "bars_out": 0, "trimmed": False, "entry_bar": str(bar),
                                  "expiry": order.get("expiry"), "signal_audit": sa.get(t),
                                  "order_audit": out.order_audits[occ],
                                  "u_entry": float(px) if px else u_px,
                                  "u_atr": u_atr_new,
                                  "u_basis_source": "entry"}
            if verbose:
                # Never format a possibly-None field bare. `_select_atm_option`
                # deliberately falls back to the strike band when an expiry has
                # no usable greeks ("delta_pool or same_exp"), so a selected
                # contract legitimately arrives with delta=None — and on
                # 2026-08-10 `delta={...:.2f}` raised TypeError on exactly that,
                # aborting build_mixed_plan and taking the whole Dealer Ranker
                # run down AFTER two contracts had been chosen. Zero orders were
                # submitted for the session because of a diagnostic print.
                # A logging statement must never be able to fail a trading run.
                print(f"  + {t:<6} {occ:<20} x{contracts} exp={order.get('expiry')} "
                      f"delta={_fmt_num(order.get('delta'))} mid={_fmt_num(order.get('mid'))}  "
                      f"oi={order.get('open_interest')}")
        else:  # equity — not a good options candidate, trade shares
            if pos_info.get(t, {}).get("qty", 0) > 0:
                out.contract_selection[t] = {"action": "skip", "reason": "already_held_equity",
                                             "signal_audit": sa.get(t)}
                continue
            shares = shares_for_notional(px, policy.target_notional)
            # Record the contract that was REJECTED, not just the reason string.
            # Without occ/strike/expiry/delta there is no way to tell an
            # genuinely illiquid chain from a bad strike pick after the fact
            # (2026-07-28 CRWV: `illiquid_option(oi=85,vol=8)` was unexplainable
            # from the log alone). `order` is None when selection never got far
            # enough to name a contract (price floor, no contracts, no greeks).
            rejected = order or {}
            out.contract_selection[t] = {"action": "equity", "reason": reason, "ref_price": px,
                                         "shares": shares,
                                         "occ": rejected.get("occ"),
                                         "strike": rejected.get("strike"),
                                         "expiry": rejected.get("expiry"),
                                         "delta": rejected.get("delta"),
                                         "open_interest": rejected.get("open_interest"),
                                         "volume": rejected.get("volume"),
                                         "liquidity_source": rejected.get("liquidity_source"),
                                         "band_size": rejected.get("band_size"),
                                         "dealer_gate": rejected.get("dealer_gate"),
                                         "signal_audit": sa.get(t)}
            out.plan.append((t, "buy", shares, "entry", "equity"))
            out.order_audits[t] = build_equity_order_audit(
                signal_audit=sa.get(t), symbol=t, side="buy", qty=shares,
                reason="entry", reference_price=px,
            )
            # Anchor the underlying at entry for equities too. Options have
            # carried u_entry/u_atr since the underlying stop was added; without
            # the same fields here an equity row cannot be ATR-normalised
            # against an option row from the same signal.
            u_px_eq, u_atr_eq = ufn(t)
            out.new_managed[t] = {"route": "equity", "symbol": t, "shares": shares,
                                  "runs_held": 0, "bars_out": 0, "trimmed": False, "entry_bar": str(bar),
                                  "signal_audit": sa.get(t), "order_audit": out.order_audits[t],
                                  "u_entry": float(px) if px else u_px_eq,
                                  "u_atr": u_atr_eq,
                                  "u_basis_source": "entry"}
            if verbose:
                print(f"  ~ {t:<6} {shares} shares  [{reason}]")

    if verbose:
        print(f"\n--- order plan ({len(out.plan)} orders) ---")
        for sym, side, qty, reason, route in out.plan:
            tag = ((f" @limit {out.limits[sym]}" if sym in out.limits else " @market")
                   if route == "option" else " shares @market")
            print(f"  {side.upper():4} {qty:>3} {sym}{tag}  [{reason}]")
        if not out.plan:
            print("  (nothing to do — positions within policy)")
    return out


# One contract controls 100 shares, the same convention `contracts_for_notional`
# sizes with.
OPTION_MULTIPLIER = 100.0


def _option_cost_basis(qty, price) -> float | None:
    """What the broker will charge for `qty` contracts at `price`, or None."""

    try:
        q, p = float(qty), float(price)
    except (TypeError, ValueError):
        return None
    if q <= 0 or p <= 0:
        return None
    return q * p * OPTION_MULTIPLIER


def filter_option_entries_by_buying_power(
    client, plan: list, limits: dict | None, *, disp: dict | None = None,
    new_managed: dict | None = None,
) -> tuple[list, list]:
    """Drop option BUYs the account cannot pay for. Returns (kept, skipped).

    Submitting them anyway does not get them filled; it gets a 403
    `insufficient options buying power` per order. Eight went out that way on
    2026-09-02 — three from Momentum at 14:32 against ~$4,235 available, then
    five from Dealer Ranker at 15:30 against ~$1,255, because Momentum's
    accepted entries had spent the difference in between. The rejections were
    only ever visible in the server log, never in the plan audit, so a module
    silently unable to take its option route looked like a module that simply
    had no option entries.

    Budget is consumed in plan order, which is rank order, so the names the
    module ranked highest are the ones that get the remaining capacity.

    An unreadable account changes nothing: this is a pre-filter that saves a
    doomed round trip, never a gate that may stop a fundable order.
    """

    limits = limits or {}
    if not hasattr(client, "get_account"):
        return plan, []
    try:
        account = client.get_account() or {}
        available = float(account.get("options_buying_power"))
    except Exception as exc:  # noqa: BLE001 - never block trading on this
        logger.warning("options buying power: could not read the account (%s); "
                       "submitting the plan unfiltered", exc)
        return plan, []

    kept, skipped = [], []
    for item in plan:
        sym, side = item[0], str(item[1]).strip().lower()
        route = item[4] if len(item) > 4 else "option"
        cost = (
            _option_cost_basis(item[2], limits.get(sym))
            if route == "option" and side == "buy" else None
        )
        if cost is None:                      # not a priced option entry
            kept.append(item)
            continue
        option_budget(client, symbol=str(sym), available=available, cost=cost)
        if cost > available:
            logger.warning(
                "options buying power: skipping buy %s x%s — cost basis $%.2f "
                "exceeds the $%.2f remaining", sym, item[2], cost, available,
            )
            print(f"  SKIP buy {item[2]} {sym}: needs ${cost:,.0f}, "
                  f"${available:,.0f} options buying power left")
            if disp is not None:
                disp[str(sym)] = "insufficient_options_buying_power"
            if new_managed is not None:
                drop_failed_entry(new_managed, sym)
            skipped.append(sym)
            continue
        available -= cost
        kept.append(item)
    return kept, skipped


def _reverify_buys_not_held(client, plan: list, new_managed: dict | None) -> list:
    """Drop BUY orders for symbols the broker now shows as already held.

    Two independently-scheduled 4H-family modules (e.g. Dealer Ranker and the
    Swing runner) can rank the same underlying and select the same
    nearest-ATM contract on the same day; each module's own ``pos_info``
    snapshot is taken once near the top of its run, so an entry the OTHER
    module places moments later isn't visible in it yet (observed
    2026-07-17: both modules bought AUR260724C00006000 within ~20s of each
    other, each believing it owned the position outright). Re-checking live
    positions immediately before submit shrinks that race window from the
    length of a full run down to a single API round-trip. Best-effort: any
    failure to fetch positions falls through to the normal submit path
    unchanged rather than blocking real entries on a transient API hiccup.
    """
    if not any(str(item[1]).strip().lower() == "buy" for item in plan):
        return plan
    try:
        held: set[str] = set()
        for p in client.get_positions() or []:
            try:
                if float(p.get("qty", 0) or 0) > 0:
                    held.add(str(p["symbol"]).upper())
            except (TypeError, ValueError, KeyError):
                continue
    except Exception:
        return plan
    out = []
    for item in plan:
        sym, side = item[0], item[1]
        if str(side).strip().lower() == "buy" and str(sym).upper() in held:
            logger.warning(
                "execute_plan: skipping buy %s — already held (cross-module race guard)", sym,
            )
            if new_managed is not None:
                drop_failed_entry(new_managed, sym)
            continue
        out.append(item)
    return out




CLOSED_TRADE_SCHEMA_VERSION = "closed_trade_v2"


def closed_trade_record(*, module, bar, ticker, order_symbol, route, qty, exit_reason,
                        entry_avg_price, exit_fill_price, realized_pnl,
                        entry_state=None, order_id=None, exit_submitted_at=None,
                        decision_gain=None) -> dict[str, Any]:
    """The one definition of a closed-trade ledger row.

    Every module that closes a position writes this shape, so a cross-module
    study joins on one schema instead of three. Before this, the 30m swing and
    the SPY daytrader wrote no ledger at all and were invisible to any
    ledger-based analysis — the 2026-08 execution study had to rebuild their 227
    trades from raw broker fills to see them.

    `entry_state` is the module's managed-state entry for the position; it
    supplies the entry-side clock and the underlying anchor. Passing None is
    allowed (those fields become null) but means the row cannot answer any
    timing question about itself.
    """
    es = entry_state or {}
    fill_gain = (exit_fill_price / float(entry_avg_price) - 1.0
                 if (exit_fill_price is not None and entry_avg_price) else None)
    threshold = _threshold_from_exit_reason(exit_reason)
    return {
        "schema_version": CLOSED_TRADE_SCHEMA_VERSION,
        "ts": now_utc_iso(),
        "module": module,
        "bar": str(bar),
        "ticker": ticker,
        "order_symbol": order_symbol,
        "route": route,
        "side": "sell",
        "qty": float(qty) if qty is not None else None,
        "exit_reason": exit_reason,
        "entry_avg_price": float(entry_avg_price) if entry_avg_price else None,
        "exit_fill_price": exit_fill_price,
        "realized_pnl": realized_pnl,
        "entry_bar": es.get("entry_bar"),
        "runs_held": es.get("runs_held"),
        "order_id": order_id,
        "entry_order_id": opening_order_id(es),
        "entry_decision_id": es.get("entry_decision_id"),
        "entry_submitted_at": es.get("entry_submitted_at"),
        "entry_filled_at": es.get("entry_filled_at"),
        "entry_fill_price": es.get("entry_fill_price"),
        "entry_filled_qty": es.get("entry_filled_qty"),
        "u_entry": es.get("u_entry"),
        "u_atr": es.get("u_atr"),
        **({"stop_evidence": es["stop_evidence"]} if es.get("stop_evidence")
           and str(exit_reason).startswith("underlying_stop_") else {}),
        # The entry rule that opened the position (momentum: break_body_prev_high
        # / pullback_continuation). Null for modules without one, and for
        # positions whose state predates the signal audit — null is UNKNOWN.
        "trigger_rule": ((es.get("signal_audit") or {}).get("extra") or {}).get("trigger_rule"),
        "exit_submitted_at": exit_submitted_at,
        "decision_gain": float(decision_gain) if decision_gain is not None else None,
        "fill_gain": round(fill_gain, 6) if fill_gain is not None else None,
        "stop_overshoot": (round(fill_gain + threshold, 6)
                           if fill_gain is not None and threshold is not None else None),
    }


def append_closed_trade(module: str, record: dict, ledger_root: str | None = None) -> None:
    """Append one closed-trade row to the module's ledger. Never raises."""
    try:
        out = Path(ledger_root or DEFAULT_LEDGER_ROOT) / str(module) / "closed_trades.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception as exc:  # noqa: BLE001 - a ledger write must not stop trading
        logger.warning("closed-trade ledger write failed (%s): %s", module, exc)


def managed_key_for_symbol(new_managed, sym: str):
    """Public alias: the managed-state key that owns this order symbol.

    The runners that keep their own copy of the submit loop need it to recover a
    trim's entry lineage, and reaching for the underscore-prefixed original from
    another package is worse than naming it.
    """
    return _managed_key_for_symbol(new_managed, sym)


def init_dispositions(plan, dispositions: dict[str, str] | None = None) -> dict[str, str]:
    """Seed a disposition map from a planned order list.

    Shared because three runners (HTF, Meta, and execute_plan itself) each own a
    copy of the submit loop. Duplicating the bookkeeping in all three is how the
    audits drifted apart in the first place.
    """
    disp = dispositions if dispositions is not None else {}
    for row in (plan or []):
        disp.setdefault(str(row[0]), "planned")
    return disp


def mark_plan_gone(disp: dict[str, str], before, after, label: str) -> None:
    """Label every symbol a pruning step removed from the plan."""
    for sym in {str(r[0]) for r in (before or [])} - {str(r[0]) for r in (after or [])}:
        disp[sym] = label


def mark_entry_disposition(disp: dict[str, str], new_managed, sym: str) -> None:
    """After a buy is submitted, record whether it actually filled."""
    key = _managed_key_for_symbol(new_managed, sym)
    st = (new_managed or {}).get(key) if key is not None else None
    if isinstance(st, dict):
        disp[str(sym)] = ("filled" if st.get("entry_fill_price") is not None
                          else "accepted_unfilled")


def execute_plan(
    client, *, plan, limits, submit: bool, equity_tif_fn: Callable[[], str],
    new_managed: dict[str, dict] | None = None,
    exit_context: dict[str, tuple[str, dict]] | None = None,
    module: str | None = None,
    pos_lookup: dict | None = None,
    bar: Any = None,
    persist_managed: Callable[[], None] | None = None,
    ledger_root: str | None = None,
    entry_ladder: bool = False,
    dispositions: dict[str, str] | None = None,
) -> set[str]:
    """Submit a mixed plan (paper/live). Each order routes per its 5th tuple element.

    If a full-exit order's submission raises, the position was never actually
    closed at the broker; when `new_managed`/`exit_context` are supplied, the
    pre-exit managed state is restored into `new_managed` so the position stays
    tracked and gets re-evaluated next pass instead of being silently orphaned.
    Conversely, a rejected ENTRY order is dropped from `new_managed` so a buy the
    broker refused (e.g. after-hours 403) never becomes a phantom position.
    Filled exits are written to the realized-PnL ledger when `module`/`pos_lookup`
    are supplied. Returns the set of order symbols whose submission failed.

    `dispositions`, when supplied, is filled in place with one entry per planned
    symbol saying what became of it — submitted, deferred, readiness-skipped,
    dropped, or failed. The 2026-08 execution study could establish that only 54%
    of planned entries became positions but not why, because the audit recorded
    the plan and the fills and nothing in between. This is that missing middle.

    `persist_managed`, when supplied, is called right after each order fills so
    the on-disk managed-state file reflects the new position immediately rather
    than only after the whole (possibly multi-symbol) plan finishes. Without
    this, a sibling module's broker reconciliation can poll Alpaca directly in
    the gap between "order filled" and "plan-wide state save", see the freshly
    opened position with no owner on disk, and adopt + defensively liquidate it
    as an "unknown restored" position — this is exactly what happened to Dealer
    Ranker's IOT260724C00031500 buy on 2026-07-23, force-sold by Swing 2 minutes
    later for -$4,945 because Swing's reconcile ran before this module's
    end-of-plan `_save_state` had written the fill.
    """
    limits = limits or {}
    failed: set[str] = set()
    disp = init_dispositions(plan, dispositions)
    if not (submit and plan):
        for _sym in list(disp):
            if disp[_sym] == "planned":
                disp[_sym] = "not_submitted_dry_run" if not submit else "no_plan"
        return failed

    # Order matters. Defer BEFORE gating on readiness: an after-close entry is
    # not being submitted now, it is being *recorded* for the next open, and
    # submit_pending_open_entries re-runs the readiness gate at flush time. Doing
    # readiness first strips the buys (and pops them from new_managed) before
    # defer_entries_if_market_closed can see any reason=="entry" item, so the
    # intent is destroyed rather than queued — the whole 18:00-UTC signal stream
    # is silently discarded whenever the stamp happens to be stale at ~16:20 ET,
    # even if the overnight refresh fixes the data hours later. Observed
    # 2026-07-29: every after-close entry vanished with no pending-open queue
    # written. When the market is open, defer_entries_if_market_closed returns
    # the plan unchanged, so live-session behaviour is identical to before.
    _before = list(plan)
    plan = defer_entries_if_market_closed(module, bar, plan, new_managed, limits,
                                         ledger_root=ledger_root)
    mark_plan_gone(disp, _before, plan, "deferred_entry_market_closed")
    # Exits are deferred separately and AFTER entries: the entry queue prunes
    # new_managed (nothing was placed), while a deferred exit must leave the
    # position tracked — it is still held, only the order waits. build_mixed_plan
    # has already removed it from new_managed, so exit_context is passed in to
    # put it back; see defer_exits_if_opg_unavailable for the VSH case this
    # prevents.
    _before = list(plan)
    plan = defer_exits_if_opg_unavailable(module, bar, plan, limits, ledger_root=ledger_root,
                                          new_managed=new_managed, exit_context=exit_context)
    mark_plan_gone(disp, _before, plan, "deferred_exit_opg_unavailable")
    plan, skipped, reason = filter_entry_orders_for_readiness(plan, new_managed=new_managed)
    for _sym in skipped:
        disp[str(_sym)] = f"readiness_skipped:{reason}"
    if skipped:
        print(f"\nreadiness gate: skipped {len(skipped)} entry orders ({reason})")
        failed.update(skipped)
    if not plan:
        return failed
    _before = list(plan)
    plan = _reverify_buys_not_held(client, plan, new_managed)
    mark_plan_gone(disp, _before, plan, "dropped_already_held")
    if not plan:
        return failed
    plan, unfunded = filter_option_entries_by_buying_power(
        client, plan, limits, disp=disp, new_managed=new_managed,
    )
    failed.update(unfunded)
    if not plan:
        return failed
    print("\nsubmitting...")
    for item in plan:
        sym, side, qty = item[0], item[1], item[2]
        route = item[4] if len(item) > 4 else "option"
        lim = limits.get(sym)
        try:
            if route == "option" and str(side).strip().lower() == "sell" and not lim:
                # Exits must actually get out. A bare market sell is rejected
                # when the contract has no quote, which stranded IOT's -50% stop
                # on 2026-07-24 until the contract expired.
                resp = submit_option_exit_with_ladder(client, symbol=sym, qty=qty)
            elif route == "option" and str(side).strip().lower() == "buy" and lim and entry_ladder:
                # `lim` is the ask (see meta_ranker.options_exec.route_option_or_shares
                # and dealer_positioning._select_atm_option), so the historical
                # path crossed the whole spread in one shot. Opt-in per module:
                # Dealer Ranker's contracts are ~3x wider than the other three,
                # so it is the only one where the crossing cost is large enough
                # to be worth a missed-entry risk.
                resp = submit_option_entry_with_ladder(client, symbol=sym, qty=qty, ask=lim)
            elif route == "option":
                resp = client.submit_option_order(symbol=sym, qty=qty, side=side,
                                                  order_type="limit" if lim else "market",
                                                  time_in_force="day", limit_price=lim)
            else:
                resp = client.submit_order(symbol=sym, qty=qty, side=side,
                                           order_type="market", time_in_force=equity_tif_fn())
            print(f"  OK {side} {qty} {sym}  id={resp.get('id', '?')}")
            disp[str(sym)] = "submitted"
            if str(side).strip().lower() == "buy":
                mark_entry_unconfirmed(new_managed, sym, resp, client=client, module=module,
                                       ledger_root=ledger_root)
                mark_entry_disposition(disp, new_managed, sym)
            if module and str(side).strip().lower() == "sell":
                es = exit_context.get(sym, (None, None))[1] if exit_context else None
                if es is None and new_managed:
                    # A TRIM is not in exit_context (that holds FULL exits only),
                    # so the ledger row lost its entry lineage: all 45 rows with
                    # entry_bar=null in the 2026-08 study were partial
                    # take-profits, none of them corrupt. Fall back to the live
                    # managed state, which still holds the position being trimmed.
                    tkr_now = _managed_key_for_symbol(new_managed, sym)
                    if tkr_now is not None and isinstance(new_managed.get(tkr_now), dict):
                        es = new_managed[tkr_now]
                # An ACCEPTED sell is not a closed position. The ladder's last
                # rung is $0.01, which is exactly the price an expiring contract
                # with an empty book will never trade at, so the order rests
                # unfilled until it expires. Booking it as a close anyway is how
                # HPE260814C00060000 and ZM260814C00110000 left the dealer's
                # managed state on 2026-08-14 with pnl=None, became unowned
                # broker positions, and were adopted by the swing module — which
                # then failed to sell them (403 uncovered, then 422 expired).
                # 43 of 62 rows in dealer_ranker/closed_trades.jsonl were written
                # this way. Confirm the fill before booking anything.
                track_exit_submission(client, module=module, item=item, resp=resp,
                    new_managed=new_managed, exit_context=exit_context,
                    pos_lookup=pos_lookup, bar=bar, ledger_root=ledger_root)

        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {side} {qty} {sym}: {exc}")
            disp[str(sym)] = f"submit_failed:{rejection_summary(exc)}"
            failed.add(sym)
            if new_managed is not None and exit_context and sym in exit_context:
                tkr, st = exit_context[sym]
                new_managed.setdefault(tkr, st)
                logger.warning(
                    "execute_plan: exit submit failed for %s (%s) — restoring to managed state",
                    tkr, sym,
                )
            elif new_managed is not None and str(side).lower() == "buy":
                drop_failed_entry(new_managed, sym)
        finally:
            if persist_managed is not None:
                try:
                    persist_managed()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("execute_plan: persist_managed callback failed after %s %s: %s", side, sym, exc)
    return failed


_EXIT_TICK = 0.01
_EXIT_LADDER_PAUSE_S = 1.5


def _option_quote(client, symbol: str) -> tuple[float | None, float | None]:
    """(bid, mid) for one contract. Either is None when the book can't price it."""
    if not hasattr(client, "get_option_quotes"):
        return None, None
    try:
        resp = client.get_option_quotes(symbols=symbol)
    except Exception:  # noqa: BLE001
        return None, None
    quotes = resp.get("quotes", resp) if isinstance(resp, dict) else None
    if not isinstance(quotes, dict):
        return None, None
    quote = quotes.get(symbol) or (next(iter(quotes.values())) if quotes else None)
    if not isinstance(quote, dict):
        return None, None

    def _num(*keys):
        for key in keys:
            try:
                val = float(quote.get(key))
            except (TypeError, ValueError):
                continue
            if val > 0:
                return val
        return None

    bid = _num("bp", "bid_price", "bid")
    ask = _num("ap", "ask_price", "ask")
    mid = (bid + ask) / 2.0 if (bid and ask) else _num("mark_price", "mark", "lp", "last_price")
    return bid, mid


def _option_bid(client, symbol: str) -> float | None:
    """Current bid for one contract, or None when the book is empty."""
    return _option_quote(client, symbol)[0]


def _exit_limit_ladder(bid: float | None, mid: float | None = None) -> list[float]:
    """Descending sell limits, from the mid down to the bid.

    A market exit is rejected outright when the contract has no quote (Alpaca:
    "order has been rejected due to no available quote for symbol, please
    reenter with a limit"). That is exactly the state an expiring contract is in,
    so the exit has to be priced.

    Anchoring on the MID rather than the bid: the old ladder started at the bid
    and walked to 0.4x the bid, so a collapsed bid priced the whole exit. On
    2026-08-05 the swing module's equivalent bid-anchored ladder sold 159 VALE
    calls at $0.01 into a 0.01 x 0.74 market, realizing $159 on a position the
    broker marked at $3,021. The bid is the floor here, not the starting price.
    One cent stays reachable only when there is no bid at all — a contract with
    an empty book still has to be closable.
    """
    has_bid = bid is not None and bid > _EXIT_TICK
    has_mid = mid is not None and mid > 0 and (not has_bid or mid >= bid)
    top = mid if has_mid else bid
    if top is None or top <= _EXIT_TICK:
        return [_EXIT_TICK]
    if has_bid:
        # A sell limit below the bid still fills AT the bid, so the last rung is
        # marketable rather than a giveaway. When the mid is unknown the bid is
        # all we have: walk a bounded 20% under it to stay marketable, never the
        # old 0.4x collapse.
        floor = bid if has_mid else bid * 0.8
    else:
        floor = _EXIT_TICK
    rungs = [top, top - (top - floor) * 0.5, floor]
    if not has_bid:
        rungs.append(_EXIT_TICK)
    out: list[float] = []
    for rung in rungs:
        rung = max(round(float(rung), 2), _EXIT_TICK)
        if rung not in out:
            out.append(rung)
    return out


def submit_option_exit_with_ladder(client, *, symbol: str, qty, sleep_fn=None,
                                   submit_fn=None, reason: str = "exit",
                                   full_exit: bool = True):
    """Sell-to-close one option, falling back to a priced ladder.

    Tries the plain market exit first (fills best when there IS a book), then
    walks a descending limit ladder with a short pause between rungs. Raises the
    last error only if every rung fails, so a genuinely stuck position still
    surfaces instead of being silently dropped.

    ``submit_fn`` replaces the direct broker call for callers that route through
    the governed path; the ladder shape, quantities, and reasons are unchanged
    either way. Callers that do not pass one keep the existing direct
    behaviour. ``reason``/``full_exit`` are carried through so the governed path
    records what this sell actually was; they do not affect the direct path,
    which has no decision record to label.
    """
    import time as _time

    sleep_fn = sleep_fn or _time.sleep
    if submit_fn is not None:
        # The governed path owns its own laddering and market fallback, so the
        # legacy retry loop below would duplicate orders.
        return submit_fn(symbol=symbol, side="sell", qty=qty, route="option", limit=None,
                         reason=reason, full_exit=full_exit)
    try:
        return client.submit_option_order(
            symbol=symbol, qty=qty, side="sell",
            order_type="market", time_in_force="day")
    except Exception as market_exc:  # noqa: BLE001
        logger.warning("exit ladder: market sell rejected for %s (%s) — repricing as limit",
                       symbol, market_exc)
        last_exc: Exception = market_exc

    ladder = _exit_limit_ladder(*_option_quote(client, symbol))
    for attempt, limit_price in enumerate(ladder, start=1):
        try:
            resp = client.submit_option_order(
                symbol=symbol, qty=qty, side="sell",
                order_type="limit", time_in_force="day", limit_price=limit_price)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("exit ladder: %s limit %.2f rejected (%d/%d): %s",
                           symbol, limit_price, attempt, len(ladder), exc)
            if attempt < len(ladder):
                sleep_fn(_EXIT_LADDER_PAUSE_S)
            continue
        logger.info("exit ladder: %s accepted at limit %.2f (%d/%d)",
                    symbol, limit_price, attempt, len(ladder))
        return resp
    raise last_exc


_ENTRY_LADDER_ATTEMPTS = 3
_ENTRY_LADDER_PAUSE_S = 2.0
# Fraction of the mid->ask distance the last entry rung may reach. 1.0 is the
# ask, which is where this ladder tops out today; below 1.0 the last rung rests
# short of the ask instead of crossing the whole spread. Default preserves
# existing behaviour — see _entry_limit_ladder for why this is not simply
# lowered.
_ENTRY_LADDER_MAX_ASK_FRACTION = float(
    os.getenv("CYNOLYCUS_ENTRY_LADDER_MAX_ASK_FRACTION", "1.0") or 1.0
)

# A queued exit is never dropped for failing — it is an open risk decision, and
# 2026-08-18 showed what dropping one costs (meta_ranker's INDI sell was wiped
# from the queue on a dead Postgres and 1,475 shares sat with no exit and no
# retry). But silence is its own failure: meta_ranker's AMLX take-profit trim
# failed on 08-18, 08-20 and 08-21 with nothing louder than a WARNING listing
# the symbol, against a position that was +$3,832 and wanted trimming. Past this
# many attempts the queue says so at ERROR every flush.
_PENDING_EXIT_MAX_ATTEMPTS = 3


_OCC_RE = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")


def route_for_symbol(symbol) -> str:
    """Route implied by an order symbol: an OCC contract is "option", else "equity".

    The fallback for an exit whose own route did not travel with it. That
    fallback used to be a bare "option", which books a share sale at the x100
    contract multiplier: five Meta equity exits between 2026-09-24 and
    2026-10-02 (EQPT, ACHR, CAVA, LITE, WDAY) were recorded 100x too large.
    """
    return "option" if _OCC_RE.match(str(symbol or "").strip().upper()) else "equity"


def plan_row_routes(plan) -> dict[str, str]:
    """Each plan row's own route, keyed by order symbol.

    `build_mixed_plan` puts option and share rows in ONE plan, so a plan-level
    "this is an options run" flag cannot say what a given row is. Rows are
    (symbol, side, qty, reason, route); a 4-field row carries no route and is
    left for the caller to label.
    """
    return {str(row[0]): str(row[4]) for row in plan if len(row) > 4}


def parse_occ_expiry(symbol: str):
    """Expiration date embedded in an OCC symbol, or None if it is not one.

    Lives here rather than in live_risk_pass, which already imports from this
    module: putting it the other way round would close an import cycle. That
    module re-exports it, so its callers and tests are unaffected.
    """
    import datetime as _dt

    match = _OCC_RE.match(str(symbol).strip().upper())
    if not match:
        return None
    stamp = match.group(2)
    try:
        return _dt.date(2000 + int(stamp[:2]), int(stamp[2:4]), int(stamp[4:6]))
    except ValueError:
        return None


def _now_et():
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("America/New_York"))


def _tickers_exited_this_session(module, bar, *, ledger_root: str | None = None) -> dict[str, str]:
    """Tickers this module already closed during the decision bar's ET session.

    Read from closed_trades.jsonl rather than from managed state, because the
    exit that matters most here comes from live_risk_pass — a separate process
    that closes a position between 4H runs, leaving no trace in the managed dict
    the next run loads. Maps ticker -> exit_reason for the log line.

    Failure is silent and empty: an unreadable ledger must not stop the module
    from trading, only from knowing it already traded this name today.
    """
    if not module:
        return {}
    import json as _json

    try:
        path = Path(ledger_root or DEFAULT_LEDGER_ROOT) / str(module) / "closed_trades.jsonl"
        if not path.exists():
            return {}
        session = pd.Timestamp(bar).tz_convert("UTC").tz_convert("America/New_York").date()
    except Exception:  # noqa: BLE001
        return {}

    out: dict[str, str] = {}
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = _json.loads(line)
                stamp = pd.Timestamp(row.get("ts"))
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                if stamp.tz_convert("America/New_York").date() != session:
                    continue
            except Exception:  # noqa: BLE001 - one unparseable row is not fatal
                continue
            ticker = str(row.get("ticker") or "").strip().upper()
            if ticker:
                out[ticker] = str(row.get("exit_reason") or "exit")
    except Exception:  # noqa: BLE001
        return {}
    return out


def _entry_limit_ladder(mid: float | None, ask: float | None,
                        attempts: int = _ENTRY_LADDER_ATTEMPTS) -> list[float]:
    """Ascending buy limits, from the mid up to the ask.

    Mirror of ``_exit_limit_ladder``. Entries have always been submitted as a
    single limit AT the ask, which crosses the whole spread on every fill: across
    22 filled 4H option entries (2026-08-03..14) the mean fill was +7.3% over
    mid, and for Dealer Ranker — whose contracts run 3x wider — +12.7% against a
    take-profit target of only +20%.

    CORRECTION (2026-08-23). This docstring used to argue that "the mid is not a
    fillable price on these contracts", from 24 multi_ticker_swing entries over
    2026-08-12..14 in which zero filled at the mid rung and 12 filled at the ask.
    Over the full audit history — 490 multi-rung ladders — it is the other way
    round: 22.0% fill at the MID rung, 76.9% at an intermediate rung, and 1.0%
    at the ask. The three-day sample was too small to generalise from, and the
    conclusion drawn from it has been steering this ladder toward the ask ever
    since.

    What remains true is that the per-rung dwell is short (see
    _ENTRY_LADDER_PAUSE_S / _poll_order_filled: a few seconds), so a passive
    rung gets little chance before the ladder escalates. Whether a longer dwell
    fills better cannot be settled from paper fills; it needs live measurement.
    _ENTRY_LADDER_MAX_ASK_FRACTION caps how far the last rung may reach, and
    defaults to 1.0 — the ask, exactly as before.
    """
    if not ask or ask <= 0:
        return []
    if not mid or mid <= 0 or mid > ask:
        mid = ask
    count = max(1, int(attempts))
    if count == 1 or math.isclose(mid, ask, rel_tol=0.0, abs_tol=1e-9):
        return [round(ask, 2)]
    fraction = min(1.0, max(0.0, _ENTRY_LADDER_MAX_ASK_FRACTION))
    top = mid + (ask - mid) * fraction
    step = (top - mid) / (count - 1)
    out: list[float] = []
    for idx in range(count):
        rung = round(mid + step * idx, 2)
        if rung > 0 and rung not in out:
            out.append(rung)
    top_rung = round(top, 2)
    if top_rung > 0 and top_rung not in out:
        out.append(top_rung)
    return out


def submit_option_entry_with_ladder(client, *, symbol: str, qty, ask: float | None,
                                    attempts: int = _ENTRY_LADDER_ATTEMPTS,
                                    sleep_fn=None, poll_fn=None):
    """Buy-to-open one option, walking a limit ladder from the mid up to the ask.

    Each unfilled rung is CANCELLED before the next is submitted — two live buy
    orders for the same contract would double the position. A rung that fills
    returns immediately. If no rung fills the last response is still returned, so
    the caller's `mark_entry_unconfirmed` path treats it exactly as it treats any
    other unconfirmed entry today (flagged `pending_fill`, dropped `not_found` on
    the next run) rather than inventing a new failure mode.
    """
    import time as _time

    sleep_fn = sleep_fn or _time.sleep
    poll_fn = poll_fn or (lambda resp: _poll_order_filled(client, resp))
    bid, mid = _option_quote(client, symbol)
    ladder = _entry_limit_ladder(mid, ask, attempts)
    if not ladder:
        # No usable quote — fall back to the historical behaviour rather than
        # refusing to trade, so a quote outage cannot silently halt entries.
        return client.submit_option_order(symbol=symbol, qty=qty, side="buy",
                                          order_type="limit", time_in_force="day",
                                          limit_price=ask)
    resp = None
    for attempt, limit_price in enumerate(ladder, start=1):
        resp = client.submit_option_order(
            symbol=symbol, qty=qty, side="buy",
            order_type="limit", time_in_force="day", limit_price=limit_price)
        if poll_fn(resp):
            return resp
        observation = observe_order(client, broker_order_id(resp), resp)
        if observation.filled_qty:
            # A partial fill keeps this rung resting. Do not replace a partially
            # filled entry with the full intent size; subsequent fills belong to
            # this one order and can be reconciled without cross-rung attribution.
            return {**resp, "status": observation.status,
                    "filled_qty": observation.filled_qty,
                    "filled_avg_price": observation.average_price}
        if attempt < len(ladder):
            _cancel_order_quietly(client, resp)
            sleep_fn(_ENTRY_LADDER_PAUSE_S)
            canceled = observe_order(client, broker_order_id(resp))
            if not canceled.terminal or canceled.filled_qty is None:
                logger.warning("entry ladder: %s cancellation unconfirmed; keeping order %s claimed",
                               symbol, broker_order_id(resp))
                return resp
            if canceled.filled_qty:
                return {**resp, "status": canceled.status,
                        "filled_qty": canceled.filled_qty, "filled_avg_price": canceled.average_price}
            if canceled.status == "filled":
                return resp  # inconsistent fill evidence: do not add exposure
    return resp


def _poll_order_filled(client, resp, *, timeout_s: float = 3.0, poll_s: float = 0.4) -> bool:
    """True once the broker reports the order filled. Never blocks past timeout."""
    import time as _time

    oid = (resp or {}).get("id") if isinstance(resp, dict) else None
    if not oid:
        return False
    if str((resp or {}).get("status", "")).lower() == "filled":
        return True
    deadline = _time.time() + timeout_s
    while _time.time() < deadline:
        try:
            order = client.get_order(str(oid))
        except Exception:  # noqa: BLE001 — a poll failure is not a fill
            return False
        if str((order or {}).get("status", "")).lower() == "filled":
            return True
        _time.sleep(poll_s)
    return False


def _cancel_order_quietly(client, resp) -> None:
    """Cancel an unfilled ladder rung. A failure here is logged, never raised."""
    oid = (resp or {}).get("id") if isinstance(resp, dict) else None
    if not oid:
        return
    try:
        client.cancel_order(str(oid))
    except Exception as exc:  # noqa: BLE001
        logger.warning("entry ladder: cancel failed for order %s: %s", oid, exc)


def _resp_fill_price(resp) -> float | None:
    if not isinstance(resp, dict):
        return None
    raw = resp.get("filled_avg_price")
    try:
        return float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None


# A submit response that carries no usable broker order ID. The Meta gateway
# path prints "?" as a placeholder when `broker_order_id` is None, and that
# string used to be passed straight into the fill polls below, which then asked
# the broker about an order literally named "?" and quietly returned no fill —
# every phantom `realized_pnl: null` row on 2026-08-27 and 2026-09-02 came
# through here. A placeholder is the absence of an ID, not an ID.
_PLACEHOLDER_ORDER_IDS = frozenset({"", "?", "none", "null"})


def broker_order_id(resp) -> str:
    """The broker's order ID from a submit response, or "" if there isn't one."""

    oid = str((resp or {}).get("id", "")).strip()
    return "" if oid.lower() in _PLACEHOLDER_ORDER_IDS else oid


def poll_exit_fill_price(client, resp, *, timeout_s: float = 4.0, poll_s: float = 0.4) -> float | None:
    """Best-effort fill price for a just-submitted order (paper fills settle fast).

    Returns None rather than blocking indefinitely so the live loop never stalls.
    """
    fp = _resp_fill_price(resp)
    if fp:
        return fp
    order_id = broker_order_id(resp)
    if not order_id or not hasattr(client, "get_order"):
        return None
    import time
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        try:
            cur = client.get_order(order_id)
        except Exception:
            continue
        fp = _resp_fill_price(cur)
        if fp:
            return fp
        status = str((cur or {}).get("status", "")).strip().lower()
        if status in {"filled", "canceled", "cancelled", "rejected", "expired", "done_for_day"}:
            break
    return fp


_STOP_REASON_RE = re.compile(r"^stop_-(\d+)%$")


def _threshold_from_exit_reason(reason) -> float | None:
    """The stop fraction an exit reason names, e.g. "stop_-39%" -> 0.39.

    Returns None for every non-stop reason, so `stop_overshoot` stays null on
    take-profits, trails and horizon exits rather than being computed against a
    threshold that was never the trigger.
    """
    m = _STOP_REASON_RE.match(str(reason or ""))
    return int(m.group(1)) / 100.0 if m else None


def record_exit_realized_pnl(client, *, module, item, resp, entry_state, pos_lookup, bar,
                             ledger_root: str | None = None,
                             exit_fill: float | None = None) -> None:
    """Append a realized-PnL row for a filled SELL (exit or trim). Never raises.

    Cost basis is the broker's average entry (from `pos_lookup`), so this is a
    true realized number rather than a reference-price proxy — the piece the 4H
    modules were missing. One JSON line per exit lands in
    Data/inference/<module>/closed_trades.jsonl for the daily report.
    """
    try:
        import json
        from pathlib import Path
        sym, side, qty = item[0], item[1], item[2]
        if str(side).strip().lower() != "sell":
            return
        reason = item[3] if len(item) > 3 else "exit"
        route = item[4] if len(item) > 4 else "option"
        mult = 100.0 if route == "option" else 1.0
        if exit_fill is None:
            exit_fill = poll_exit_fill_price(client, resp)
        avg_entry = (pos_lookup or {}).get(sym, {}).get("avg_entry")
        realized = None
        if exit_fill is not None and avg_entry:
            realized = round((exit_fill - float(avg_entry)) * mult * float(qty), 2)
        es = entry_state or {}
        # Underlying ticker: prefer explicit state, else strip an OCC symbol
        # (e.g. SOC260717C00005000 -> SOC) so option rows aren't keyed by the OCC.
        occ_m = re.match(r"^([A-Z]+)\d{6}[CP]\d{8}$", str(sym))
        ticker = es.get("ticker") or (es.get("symbol") if route != "option" else None) \
            or (occ_m.group(1) if occ_m else sym)
        # Built by closed_trade_record so every module's ledger row has exactly
        # one shape — the 30m swing and the SPY daytrader write the same schema
        # through append_closed_trade, and a cross-module study joins on one
        # definition instead of three.
        #
        # decision_gain vs fill_gain: a stop is only TESTED when a runner fires,
        # so between tests a position can travel arbitrarily far past the
        # threshold. `exit_reason` names the policy ("stop_-39%") and says
        # nothing about where the position actually was, which made the two
        # causes of a bad exit inseparable — gapping past the level before we
        # looked versus filling badly once we did. 2026-08-06/07: 9 option stops
        # labelled -39% realized a mean of -57.1%.
        rec = closed_trade_record(
            module=module, bar=bar, ticker=ticker, order_symbol=sym, route=route,
            qty=qty, exit_reason=reason, entry_avg_price=avg_entry,
            exit_fill_price=exit_fill, realized_pnl=realized,
            entry_state=es, order_id=str((resp or {}).get("id", "")) or None,
            exit_submitted_at=(resp or {}).get("submitted_at"),
            decision_gain=es.get("unrealized_gain"),
        )
        append_closed_trade(module, rec, ledger_root)
        logger.info("realized-PnL logged: %s %s qty=%s reason=%s pnl=%s",
                    module, sym, qty, reason, realized)
    except Exception as exc:  # noqa: BLE001
        logger.warning("record_exit_realized_pnl failed (%s %s): %s", module, item, exc)


def mark_entry_unconfirmed(new_managed: dict | None, sym: str, resp, *, client=None,
                           module: str | None = None, ledger_root: str | None = None) -> None:
    """Record that an ENTRY order was ACCEPTED, not that a position now exists.

    build_mixed_plan writes a new position into managed state when it plans the
    entry, and execute_plan only removes it if the submission raises. An order
    the broker accepts but never fills therefore persists as a position the
    account does not hold. Dealer Ranker showed this on 2026-08-11: it submitted
    nine limit entries at 15:53 ET, seven minutes before the close; four (UMC
    19C, P 110C, GRAB 3.5C, TSCO 36C) never filled, and `live_state.json` claimed
    11 managed positions against the broker's 7.

    The fix is a flag rather than a fill poll on purpose. Dropping an unfilled
    entry is not safe — a limit that fills later would become an unowned
    position, which is how Swing force-sold Dealer Ranker's IOT260724C00031500
    for -$4,945 on 2026-07-23 (see execute_plan). So the entry stays claimed
    (conservative for sibling reconciliation) and is simply labelled unconfirmed
    until a broker read settles it: build_mixed_plan already drops anything with
    qty <= 0 on the next pass, so the flag clears itself either way.

    Also captures the ENTRY CLOCK, which nothing persisted before: submit time,
    fill time, fill price and filled qty. Exits have carried these since the
    ledger existed; entries did not, so the 2026-08 execution study had to
    reconstruct them from Alpaca order history — which works, but only back to
    the broker's retention floor (2026-07-13), and four sessions of live history
    are permanently unrecoverable. Everything from here on is measurable in
    place.

    The fill poll is best-effort and short: an unfilled entry is the normal
    ladder case, and a trading run must never stall on instrumentation.
    """
    tkr = _managed_key_for_symbol(new_managed, sym)
    if tkr is None:
        return
    st = new_managed.get(tkr)
    if isinstance(st, dict):
        st["pending_fill"] = True
        st["entry_order_id"] = broker_order_id(resp or {})
        if st["entry_order_id"]:
            st["opening_order_id"] = st["entry_order_id"]
        decision_id, _ = current_decision()
        if decision_id:
            st["entry_decision_id"] = decision_id
        st["entry_submitted_at"] = (resp or {}).get("submitted_at") or now_utc_iso()
        if module:
            # Entries were never registered, only exits, so every certificate
            # FAILed on unattributed buys (26 of 31 on 2026-10-26) and no repair
            # could prove who opened a position (FSLY261016C00026000, 10-26).
            route = st.get("route") or route_for_symbol(sym)
            try:
                register_order_ownership(
                    order_id=st["entry_order_id"], module=module, symbol=sym, side="buy",
                    qty=number(st.get(_size_key(route))) or 0.0, route=route, reason="entry",
                    root=ledger_root or DEFAULT_LEDGER_ROOT,
                    account_label=account_label_for_client(client) if client is not None else "paper",
                    submitted_at=(resp or {}).get("submitted_at"),
                )
            except Exception as exc:  # noqa: BLE001 - instrumentation must not break trading
                logger.warning("entry %s for %s not registered: %s", st["entry_order_id"], sym, exc)
        fill = _resp_fill_price(resp)
        filled_at = (resp or {}).get("filled_at")
        filled_qty = (resp or {}).get("filled_qty")
        if fill is None and client is not None:
            cur = _poll_entry_order(client, resp)
            if cur:
                fill = _resp_fill_price(cur)
                filled_at = cur.get("filled_at") or filled_at
                filled_qty = cur.get("filled_qty") or filled_qty
        st["entry_fill_price"] = fill
        st["entry_filled_at"] = filled_at
        try:
            st["entry_filled_qty"] = float(filled_qty) if filled_qty not in (None, "") else None
        except (TypeError, ValueError):
            st["entry_filled_qty"] = None
        obs = observe_order(client, st["entry_order_id"], resp) if client is not None else None
        if obs is not None and obs.known and obs.filled_qty:
            # The later read is the size. The poll above stops at the first fill
            # price, which a partial fill already carries: Dealer's ULS on
            # 2026-10-08 read 18 of 71, this read saw the order filled at 71, and
            # taking only its terminal flag cleared pending_fill at 18 shares, so
            # settle_entry_fill never ran and 53 shares were left unowned.
            st["entry_filled_qty"] = obs.filled_qty
            if obs.average_price is not None:
                fill = st["entry_fill_price"] = obs.average_price
        if fill is not None and st.get("entry_filled_qty"):
            st["pending_fill"] = not (obs and obs.terminal)
            st["remaining_qty"] = st["entry_filled_qty"]
            st["contracts" if st.get("route", "option") == "option" else "shares"] = st["entry_filled_qty"]


def _poll_entry_order(client, resp, *, timeout_s: float = 2.0, poll_s: float = 0.4):
    """Re-read a just-submitted ENTRY order once it has had a moment to fill.

    Deliberately shorter than the exit poll (4s): an exit that does not fill is a
    stuck position and worth waiting on, while an entry that does not fill is the
    ladder working as designed. With up to ten entries per pass the wait is
    bounded at ~20s of a 4-hour cycle.
    """
    order_id = broker_order_id(resp)
    if not order_id or not hasattr(client, "get_order"):
        return None
    import time
    deadline = time.monotonic() + timeout_s
    cur = None
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        try:
            cur = client.get_order(order_id)
        except Exception:  # noqa: BLE001 - instrumentation must not break trading
            continue
        if _resp_fill_price(cur):
            return cur
        status = str((cur or {}).get("status", "")).strip().lower()
        if status in {"filled", "canceled", "cancelled", "rejected", "expired", "done_for_day"}:
            break
    return cur


# Order states in which an accepted order can still fill. Anything else --
# filled, expired, canceled, rejected, replaced, done_for_day -- is finished.
_WORKING_ORDER_STATUSES = frozenset({
    "new", "accepted", "pending_new", "accepted_for_bidding",
    "partially_filled", "held", "pending_replace", "pending_cancel",
})


def _order_is_working(client, order_id) -> bool:
    """Working OR unknown keeps a reservation; only proven terminal releases it."""
    return not observe_order(client, order_id).terminal


def _retain_opening_order(state: dict) -> None:
    """The pending-order handle can clear while the holding keeps its lineage."""
    order_id = opening_order_id(state)
    if order_id:
        state["opening_order_id"] = order_id
    state.pop("entry_order_id", None)


def settle_entry_fill(client, st: dict) -> bool:
    """Size a flagged entry from what its one order filled. True once it is settled.

    `mark_entry_unconfirmed` reads the order about a second after it is sent. A
    market buy of a thin name is often only partly filled by then, and that
    first reading used to become the position's permanent size: MYGN was
    ordered at 1,264 shares on 2026-09-22, read at 51, and filled in full
    moments later. Every later sell is capped at the recorded size
    (`owned_quantity`), so the module exits its 51 and strands the rest as
    shares nothing owns. 56 positions were short of the broker this way on
    2026-10-05.

    The entry ladder keeps every fill on one order, so that order is the whole
    truth about the entry and is read again here, when the broker first reports
    the position. Whatever has already been sold is carried over. An order
    still working keeps its flag and is read again next pass. An order that
    cannot be read at all settles as before, on the broker position alone.
    """
    order_id = broker_order_id({"id": st.get("entry_order_id")})
    obs = (observe_order(client, order_id)
           if order_id and hasattr(client, "get_order") else None)
    if obs is not None and obs.known:
        if obs.filled_qty:
            recorded, remaining = number(st.get("entry_filled_qty")), number(st.get("remaining_qty"))
            sold = (max(0.0, recorded - remaining)
                    if recorded is not None and remaining is not None else 0.0)
            size_key = "contracts" if st.get("route", "option") == "option" else "shares"
            st["entry_filled_qty"] = obs.filled_qty
            st["remaining_qty"] = st[size_key] = max(0.0, obs.filled_qty - sold)
            if obs.average_price is not None:
                st["entry_fill_price"] = obs.average_price
        if not obs.terminal:
            return False
    elif obs is not None:
        logger.warning("entry order %s could not be read; %s keeps its recorded size",
                       order_id, st.get("occ") or st.get("symbol"))
    st.pop("pending_fill", None)
    _retain_opening_order(st)
    return True


def mark_exit_unconfirmed(new_managed: dict | None, sym: str, resp, *, item, exit_context,
                          pos_lookup, bar) -> None:
    """Record that an EXIT order was ACCEPTED but has not filled.

    The position is restored to managed state — still ours, still risk-managed —
    rather than being booked as closed. Two things follow from that:

    * No `closed_trades.jsonl` row is written yet, so the realized ledger never
      carries a `realized_pnl=None` phantom close.
    * The position stays claimed, so a sibling module doing broker
      reconciliation cannot adopt it as an unowned position and fire its own
      exit at it. That cross-module fight is what stranded ZM on 2026-08-14.

    The entry basis is snapshotted here because it has to be: once the contract
    settles, the position is gone from the broker and `pos_lookup` can no longer
    answer what it cost. `resolve_settled_exit` reads it back to book the close.
    """
    tkr = _managed_key_for_symbol(new_managed, sym)
    if tkr is None and exit_context and sym in exit_context:
        # Full exits are removed from new_managed when the plan is built; put the
        # pre-exit state back so the position stays owned.
        tkr, st = exit_context[sym]
        if new_managed is not None:
            new_managed[tkr] = st
    if tkr is None or new_managed is None:
        return
    st = new_managed.get(tkr)
    if not isinstance(st, dict):
        return
    basis = st.get("entry_fill_price") or (pos_lookup or {}).get(sym, {}).get("avg_entry")
    if basis is None:
        basis = st.get("entry_avg_price")
    route = item[4] if len(item) > 4 else route_for_symbol(sym)
    st["exit_pending"] = {
        "order_id": str((resp or {}).get("id", "")) or None,
        "reason": item[3] if len(item) > 3 else "exit",
        "route": route,
        "qty": float(item[2]),
        "position_qty": max(float(item[2]), number(st.get("remaining_qty")) or number(st.get(
            "contracts" if route == "option" else "shares")) or float(item[2])),
        "full_exit": bool(exit_context and sym in exit_context),
        "entry_avg_price": float(basis) if basis else None,
        "submitted_bar": str(bar),
        "submitted_ts": now_utc_iso(),
    }
    logger.warning(
        "exit accepted but UNFILLED for %s (%s) — order resting, position kept in managed "
        "state and NOT booked as closed; will be resolved on the next run",
        tkr, sym,
    )


def _verified_expiry(activity, symbol, qty, bar) -> bool:
    """An executed OPEXP for this contract, dated within [expiry, bar], covering
    ``qty`` at zero proceeds. Anything less does not prove a worthless settlement."""
    expiry = parse_occ_expiry(symbol)
    try:
        expired_qty = -float(activity.get("qty", 0))
        date = pd.Timestamp(activity.get("date")).date()
        return (activity.get("activity_type") == "OPEXP" and expiry is not None
                and expiry <= date <= pd.Timestamp(bar).date()
                and expired_qty >= qty and float(activity.get("net_amount")) == 0)
    except (ValueError, TypeError):
        return False


def book_unexited_expiry(client, *, module, ticker, symbol, state, bar, ledger_root=None):
    """Book a claimed contract that expired with no exit of ours sent. Returns the row.

    The pending-exit path books expiries, but only for a contract it had already
    tried to sell. HTF's FSLY261016C00026000 x25 expired on 2026-10-16 while the
    server was down, so no exit existed; the claim was dropped on 10-26 with the
    $5,000 premium in no ledger (GOOGL261005C00350000 was the same case on 10-05).
    The broker's OPEXP activity is the only proof accepted, under the same rules.
    """
    qty = number(state.get("remaining_qty")) or number(state.get("contracts"))
    basis = number(state.get("entry_fill_price")) or number(state.get("entry_avg_price"))
    if not qty or basis is None:
        return None
    activity = settlement_activity(client, symbol, state, now=bar)
    if not activity or not _verified_expiry(activity, symbol, qty, bar):
        return None
    row = closed_trade_record(
        module=module, bar=bar, ticker=state.get("ticker", ticker), order_symbol=symbol,
        route="option", qty=qty, exit_reason="expired_without_exit", entry_avg_price=basis,
        exit_fill_price=0.0, realized_pnl=round(-basis * qty * 100.0, 2), entry_state=state,
        order_id=None)
    row.update(settle_outcome="expired_worthless", activity_id=activity["id"])
    append_once(Path(ledger_root or DEFAULT_LEDGER_ROOT) / module / "closed_trades.jsonl", row,
                identity=f"{symbol}:expiry:{activity['id']}")
    return row


def reconcile_pending_exit(client, *, module, ticker, symbol, state, bar,
                           held_qty=None, response=None, ledger_root=None):
    """Project broker-confirmed fills; returns (closed/pending/retry/unresolved, row).

    Evidence and projections are idempotent by broker order ID. A status read
    failure cannot release a reservation, and a missing position cannot create P&L.
    """
    import copy
    pending = state.get("exit_pending")
    if not isinstance(pending, dict):
        return "retry", None
    root = ledger_root or DEFAULT_LEDGER_ROOT
    oid = pending.get("order_id")
    if not oid or oid == "?":
        state["reconciliation_required"] = "exit_order_id_unavailable"
        return "unresolved", None
    previous = read_evidence(root, module, oid) or {}
    prior = previous.get("state", {}).get("exit_pending", {})
    requested = float(pending.get("qty") or 0)
    route = pending.get("route", state.get("route", route_for_symbol(symbol)))
    position_qty = float(pending.setdefault("position_qty", max(
        requested, number(state.get("remaining_qty")) or number(state.get(
            "contracts" if route == "option" else "shares")) or requested)))
    full_exit = pending.setdefault("full_exit", requested >= position_qty)
    old_qty = float(prior.get("confirmed_qty", 0))
    old_proceeds = float(prior.get("confirmed_proceeds", 0))
    observation = observe_order(client, oid, response)
    q, px = observation.filled_qty, observation.average_price
    valid = q is not None and q <= requested and q >= old_qty and (q == 0 or px is not None)
    # Filled status with a contradictory size, or a missing filled_qty, is not
    # authority to remove a position. Preserve previously established facts.
    if observation.status == "filled" and q != requested:
        valid = False
    if valid and q == old_qty and q > 0 and not math.isclose(q * px, old_proceeds) and old_qty:
        valid = False  # corrections require explicit broker-activity reconciliation
    qty = float(q) if valid else old_qty
    proceeds = qty * float(px) if valid and qty else old_proceeds
    basis = number(pending.get("entry_avg_price"))
    mult = 100.0 if route == "option" else 1.0
    if qty > old_qty:
        delta = qty - old_qty
        delta_proceeds = proceeds - old_proceeds
        append_once(Path(root) / module / "exit_fills.jsonl", {
            "ts": now_utc_iso(), "module": module, "order_id": oid,
            "ticker": state.get("ticker", ticker), "order_symbol": symbol,
            "qty": delta, "cumulative_qty": qty, "proceeds": delta_proceeds * mult,
            "realized_pnl": None if basis is None else round((delta_proceeds - basis * delta) * mult, 2),
        }, identity=f"{oid}:fill:{qty}")
    pending.update(confirmed_qty=qty, confirmed_proceeds=proceeds,
                   status=observation.status, observed_at=now_utc_iso())
    remaining = max(0.0, position_qty - qty)
    state["remaining_qty"] = remaining
    size_key = "contracts" if route == "option" else "shares"
    state[size_key] = remaining
    if "qty" in state:
        state["qty"] = remaining
    # Alpaca's order stream and REST representation can briefly disagree on
    # status.  A complete quantity *and* an average fill price are nevertheless
    # sufficient execution evidence; the reverse is not true.  In particular,
    # never turn a bare ``filled`` status into a close when ``filled_qty`` is
    # absent.
    fully_filled = valid and q == requested and q > 0 and px is not None
    terminal = valid and (observation.terminal or fully_filled)
    result = "pending" if (observation.known and valid) else "unresolved"
    # A whole-share exit cannot sell a fractional remainder (corporate actions leave
    # e.g. 343.6 shares; the order is 343), and the runners read broker quantities
    # through int(), so the leftover looked like a vanished position and the exit
    # stayed "unresolved" forever (HTF ENHA, 2026-11-05..12-04, an ERROR every 5
    # minutes). A complete fill that leaves under one share is a closed position;
    # the remainder is recorded on the row and stays at the broker.
    fractional_dust = (route == "equity" and full_exit and fully_filled
                       and 0 < remaining < 1)
    row = None
    if terminal and qty > 0:
        row = closed_trade_record(
            module=module, bar=bar, ticker=state.get("ticker", ticker), order_symbol=symbol,
            route=route, qty=qty, exit_reason=pending.get("reason", "exit"),
            entry_avg_price=basis, exit_fill_price=proceeds / qty,
            realized_pnl=None if basis is None else round((proceeds - basis * qty) * mult, 2),
            entry_state=state, order_id=oid, exit_submitted_at=pending.get("submitted_ts"),
            decision_gain=(pending.get("ledger_context") or {}).get(
                "decision_gain", state.get("unrealized_gain")))
        row.update(pending.get("ledger_context") or {})
        row.update(settle_outcome="exit_filled", exit_order_status=observation.status)
        if fractional_dust:
            row["fractional_remainder_left"] = round(remaining, 6)
        append_once(Path(root) / module / "closed_trades.jsonl", row, identity=f"{oid}:close")
    if terminal:
        if full_exit and remaining == 0:
            result = "closed"
        elif fractional_dust:
            result = "closed"
            pending["fractional_remainder_left"] = round(remaining, 6)
            logger.warning("%s %s exit %s filled %s of %s; closing with a %.6f-share fractional "
                           "remainder left at the broker", module, symbol, oid, q, position_qty, remaining)
        elif held_qty is not None and held_qty <= 0 and remaining > 0:
            result = "unresolved"  # disappearance requires activity evidence
        else:
            result = "retry"
            if not full_exit:
                state["trimmed"] = qty >= requested
                state["trim_remaining_qty"] = max(0.0, requested - qty)
    if held_qty is not None and held_qty <= 0 and remaining > 0 and route == "option":
        activity = settlement_activity(client, symbol, state, now=bar)
        if activity:
            pending["settlement_activity"] = activity
            if _verified_expiry(activity, symbol, remaining, bar) and basis is not None:
                row = closed_trade_record(module=module, bar=bar, ticker=state.get("ticker", ticker),
                    order_symbol=symbol, route=route, qty=remaining, exit_reason=pending.get("reason", "exit"),
                    entry_avg_price=basis, exit_fill_price=0.0, realized_pnl=round(-basis * remaining * mult, 2),
                    entry_state=state, order_id=oid)
                row.update(settle_outcome="expired_worthless", activity_id=activity["id"])
                append_once(Path(root) / module / "closed_trades.jsonl", row,
                            identity=f"{oid}:expiry:{activity['id']}")
                state["remaining_qty"] = state[size_key] = 0.0
                result = "closed"
    if result == "unresolved":
        state["reconciliation_required"] = "exit_evidence_incomplete"
        logger.error("%s %s exit %s unresolved (status=%s, filled=%s)", module, symbol, oid, observation.status, q)
    else:
        state.pop("reconciliation_required", None)
    if result in {"closed", "retry"}:
        state["exit_reconciled_ids"] = list(dict.fromkeys([*state.get("exit_reconciled_ids", []), oid]))
    # Save before releasing the pending flag: restart can replay a stale state
    # against the same cumulative evidence and ledger event identities.
    save_evidence(root, module, oid, {"owner": ticker, "symbol": symbol,
        "state": copy.deepcopy(state), "complete": result in {"closed", "retry"}, "result": result})
    if result in {"closed", "retry"}:
        state.pop("exit_pending", None)
    return result, row


def track_exit_submission(client, *, module, item, resp, new_managed,
                          exit_context=None, pos_lookup=None, bar=None, ledger_root=None,
                          ledger_context=None):
    """Keep an accepted exit owned, then project only its confirmed fills."""
    sym = item[0]
    mark_exit_unconfirmed(new_managed, sym, resp, item=item, exit_context=exit_context,
                          pos_lookup=pos_lookup, bar=bar)
    key = _managed_key_for_symbol(new_managed, sym)
    if key is None:
        raise ValueError(f"Exit {sym} has no owning state")
    st = new_managed[key]
    pending = st["exit_pending"]
    pending["ledger_context"] = ledger_context or {}
    root = ledger_root or DEFAULT_LEDGER_ROOT
    if pending.get("order_id"):
        # Account-wide ownership is independent of the managed-state save below.
        # If this process dies after an accepted order, the reconciliation sweep
        # can still prove its owner or block the report instead of losing the fill.
        register_order_ownership(
            order_id=pending["order_id"], module=module, symbol=sym,
            side=item[1], qty=item[2], route=pending.get("route") or route_for_symbol(sym),
            entry_avg_price=pending.get("entry_avg_price"),
            reason=pending.get("reason"), root=root,
            account_label=account_label_for_client(client),
        )
        import copy
        # Initial durable evidence closes the submit-response -> state-save gap.
        if read_evidence(root, module, pending["order_id"]) is None:
            save_evidence(root, module, pending["order_id"],
                          {"owner": key, "symbol": sym, "state": copy.deepcopy(st), "complete": False})
    result, row = reconcile_pending_exit(client, module=module, ticker=key,
        symbol=sym, state=st, bar=bar, response=resp, ledger_root=root)
    if result == "closed":
        new_managed.pop(key, None)
    return result, row


def resolve_settled_exit(client, *, module, ticker, symbol, state, bar,
                         ledger_root=None) -> bool:
    """Only proven complete fills settle; absence is never a zero-price fill."""
    result, _ = reconcile_pending_exit(client, module=module, ticker=ticker,
        symbol=symbol, state=state, bar=bar, held_qty=0, ledger_root=ledger_root)
    return result == "closed"


def drop_failed_entry(new_managed: dict | None, sym: str) -> None:
    """Remove a position whose ENTRY order was rejected from managed state.

    Without this, a 403/422-rejected buy still leaves a phantom position in
    state that the account never actually opened (the source of the untracked /
    "restored unknown" positions). Equity is keyed by ticker (== order symbol);
    options are keyed by ticker with the OCC under 'occ'/'symbol'.
    """
    if not new_managed:
        return
    if sym in new_managed:
        new_managed.pop(sym, None)
        return
    for tkr, st in list(new_managed.items()):
        if isinstance(st, dict) and sym in (st.get("occ"), st.get("symbol")):
            new_managed.pop(tkr, None)
            return


# --- after-close entry deferral -------------------------------------------------
# The pm 4H bar (18:00 UTC = 2-6pm ET) only finishes AFTER the 16:00 equity close,
# so its entries can never fill same-day and after-hours submission is rejected
# (equity opg 403 / options 422). Instead of erroring, queue those entries and let
# a pre-open flush re-rank them against the fresh top-K and submit at the next open
# (the "next_open" fill validated by backtest_exits.py, ~0.17%/trade erosion).

def pending_open_path(module: str, ledger_root: str | None = None):
    from pathlib import Path
    return Path(ledger_root or DEFAULT_LEDGER_ROOT) / str(module) / "pending_open_entries.json"


def pending_exit_path(module: str, ledger_root: str | None = None):
    from pathlib import Path
    return Path(ledger_root or DEFAULT_LEDGER_ROOT) / str(module) / "pending_exit_orders.json"


# Alpaca only ACCEPTS an 'opg' order between 19:00 and 09:28 ET. equity_order_tif()
# returns 'opg' whenever the market is closed, which covers 16:00-19:00 ET too —
# and the 4H runners fire at ~16:20-16:35 ET, squarely inside that dead zone. So
# every after-close EQUITY exit is submitted with a TIF the broker refuses:
#   HTTP 403 {"code":40310000,"message":"opg orders must be submitted after
#             7:00pm and before 9:28am"}
# Observed 2026-08-03 on the Meta CRWV take_profit_+30% sell. Entries already
# survive this via the pending-open queue; exits had no equivalent path, so they
# just failed and were restored to managed state to fail again the next run.
_OPG_WINDOW_OPEN_HOUR, _OPG_WINDOW_OPEN_MINUTE = 19, 0
_OPG_WINDOW_CLOSE_HOUR, _OPG_WINDOW_CLOSE_MINUTE = 9, 28


def opg_window_is_open(now=None) -> bool:
    """True when the broker will accept an 'opg' order (19:00-09:28 ET)."""
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    local = now.astimezone(et)
    minutes = local.hour * 60 + local.minute
    return (minutes >= _OPG_WINDOW_OPEN_HOUR * 60 + _OPG_WINDOW_OPEN_MINUTE
            or minutes < _OPG_WINDOW_CLOSE_HOUR * 60 + _OPG_WINDOW_CLOSE_MINUTE)


def defer_exits_if_opg_unavailable(module, bar, plan, limits, *, now=None,
                                   ledger_root: str | None = None,
                                   new_managed: dict | None = None,
                                   exit_context: dict | None = None,
                                   force: bool = False,
                                   reason: str = "market closed") -> list:
    """Queue exits the broker would reject after the close, instead of failing them.

    Two different broker restrictions, so two different conditions:

    * EQUITY sells use TIF 'opg' once the market is closed, and Alpaca only
      accepts an OPG order between 19:00 and 09:28 ET. So they are deferred only
      in the 16:00-19:00 dead zone; inside the OPG window the order is accepted
      and queues at the broker for the open, which is strictly better.
    * OPTION sells are market orders on an instrument that only trades in RTH:
      ``422 options market orders are only allowed during market hours``. There
      is no after-hours window that works, so they are deferred whenever the
      market is closed. Observed 2026-08-05 on the HTF CLSK260821C00015000
      stop_-39%, which failed at 16:25 and left the position unstopped overnight.

    Unlike the entry path this never DROPS anything from managed state — the
    position is still held, so it must stay tracked; only the order is postponed.
    It does the opposite: when `new_managed`/`exit_context` are supplied it
    RESTORES the position, because build_mixed_plan already removed it.

    That removal is the subtle part. build_mixed_plan drops a position from
    new_managed the moment it plans a full exit for it, and execute_plan only
    puts it back if the submission raises. A deferred exit is pulled from the
    plan before submission, so neither path runs and the position ends up held
    at the broker but claimed by nobody. Swing's broker reconciliation reads
    siblings' `managed` sets (position_manager._sibling_module_owned_symbols) to
    decide what it may adopt, so an unclaimed position is an adoptable one: on
    2026-08-11 Swing restored HTF's VSH (19x VSH260821C00035000) as its own at
    09:06:28 ET, and HTF's own deferred exit sold those same contracts at
    09:37:04. It self-healed 31 seconds later via broker_position_missing, but
    for half an hour two modules both believed they owned the position, and a
    stop firing in that window would have tried to sell contracts already spoken
    for. See research/daily_live_reports/2026-08-11.md.

    ``force`` queues every sell regardless of the calendar, for a caller that has
    already established the plan cannot be submitted on this pass -- an
    unreachable governed path. Without it a market-hours exit stays in a plan
    that is never submitted: not sent, not queued, and already dropped from
    managed. That is how Meta lost MSTR's horizon exit at 14:20 ET on
    2026-09-10 during the Postgres outage, leaving 50 shares claimed by nobody.
    """
    if not module:
        return plan
    if force:
        opg_open = False  # nothing reaches the broker this pass, OPG included
    else:
        try:
            from core.calendar import is_market_open_now
            market_open = is_market_open_now(now)
            if market_open:
                return plan
            opg_open = opg_window_is_open(now)
        except Exception:
            return plan  # fail safe: if we can't tell, behave as before (submit)
    import json
    kept, deferred = [], []
    for item in plan:
        sym = item[0]
        side = str(item[1]).strip().lower()
        reason = item[3] if len(item) > 3 else ""
        route = item[4] if len(item) > 4 else "option"
        is_option = route == "option"
        rejectable = side == "sell" and (is_option or not opg_open)
        if rejectable:
            deferred.append({
                "order_symbol": sym, "side": item[1], "qty": item[2], "route": route,
                "limit": (limits or {}).get(sym), "reason": reason, "bar": str(bar),
                # Whether this sell closes the position or only trims it. Recorded
                # here because exit_context membership is the structural signal and
                # it is only available now — by flush time the plan is gone, and
                # pattern-matching the reason string would be guesswork. A governed
                # submitter needs it to record an EXIT rather than an ADJUSTMENT.
                "full_exit": bool(exit_context and sym in exit_context),
                # The pass that decided it, so the flush registers the order
                # against that decision rather than the flush pass.
                "decision_id": current_decision()[0],
            })
            # Keep claiming it until the exit actually fills.
            if new_managed is not None and exit_context and sym in exit_context:
                tkr, st = exit_context[sym]
                if tkr not in new_managed:
                    new_managed[tkr] = st
                    logger.info(
                        "%s: exit for %s (%s) deferred — restoring to managed state so the "
                        "position stays claimed until the pre-open flush", module, tkr, sym)
        else:
            kept.append(item)
    if deferred:
        out = pending_exit_path(module, ledger_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        by_sym = {}
        if out.exists():
            try:
                by_sym = {e["order_symbol"]: e for e in json.loads(out.read_text()).get("entries", [])}
            except Exception:
                by_sym = {}
        for e in deferred:
            by_sym[e["order_symbol"]] = e  # newest wins
        out.write_text(json.dumps({"updated": now_utc_iso(), "entries": list(by_sym.values())},
                                  default=str, indent=1))
        n_opt = sum(1 for e in deferred if e["route"] == "option")
        logger.info("%s: %s — deferred %d exits to next open (%d option, %d equity) -> %s",
                    module, reason, len(deferred), n_opt, len(deferred) - n_opt, out)
        print(f"\n{module}: deferred {len(deferred)} exit(s) to next open "
              f"({n_opt} option, {len(deferred) - n_opt} equity)")
    return kept


def queued_decision_id(rec: dict) -> str | None:
    """The decision that queued this order: its own ``decision_id``, else the run
    id stamped on its signal audit (records queued before 2026-12-01), else None.
    The flush registers the order against it, never against the flush pass."""
    if rec.get("decision_id"):
        return str(rec["decision_id"])
    managed = rec.get("managed") if isinstance(rec.get("managed"), dict) else {}
    for audit in (managed.get("signal_audit"), (managed.get("order_audit") or {}).get("signal_audit")):
        if isinstance(audit, dict) and audit.get("decision_run_id"):
            return str(audit["decision_run_id"])
    return None


def submit_pending_exit_orders(client, module, *, equity_tif_fn, pos_lookup=None,
                               ledger_root: str | None = None,
                               managed: dict | None = None,
                               submit_fn=None, now=None) -> dict:
    """Pre-open flush of queued exits. Skips anything no longer held. Clears the queue.

    Deliberately does NOT re-rank: an exit decision was already made on its own
    bar (take-profit, horizon, dropped_out) and is not conditional on today's
    top-K the way a deferred entry is.

    Every filled exit is written to the realized-PnL ledger, exactly as
    execute_plan does for a same-run exit. This path was missing that call
    entirely: on 2026-08-11 the AMAT260821C00550000 and VSH260821C00035000
    stops both flushed here with broker order ids and neither produced a
    closed_trades.jsonl row, so the day's realized P&L was understated and the
    fills were recorded nowhere. That gap fell precisely on the population the
    stop-overshoot fields exist to measure — a deferred exit sits unpriced from
    the 16:20 ET decision to the 09:35 ET flush, which is the longest a stop can
    travel past its threshold. See research/daily_live_reports/2026-08-11.md.

    `managed` (the module's own managed state) supplies entry_bar / runs_held /
    decision_gain for those rows; without it the row is still written, just with
    those provenance fields null.

    ``submit_fn`` replaces the direct broker call for callers that route through
    the governed path, matching submit_pending_open_entries. A queued exit is
    still an order, so a module that has cut over must not reach the broker
    directly here just because the decision was made on an earlier bar.

    ``now`` (ET) is injectable because the expiry check below is date-relative:
    a test that pins a real historical contract would otherwise pass until that
    contract's expiry and fail every day after, which is a property of the
    calendar rather than of the code under test.
    """
    import json
    out = pending_exit_path(module, ledger_root)
    if not out.exists():
        return {"submitted": [], "skipped": [], "count": 0}
    try:
        entries = json.loads(out.read_text()).get("entries", [])
    except Exception:
        entries = []
    pos_lookup = pos_lookup or {}
    # Current runners always supply their managed state.  Keep old queue files
    # executable for the one-pass, fully-confirmed case by constructing a
    # short-lived owner from the queue record.  An explicit but missing owner is
    # still an error: it means a live runner lost state and must reconcile before
    # it is allowed to sell.
    legacy_managed = managed is None
    if legacy_managed:
        managed = {}
    submitted, skipped = [], []
    if managed is not None:
        recover_pending_exits(ledger_root or DEFAULT_LEDGER_ROOT, module, managed)
    today_et = (now or _now_et()).date()
    for rec in entries:
        sym = rec.get("order_symbol")
        held = pos_lookup.get(sym, {}).get("qty", 0)
        if held <= 0:
            skipped.append({**rec, "skip": "not_held"})
            continue
        tkr = _managed_key_for_symbol(managed, sym)
        if tkr is None and legacy_managed:
            tkr = str(rec.get("owner") or rec.get("ticker") or sym)
            route = rec.get("route", "option")
            managed[tkr] = {
                "route": route,
                "occ" if route == "option" else "symbol": sym,
                "contracts" if route == "option" else "shares": float(held),
                "entry_avg_price": pos_lookup.get(sym, {}).get("avg_entry"),
            }
        if tkr is None:
            skipped.append({**rec, "skip": "submit_failed: missing owner; reconcile first"})
            continue
        st = managed[tkr]
        if isinstance(st.get("exit_pending"), dict):
            oid = st["exit_pending"].get("order_id")
            result, _ = reconcile_pending_exit(client, module=module, ticker=tkr,
                symbol=sym, state=st, bar=rec.get("bar"), held_qty=held, ledger_root=ledger_root)
            if result != "retry":
                if result == "closed":
                    managed.pop(tkr, None)
                submitted.append({**rec, "order_id": oid, "reconciled": result})
                continue
        held = owned_quantity(st, rec.get("route", "option"), held)
        # An expired contract cannot be sold. Terminal like "not_held": retrying
        # it every session forever is noise that buries the queue entries a human
        # actually needs to see. The position, if the broker still reports one,
        # is an expiry/assignment matter and not something an exit order fixes.
        expiry = parse_occ_expiry(sym)
        if expiry is not None and expiry < today_et:
            logger.error(
                "%s pending-exit: %s expired %s and is still queued (%d held) — "
                "dropping the order; settle the position with the broker",
                module, sym, expiry.isoformat(), held,
            )
            skipped.append({**rec, "skip": f"contract_expired:{expiry.isoformat()}"})
            continue
        attempts = int(rec.get("attempts", 0) or 0)
        if attempts >= _PENDING_EXIT_MAX_ATTEMPTS:
            # Still queued and still retried — dropping it would silently strand
            # an open risk decision, which is the failure this queue exists to
            # prevent. But it stops being background noise: after this many
            # sessions the cause is not transient and needs a human.
            logger.error(
                "%s pending-exit: %s has failed %d times (last: %s) — a queued exit "
                "that will not submit needs a human look",
                module, sym, attempts, str(rec.get("last_skip", ""))[:160],
            )
        qty = min(int(rec.get("qty") or 0), int(held))
        if qty <= 0:
            skipped.append({**rec, "skip": "zero_qty"})
            continue
        try:
            # Registered against the pass that queued it, not this flush.
            with decision_scope(queued_decision_id(rec), module=module):
                # Legacy queue entries predate `full_exit`; treat them as full exits.
                # Both readings are only a label on the decision record, and a stop or
                # horizon exit is far and away the common deferred sell.
                full_exit = bool(rec.get("full_exit", True))
                reason = rec.get("reason") or "exit"
                if rec.get("route") == "option":
                    # Options are day-only: this is the first moment since the exit
                    # decision that a two-sided book exists. Price it off the mid via
                    # the shared ladder rather than firing a bare market order.
                    resp = submit_option_exit_with_ladder(client, symbol=sym, qty=qty,
                                                          submit_fn=submit_fn,
                                                          reason=reason, full_exit=full_exit)
                elif submit_fn is not None:
                    resp = submit_fn(symbol=sym, side=rec.get("side", "sell"), qty=qty,
                                     route="equity", limit=None,
                                     reason=reason, full_exit=full_exit)
                else:
                    resp = client.submit_order(symbol=sym, qty=qty, side=rec.get("side", "sell"),
                                               order_type="market", time_in_force=equity_tif_fn())
                tkr = _managed_key_for_symbol(managed, sym)
                if tkr is None:
                    raise ValueError(f"Deferred exit {sym} has no owning state")
                context = {sym: (tkr, managed[tkr])} if full_exit else {}
                track_exit_submission(client, module=module,
                    item=(sym, rec.get("side", "sell"), qty, reason, rec.get("route", "option")),
                    resp=resp, new_managed=managed, exit_context=context,
                    pos_lookup=pos_lookup, bar=rec.get("bar"), ledger_root=ledger_root)
                submitted.append({**rec, "qty": qty, "order_id": resp.get("id", "")})
                print(f"  OK deferred-exit sell {qty} {sym}  id={resp.get('id', '?')}")

        except Exception as exc:  # noqa: BLE001
            skipped.append({**rec, "skip": f"submit_failed: {exc}"})
            print(f"  FAIL deferred-exit sell {qty} {sym}: {exc}")
    # An exit that FAILED to submit is still an open risk decision, so it stays
    # queued for the next flush. Clearing the queue unconditionally is what lost
    # meta_ranker's INDI sell on 2026-08-18: the submit raised on a dead
    # nervous-system Postgres, the queue was wiped, and 1,475 shares stayed in
    # the book with no pending exit and no retry. "not_held" and "zero_qty" ARE
    # terminal — the position is already gone, so there is nothing left to sell.
    retained = []
    for rec in skipped:
        if not str(rec.get("skip", "")).startswith("submit_failed"):
            continue
        kept_rec = {key: value for key, value in rec.items() if key != "skip"}
        kept_rec["last_skip"] = str(rec.get("skip", ""))[:300]
        kept_rec["attempts"] = int(rec.get("attempts", 0) or 0) + 1
        retained.append(kept_rec)
    if retained:
        logger.warning("%s pending-exit: %d exit(s) failed to submit and stay queued: %s",
                       module, len(retained), [r.get("order_symbol") for r in retained])
    out.write_text(json.dumps({"updated": now_utc_iso(), "entries": retained,
                               "last_flush": {"submitted": submitted, "skipped": skipped}},
                              default=str, indent=1))
    return {"submitted": submitted, "skipped": skipped, "count": len(submitted)}


def _managed_key_for_symbol(new_managed: dict | None, sym: str) -> str | None:
    if not isinstance(new_managed, dict) or not new_managed:
        return None
    if sym in new_managed:
        return sym  # equity keyed by ticker
    for tkr, st in new_managed.items():
        if isinstance(st, dict) and sym in (st.get("occ"), st.get("symbol")):
            return tkr  # option keyed by ticker, OCC under 'occ'/'symbol'
    return None


def defer_entries_if_market_closed(module, bar, plan, new_managed, limits, *,
                                   now=None, ledger_root: str | None = None,
                                   force: bool = False,
                                   reason: str = "market closed") -> list:
    """When the US equity market is CLOSED, pull ENTRY orders out of the plan into a
    per-module pending-open queue (they'd be rejected after hours) and prune them
    from new_managed (nothing was placed). Exits stay in the plan. Returns the plan
    to submit now — unchanged when the market is open or `module` is unset.

    ``force`` queues regardless of the calendar, for a caller that has already
    established the orders cannot be submitted on this pass for some other
    reason — an unreachable governed path, say. Queueing is what turns "we
    cannot submit right now" into a retry instead of a lost plan.
    """
    if not module:
        return plan
    if force:
        pass
    else:
        try:
            from core.calendar import is_market_open_now
            if is_market_open_now(now):
                return plan
        except Exception:  # noqa: BLE001
            # Fail closed for entries. "I could not tell whether the market is
            # open" is not "the market is open"; treating it as open fires
            # after-hours entries that will be rejected, and does so silently.
            # Exits keep going below -- an unreadable calendar must never trap a
            # position.
            logger.warning(
                "%s: market calendar unavailable — deferring entries, exits still go",
                module,
            )
    import json
    # The loop below binds `reason` per item, so hold the caller's label here.
    defer_reason = reason
    kept, deferred = [], []
    for item in plan:
        sym = item[0]
        reason = item[3] if len(item) > 3 else ""
        route = item[4] if len(item) > 4 else "option"
        if reason == "entry":
            tkr = _managed_key_for_symbol(new_managed, sym)
            deferred.append({
                "order_symbol": sym, "side": item[1], "qty": item[2], "route": route,
                "limit": (limits or {}).get(sym), "ticker": tkr or sym, "bar": str(bar),
                "managed": (new_managed or {}).get(tkr) if tkr else None,
                "decision_id": current_decision()[0],
            })
            if tkr and new_managed is not None:
                new_managed.pop(tkr, None)  # not placed -> don't track yet
        else:
            kept.append(item)
    if deferred:
        out = pending_open_path(module, ledger_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        by_sym = {}
        if out.exists():
            try:
                by_sym = {e["order_symbol"]: e for e in json.loads(out.read_text()).get("entries", [])}
            except Exception:
                by_sym = {}
        for e in deferred:
            # Dedup on the TICKER, not the contract. Keying on order_symbol let
            # one name accumulate a row per expiry cycle — HTF held both
            # LPTH260821C00015000 (08-14 bar) and LPTH260918C00015000 (08-17
            # bar) at once, two rows expressing the same one idea. The newest
            # decision for a ticker supersedes any older one.
            tkr_e = e.get("ticker")
            if tkr_e:
                for old_sym, old_e in list(by_sym.items()):
                    if old_e.get("ticker") == tkr_e and old_sym != e["order_symbol"]:
                        logger.info(
                            "%s: superseding queued entry %s with newer %s for %s",
                            module, old_sym, e["order_symbol"], tkr_e,
                        )
                        by_sym.pop(old_sym, None)
            by_sym[e["order_symbol"]] = e  # newest wins
        out.write_text(json.dumps({"updated": now_utc_iso(), "entries": list(by_sym.values())},
                                  default=str, indent=1))
        logger.info("%s: %s — deferred %d entries to next open -> %s",
                    module, defer_reason, len(deferred), out)
    return kept


def working_order_symbols(client) -> set[str] | None:
    """Symbols with a live (unfilled) order at the broker, or None if unreadable.

    ``pos_lookup`` only sees FILLED positions, so it cannot see an order that is
    still working. That gap is cross-module: on 2026-08-24 Meta's 09:35 flush
    correctly found PSIG/RZLT/PATH260918C00018000 unheld and vetoed them anyway,
    HTF filled PSIG and RZLT at 09:37 and momentum filled the PATH call at
    09:45, and Meta's queue kept all three — sized identically, because sizing
    is deterministic given a shared target notional. Nothing between the flushes
    would have stopped the account buying the same names twice; only the
    POLICY_VETO did. PLUG x2273 is queued for the same bar in both Meta and HTF
    right now.

    Returns None when the broker cannot be asked. That is deliberately distinct
    from an empty set: the caller must not read "I could not check" as "nothing
    is working". Failure is non-fatal — the pre-existing ``already_held`` check
    still applies — because making a transient orders-endpoint error block every
    deferred entry would trade a rare double-buy for a common silent outage.
    """
    get_orders = getattr(client, "get_orders", None)
    if not callable(get_orders):
        return None
    try:
        orders = get_orders(status="open")
    except Exception as exc:  # noqa: BLE001 - never let this block a flush
        logger.warning("pending-open: could not read open orders (%s) — "
                       "duplicate-order guard is OFF for this flush", exc)
        return None
    if not isinstance(orders, (list, tuple)):
        logger.warning("pending-open: get_orders(status='open') returned %s, not a list — "
                       "duplicate-order guard is OFF for this flush", type(orders).__name__)
        return None
    symbols = set()
    for order in orders:
        try:
            symbol = str(order.get("symbol") or "").strip()
        except AttributeError:
            continue
        if symbol:
            symbols.add(symbol)
    return symbols


def pending_entry_bar_is_stale(bar, *, now=None) -> bool:
    """True when a queued entry's decision bar predates the last trading session.

    A deferred entry gets exactly one pre-open flush. If it is still queued the
    session after that, the 4H bar it was ranked on is two or more sessions old
    and acting on it is trading a stale signal. 2026-08-18 found
    LPTH260821C00015000 still queued from the 08-14 bar — an option expiring that
    same week, re-submitted every morning because a silent submit failure is not
    a terminal skip. Unparseable or missing bars are NOT treated as stale: the
    queue is the only record that a decision is waiting, and a parse bug must not
    silently discard orders.
    """
    try:
        stamp = pd.Timestamp(str(bar))
        if stamp is pd.NaT:
            return False
        bar_date = stamp.date()
    except Exception:  # noqa: BLE001
        return False
    try:
        from core.calendar import prev_trading_day
        today = (now or datetime.now(timezone.utc)).date()
        return bar_date < prev_trading_day(today)
    except Exception:  # noqa: BLE001
        return False


def submit_pending_open_entries(client, module, targets, *, equity_tif_fn,
                                pos_lookup=None, ledger_root: str | None = None,
                                submit_fn=None, max_notional: float | None = None) -> dict:
    """Pre-open flush: submit queued after-close entries that are STILL in the current
    top-K (re-rank) and not already held, as normal day orders. Clears the queue.
    Returns {"submitted": {ticker: managed_dict}, "skipped": [...], "count": n}; never
    raises on an individual order (records it as skipped instead).

    ``submit_fn`` replaces the direct broker call for callers that route through
    the governed path. It receives ``(symbol, side, qty, route, limit)`` and
    returns the broker response. Callers that do not pass one keep the existing
    direct behaviour unchanged, so modules still on the legacy path are not
    affected by another module's cutover.

    ``max_notional``, when given, caps each queued entry at that many dollars at
    its planned price (see ``capped_pending_entry``), so an entry queued under a
    larger size setting is not sent at the old size. None leaves sizes as queued.
    """
    import json
    out = pending_open_path(module, ledger_root)
    if not out.exists():
        return {"submitted": {}, "skipped": [], "count": 0}
    try:
        entries = json.loads(out.read_text()).get("entries", [])
    except Exception:
        entries = []
    tset = set(targets or [])
    pos_lookup = pos_lookup or {}
    submitted, skipped = {}, []
    eligible = []
    attempted = []
    # None means "could not ask", which is not the same as "nothing is working".
    working = working_order_symbols(client)
    for rec in entries:
        tkr, sym = rec.get("ticker"), rec.get("order_symbol")
        if tset and tkr not in tset:
            skipped.append({**rec, "skip": "no_longer_top_k"}); continue
        if pos_lookup.get(sym, {}).get("qty", 0) > 0:
            skipped.append({**rec, "skip": "already_held"}); continue
        if pending_entry_bar_is_stale(rec.get("bar")):
            logger.warning(
                "%s pending-open: EXPIRED %s %s x%s from bar %s — decision is "
                "older than the last session, dropping (attempts=%s, last_skip=%s)",
                module, rec.get("side"), sym, rec.get("qty"), rec.get("bar"),
                rec.get("attempts", 0), rec.get("last_skip", "none"),
            )
            skipped.append({**rec, "skip": "stale_bar"}); continue
        # Checked after staleness on purpose: a decision too old to act on is
        # finished regardless of what is working at the broker, and retaining it
        # as already_working would keep a dead signal alive another session.
        if working is not None and sym in working:
            # Retained, not terminal: the exposure is being established right
            # now, but a working order can still be cancelled unfilled, and the
            # queue is the only record that the decision was made. Tomorrow it
            # either resolves to already_held or ages out on the bar guard.
            logger.warning(
                "%s pending-open: %s %s x%s already has a working order at the "
                "broker — not sending a duplicate (bar %s)",
                module, rec.get("side"), sym, rec.get("qty"), rec.get("bar"),
            )
            skipped.append({**rec, "skip": "already_working"}); continue
        eligible.append(rec)

    readiness_plan = [
        (rec.get("order_symbol"), rec.get("side"), rec.get("qty"), "pending_open", rec.get("route", "option"))
        for rec in eligible
    ]
    # These records carry their ticker explicitly, so the per-ticker gate does not
    # have to infer it from an OCC root.
    _kept, readiness_skipped, readiness_reason = filter_entry_orders_for_readiness(
        readiness_plan,
        symbol_tickers={
            str(rec.get("order_symbol")): str(rec.get("ticker"))
            for rec in eligible
            if rec.get("order_symbol") and rec.get("ticker")
        },
    )
    if readiness_skipped:
        logger.warning(
            "%s pending-open: readiness gate skipped %d entries (%s)",
            module, len(readiness_skipped), readiness_reason,
        )

    for rec in eligible:
        tkr, sym = rec.get("ticker"), rec.get("order_symbol")
        route = rec.get("route", "option")
        if str(sym) in readiness_skipped:
            skipped.append({**rec, "skip": f"readiness:{readiness_reason}"})
            continue
        if max_notional is not None:
            resized = capped_pending_entry(rec, max_notional)
            if resized is None:
                logger.warning(
                    "%s pending-open: %s %s x%s has no planned price to cap at $%.0f — not sent",
                    module, rec.get("side"), sym, rec.get("qty"), max_notional,
                )
                skipped.append({**rec, "skip": "max_notional_unpriced"})
                continue
            if resized["qty"] != rec.get("qty"):
                logger.info(
                    "%s pending-open: %s resized x%s -> x%s to the $%.0f entry size",
                    module, sym, rec.get("qty"), resized["qty"], max_notional,
                )
            rec = resized
        try:
            # Registered against the pass that queued it, not this flush.
            with decision_scope(queued_decision_id(rec), module=module):
                lim = rec.get("limit")
                if submit_fn is not None:
                    # The record's own ticker, not an OCC root guessed downstream.
                    resp = submit_fn(symbol=sym, side=rec["side"], qty=rec["qty"],
                                     route=route, limit=lim, ticker=tkr)
                elif route == "option":
                    resp = client.submit_option_order(symbol=sym, qty=rec["qty"], side=rec["side"],
                              order_type="limit" if lim else "market", time_in_force="day", limit_price=lim)
                else:
                    resp = client.submit_order(symbol=sym, qty=rec["qty"], side=rec["side"],
                              order_type="market", time_in_force=equity_tif_fn())
                logger.info("%s pending-open: submitted %s %s x%s id=%s",
                            module, rec["side"], sym, rec["qty"], (resp or {}).get("id", "?"))
                if tkr and rec.get("managed"):
                    # The same accepted-not-filled bookkeeping as every other entry
                    # path. Without it a flushed entry kept its planned size with no
                    # pending_fill flag, and was never registered: 2026-10-28..11-02
                    # the 09:35/09:37 flushes were the 4H modules' unattributed buys.
                    entry = {tkr: dict(rec["managed"])}
                    mark_entry_unconfirmed(entry, sym, resp, client=client, module=module,
                                           ledger_root=ledger_root)
                    submitted[tkr] = entry[tkr]
                attempted.append((rec, "submitted"))
        except Exception as exc:  # noqa: BLE001
            # A retained entry retries every morning, so a failure that is never
            # logged loops forever invisibly. The deferred-EXIT flush has always
            # printed its failures; this path did not, which is why 2026-08-18
            # could not say why LPTH had been re-queued since 08-14.
            logger.error("%s pending-open: FAILED %s %s x%s: %s",
                         module, rec.get("side"), sym, rec.get("qty"), exc)
            print(f"  FAIL pending-open {rec.get('side')} {rec.get('qty')} {sym}: {exc}")
            skipped.append({**rec, "skip": f"submit_failed:{exc}"})

    # A retained entry is never silently deleted: the queue is the only record
    # that a decision is still waiting. Only entries that were submitted, or
    # that are genuinely finished (the rank they depended on is gone, the
    # position is already held, or the decision bar has aged out), leave the
    # queue.
    terminal_skips = ("no_longer_top_k", "already_held", "stale_bar")
    retained = []
    for rec in skipped:
        if str(rec.get("skip", "")).startswith(terminal_skips):
            continue
        # Carry the reason forward instead of stripping it. Without this the
        # requeued record is indistinguishable from a fresh one and the queue
        # file holds no evidence of why it is still there.
        kept_rec = {key: value for key, value in rec.items() if key != "skip"}
        kept_rec["last_skip"] = str(rec.get("skip", ""))[:300]
        kept_rec["attempts"] = int(rec.get("attempts", 0) or 0) + 1
        retained.append(kept_rec)
    try:
        if retained:
            out.write_text(
                json.dumps(
                    {"updated": now_utc_iso(), "entries": retained},
                    default=str,
                    indent=1,
                )
            )
        else:
            out.unlink()
    except Exception:  # noqa: BLE001 - the flush result still stands
        logger.warning("%s pending-open: could not rewrite the queue", module)
    # The outer flush scope holds the paper reads already made before the
    # attempts. Keep the original decision ID on each queued entry.
    from core.paper_capacity_probe import pending_open_observation
    observations = attempted + [(rec, str(rec["skip"]).split(":", 1)[0]) for rec in skipped]
    for rec, disposition in observations:
        try:
            pending_open_observation(client, root=ledger_root or DEFAULT_LEDGER_ROOT,
                                     module=module, plan=rec, decision_id=queued_decision_id(rec),
                                     disposition=disposition)
        except (OSError, ValueError, TypeError):
            logger.warning("%s pending-open: observation could not be written", module)
    logger.info("%s pending-open flush: submitted=%d skipped=%d", module, len(submitted), len(skipped))
    return {"submitted": submitted, "skipped": skipped, "count": len(submitted)}


def order_plan_audit_record(*, module, bar, mode, submit, targets, plan,
                            signal_audits, order_audits, contract_selection,
                            dropped=None, dispositions=None) -> dict[str, Any]:
    """One order_plan audit row.

    `dispositions` is the map execute_plan fills in — what became of every
    planned symbol. `plan` alone records intent and the ledger records fills;
    the reason a planned entry never became a position lived nowhere until this.
    """
    return {
        "event": "order_plan",
        "module": module,
        "bar": bar,
        "mode": mode,
        "submit": bool(submit),
        "targets": targets,
        "plan": [
            {"symbol": p[0], "side": p[1], "qty": p[2], "reason": p[3],
             "route": p[4] if len(p) > 4 else mode}
            for p in plan
        ],
        "signal_audits": signal_audits or {},
        "order_audits": order_audits or {},
        "contract_selection": contract_selection or {},
        "dropped": dropped or {},
        "planned": [
            {"symbol": p[0], "side": p[1], "qty": p[2], "reason": p[3],
             "route": p[4] if len(p) > 4 else mode,
             "disposition": (dispositions or {}).get(str(p[0]), "submitted")}
            for p in plan
        ],
        "dispositions": dispositions or {},
    }


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
