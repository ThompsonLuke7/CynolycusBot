"""Instrument arms: price every engine trade four ways, from trade prints.

Arms (one contract, or one spread, each):
  letf_call   the user's instrument: a TQQQ call for a long, an SQQQ call for a short; first
              out-of-the-money strike on the ETF's price at the decision; the nearest expiry with
              prints that day (SQQQ lists Friday weeklies only, TQQQ Mon/Wed/Fri).
  qqq_0dte    QQQ same-day option, first out-of-the-money strike (put for a short, call for a long).
  qqq_spread  QQQ same-day vertical from the level to the target: buy the strike nearest the entry
              price, sell the strike nearest the target.
  qqq_next    QQQ next-session expiry, first out-of-the-money strike (slower decay).
Fills: the first print at or after the decision time, within ``max_fill_wait_s``; otherwise the arm
records ``no_fill``. Costs: half the instrument's spread per leg on each side plus the per-contract
fee; the raw prints are stored so costs can be re-applied.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from strategies.level_fade_shadow.config import RuleConfig
from strategies.level_fade_shadow.data import PrintStore
from strategies.level_fade_shadow.engine import EXIT_STYLES, Trade

ARMS = ("letf_call", "qqq_0dte", "qqq_spread", "qqq_next")


def occ(root: str, expiry: date, cp: str, strike: float) -> str:
    return f"{root}{expiry:%y%m%d}{cp}{int(round(strike * 1000)):08d}"


def first_otm(price: float, cp: str, step: float) -> float:
    """Call: smallest grid strike strictly above price. Put: largest strictly below."""
    if cp == "C":
        k = math.floor(price / step + 1e-9) * step + step
    else:
        k = math.ceil(price / step - 1e-9) * step - step
    return round(k, 4)


def nearest(price: float, step: float) -> float:
    return round(round(price / step) * step, 4)


def first_print(prints: pd.DataFrame, at: pd.Timestamp, max_wait_s: int) -> tuple[float, pd.Timestamp] | None:
    """First trade at or after ``at`` and within ``max_wait_s`` (no look-back: a later print is not used early)."""
    if prints.empty:
        return None
    at_utc = at.tz_convert("UTC")
    i = prints["ts"].searchsorted(at_utc, side="left")
    if i >= len(prints):
        return None
    row = prints.iloc[i]
    if (row["ts"] - at_utc).total_seconds() > max_wait_s:
        return None
    return float(row["price"]), row["ts"]


def _trading_days_from(session: date, days: int) -> list[date]:
    from core.calendar.us_market_calendar import is_trading_day
    return [session + timedelta(days=i) for i in range(days + 1) if is_trading_day(session + timedelta(days=i))]


def _has_prints(store: PrintStore, sym: str) -> bool:
    return not store.get(sym).empty


def choose_letf(store: PrintStore, root: str, price: float, session: date) -> str | None:
    for expiry in _trading_days_from(session, 7):
        for step in (0.5, 1.0):
            sym = occ(root, expiry, "C", first_otm(price, "C", step))
            if _has_prints(store, sym):
                return sym
    return None


def arm_contracts(t: Trade, letf_price: float | None, store: PrintStore, cfg: RuleConfig) -> dict[str, list[tuple[str, int]]]:
    """Arm -> legs as (OCC symbol, +1 long / -1 short). An arm whose contract can't be found is absent."""
    from core.calendar.us_market_calendar import next_trading_day
    cp = "P" if t.side == "short" else "C"
    out: dict[str, list[tuple[str, int]]] = {}
    root = cfg.bear_letf if t.side == "short" else cfg.bull_letf
    if letf_price is not None:
        sym = choose_letf(store, root, letf_price, t.session)
        if sym:
            out["letf_call"] = [(sym, +1)]
    sym0 = occ(cfg.symbol, t.session, cp, first_otm(t.entry_qqq, cp, 1.0))
    if _has_prints(store, sym0):
        out["qqq_0dte"] = [(sym0, +1)]
    long_k = nearest(t.entry_qqq, 1.0)
    short_k = nearest(t.target, 1.0)
    if short_k == long_k:
        short_k = long_k - 1.0 if t.side == "short" else long_k + 1.0
    legs = [(occ(cfg.symbol, t.session, cp, long_k), +1), (occ(cfg.symbol, t.session, cp, short_k), -1)]
    if all(_has_prints(store, s) for s, _ in legs):
        out["qqq_spread"] = legs
    symn = occ(cfg.symbol, next_trading_day(t.session), cp, first_otm(t.entry_qqq, cp, 1.0))
    if _has_prints(store, symn):
        out["qqq_next"] = [(symn, +1)]
    return out


def _root(sym: str) -> str:
    return "".join(ch for ch in sym[:6] if ch.isalpha())


def price_arm(legs: list[tuple[str, int]], t: Trade, store: PrintStore, cfg: RuleConfig) -> dict:
    """Entry and both exit styles for one arm. Per-contract dollars, fees included."""
    entry = []
    for sym, sign in legs:
        fp = first_print(store.get(sym), t.decided_at, cfg.max_fill_wait_s)
        if fp is None:
            return {"legs": [s for s, _ in legs], "status": "no_fill_entry"}
        entry.append((sym, sign, fp[0], fp[1]))
    hs = {sym: cfg.half_spread.get(_root(sym), 0.01) for sym, _ in legs}
    n_legs = len(legs)
    debit = sum(sign * (px + sign * hs[sym]) for sym, sign, px, _ in entry)
    out = {"legs": [s for s, _ in legs], "status": "ok",
           "entry_prints": {sym: [px, ts.isoformat()] for sym, _, px, ts in entry},
           "entry_debit": debit, "exits": {}}
    if debit <= 0:
        out["status"] = "bad_debit"
        return out
    cost = debit * 100 + cfg.fee_per_contract * n_legs
    for style in EXIT_STYLES:
        ex = t.exits.get(style)
        if ex is None:
            out["exits"][style] = {"status": "no_exit"}
            continue
        prints = []
        for sym, sign in legs:
            fp = first_print(store.get(sym), ex.decided_at, cfg.max_fill_wait_s)
            prints.append(None if fp is None else (sym, sign, fp[0], fp[1]))
        if any(p is None for p in prints):
            out["exits"][style] = {"status": "no_fill_exit", "reason": ex.reason}
            continue
        credit = max(sum(sign * (px - sign * hs[sym]) for sym, sign, px, _ in prints), 0.0)
        pnl = credit * 100 - cfg.fee_per_contract * n_legs - cost
        out["exits"][style] = {"status": "ok", "reason": ex.reason, "exit_credit": credit,
                               "exit_prints": {sym: [px, ts.isoformat()] for sym, _, px, ts in prints},
                               "pnl_usd": pnl, "ret": pnl / cost,
                               "minutes": (ex.decided_at - t.decided_at).total_seconds() / 60}
    return out


def tracking_corr(prints: pd.DataFrame, underlying_close: pd.Series) -> tuple[float | None, int]:
    """1-minute change correlation of an option's last print with the underlying (sanity check).

    Only consecutive minutes that both have a print are used. Calls on QQQ/TQQQ should be clearly
    positive, puts on QQQ and SQQQ calls clearly negative; near zero means the prints are stale.
    """
    if prints.empty:
        return None, 0
    last = prints.set_index(prints["ts"].dt.tz_convert(underlying_close.index.tz))["price"].resample("1min").last()
    j = pd.concat([last.rename("o"), underlying_close.rename("u")], axis=1).dropna()
    consec = j.index.to_series().diff() == pd.Timedelta(minutes=1)
    d = j.diff()[consec]
    if len(d) < 30 or d["o"].std() == 0 or d["u"].std() == 0:
        return None, len(d)
    return float(np.corrcoef(d["o"], d["u"])[0, 1]), len(d)
