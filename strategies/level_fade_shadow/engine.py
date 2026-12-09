"""Decision engine: fade an armed level, target the next level, stop past the faded level.

Pure function of (regular-session minute bars, per-minute level sets, prior-session ATR, rule).
Every decision is made at a bar's close using only that bar and earlier ones; the level set for a
bar is the one known at its close (``levels.minute_level_sets``).

Rule (levelfade@1, bands are multiples of ATR "A"):
  Arming   a level is spent by a touch (a bar trading within k_touch*A of it) and re-arms once a
           bar closes >= k_rearm*A away. A level first seen in a bar that touches it starts spent.
           So the first touch after price has been away is the tradable one, however slowly price
           grinds toward the level.
  Short    at an armed level L when the previous close was below L - k_touch*A (approach from
           below), the bar's high reached L - k_touch*A, and the close is within k_at_level*A of L
           but not above L + k_touch*A. Long is the mirror image.
           Both sides firing in one bar -> no trade. Several levels on one side -> the nearest.
  Target   the nearest level in the trade's direction at least k_target_min*A beyond the entry
           close (any source, armed or not), within target_max_pct; none -> no trade.
  Stop     L + k_stop*A for a short (L - k_stop*A for a long), hit when a bar trades through it.
  Exits    "target": stop, the target (within k_touch*A), or the time exit.
           "scalp":  stop, scalp_fraction of the way to the target, or the time exit.
           A bar that reaches both the stop and an exit level counts as the stop (conservative).
  Position one at a time; occupancy follows the "target" exit, so both exit styles are scored on
           the same entries (a paired comparison). At most max_trades entries per session.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, time

import pandas as pd

from strategies.level_fade_shadow.config import RuleConfig
from strategies.level_fade_shadow.levels import Level

EXIT_STYLES = ("target", "scalp")


@dataclass
class Exit:
    bar: pd.Timestamp            # bar start of the exit bar; the decision is at its close
    reason: str                  # stop | target | scalp | time | data_end
    qqq_close: float

    @property
    def decided_at(self) -> pd.Timestamp:
        return self.bar + pd.Timedelta(minutes=1)


@dataclass
class Trade:
    session: date
    rule_version: str
    entry_bar: pd.Timestamp
    side: str                    # short | long
    entry_qqq: float
    level: float
    level_sources: list[str]
    target: float
    target_sources: list[str]
    stop: float
    scalp_level: float
    atr: float
    touch_band: float            # k_touch * ATR: the target counts as reached within this distance
    ladder_at: str | None
    exits: dict[str, Exit] = field(default_factory=dict)
    mfe_pts: float = 0.0         # best QQQ move in the trade's favour until the "target" exit
    mae_pts: float = 0.0         # worst move against

    @property
    def decided_at(self) -> pd.Timestamp:
        return self.entry_bar + pd.Timedelta(minutes=1)

    def random_walk_hit_prob(self, style: str) -> float:
        """Gambler's-ruin chance a driftless walk reaches the exit level before the stop.

        The baseline for any "levels hold / price travels to the next level" reading: hit rates
        must be compared with this, not with 50% (see research/es_book_levels_2026-12-06).
        """
        d_stop = abs(self.stop - self.entry_qqq)
        if style == "target":
            d_exit = max(abs(self.target - self.entry_qqq) - self.touch_band, 1e-9)
        else:
            d_exit = max(abs(self.scalp_level - self.entry_qqq), 1e-9)
        return d_stop / (d_stop + d_exit)

    def to_record(self) -> dict:
        rec = asdict(self)
        rec["entry_bar"] = self.entry_bar.isoformat()
        rec["decided_at"] = self.decided_at.isoformat()
        rec["session"] = self.session.isoformat()
        rec["exits"] = {k: {"bar": e.bar.isoformat(), "decided_at": e.decided_at.isoformat(),
                            "reason": e.reason, "qqq_close": e.qqq_close} for k, e in self.exits.items()}
        rec["rw_hit_prob"] = {k: self.random_walk_hit_prob(k) for k in EXIT_STYLES}
        return rec


def _key(lv: Level) -> tuple[str, float]:
    return lv.source, round(lv.price, 2)


def run_session(bars: pd.DataFrame, level_sets: dict[pd.Timestamp, dict], atr: float, cfg: RuleConfig,
                session: date) -> tuple[list[Trade], dict]:
    """Replay one session. ``bars``: regular-session minute bars indexed by bar start (ET)."""
    from core.calendar.us_market_calendar import close_relative_time

    if not atr or atr <= 0:
        raise ValueError(f"{session}: ATR must be positive, got {atr}")
    if bars.empty:
        raise ValueError(f"{session}: no bars")
    A = float(atr)
    touch, at_lv, stop_k, tmin, rearm = (cfg.k_touch * A, cfg.k_at_level * A, cfg.k_stop * A,
                                         cfg.k_target_min * A, cfg.k_rearm * A)
    entry_start = time.fromisoformat(cfg.entry_start)
    entry_end = close_relative_time(time.fromisoformat(cfg.entry_end), session)
    exit_time = close_relative_time(time.fromisoformat(cfg.exit_time), session)

    armed: dict[tuple[str, float], bool] = {}
    trades: list[Trade] = []
    diag = {"bars": len(bars), "dealer_fresh_bars": 0, "signals_conflict": 0, "skipped_no_target": 0,
            "skipped_busy": 0, "skipped_max_trades": 0, "first_dealer_bar": None}
    open_trade: Trade | None = None
    prev_close = None
    rows = list(bars.itertuples())
    for i, b in enumerate(rows):
        ts: pd.Timestamp = b.Index
        info = level_sets.get(ts, {"levels": [], "dealer_fresh": False, "ladder_at": None})
        levels: list[Level] = info["levels"]
        if info["dealer_fresh"]:
            diag["dealer_fresh_bars"] += 1
            diag["first_dealer_bar"] = diag["first_dealer_bar"] or ts.isoformat()

        # 1) manage the open trade on this bar
        if open_trade is not None:
            _update_exits(open_trade, b, ts, exit_time, is_last=(i == len(rows) - 1))
            if "target" in open_trade.exits:
                open_trade = None

        # 2) look for an entry at this bar's close
        if prev_close is not None and entry_start <= ts.time() < entry_end and info["dealer_fresh"]:
            shorts, longs = [], []
            for lv in levels:
                if not armed.get(_key(lv), False):
                    continue
                L = lv.price
                if (prev_close < L - touch and b.high >= L - touch and abs(b.close - L) <= at_lv
                        and b.close <= L + touch):
                    shorts.append(lv)
                if (prev_close > L + touch and b.low <= L + touch and abs(b.close - L) <= at_lv
                        and b.close >= L - touch):
                    longs.append(lv)
            if shorts and longs:
                diag["signals_conflict"] += 1
            elif shorts or longs:
                if open_trade is not None:
                    diag["skipped_busy"] += 1
                elif len(trades) >= cfg.max_trades:
                    diag["skipped_max_trades"] += 1
                else:
                    t = _open(shorts or longs, "short" if shorts else "long", b, ts, levels, A, cfg, session,
                              info["ladder_at"], touch, stop_k, tmin)
                    if t is None:
                        diag["skipped_no_target"] += 1
                    else:
                        trades.append(t)
                        open_trade = t

        # 3) arming, anchored on each level, from this bar's close
        for lv in levels:
            k = _key(lv)
            touched = b.high >= lv.price - touch and b.low <= lv.price + touch
            if k not in armed or touched:
                armed[k] = not touched
            elif abs(b.close - lv.price) >= rearm:
                armed[k] = True
        prev_close = b.close

    if open_trade is not None:      # the session ended before any "target"-style exit
        last = rows[-1]
        for style in EXIT_STYLES:
            open_trade.exits.setdefault(style, Exit(last.Index, "data_end", float(last.close)))
    diag["trades"] = len(trades)
    return trades, diag


def _open(cands: list[Level], side: str, b, ts, levels: list[Level], A: float, cfg: RuleConfig, session: date,
          ladder_at, touch: float, stop_k: float, tmin: float) -> Trade | None:
    L = min(cands, key=lambda lv: abs(b.close - lv.price)).price
    same = sorted({lv.source for lv in levels if abs(lv.price - L) <= cfg.k_at_level * A})
    sign = -1 if side == "short" else 1
    beyond = [lv for lv in levels
              if (lv.price - b.close) * sign >= tmin and abs(lv.price - b.close) <= cfg.target_max_pct * b.close]
    if not beyond:
        return None
    T = min(beyond, key=lambda lv: abs(lv.price - b.close)).price
    t_src = sorted({lv.source for lv in levels if abs(lv.price - T) < 1e-6})
    stop = L - sign * stop_k
    scalp = b.close + sign * abs(T - b.close) * cfg.scalp_fraction
    return Trade(session=session, rule_version=cfg.version, entry_bar=ts, side=side, entry_qqq=float(b.close),
                 level=float(L), level_sources=same, target=float(T), target_sources=t_src, stop=float(stop),
                 scalp_level=float(scalp), atr=A, touch_band=touch, ladder_at=ladder_at)


def _update_exits(t: Trade, b, ts: pd.Timestamp, exit_time: time, is_last: bool) -> None:
    if ts <= t.entry_bar:
        return
    short = t.side == "short"
    fav = (t.entry_qqq - b.low) if short else (b.high - t.entry_qqq)
    adv = (b.high - t.entry_qqq) if short else (t.entry_qqq - b.low)
    if "target" not in t.exits:
        t.mfe_pts, t.mae_pts = max(t.mfe_pts, fav), max(t.mae_pts, adv)
    stop_hit = b.high >= t.stop if short else b.low <= t.stop
    levels = {"target": (t.target + t.touch_band) if short else (t.target - t.touch_band), "scalp": t.scalp_level}
    at_time = (ts + pd.Timedelta(minutes=1)).time() >= exit_time
    for style in EXIT_STYLES:
        if style in t.exits:
            continue
        lvl = levels[style]
        hit = b.low <= lvl if short else b.high >= lvl
        if stop_hit:
            t.exits[style] = Exit(ts, "stop", float(b.close))
        elif hit:
            t.exits[style] = Exit(ts, style, float(b.close))
        elif at_time:
            t.exits[style] = Exit(ts, "time", float(b.close))
        elif is_last:
            t.exits[style] = Exit(ts, "data_end", float(b.close))
