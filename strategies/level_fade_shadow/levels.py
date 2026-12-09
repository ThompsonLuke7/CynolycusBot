"""Point-in-time level sets: dealer levels from the archived ladders plus session levels.

Dealer levels: the call wall and put wall come from ``_core_levels_from_ladder``, the function
the live dealer poller uses. Magnets follow the Amethyst page's display rule (strength-ranked |net
GEX| within 3% of spot, see ``rank_magnets``; ``tests`` check parity with
``UI.amethyst_dashboard._rank_levels``). The gamma flip is NOT used: the archive only allows the
strike-sign-change estimate, which jumps between distant strikes minute to minute and is not the
page's repriced zero-gamma level.

Known parity gap: the archive holds the poller's 0-2 DTE ladder with a 4% strike window. The page
defaults to the "daily/week" expiry scope (0DTE only on Fridays, the rest of the week otherwise)
with a 50% window, so walls can differ from what the page showed on some days.

Session levels follow the Amethyst page: the prior session's regular-hours high/low and last-minute
close, and the premarket (04:00-09:30 ET) high/low, all known at the open.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from strategies.dealer_positioning.levels import _core_levels_from_ladder
from strategies.level_fade_shadow.config import RuleConfig

REPO = Path(__file__).resolve().parents[2]
LADDER_ROOT = REPO / "Data" / "dealer_positioning"
ET = "America/New_York"
_STAMP = re.compile(r"gamma_ladder_(\d{8}T\d{6}(?:\.\d+)?)_")


@dataclass(frozen=True)
class Level:
    price: float
    source: str          # call_wall | put_wall | magnet | PDH | PDL | PDC | PMH | PML
    strength: float | None = None


def ladder_index(symbol: str, session: date, root: Path = LADDER_ROOT) -> list[tuple[datetime, Path]]:
    """(UTC write time, path) for every archived ladder written on the session's UTC date (covers RTH)."""
    out = []
    for path in (root / symbol / "snapshots").glob(f"gamma_ladder_{session:%Y%m%d}T*.csv"):
        m = _STAMP.match(path.name)
        if not m:
            continue
        stamp = m.group(1)
        fmt = "%Y%m%dT%H%M%S.%f" if "." in stamp else "%Y%m%dT%H%M%S"
        out.append((datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc), path))
    return sorted(out)


def rank_magnets(rows: pd.DataFrame, spot: float, cfg: RuleConfig) -> list[tuple[float, float]]:
    """(strike, strength) for the Amethyst magnets: |net GEX| relative to the largest strike in the band.

    Same rule as ``UI.amethyst_dashboard._rank_levels``: band = max(3% of spot, distance to the 10th
    nearest strike); keep the top 6 by |net GEX| whose strength is at least 0.25.
    """
    if rows.empty or spot <= 0.0:
        return []
    dist = (rows["strike"].astype(float) - spot).abs()
    ordered = sorted(dist)
    half_width = max(spot * cfg.magnet_band_pct, ordered[min(cfg.magnet_band_min_strikes, len(ordered)) - 1])
    band = rows[dist <= half_width]
    size = band["net_gex"].astype(float).abs()
    top = float(size.max()) if len(size) else 0.0
    if top <= 0.0:
        return []
    ranked = band.assign(mag_size=size).sort_values("mag_size", ascending=False, kind="stable").head(cfg.magnet_max)
    return [(float(r.strike), float(r.mag_size) / top) for r in ranked.itertuples()
            if r.mag_size > 0.0 and r.mag_size / top >= cfg.magnet_min_strength]


def dealer_levels(ladder: pd.DataFrame, cfg: RuleConfig) -> list[Level]:
    spot = float(ladder["spot"].iloc[0])
    core = _core_levels_from_ladder(ladder, spot, 0.90)
    out = []
    if core["call_wall"] is not None and "call_wall" in cfg.level_sources:
        out.append(Level(float(core["call_wall"]), "call_wall"))
    if core["put_wall"] is not None and "put_wall" in cfg.level_sources:
        out.append(Level(float(core["put_wall"]), "put_wall"))
    if "magnet" in cfg.level_sources:
        out += [Level(k, "magnet", s) for k, s in rank_magnets(ladder, spot, cfg)]
    return out


def session_levels(ext_bars: pd.DataFrame, session: date, prev_session: date) -> list[Level]:
    """PDH/PDL/PDC from the prior regular session, PMH/PML from today's 04:00-09:30 ET bars.

    ``ext_bars``: minute bars indexed by bar START in ET, extended hours included.
    """
    idx = ext_bars.index
    prev = ext_bars[(idx.date == prev_session)].between_time("09:30", "15:59")
    pre = ext_bars[(idx.date == session)].between_time("04:00", "09:29")
    if prev.empty:
        raise ValueError(f"no regular-session bars for the prior session {prev_session}")
    out = [Level(float(prev["high"].max()), "PDH"), Level(float(prev["low"].min()), "PDL"),
           Level(float(prev["close"].iloc[-1]), "PDC")]
    if not pre.empty:      # premarket can be empty on a data gap: levels are then simply absent
        out += [Level(float(pre["high"].max()), "PMH"), Level(float(pre["low"].min()), "PML")]
    return out


def minute_level_sets(bar_starts: Iterable[pd.Timestamp], ladders: list[tuple[datetime, Path]],
                      fixed: list[Level], cfg: RuleConfig) -> dict[pd.Timestamp, dict]:
    """For each minute bar: the levels known at its close (bar start + 1 min).

    Dealer levels come from the newest ladder written at or before the close and at most
    ``ladder_max_age_s`` old; without one the minute has ``dealer_fresh=False`` and the engine
    takes no entries (exits still run).
    """
    stamps = [s for s, _ in ladders]
    cache: dict[int, list[Level]] = {}
    out = {}
    for start in bar_starts:
        close_utc = (start + pd.Timedelta(minutes=1)).tz_convert("UTC").to_pydatetime()
        i = bisect_right(stamps, close_utc) - 1
        fresh = i >= 0 and (close_utc - stamps[i]).total_seconds() <= cfg.ladder_max_age_s
        dealer: list[Level] = []
        if fresh:
            if i not in cache:
                cache[i] = dealer_levels(pd.read_csv(ladders[i][1]), cfg)
            dealer = cache[i]
        session_fixed = [lv for lv in fixed if lv.source in cfg.level_sources]
        out[start] = {"levels": dealer + session_fixed, "dealer_fresh": fresh,
                      "ladder_at": stamps[i].isoformat() if i >= 0 else None}
    return out


def to_et_index(df: pd.DataFrame) -> pd.DataFrame:
    """Alpaca bar frame (``timestamp`` column or index) -> OHLC indexed by bar start in ET."""
    if "timestamp" in df.columns:
        df = df.set_index(pd.to_datetime(df["timestamp"], utc=True))
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("bars need a timestamp column or a DatetimeIndex")
    df = df.copy()
    df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(ET)
    return df.sort_index()[["open", "high", "low", "close", "volume"]]

