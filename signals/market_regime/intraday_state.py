"""Intraday market state: a 30-minute range/volatility state for SPY and QQQ.

WHY. The daily 7-vote (``regime_vote.py``) is published once a night, so every
intraday decision sees yesterday's close.  E5
(research/regime_experiments_2026-11-24/README.md) measured what an intraday
state is worth and fixed this spec before this module was written:

* refresh every 30 minutes (91-92% of a 5-minute refresh's gain on rest-of-day
  range; a state computed once at 10:00 gets ~40%);
* publish range/volatility, NOT direction (no refresh rate beat a coin flip on
  rest-of-day direction);
* carry scheduled-event flags (the FOMC flag on top of the 30-minute state
  helped on FOMC afternoons; event-triggered refreshes did not).

What it publishes per symbol at each clock (bar close 10:00, 10:30 ... 15:30 ET):

* the E5 session features (gap, return since the open, close vs VWAP,
  opening-range break, range so far / ATR, realised vol so far vs normal,
  VIXY change since the prior close) -- descriptive facts, not forecasts;
* a frozen linear forecast of the REST-OF-DAY range (log of high-low after the
  clock / price), its ratio to a typical rest-of-day range at the same clock,
  and a bucket QUIET / NORMAL / ACTIVE / VOLATILE;
* flags: FOMC day, after the 14:00 statement, half day.

Model. OLS on standardised features, fit once by ``fit`` on 2016..2024 and
checked on 2025 (validation); the coefficients are frozen in
``models/intraday_range_v1.json`` and never refit on 2026, so every 2026
output is out of sample.  Inputs are bar-derived only.  E5's research arm also
used the long-history vote and Yahoo VIX, which have no live source; on 2025
validation, replacing them with 5-day RV and the prior session's range costs
<2% of MSE (SPY 0.1964 vs 0.1954, QQQ 0.1967 vs 0.1968; 2026-11-26).

Bucket edges are round values fixed before any replay was looked at:
ratio < 0.75 QUIET, < 1.33 NORMAL, < 2.0 ACTIVE, else VOLATILE.  The
"typical" denominator is the training median rest-of-day range per SYMBOL and
clock.  Bug fixed after the first 2026 replay (2026-11-26): the first table was
pooled over SPY and QQQ, which read SPY too quiet and QQQ too active.  The
coefficients did not change.

Known limitation (E13, 2026-11-26): in 2026 the frozen model over-forecasts the
rest-of-day range by ~17% on average (mean log residual -0.19; 2025 -0.09;
2016-2024 within +/-0.09).  The ordering still holds (realised ranges rise
monotonically across the buckets), so read the state as a rank, not a level.
Next variant: a causal trailing-residual intercept correction, tested on 2025
before any use.

Time correctness. A clock's features use only bars that CLOSED at or before
the clock.  Every published row carries ``as_of`` (the clock's bar close) and
``available_at`` (when this process actually had it: SIP bars arrive ~15
minutes late).  Half days get features and flags but no forecast: the model
was fit on full sessions only and its clock is wrong after a 13:00 close.

Data. Alpaca SIP 5-minute bars, SPY/QQQ dividend-adjusted (``adjustment="all"``,
matching the research cache), VIXY split-adjusted.  Every feature is a
within-session ratio or a gap to the same-basis prior close, so the
adjustment factor cancels.

    python -m signals.market_regime.intraday_state fit
    python -m signals.market_regime.intraday_state publish        # live, appends today's new clocks
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
import math
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from core.calendar import is_early_close, is_trading_day

from .config import MARKET_REGIME_DIR, REPO_ROOT

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

STATE_VERSION = "intraday-market-state@1"
MODEL_VERSION = "intraday-range-ols@1"
SYMBOLS: tuple[str, ...] = ("SPY", "QQQ")
VOL_PROXY = "VIXY"

RTH_START_MIN = 9 * 60 + 30
RTH_END_MIN = 16 * 60
OPENING_RANGE_END_MIN = 10 * 60
# Bar-close clocks in minutes after midnight ET: 10:00, 10:30 ... 15:30.
CLOCKS: tuple[int, ...] = tuple(range(OPENING_RANGE_END_MIN, 15 * 60 + 31, 30))
FOMC_STATEMENT_MIN = 14 * 60 + 5  # first bar close after the 14:00 statement

SESSION_FEATURES: tuple[str, ...] = (
    "s_gap", "s_ret_open", "s_vwap", "s_or_break", "s_range_atr", "s_rv_ratio", "s_vixy",
)
DAILY_FEATURES: tuple[str, ...] = ("d_log_rv20", "d_log_rv5", "d_prev_range", "d_atr_pct")
MODEL_FEATURES: tuple[str, ...] = (
    DAILY_FEATURES + ("log_mins_left",) + SESSION_FEATURES + ("fomc", "fomc_post14")
)
RANGE_BUCKETS: tuple[tuple[float, str], ...] = (
    (0.75, "QUIET"), (1.33, "NORMAL"), (2.0, "ACTIVE"), (math.inf, "VOLATILE"),
)

INTRADAY_DIR = MARKET_REGIME_DIR / "intraday"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "intraday_range_v1.json"
# SIP bars are served ~15 minutes late on this account; one more minute of margin.
SIP_DELAY = timedelta(minutes=16)
HISTORY_DAYS = 45  # calendar days of 5-minute bars a live run needs (20-session windows + margin)

# Research caches the model was fit on (immutable; see the module docstring).
TRAIN_BARS = {
    "SPY": REPO_ROOT / "Data/research/regime_switch_2026-11-20/bars_5m/SPY.parquet",
    "QQQ": REPO_ROOT / "Data/research/regime_switch_2026-11-20/bars_5m/QQQ.parquet",
    VOL_PROXY: REPO_ROOT / "Data/research/regime_40y/bars_5m/VIXY.parquet",
}

# Scheduled FOMC statement days (14:00 ET).  2016-2021 copied from the E5 research
# script (federalreserve.gov historical pages); 2022+ from the shared economic
# calendar.  Unscheduled actions are not 14:00 events and are excluded.
_FOMC_2016_2021 = (
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15", "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14", "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
)


def fomc_statement_days() -> frozenset[pd.Timestamp]:
    from signals.events.economic_calendar import _FOMC_DATES

    return frozenset(pd.Timestamp(d) for d in (*_FOMC_2016_2021, *_FOMC_DATES))


def range_bucket(ratio: float | None) -> str:
    if ratio is None or not math.isfinite(ratio):
        return "UNKNOWN"
    for edge, label in RANGE_BUCKETS:
        if ratio < edge:
            return label
    return RANGE_BUCKETS[-1][1]


# ---------------------------------------------------------------------------
# Bars and daily context
# ---------------------------------------------------------------------------


def normalize_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """5-minute bars (bar-START timestamps, UTC) -> regular-session rows with
    ``session`` (tz-naive ET date), ``bar_min`` and ``end_min`` (minutes ET)."""
    d = frame.reset_index() if "timestamp" not in frame.columns else frame.copy()
    missing = {"timestamp", "open", "high", "low", "close", "volume", "vwap"} - set(d.columns)
    if missing:
        raise KeyError(f"5-minute bars lack columns: {sorted(missing)}")
    et = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(ET)
    d["session"] = et.dt.normalize().dt.tz_localize(None)
    d["bar_min"] = et.dt.hour * 60 + et.dt.minute
    d["end_min"] = d["bar_min"] + 5
    d = d[(d["bar_min"] >= RTH_START_MIN) & (d["bar_min"] < RTH_END_MIN)]
    d = d.sort_values(["session", "bar_min"]).drop_duplicates(["session", "bar_min"], keep="last")
    return d.reset_index(drop=True)


def daily_context(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-session inputs known at the PRIOR close (every window is shifted one session).

    Definitions follow E5: ATR20 is the mean true range of the last 20 sessions,
    RV is the SD of daily log returns, ``sd5`` is the mean over the last 20
    sessions of each session's SD of 5-minute log returns."""
    day = bars.groupby("session").agg(
        o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"),
        first_bar=("bar_min", "min"), last_bar=("bar_min", "max"), n_bars=("bar_min", "count"),
    )
    prev_c = day["c"].shift(1)
    tr = pd.concat([day["h"] - day["l"], (day["h"] - prev_c).abs(), (day["l"] - prev_c).abs()], axis=1).max(axis=1)
    lr_d = np.log(day["c"]).diff()
    lr5 = np.log(bars["close"]).groupby(bars["session"]).diff()
    ctx = pd.DataFrame(
        {
            "prev_close": prev_c,
            "atr20": tr.rolling(20, min_periods=20).mean().shift(1),
            "rv20": lr_d.rolling(20, min_periods=20).std().shift(1),
            "rv5": lr_d.rolling(5, min_periods=5).std().shift(1),
            "prev_range": ((day["h"] - day["l"]) / day["c"]).shift(1),
            "sd5": lr5.groupby(bars["session"]).std().shift(1).rolling(20, min_periods=20).mean(),
            "first_bar": day["first_bar"],
            "last_bar": day["last_bar"],
            "n_bars": day["n_bars"],
        }
    )
    return ctx


def _full_session(row: pd.Series, *, half_day: bool) -> bool:
    last_start = (13 * 60 if half_day else RTH_END_MIN) - 5
    expected = (last_start + 5 - RTH_START_MIN) // 5
    return bool(row["first_bar"] == RTH_START_MIN and row["last_bar"] == last_start and row["n_bars"] >= expected - 2)


# ---------------------------------------------------------------------------
# Session states
# ---------------------------------------------------------------------------


def session_states(
    symbol: str,
    bars: pd.DataFrame,
    vixy_bars: pd.DataFrame,
    *,
    fomc_days: Iterable[pd.Timestamp],
    sessions: Iterable[pd.Timestamp] | None = None,
    clocks: Iterable[int] = CLOCKS,
    with_targets: bool = False,
    require_full_session: bool = False,
) -> pd.DataFrame:
    """One row per (session, clock) with the features known at that clock.

    ``bars``/``vixy_bars`` come from ``normalize_bars``.  A clock is emitted only
    when the bar CLOSING at it exists.  ``with_targets`` adds the realised
    rest-of-day range (history only; it reads bars after the clock).
    ``require_full_session`` keeps only complete sessions (training)."""
    fomc = set(fomc_days)
    ctx = daily_context(bars)
    vx_ctx = vixy_bars.groupby("session")["close"].last().shift(1)
    vx_by_sess = {k: g.set_index("bar_min")["close"] for k, g in vixy_bars.groupby("session")}
    wanted = None if sessions is None else {pd.Timestamp(s) for s in sessions}
    clock_set = set(int(c) for c in clocks)
    out: list[dict[str, Any]] = []
    for sess, g in bars.groupby("session"):
        if wanted is not None and sess not in wanted:
            continue
        c = ctx.loc[sess]
        half_day = is_early_close(sess.date())
        if require_full_session and (half_day or not _full_session(c, half_day=half_day)):
            continue
        if c["first_bar"] != RTH_START_MIN:
            continue  # no 09:30 bar: gap, return-from-open and VWAP are undefined
        daily_vals = [c["prev_close"], c["atr20"], c["rv20"], c["rv5"], c["prev_range"], c["sd5"]]
        if not all(np.isfinite(v) and v > 0 for v in daily_vals):
            continue
        g = g.sort_values("bar_min")
        open0 = float(g["open"].iloc[0])
        close = g["close"].to_numpy(float)
        hi, lo = g["high"].to_numpy(float), g["low"].to_numpy(float)
        end_min = g["end_min"].to_numpy(int)
        vol = g["volume"].to_numpy(float)
        cum_vol = np.cumsum(vol)
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = np.cumsum(g["vwap"].to_numpy(float) * vol) / cum_vol
        cum_hi, cum_lo = np.maximum.accumulate(hi), np.minimum.accumulate(lo)
        or_mask = end_min <= OPENING_RANGE_END_MIN
        has_or = bool((end_min == OPENING_RANGE_END_MIN).any())
        or_hi = hi[or_mask].max() if has_or else np.nan
        or_lo = lo[or_mask].min() if has_or else np.nan
        lr = np.diff(np.log(close), prepend=math.log(open0))
        rv_so_far = np.sqrt(np.cumsum(lr ** 2) / np.arange(1, len(lr) + 1))
        vxs = vx_by_sess.get(sess)
        vx_at = (
            vxs.reindex(g["bar_min"].to_numpy()).ffill().to_numpy(float)
            if vxs is not None else np.full(len(g), np.nan)
        )
        vx_prev = float(vx_ctx.get(sess, np.nan))
        rev_hi = np.maximum.accumulate(hi[::-1])[::-1]
        rev_lo = np.minimum.accumulate(lo[::-1])[::-1]
        atr, prev_c = float(c["atr20"]), float(c["prev_close"])
        is_fomc = sess in fomc
        close_min = (13 * 60) if half_day else RTH_END_MIN
        for k, t in enumerate(end_min):
            if t not in clock_set or t >= close_min:
                continue
            ck = close[k]
            if ck > or_hi:
                or_break = (ck - or_hi) / atr
            elif ck < or_lo:
                or_break = (ck - or_lo) / atr
            else:
                or_break = 0.0 if has_or else np.nan
            row: dict[str, Any] = {
                "symbol": symbol,
                "session": sess,
                "clock_min": int(t),
                "half_day": bool(half_day),
                "close": ck,
                "atr20": atr,
                "s_gap": math.log(open0 / prev_c),
                "s_ret_open": math.log(ck / open0),
                "s_vwap": math.log(ck / vwap[k]) if np.isfinite(vwap[k]) and vwap[k] > 0 else np.nan,
                "s_or_break": or_break,
                "s_range_atr": (cum_hi[k] - cum_lo[k]) / atr,
                "s_rv_ratio": math.log(rv_so_far[k] / c["sd5"]) if rv_so_far[k] > 0 else np.nan,
                "s_vixy": math.log(vx_at[k] / vx_prev) if np.isfinite(vx_at[k]) and np.isfinite(vx_prev) and vx_prev > 0 else np.nan,
                "d_log_rv20": math.log(c["rv20"]),
                "d_log_rv5": math.log(c["rv5"]),
                "d_prev_range": math.log(c["prev_range"]),
                "d_atr_pct": math.log(atr / prev_c),
                "log_mins_left": math.log(close_min - t),
                "fomc": float(is_fomc),
                "fomc_post14": float(is_fomc and t >= FOMC_STATEMENT_MIN),
            }
            if with_targets:
                row["y_range"] = (
                    math.log(max(rev_hi[k + 1] - rev_lo[k + 1], 1e-6) / ck) if k + 1 < len(g) else np.nan
                )
            out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Frozen range model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RangeModel:
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    # symbol -> clock -> median realised rest-of-day range (training rows only)
    typical_range_by_clock: Mapping[str, Mapping[int, float]]
    meta: Mapping[str, Any]

    def typical(self, symbols: Iterable[str], clocks: Iterable[int]) -> np.ndarray:
        return np.array(
            [self.typical_range_by_clock.get(s, {}).get(int(c), np.nan) for s, c in zip(symbols, clocks)],
            dtype=float,
        )

    def predict_log_range(self, rows: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in rows.columns]
        if missing:
            raise KeyError(f"state rows lack model features: {missing}")
        X = rows[list(self.features)].to_numpy(float)
        z = (X - np.asarray(self.mean)) / np.asarray(self.scale)
        return self.intercept + z @ np.asarray(self.coef)

    def to_json(self) -> dict[str, Any]:
        return {
            "model_version": MODEL_VERSION,
            "features": list(self.features),
            "mean": list(self.mean),
            "scale": list(self.scale),
            "coef": list(self.coef),
            "intercept": self.intercept,
            "typical_range_by_clock": {
                sym: {str(k): v for k, v in table.items()} for sym, table in self.typical_range_by_clock.items()
            },
            "range_buckets": [[e if math.isfinite(e) else "inf", lab] for e, lab in RANGE_BUCKETS],
            "meta": dict(self.meta),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "RangeModel":
        if payload.get("model_version") != MODEL_VERSION:
            raise ValueError(f"model version {payload.get('model_version')!r} != {MODEL_VERSION!r}")
        if tuple(payload["features"]) != MODEL_FEATURES:
            raise ValueError("model features do not match MODEL_FEATURES; refit the model")
        return cls(
            features=tuple(payload["features"]),
            mean=tuple(float(v) for v in payload["mean"]),
            scale=tuple(float(v) for v in payload["scale"]),
            coef=tuple(float(v) for v in payload["coef"]),
            intercept=float(payload["intercept"]),
            typical_range_by_clock={
                sym: {int(k): float(v) for k, v in table.items()}
                for sym, table in payload["typical_range_by_clock"].items()
            },
            meta=dict(payload.get("meta", {})),
        )


def load_model(path: Path = MODEL_PATH) -> RangeModel:
    if not path.exists():
        raise FileNotFoundError(f"intraday range model missing: {path} (run `fit`)")
    return RangeModel.from_json(json.loads(path.read_text()))


def fit_range_model(train_rows: pd.DataFrame, *, meta: Mapping[str, Any]) -> RangeModel:
    """OLS on standardised MODEL_FEATURES; one pooled model for both symbols.
    The scaler and the per-symbol typical-range table use training rows only."""
    rows = train_rows.dropna(subset=list(MODEL_FEATURES) + ["y_range"])
    X = rows[list(MODEL_FEATURES)].to_numpy(float)
    y = rows["y_range"].to_numpy(float)
    mean, scale = X.mean(axis=0), X.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    typical = rows.assign(r=np.exp(rows["y_range"])).groupby(["symbol", "clock_min"])["r"].median()
    return RangeModel(
        features=MODEL_FEATURES,
        mean=tuple(mean.tolist()),
        scale=tuple(scale.tolist()),
        coef=tuple(beta[1:].tolist()),
        intercept=float(beta[0]),
        typical_range_by_clock={
            sym: {int(c): float(v) for c, v in typical.loc[sym].items()}
            for sym in typical.index.get_level_values(0).unique()
        },
        meta={**meta, "train_rows": int(len(rows))},
    )


def apply_model(rows: pd.DataFrame, model: RangeModel) -> pd.DataFrame:
    """Add forecast columns. Half-day rows and rows with a missing feature get none."""
    out = rows.copy()
    ok = ~out["half_day"].astype(bool) & out[list(model.features)].notna().all(axis=1)
    pred = np.full(len(out), np.nan)
    if ok.any():
        pred[ok.to_numpy()] = model.predict_log_range(out.loc[ok])
    typical = model.typical(out["symbol"], out["clock_min"])
    rest = np.exp(pred)
    out["forecast_rest_range_pct"] = 100.0 * rest
    out["forecast_rest_range_atr"] = rest * out["close"].to_numpy(float) / out["atr20"].to_numpy(float)
    out["range_ratio"] = rest / typical
    out["range_state"] = [range_bucket(r) for r in out["range_ratio"]]
    return out


# ---------------------------------------------------------------------------
# Published rows
# ---------------------------------------------------------------------------


def clock_as_of(session: pd.Timestamp, clock_min: int) -> datetime:
    local = datetime.combine(pd.Timestamp(session).date(), datetime.min.time(), tzinfo=ET)
    return (local + timedelta(minutes=int(clock_min))).astimezone(UTC)


def _finite_or_none(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def to_published_rows(states: pd.DataFrame, *, available_at: Callable[[datetime], datetime], feed: str) -> list[dict[str, Any]]:
    """Rows in the on-disk JSONL shape the client reads. ``available_at`` maps a
    clock's as_of to when the row was (or, in a replay, would have been) known."""
    rows: list[dict[str, Any]] = []
    for r in states.to_dict("records"):
        as_of = clock_as_of(r["session"], r["clock_min"])
        issues = []
        if r.get("half_day"):
            issues.append("HALF_DAY_UNMODELED")
        missing = [f for f in MODEL_FEATURES if _finite_or_none(r.get(f)) is None]
        if missing:
            issues.append("MISSING_FEATURES:" + ",".join(missing))
        rows.append(
            {
                "schema_version": STATE_VERSION,
                "model_version": MODEL_VERSION,
                "symbol": r["symbol"],
                "session": pd.Timestamp(r["session"]).date().isoformat(),
                "clock_et": f"{r['clock_min'] // 60:02d}:{r['clock_min'] % 60:02d}",
                "as_of": as_of.isoformat(),
                "available_at": available_at(as_of).isoformat(),
                "feed": feed,
                "range_state": r.get("range_state", "UNKNOWN"),
                "range_ratio": _finite_or_none(r.get("range_ratio")),
                "forecast_rest_range_pct": _finite_or_none(r.get("forecast_rest_range_pct")),
                "forecast_rest_range_atr": _finite_or_none(r.get("forecast_rest_range_atr")),
                "flags": {
                    "fomc_day": bool(r.get("fomc")),
                    "after_fomc_statement": bool(r.get("fomc_post14")),
                    "half_day": bool(r.get("half_day")),
                },
                "features": {f: _finite_or_none(r.get(f)) for f in (*SESSION_FEATURES, *DAILY_FEATURES)},
                "close": _finite_or_none(r.get("close")),
                "atr20": _finite_or_none(r.get("atr20")),
                "direction": None,  # by design: E5 found no predictable direction at any refresh rate
                "quality_issues": issues,
            }
        )
    return rows


def session_file(session: date, root: Path = INTRADAY_DIR) -> Path:
    return root / f"{session:%Y%m%d}.jsonl"


def append_rows(path: Path, rows: list[dict[str, Any]]) -> int:
    """Append rows whose (symbol, clock) is not already in the file. Returns rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                seen.add((rec["symbol"], rec["clock_et"]))
    new = [r for r in rows if (r["symbol"], r["clock_et"]) not in seen]
    if not new:
        return 0
    with path.open("a") as fh:
        for r in new:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return len(new)


# ---------------------------------------------------------------------------
# Live publication
# ---------------------------------------------------------------------------


def _fetch_5m(symbol: str, start: datetime, end: datetime, *, feed: str) -> pd.DataFrame:
    from core.API.Alpaca_API.market_data.fetch_intraday import fetch_intraday

    adjustment = "split" if symbol == VOL_PROXY else "all"
    bars = fetch_intraday(
        ticker=symbol, start=start, end=end, timeframe="5Min", limit=None,
        adjustment=adjustment, feed=feed, skip_delisted=False,
    )
    if bars is None or bars.empty:
        raise RuntimeError(f"no 5-minute {feed} bars for {symbol} {start:%Y-%m-%d}..{end:%Y-%m-%d %H:%M}Z")
    return bars


def publish(
    now: datetime | None = None,
    *,
    feed: str = "SIP",
    root: Path = INTRADAY_DIR,
    fetch: Callable[..., pd.DataFrame] = _fetch_5m,
    model: RangeModel | None = None,
) -> int:
    """Append today's not-yet-published clocks for SPY and QQQ. Returns rows written."""
    now = (now or datetime.now(UTC)).astimezone(UTC)
    session = now.astimezone(ET).date()
    if not is_trading_day(session):
        logger.info("intraday state: %s is not a trading day", session)
        return 0
    end = now - SIP_DELAY if feed.upper() == "SIP" else now
    start = end - timedelta(days=HISTORY_DAYS)
    model = model or load_model()
    vixy = normalize_bars(fetch(VOL_PROXY, start, end, feed=feed))
    rows: list[dict[str, Any]] = []
    for sym in SYMBOLS:
        bars = normalize_bars(fetch(sym, start, end, feed=feed))
        st = session_states(sym, bars, vixy, fomc_days=fomc_statement_days(), sessions=[pd.Timestamp(session)])
        if not st.empty:
            # Alpaca serves forming bars: a clock counts only if its bar had closed by the cutoff.
            closed = [clock_as_of(s, c) <= end for s, c in zip(st["session"], st["clock_min"])]
            st = st[closed]
        if st.empty:
            logger.warning("intraday state: no complete clock for %s on %s yet", sym, session)
            continue
        st = apply_model(st, model)
        # A clock is usable only once its bar is in hand: never before now.
        rows += to_published_rows(st, available_at=lambda _as_of: now, feed=feed)
    written = append_rows(session_file(session, root), rows)
    logger.info("intraday state: %d new rows for %s (%d computed)", written, session, len(rows))
    return written


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def training_rows(train_bars: Mapping[str, Path] = TRAIN_BARS) -> pd.DataFrame:
    vixy = normalize_bars(pd.read_parquet(train_bars[VOL_PROXY]))
    fomc = fomc_statement_days()
    parts = [
        session_states(sym, normalize_bars(pd.read_parquet(train_bars[sym])), vixy,
                       fomc_days=fomc, with_targets=True, require_full_session=True)
        for sym in SYMBOLS
    ]
    return pd.concat(parts, ignore_index=True)


def fit(
    *,
    train_end: str = "2024-12-31",
    validation_year: int = 2025,
    out: Path = MODEL_PATH,
    train_bars: Mapping[str, Path] = TRAIN_BARS,
) -> dict[str, Any]:
    rows = training_rows(train_bars)
    rows = rows.dropna(subset=list(MODEL_FEATURES) + ["y_range"])
    train = rows[rows["session"] <= pd.Timestamp(train_end)]
    val = rows[rows["session"].dt.year == validation_year]
    meta = {
        "fit_at_utc": datetime.now(UTC).isoformat(),
        "train_start": str(train["session"].min().date()),
        "train_end": str(train["session"].max().date()),
        "validation_year": validation_year,
        "symbols": list(SYMBOLS),
        "clocks": list(CLOCKS),
        "sources": {k: {"path": str(v.relative_to(REPO_ROOT)), "sha256": _file_sha256(v)} for k, v in train_bars.items()},
        "note": "frozen; never refit on 2026 so 2026 outputs stay out of sample",
    }
    model = fit_range_model(train, meta=meta)
    report: dict[str, Any] = {}
    for sym in SYMBOLS:
        v = val[val["symbol"] == sym]
        pred = model.predict_log_range(v)
        clock_mean = train[train["symbol"] == sym].groupby("clock_min")["y_range"].mean()
        base = v["clock_min"].map(clock_mean).to_numpy(float)
        mse, mse_clock = float(np.mean((v["y_range"] - pred) ** 2)), float(np.mean((v["y_range"] - base) ** 2))
        report[sym] = {
            "validation_rows": int(len(v)),
            "mse": mse,
            "mse_time_of_day_only": mse_clock,
            "mse_reduction_vs_time_of_day": 1 - mse / mse_clock,
            "corr_pred_actual": float(np.corrcoef(pred, v["y_range"])[0, 1]),
        }
    model = RangeModel(**{**model.__dict__, "meta": {**model.meta, "validation": report}})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model.to_json(), indent=2, sort_keys=True) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit and freeze the rest-of-day range model")
    f.add_argument("--train-end", default="2024-12-31")
    f.add_argument("--validation-year", type=int, default=2025)
    pub = sub.add_parser("publish", help="append today's new clocks (live)")
    pub.add_argument("--feed", default="SIP")
    args = p.parse_args(argv)
    if args.cmd == "fit":
        print(json.dumps(fit(train_end=args.train_end, validation_year=args.validation_year), indent=2))
        return 0
    print(f"rows written: {publish(feed=args.feed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
