from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import contextlib
import io
import json
import logging
from pathlib import Path
import re
import time as _time
from typing import Callable, Iterator, Optional
import warnings

import numpy as np
import pandas as pd
import pandas_ta as ta  # registers df.ta accessor
import torch
import xgboost as xgb

from strategies.spy_intraday.Policy.Agent.env import sincos_time_of_day
from strategies.spy_intraday.Policy.Agent.model import ActorCritic
from strategies.spy_intraday.Policy.regime_filter import StickyRegimeConfig, add_sticky_trend_regime
from strategies.spy_intraday.Policy.regime_probability_filter import RegimeProbabilityCalibrator
from strategies.spy_intraday.Features.feature_matrix import (
    DEFAULT_FEATURE_TIMEFRAMES,
    _add_feature_set,
    _add_lstm_features_for_tree,
    _add_vix_suite_to_frame,
    _align_htf_features,
    _load_vix_1m,
)
from strategies.spy_intraday.Features.feature_matrix_regime import (
    AgentFeatureConfig,
    CROSS_ASSET_FEATURE_COLUMNS,
    MARKET_BREADTH_FEATURE_COLUMNS,
    META_INTERACTION_FEATURE_COLUMNS,
    ORDER_FLOW_PROXY_FEATURE_COLUMNS,
    POSITIONING_FEATURE_COLUMNS,
    REGIME_STABILITY_FEATURE_COLUMNS,
    VIX_FEATURE_COLUMNS,
    _add_cross_asset_features,
    _add_intraday_sr_distance_features,
    _add_market_breadth_features,
    _add_meta_interaction_features,
    _add_order_flow_proxy_features,
    _add_pivot_features,
    _add_positioning_features,
    _add_probability_confidence_features,
    _add_regime_stability_features,
    _add_vix_feature_suite,
    _add_volatility_regime_features,
    _compute_prior_day_high,
    _compute_time_features,
    _ensure_vix_feature_cols,
    _load_align_vix_ohlcv,
    _series_from_ta,
)
from strategies.spy_intraday.Features.label_generations import add_trend_phase_labels
from strategies.spy_intraday.Features.multi_timeframe_features import ensure_time_index, resample_ohlcv
from strategies.spy_intraday.Models.competition_ranker import CompetitionSwingRanker


_EMITTED_RUNTIME_WARNINGS: set[str] = set()
_LIVE_VIX_RANGE_CACHE: dict[str, tuple[int, pd.Timestamp | None, pd.Timestamp | None]] = {}


logger = logging.getLogger(__name__)

# UI.live_dashboard's SLOW PHASE timers narrowed the 2026-09 live-loop stall to
# a single phase — `inference.on_15m_close` — which on 2026-09-08 ran 325-506s
# per SPY bar and pushed the daytrader's decisions up to 152 minutes behind the
# tape. Naming the phase is as far as that instrumentation reaches; these
# sub-timers say which part of the phase. Same threshold and the same
# report-only stance: nothing here changes what the agent decides.
INFERENCE_SUBPHASE_WARN_SECONDS = 5.0


@contextmanager
def _timed_subphase(name: str, *, rows: int | None = None):
    started = _time.monotonic()
    try:
        yield
    finally:
        elapsed = _time.monotonic() - started
        if elapsed >= INFERENCE_SUBPHASE_WARN_SECONDS:
            size = "" if rows is None else f" over {rows} rows"
            logger.warning(
                "[live] SLOW SUBPHASE %s took %.1fs%s — this is the part of "
                "inference.on_15m_close that is stalling the loop",
                name, elapsed, size,
            )


def _warn_once(message: str) -> None:
    if message in _EMITTED_RUNTIME_WARNINGS:
        return
    _EMITTED_RUNTIME_WARNINGS.add(message)
    print(message)


def _merge_frame_attrs(target: pd.DataFrame, *sources: pd.DataFrame | None) -> pd.DataFrame:
    for source in sources:
        if not isinstance(source, pd.DataFrame):
            continue
        attrs = getattr(source, "attrs", None)
        if not isinstance(attrs, dict):
            continue
        for key, value in attrs.items():
            target.attrs[key] = value
    return target


def _copy_without_attrs(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.attrs = {}
    return out


def _default_live_vix_parquet_path(target_index: pd.DatetimeIndex | None = None) -> str:
    static_path = Path("Data/raw/vix/vixy_10min.parquet")
    runtime = Path("Data") / "raw" / "vix" / "vixy_10min_live_runtime.parquet"
    if not runtime.exists():
        return str(static_path)
    if target_index is None or len(target_index) == 0:
        return str(runtime)

    def _cached_range(path: Path) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        stat = path.stat()
        cache_key = str(path.resolve())
        cached = _LIVE_VIX_RANGE_CACHE.get(cache_key)
        if cached is None or cached[0] != int(stat.st_mtime_ns):
            ts_df = pd.read_parquet(path, columns=["timestamp"])
            ts = pd.to_datetime(ts_df["timestamp"], utc=True, errors="coerce").dropna()
            ts_min = ts.min() if not ts.empty else None
            ts_max = ts.max() if not ts.empty else None
            cached = (int(stat.st_mtime_ns), ts_min, ts_max)
            _LIVE_VIX_RANGE_CACHE[cache_key] = cached
        return cached[1], cached[2]

    try:
        runtime_min, runtime_max = _cached_range(runtime)
        static_min, static_max = _cached_range(static_path) if static_path.exists() else (None, None)
        target_min = pd.to_datetime(target_index.min(), utc=True, errors="coerce")
        target_max = pd.to_datetime(target_index.max(), utc=True, errors="coerce")
        if pd.isna(target_min) or pd.isna(target_max):
            return str(runtime)
        # Intraday files normally end at the final 15:50 bar, while the
        # resampled target frame can include a 16:00 close bucket.
        target_max_with_grace = target_max - pd.Timedelta(minutes=10)

        def _covers(ts_min: pd.Timestamp | None, ts_max: pd.Timestamp | None) -> bool:
            return (
                ts_min is not None
                and ts_max is not None
                and ts_min <= target_min
                and ts_max >= target_max_with_grace
            )

        def _covers_end(ts_max: pd.Timestamp | None) -> bool:
            return ts_max is not None and ts_max >= target_max_with_grace

        if _covers(static_min, static_max):
            return str(static_path)
        if _covers(runtime_min, runtime_max):
            return str(runtime)
        if _covers_end(runtime_max):
            return str(runtime)
        if _covers_end(static_max):
            return str(static_path)
    except Exception:
        pass
    return str(static_path)


def _default_live_external_parquet_path(
    symbol: str,
    target_index: pd.DatetimeIndex | None = None,
) -> str:
    clean = str(symbol or "").strip().upper()
    slug = clean.lower()
    static_path = Path("Data") / "raw" / slug / f"{slug}_intraday_10min.parquet"
    runtime_path = Path("Data") / "raw" / slug / f"{slug}_10min_live_runtime.parquet"
    if not runtime_path.exists():
        return str(static_path)
    if target_index is None or len(target_index) == 0:
        return str(runtime_path)

    def _read_range(path: Path) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        ts_df = pd.read_parquet(path, columns=["timestamp"])
        ts = pd.to_datetime(ts_df["timestamp"], utc=True, errors="coerce").dropna()
        if ts.empty:
            return None, None
        return ts.min(), ts.max()

    try:
        runtime_min, runtime_max = _read_range(runtime_path)
        static_min, static_max = _read_range(static_path) if static_path.exists() else (None, None)
        target_min = pd.to_datetime(target_index.min(), utc=True, errors="coerce")
        target_max = pd.to_datetime(target_index.max(), utc=True, errors="coerce")
        if pd.isna(target_min) or pd.isna(target_max):
            return str(runtime_path)

        target_max_with_grace = target_max - pd.Timedelta(minutes=10)

        def _covers(ts_min: pd.Timestamp | None, ts_max: pd.Timestamp | None) -> bool:
            return (
                ts_min is not None
                and ts_max is not None
                and ts_min <= target_min
                and ts_max >= target_max_with_grace
            )

        def _covers_end(ts_max: pd.Timestamp | None) -> bool:
            return ts_max is not None and ts_max >= target_max_with_grace

        if _covers(static_min, static_max):
            return str(static_path)
        if _covers(runtime_min, runtime_max):
            return str(runtime_path)
        if _covers_end(runtime_max):
            return str(runtime_path)
        if _covers_end(static_max):
            return str(static_path)
    except Exception:
        pass
    # Prefer runtime over static when range-check fails (e.g. malformed timestamp column)
    return str(runtime_path) if runtime_path.exists() else str(static_path)


def _resolve_device(device: str) -> torch.device:
    dev = (device or "auto").lower()
    if dev in ("auto", "gpu", "cuda"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


@contextlib.contextmanager
def _quiet_feature_ops() -> Iterator[None]:
    """
    Suppress noisy indicator/progress output during live/replay feature builds.
    """
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


def build_15m(
    df_1m: pd.DataFrame,
    *,
    rule: str = "15min",
    label: str = "left",
    closed: str = "left",
    tz: str | None = None,
    assume_tz: str = "UTC",
) -> pd.DataFrame:
    """
    Resample 1-minute OHLCV data into 15-minute bars.

    Defaults match training pipeline settings (label=left, closed=left).
    """
    if df_1m.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    if not isinstance(df_1m.index, pd.DatetimeIndex):
        if "timestamp" not in df_1m.columns:
            raise ValueError("df_1m must have a DatetimeIndex or a 'timestamp' column")
        df_1m = df_1m.copy()
        df_1m["timestamp"] = pd.to_datetime(df_1m["timestamp"], utc=True, errors="coerce")
        df_1m = df_1m.dropna(subset=["timestamp"]).set_index("timestamp")

    if df_1m.index.tz is None:
        df_1m.index = df_1m.index.tz_localize(assume_tz)
    if tz is not None:
        df_1m.index = df_1m.index.tz_convert(tz)

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    df_15 = df_1m.resample(rule, label=label, closed=closed).agg(agg)
    df_15 = df_15.dropna(subset=["open", "high", "low", "close"])
    return df_15


# Where the tree frame's higher-timeframe bins are cut from. The live SPY setup models
# (competition_20260619, swing_support_single) were trained on the 10-minute tree table that
# starts 2020-12-01, so pandas cut its 4h bars from midnight EST: 08:00/12:00 ET in winter,
# 09:00/13:00 in summer (BOP__4h rebuilt on that origin matched the table at corr 0.95-0.997
# in 2021/2023/2025, the summer-time origin 0.40-0.78). Left to pandas, live cut them from
# midnight of the buffer's first day, so a buffer starting in summer time (every December)
# cut them at 07:00/11:00/15:00. 30m/1h/1d bins are the same from either midnight.
TREE_HTF_ORIGIN = pd.Timestamp("2020-12-01", tz="America/New_York")


def build_tree_feature_frame_from_1m(
    df_1m: pd.DataFrame,
    *,
    label_timeframe: str = "15min",
    feature_timeframes: dict[str, str] | None = None,
    include_custom: bool = True,
    include_date_features: bool = True,
    include_htf_date_features: bool = True,
    shift_htf_bars: int = 1,
    resample_label: str = "left",
    resample_closed: str = "left",
    tz: str | None = "America/New_York",
    assume_tz: str = "UTC",
    include_vix_features: bool = True,
    vix_ticker: str = "VIXY",
    vix_parquet_path: str | Path | None = None,
    htf_origin: pd.Timestamp = TREE_HTF_ORIGIN,
) -> pd.DataFrame:
    if df_1m.empty:
        return pd.DataFrame()

    df, vix_1m = _tree_frame_inputs(
        df_1m,
        tz=tz,
        assume_tz=assume_tz,
        include_vix_features=include_vix_features,
        vix_ticker=vix_ticker,
        vix_parquet_path=vix_parquet_path,
    )
    feature_timeframes = feature_timeframes or DEFAULT_FEATURE_TIMEFRAMES
    common = dict(
        vix_1m=vix_1m,
        include_custom=include_custom,
        resample_label=resample_label,
        resample_closed=resample_closed,
        resample_origin=htf_origin,
        tz=tz,
        include_vix_features=include_vix_features,
    )

    with _quiet_feature_ops():
        f15 = _tree_timeframe_features(
            df, label_timeframe,
            include_date_features=include_date_features, include_time_features=True, **common,
        )
        if f15.empty:
            return pd.DataFrame()

        frames = [f15]
        for tf_label, tf_rule in feature_timeframes.items():
            tf_feat = _tree_timeframe_features(
                df, tf_rule,
                include_date_features=include_htf_date_features,
                include_time_features=include_htf_date_features,
                **common,
            )
            if tf_feat.empty:
                continue
            aligned = _align_htf_features(
                tf_feat,
                base_index=f15.index,
                suffix=tf_label,
                shift_bars=shift_htf_bars,
            )
            frames.append(aligned)

    return pd.concat(frames, axis=1)


def _tree_frame_inputs(
    df_1m: pd.DataFrame,
    *,
    tz: str | None,
    assume_tz: str,
    include_vix_features: bool,
    vix_ticker: str = "VIXY",
    vix_parquet_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The 1m buffer on a tz-aware index, and the VIXY minutes chosen for its whole range."""
    df = df_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" not in df.columns:
            raise ValueError("df_1m must have a DatetimeIndex or a 'timestamp' column")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"]).set_index("timestamp")

    df = ensure_time_index(df, tz=tz, assume_tz=assume_tz)

    vix_1m: pd.DataFrame | None = None
    if include_vix_features:
        try:
            if vix_parquet_path is None:
                vix_parquet_path = _default_live_vix_parquet_path(df.index)
            vix_1m = _load_vix_1m(
                vix_ticker=vix_ticker,
                vix_parquet_path=vix_parquet_path,
                tz=tz,
            )
        except Exception:
            vix_1m = None
    return df, vix_1m


def _tree_timeframe_features(
    df: pd.DataFrame,
    rule: str,
    *,
    vix_1m: pd.DataFrame | None,
    include_custom: bool,
    include_date_features: bool,
    include_time_features: bool,
    resample_label: str,
    resample_closed: str,
    resample_origin: pd.Timestamp,
    tz: str | None,
    include_vix_features: bool,
) -> pd.DataFrame:
    """One timeframe's tree features, not yet aligned: indicators, LSTM-derived features and
    the VIXY suite on ``rule`` bars. Empty when the buffer has no bar. Call it inside
    ``_quiet_feature_ops``."""
    bars = resample_ohlcv(df, rule, label=resample_label, closed=resample_closed, origin=resample_origin)
    if bars.empty:
        return bars
    feats = _add_feature_set(
        bars,
        include_custom=include_custom,
        include_date_features=include_date_features,
        verbose=False,
        model="tree",
    )
    feats = _add_lstm_features_for_tree(feats, include_time_features=include_time_features, tz=tz)
    if include_vix_features:
        feats = _add_vix_suite_to_frame(
            feats,
            vix_1m=vix_1m,
            timeframe_rule=rule,
            resample_label=resample_label,
            resample_closed=resample_closed,
            resample_origin=resample_origin,
        )
    return feats


# Warm-up for the 10-minute block, in sessions of 390 one-minute bars. Measured 2026-12-08
# against the full 50,000-minute build: from 20 sessions the newest row matched on every live
# model feature except the window-anchored levels continued below. Higher timeframes are
# computed over the whole buffer (only when one of their bars closes): a tail never matched
# 4h/1d, and it re-anchors their running levels (1.9 s vs 7.7 s for 30m; 2.4 s vs 6.0 s for 1h).
TREE_BASE_TAIL_SESSIONS = 20
_MINUTES_PER_SESSION = 390
# Window-dependent levels, which a later-starting tail shifts by a constant (running sums and
# their averages) or scales by a factor. pandas-ta's VHM divides by statistics.pstdev(volume,
# 610): 610 lands in the mean argument, so it is one number for the whole window. PVI is listed
# but does not move with the window (feature audit 2026-12-09): with overlay off it starts at
# 100 and its kernel reads result[i - i], so it is 100 times a one-bar ratio, and the factor
# fitted for it is 1; PVIe_255 is a slow EMA of that ratio. The live
# competition model uses them on every timeframe; without carrying the cached level forward
# its long probability moved by up to 0.018 against the full build (replay of 2026-12-04/07).
_RUNNING_SUM_COLUMNS = re.compile(r"^(?:OBV|OBVe_\d+|AD|PVT|NVI_\d+)$")
_RUNNING_SCALED_COLUMNS = re.compile(r"^(?:PVI|PVIe_\d+|VHM_\d+(?:_\d+)?)$")
# Cached rows the shift or factor is estimated on (one session: a single row can sit near 0).
_CONTINUE_OVERLAP_ROWS = 39
# Rows before the first unscored row that the setup models see when only new rows are
# scored. The competition ranker builds liquidity zones over a 78-bar look-back (18-bar
# swings, 39-bar volume, 14-bar ATR) inside predict_frame.
SETUP_SCORE_CONTEXT_ROWS = 400


@dataclass
class _HtfCache:
    key: tuple
    shifted: pd.DataFrame
    columns: pd.Index


class IncrementalTreeFrame:
    """The live tree feature frame, kept between decisions instead of rebuilt for each one.

    ``build_tree_feature_frame_from_1m`` over the 50,000-minute live buffer took 40-50s per
    10-minute SPY decision (up to 285s under load on 2026-12-08) to produce one new row. This
    keeps the rows it has and adds only new complete ones:

    * base (10-minute) features are recomputed on every update over a 20-session tail; only
      rows after the newest cached one are kept, with window-dependent levels (running sums,
      PVI, VHM) carried on from the cached rows. Cached rows are never rewritten, the same
      append-only rule as the cached base frame;
    * a higher timeframe's features only change when one of its bars closes (they are
      shifted one bar), so they are recomputed over the whole buffer when a new bar starts,
      or when a recent closed bar or its VIXY bar changed, and are reused until then.

    The first update is a full build through the same helpers as
    ``build_tree_feature_frame_from_1m``; it fixes the columns that later rows are held to.
    Only complete bars are kept (the forming bar is never cached).

    Not reproduced: the 10-minute TOS_STDEVALL fit (pandas-ta fits it over the whole series,
    so its value depends on the window and on the forming bar). Window-dependent levels already
    disagreed with training by up to 53 sd; they carry about 1% of the live models' gain, and
    the spy.py@3 retrain drops the running sums and PVI (VHM: retrain mishap checklist row 38).

    ``scripts/spy_tree_frame_parity.py`` replays decisions against the full build. 2026-12-04 and
    2026-12-07, 78 decisions with 20 checked: every 10-minute, 30m and 1h feature was exact, and
    so were 4h and 1d at each recompute; both live setup models' probabilities equalled the full
    build's at all 20. Update 3.6 s median, 15-19 s at the half-hourly and hourly recomputes,
    against 33 s for the full build.
    """

    def __init__(
        self,
        *,
        label_timeframe: str,
        resample_label: str = "left",
        resample_closed: str = "left",
        tz: str | None = "America/New_York",
        assume_tz: str = "UTC",
        include_vix_features: bool = True,
        feature_timeframes: dict[str, str] | None = None,
        shift_htf_bars: int = 1,
        include_custom: bool = True,
        include_date_features: bool = True,
        include_htf_date_features: bool = True,
        htf_origin: pd.Timestamp = TREE_HTF_ORIGIN,
    ) -> None:
        self._label_timeframe = label_timeframe
        self._htf_origin = htf_origin
        self._resample_label = resample_label
        self._resample_closed = resample_closed
        self._tz = tz
        self._assume_tz = assume_tz
        self._include_vix_features = include_vix_features
        self._feature_timeframes = dict(feature_timeframes or DEFAULT_FEATURE_TIMEFRAMES)
        self._shift_htf_bars = shift_htf_bars
        self._include_custom = include_custom
        self._include_date_features = include_date_features
        self._include_htf_date_features = include_htf_date_features
        self._frame: pd.DataFrame | None = None
        self._columns: pd.Index | None = None
        self._htf: dict[str, _HtfCache] = {}
        self.full_builds = 0
        self.htf_recomputes: dict[str, int] = {}

    def update(self, df_1m: pd.DataFrame) -> pd.DataFrame:
        """The tree frame for this buffer, complete bars only."""
        if df_1m.empty:
            return pd.DataFrame()
        df, vix_1m = _tree_frame_inputs(
            df_1m, tz=self._tz, assume_tz=self._assume_tz,
            include_vix_features=self._include_vix_features,
        )
        if df.empty:
            return pd.DataFrame()
        if self._frame is None or self._frame.empty or df.index.max() < self._frame.index.max():
            return self._full_build(df, vix_1m)
        try:
            return self._append(df, vix_1m)
        except Exception as exc:
            logger.warning(
                "[live] incremental tree frame update failed (%s); rebuilding from the whole buffer",
                exc, exc_info=True,
            )
            return self._full_build(df, vix_1m)

    def _features(self, df: pd.DataFrame, rule: str, vix_1m: pd.DataFrame | None, *,
                  base: bool) -> pd.DataFrame:
        dates = self._include_date_features if base else self._include_htf_date_features
        return _tree_timeframe_features(
            df, rule,
            vix_1m=vix_1m,
            include_custom=self._include_custom,
            include_date_features=dates,
            include_time_features=True if base else dates,
            resample_label=self._resample_label,
            resample_closed=self._resample_closed,
            resample_origin=self._htf_origin,
            tz=self._tz,
            include_vix_features=self._include_vix_features,
        )

    def _shifted(self, feats: pd.DataFrame, tf_label: str) -> pd.DataFrame:
        # `_align_htf_features` before its reindex onto the base rows.
        out = feats.add_suffix(f"__{tf_label}")
        return out.shift(self._shift_htf_bars) if self._shift_htf_bars else out

    def _htf_key(self, df: pd.DataFrame, vix_1m: pd.DataFrame | None, rule: str) -> tuple:
        """The newest bar's start, the two closed bars before it, and the VIXY minutes they span.

        Resampled over the whole buffer from the same origin as the features. Before the origin
        was fixed (TREE_HTF_ORIGIN), pandas cut the bins from midnight of the data's first day,
        and a five-session slice cut 4h bins an hour away from the whole buffer's (replay
        2026-12-08: the slice missed the 11:00 and 15:00 closes)."""
        bars = resample_ohlcv(df, rule, label=self._resample_label, closed=self._resample_closed,
                              origin=self._htf_origin)
        if bars.empty:
            return ()
        newest = bars.index[-1]
        key: tuple = (newest, bars.iloc[-3:-1].to_numpy(dtype=float).tobytes())
        if vix_1m is not None and not vix_1m.empty:
            since = bars.index[max(0, len(bars) - 3)]
            vix_recent = vix_1m.loc[(vix_1m.index >= since) & (vix_1m.index < newest)]
            cols = [c for c in ("open", "high", "low", "close") if c in vix_recent.columns]
            key += (vix_recent[cols].to_numpy(dtype=float).tobytes(),)
        return key

    @staticmethod
    def _continue_running_levels(cached: pd.DataFrame, overlap: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
        """Re-anchor window-dependent levels in ``fresh`` on the rows the cache and the tail
        share (``cached`` and ``overlap``: the same timestamps from each)."""
        out = fresh
        for col in fresh.columns:
            additive = bool(_RUNNING_SUM_COLUMNS.match(col))
            if not (additive or _RUNNING_SCALED_COLUMNS.match(col)):
                continue
            if col not in cached.columns or col not in overlap.columns:
                continue
            a = pd.to_numeric(cached[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(overlap[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(a) & np.isfinite(b)
            if not ok.any():
                continue
            a, b = a[ok], b[ok]
            values = pd.to_numeric(fresh[col], errors="coerce")
            if additive:
                shifted = values + float(np.mean(a - b))
            else:
                denom = float(np.dot(b, b))
                if denom <= 0.0:
                    continue
                shifted = values * (float(np.dot(a, b)) / denom)
            if out is fresh:
                out = fresh.copy()
            out[col] = shifted
        return out

    def _trim(self, frame: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        # A full build starts at the buffer's first bar; keep the cache the same length.
        start = pd.Timestamp(df.index.min()).floor(self._label_timeframe)
        return frame.loc[frame.index >= start]

    def _full_build(self, df: pd.DataFrame, vix_1m: pd.DataFrame | None) -> pd.DataFrame:
        self.full_builds += 1
        with _quiet_feature_ops():
            base = self._features(df, self._label_timeframe, vix_1m, base=True)
            if base.empty:
                self._frame = None
                return pd.DataFrame()
            frames = [base]
            htf: dict[str, _HtfCache] = {}
            for tf_label, tf_rule in self._feature_timeframes.items():
                feats = self._features(df, tf_rule, vix_1m, base=False)
                if feats.empty:
                    continue
                aligned = _align_htf_features(
                    feats, base_index=base.index, suffix=tf_label, shift_bars=self._shift_htf_bars,
                )
                htf[tf_label] = _HtfCache(
                    key=self._htf_key(df, vix_1m, tf_rule),
                    shifted=self._shifted(feats, tf_label),
                    columns=aligned.columns,
                )
                frames.append(aligned)
        full = pd.concat(frames, axis=1)
        # The setup frame keeps the last of any duplicated column; so does the cache.
        full = full.loc[:, ~full.columns.duplicated(keep="last")]
        self._htf = htf
        self._columns = full.columns
        self._frame = complete_rows_only(full, last_minute=df.index.max(), rule=self._label_timeframe)
        return self._frame

    def _append(self, df: pd.DataFrame, vix_1m: pd.DataFrame | None) -> pd.DataFrame:
        frame = self._frame
        cached_max = frame.index.max()
        last_minute = df.index.max()
        after = df.loc[df.index > cached_max]
        new_bars = resample_ohlcv(
            after, self._label_timeframe, label=self._resample_label, closed=self._resample_closed,
            origin=self._htf_origin,
        ) if not after.empty else after
        new_bars = complete_rows_only(
            new_bars.loc[new_bars.index > cached_max], last_minute=last_minute, rule=self._label_timeframe,
        ) if not new_bars.empty else new_bars
        if new_bars.empty:
            self._frame = self._trim(frame, df)
            return self._frame

        start = max(0, int(df.index.searchsorted(cached_max)) - TREE_BASE_TAIL_SESSIONS * _MINUTES_PER_SESSION)
        with _quiet_feature_ops():
            base = self._features(df.iloc[start:], self._label_timeframe, vix_1m, base=True)
        fresh = complete_rows_only(
            base.loc[base.index > cached_max], last_minute=last_minute, rule=self._label_timeframe,
        )
        if fresh.empty:
            self._frame = self._trim(frame, df)
            return self._frame
        shared = frame.index[frame.index <= cached_max].intersection(base.index)[-_CONTINUE_OVERLAP_ROWS:]
        if len(shared):
            fresh = self._continue_running_levels(frame.loc[shared], base.loc[shared], fresh)

        parts = [fresh]
        for tf_label, tf_rule in self._feature_timeframes.items():
            cache = self._htf.get(tf_label)
            if cache is None:
                continue
            key = self._htf_key(df, vix_1m, tf_rule)
            if key != cache.key:
                with _quiet_feature_ops():
                    feats = self._features(df, tf_rule, vix_1m, base=False)
                cache.shifted = self._shifted(feats, tf_label)
                cache.key = key
                self.htf_recomputes[tf_label] = self.htf_recomputes.get(tf_label, 0) + 1
            parts.append(
                cache.shifted.reindex(fresh.index, method="ffill").reindex(columns=cache.columns)
            )
        fresh = pd.concat(parts, axis=1)
        fresh = fresh.loc[:, ~fresh.columns.duplicated(keep="last")]
        if not fresh.columns.equals(self._columns):
            missing = self._columns.difference(fresh.columns)
            extra = fresh.columns.difference(self._columns)
            _warn_once(
                "[live] incremental tree frame: new rows have "
                f"{len(missing)} fewer and {len(extra)} extra columns than the first build; "
                "holding them to the first build's columns"
            )
            fresh = fresh.reindex(columns=self._columns)
        fresh = continue_origin_relative_columns(frame, fresh)
        self._frame = self._trim(pd.concat([frame, fresh], axis=0), df)
        return self._frame


def build_agent_feature_frame_from_15m(
    df_15m: pd.DataFrame,
    *,
    include_pivot_probs: bool = True,
    include_tb_probs: bool = True,
    include_vix_features: bool = True,
    tz: str | None = "America/New_York",
    assume_tz: str = "UTC",
    session_open: str = "09:30",
    session_close: str = "16:00",
    fill_missing_prob: float = 0.0,
    include_state_placeholders: bool = True,
) -> pd.DataFrame:
    if df_15m.empty:
        return df_15m.copy()

    df = df_15m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" not in df.columns:
            raise ValueError("df_15m must have a DatetimeIndex or a 'timestamp' column")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"]).set_index("timestamp")

    if df.index.tz is None:
        df.index = df.index.tz_localize(assume_tz)
    if tz is not None:
        df.index = df.index.tz_convert(tz)

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    if include_pivot_probs:
        if "p_pivot_long" not in df.columns:
            df["p_pivot_long"] = float(fill_missing_prob)
        if "p_pivot_short" not in df.columns:
            df["p_pivot_short"] = float(fill_missing_prob)
        df = _add_pivot_features(df, "p_pivot_long")
        df = _add_pivot_features(df, "p_pivot_short")

    if include_tb_probs:
        if "p_tb_long" not in df.columns:
            df["p_tb_long"] = float(fill_missing_prob)
        if "p_tb_short" not in df.columns:
            df["p_tb_short"] = float(fill_missing_prob)
        df = _add_pivot_features(df, "p_tb_long")
        df = _add_pivot_features(df, "p_tb_short")
    df = _add_probability_confidence_features(df)

    def _quiet_ta(fn, *args, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return fn(*args, **kwargs)

    (
        sin_time,
        cos_time,
        minutes_since_open,
        minutes_to_close,
        day_of_week_sin,
        day_of_week_cos,
    ) = _compute_time_features(
        df.index, tz=tz, session_open=session_open, session_close=session_close
    )
    df["sin_time_of_day"] = sin_time
    df["cos_time_of_day"] = cos_time
    df["minutes_since_open"] = minutes_since_open
    df["minutes_to_close"] = minutes_to_close
    df["day_of_week_sin"] = day_of_week_sin
    df["day_of_week_cos"] = day_of_week_cos

    atr = _series_from_ta(_quiet_ta(df.ta.atr, length=14, append=False))
    df["atr_pct"] = atr / df["close"].replace(0, np.nan)

    vwap = _series_from_ta(_quiet_ta(df.ta.vwap, append=False, anchor="D"))
    df["dist_to_vwap"] = (df["close"] - vwap) / df["close"].replace(0, np.nan)

    pdh = _compute_prior_day_high(df)
    df["dist_to_pdh"] = df["close"] - pdh
    df = _add_intraday_sr_distance_features(
        df,
        atr=atr,
        tz=tz,
        session_open=session_open,
        open_range_minutes=30,
    )

    adx_df = _quiet_ta(df.ta.adx, length=14, append=False)
    df["trend_strength"] = _series_from_ta(adx_df, prefix="ADX")

    df["timestamp"] = df.index
    df["day_id"] = pd.Series(df.index.normalize()).factorize()[0]

    close = df["close"].replace(0, np.nan).astype(float)
    for lag in (1, 2, 4, 8, 16):
        df[f"ret_{lag}"] = close.pct_change(lag)
    df = _add_volatility_regime_features(df)

    external_cfg = AgentFeatureConfig(
        dataset_name="live",
        tz=tz,
        session_open=session_open,
        session_close=session_close,
        include_vix_features=include_vix_features,
        vix_parquet_path=_default_live_vix_parquet_path(df.index),
        vix_fetch_if_missing=False,
        vix_refetch_if_low_coverage=False,
        vix_warn_on_missing=True,
        external_warn_on_missing=True,
        # Use 24h max_lag so yesterday's close can fill forward to today's open bars.
        # The runtime parquets are updated live, so the gap closes as bars arrive;
        # overnight the previous session's close is an acceptable regime proxy.
        external_max_lag="24h",
        external_ffill_limit=None,
        qqq_parquet_path=_default_live_external_parquet_path("QQQ", df.index),
        iwm_parquet_path=_default_live_external_parquet_path("IWM", df.index),
        tlt_parquet_path=_default_live_external_parquet_path("TLT", df.index),
        dxy_ticker="UUP",
        dxy_parquet_path=_default_live_external_parquet_path("UUP", df.index),
    )
    df = _add_cross_asset_features(df, cfg=external_cfg)
    df = _add_market_breadth_features(df, cfg=external_cfg)
    df = _add_order_flow_proxy_features(df)
    df = _add_regime_stability_features(df)
    df = _add_positioning_features(df, tz=tz)

    if include_vix_features:
        try:
            vix_ohlcv = _load_align_vix_ohlcv(cfg=external_cfg, target_index=df.index)
            df = _add_vix_feature_suite(df, vix_ohlcv=vix_ohlcv)
            coverage = float(vix_ohlcv["close"].notna().mean()) if "close" in vix_ohlcv.columns else float("nan")
            df.attrs["vix_feature_status"] = {
                "enabled": True,
                "status": "ok",
                "coverage_ratio": coverage if np.isfinite(coverage) else None,
                "source_rows": int(len(vix_ohlcv)),
                "source_path": str(external_cfg.vix_parquet_path),
            }
        except Exception as exc:
            _warn_once(f"[live] VIX feature alignment failed; filling VIX features with NaNs: {exc}")
            df = _ensure_vix_feature_cols(df)
            df.attrs["vix_feature_status"] = {
                "enabled": True,
                "status": "missing",
                "coverage_ratio": 0.0,
                "error": str(exc),
                "source_path": str(external_cfg.vix_parquet_path),
            }
    else:
        df = _ensure_vix_feature_cols(df)
        df.attrs["vix_feature_status"] = {
            "enabled": False,
            "status": "disabled",
            "coverage_ratio": None,
        }

    df = _add_meta_interaction_features(df)

    if include_state_placeholders:
        df["current_position"] = 0.0
        df["time_in_position"] = 0.0
        df["bars_since_last_trade"] = 0.0
        df["unrealized_pnl"] = 0.0
        df["realized_pnl_today"] = 0.0

    cols = [
        "timestamp",
        "day_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "sin_time_of_day",
        "cos_time_of_day",
        "minutes_since_open",
        "day_of_week_sin",
        "day_of_week_cos",
        "atr_pct",
        "dist_to_vwap",
        "dist_to_pdh",
        "dist_to_day_high_so_far_atr",
        "dist_to_day_low_so_far_atr",
        "dist_to_or_high_30m_atr",
        "dist_to_or_low_30m_atr",
        "trend_strength",
        "ret_1",
        "ret_2",
        "ret_4",
        "ret_8",
        "ret_16",
        "atr_pct_z_64",
        "atr_pct_rank_64",
        "realized_vol_4",
        "realized_vol_16",
        "realized_vol_32",
        "range_regime_8_32",
        "range_expansion_32",
    ]
    cols.extend([col for col in MARKET_BREADTH_FEATURE_COLUMNS if col in df.columns])
    cols.extend([col for col in CROSS_ASSET_FEATURE_COLUMNS if col in df.columns])
    cols.extend([col for col in ORDER_FLOW_PROXY_FEATURE_COLUMNS if col in df.columns])
    cols.extend([col for col in REGIME_STABILITY_FEATURE_COLUMNS if col in df.columns])
    cols.extend([col for col in POSITIONING_FEATURE_COLUMNS if col in df.columns])
    if include_pivot_probs:
        cols.extend(
            [
                "p_pivot_long",
                "p_pivot_long_lag1",
                "p_pivot_long_lag2",
                "p_pivot_long_max_last_4",
                "p_pivot_long_delta_1",
                "p_pivot_short",
                "p_pivot_short_lag1",
                "p_pivot_short_lag2",
                "p_pivot_short_max_last_4",
                "p_pivot_short_delta_1",
                "pivot_edge",
                "pivot_edge_abs",
            ]
        )
    if include_tb_probs:
        cols.extend(
            [
                "p_tb_long",
                "p_tb_long_lag1",
                "p_tb_long_lag2",
                "p_tb_long_max_last_4",
                "p_tb_long_delta_1",
                "p_tb_short",
                "p_tb_short_lag1",
                "p_tb_short_lag2",
                "p_tb_short_max_last_4",
                "p_tb_short_delta_1",
                "tb_edge",
                "tb_edge_abs",
            ]
        )
    if include_pivot_probs and include_tb_probs:
        cols.extend(["edge_disagreement_abs", "edge_sign_disagreement"])
    if include_vix_features:
        cols.extend(VIX_FEATURE_COLUMNS)
    cols.extend([col for col in META_INTERACTION_FEATURE_COLUMNS if col in df.columns])

    if include_state_placeholders:
        cols.extend(
            [
                "current_position",
                "time_in_position",
                "bars_since_last_trade",
                "unrealized_pnl",
                "realized_pnl_today",
            ]
        )

    cols = [c for c in cols if c in df.columns]
    return df[cols].copy()


_PROB_DERIVATIVE_BASES = ("p_pivot_long", "p_pivot_short", "p_tb_long", "p_tb_short")


def recompute_prob_derivatives(
    frame: pd.DataFrame, *, bases: tuple[str, ...] = _PROB_DERIVATIVE_BASES
) -> pd.DataFrame:
    """Rebuild the lag/rolling/delta family from the frame's own history.

    `_add_pivot_features` (strategies/spy_intraday/Features/feature_matrix_regime.py)
    derives four columns per probability, each reading at most three rows back:
    `_lag1` = shift(1), `_lag2` = shift(2), `_max_last_4` = rolling(4).max(),
    `_delta_1` = diff(1).

    A tail recomputed over a warm-up window brings its own recomputed
    predecessors, so those four drifted up to 0.06 from the full-history values
    even at a 160-day window (2026-09-12 measurement) while the base probability
    itself matched to ~1e-5. They are live model inputs -- `p_pivot_long_lag1`,
    `_delta_1` and friends are in the entry and exit feature lists. Rebuilt
    against the cached rows, which were computed over full history, they are
    exact. Only existing columns are rewritten, so a frame built without TB or
    pivot probabilities never gains columns here.
    """
    out = frame
    for base in bases:
        if base not in frame.columns:
            continue
        series = pd.to_numeric(frame[base], errors="coerce")
        derived = {
            f"{base}_lag1": series.shift(1),
            f"{base}_lag2": series.shift(2),
            f"{base}_max_last_4": series.rolling(4, min_periods=1).max(),
            f"{base}_delta_1": series - series.shift(1),
        }
        for column, values in derived.items():
            if column not in frame.columns:
                continue
            if out is frame:
                out = frame.copy()
            out[column] = values
    return out


def complete_rows_only(frame: pd.DataFrame, *, last_minute: pd.Timestamp, rule: str) -> pd.DataFrame:
    """Rows of a left-labelled ``rule`` bar frame whose last 1m bar has arrived.

    ``last_minute`` is the newest 1m bar's start. A bar at T is complete once a minute at
    or after T + rule - 1min exists: its own last minute, or any later minute when the
    feed skipped it. The session's final flush (on the 15:59 minute) therefore counts."""
    if frame.empty or last_minute is None or pd.isna(last_minute):
        return frame
    span = pd.Timedelta(rule) - pd.Timedelta(minutes=1)
    idx = pd.DatetimeIndex(frame.index)
    last = pd.Timestamp(last_minute)
    if idx.tz is not None and last.tzinfo is not None:
        last = last.tz_convert(idx.tz)
    return frame.loc[idx + span <= last]


def continue_origin_relative_columns(cached: pd.DataFrame, appended: pd.DataFrame) -> pd.DataFrame:
    """Renumber `appended`'s origin-relative columns to continue `cached`.

    `day_id` is `factorize(session dates)`, so it counts from the start of
    whichever window computed it. A tail recomputed over a short warm-up window
    therefore restarts it at 0, and a naive merge yields a column that runs
    ... 1446, 1447, 0, 1, 2. It is a live model input -- it appears in the entry
    (97 features), exit (104) and swing-setup selected-feature lists -- so that
    discontinuity is a feature bug, not cosmetics.

    A tail that continues the session `cached` ended in keeps that session's id;
    each later session takes the next one.
    """
    if cached.empty or appended.empty:
        return appended
    if "day_id" not in cached.columns or "day_id" not in appended.columns:
        return appended
    base = pd.to_numeric(cached["day_id"], errors="coerce").max()
    if not np.isfinite(base):
        return appended
    out = appended.copy()
    days = pd.DatetimeIndex(out.index).normalize()
    unique_days = pd.Index(days.unique())
    same_session = bool(unique_days[0] == pd.DatetimeIndex(cached.index).normalize()[-1])
    first = 0 if same_session else 1
    mapping = {day: float(base) + first + offset for offset, day in enumerate(unique_days)}
    out["day_id"] = pd.Series(days, index=out.index).map(mapping)
    return out


def build_meta_feature_frame_from_1m(
    df_1m: pd.DataFrame,
    *,
    rule: str = "10min",
    label: str = "left",
    closed: str = "left",
    tz: str | None = "America/New_York",
    assume_tz: str = "UTC",
    include_pivot_probs: bool = True,
    include_tb_probs: bool = True,
    include_vix_features: bool = True,
    fill_missing_prob: float = 0.0,
    session_open: str = "09:30",
    session_close: str = "16:00",
    ga_predictor: LiveGAXGBPredictor | None = None,
    ga_probs_frame: pd.DataFrame | None = None,
    ga_probs_mode: str = "xgb",
    x_tree: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``x_tree`` is an already-built tree feature frame for this same ``df_1m``.

    The swing-setup path builds an identical frame from the same input with the
    same arguments, and on 2026-09-10 each build cost 49.5s over a 50,000-row
    buffer. Passing it in here is exact -- same function, same inputs -- and
    halves the per-bar cost. Omit it and the frame is built as before.
    """
    prob_cols = ("p_pivot_long", "p_pivot_short", "p_tb_long", "p_tb_short")
    df_tf = build_15m(
        df_1m,
        rule=rule,
        label=label,
        closed=closed,
        tz=tz,
        assume_tz=assume_tz,
    )
    if df_tf.empty:
        return df_tf
    prob_sources = pd.DataFrame(index=df_tf.index)

    if ga_predictor is not None:
        try:
            if x_tree is None:
                x_tree = build_tree_feature_frame_from_1m(
                    df_1m,
                    label_timeframe=rule,
                    resample_label=label,
                    resample_closed=closed,
                    tz=tz,
                    assume_tz=assume_tz,
                )
            if not x_tree.empty:
                probs_df = ga_predictor.predict_frame(x_tree)
                for col in probs_df.columns:
                    aligned = pd.to_numeric(probs_df[col].reindex(df_tf.index), errors="coerce")
                    df_tf[col] = aligned
                    if col in prob_cols:
                        prob_sources[col] = np.where(aligned.notna(), "xgb", None)
        except Exception as exc:
            _warn_once(f"[live] GA-XGB inference failed: {exc}")

    if ga_probs_frame is not None and not ga_probs_frame.empty:
        idx = ga_probs_frame.index
        if isinstance(idx, pd.DatetimeIndex):
            base = ga_probs_frame
            if idx.tz is None:
                base = base.copy()
                base.index = base.index.tz_localize(assume_tz)
            if tz is not None:
                base = base.copy()
                base.index = base.index.tz_convert(tz)
            aligned = base.reindex(df_tf.index)
            for col in prob_cols:
                if col not in aligned.columns:
                    continue
                aligned_col = pd.to_numeric(aligned[col], errors="coerce")
                existing = (
                    pd.to_numeric(df_tf[col], errors="coerce")
                    if col in df_tf.columns
                    else pd.Series(np.nan, index=df_tf.index, dtype=float)
                )
                df_tf[col] = existing.where(aligned_col.isna(), aligned_col)
                existing_src = (
                    prob_sources[col]
                    if col in prob_sources.columns
                    else pd.Series(index=df_tf.index, dtype=object)
                )
                prob_sources[col] = existing_src.where(aligned_col.isna(), "frame")

    for col in prob_cols:
        if col not in df_tf.columns:
            df_tf[col] = float(fill_missing_prob)
            prob_sources[col] = "fill"
            continue
        numeric = pd.to_numeric(df_tf[col], errors="coerce")
        missing = numeric.isna()
        if missing.any():
            numeric = numeric.fillna(float(fill_missing_prob))
        df_tf[col] = numeric
        existing_src = (
            prob_sources[col]
            if col in prob_sources.columns
            else pd.Series(index=df_tf.index, dtype=object)
        )
        prob_sources[col] = existing_src.where(~missing, "fill")
        prob_sources[col] = prob_sources[col].fillna("fill")

    feat_df = build_agent_feature_frame_from_15m(
        df_tf,
        include_pivot_probs=include_pivot_probs,
        include_tb_probs=include_tb_probs,
        include_vix_features=include_vix_features,
        tz=tz,
        assume_tz=assume_tz,
        session_open=session_open,
        session_close=session_close,
        fill_missing_prob=fill_missing_prob,
        include_state_placeholders=False,
    )
    if feat_df.empty:
        return feat_df
    feat_df.attrs["ga_prob_sources"] = prob_sources
    _merge_frame_attrs(feat_df, df_tf)

    if "atr" not in feat_df.columns:
        feat_df["atr"] = ta.atr(feat_df["high"], feat_df["low"], feat_df["close"], length=14)
    feat_df = add_trend_phase_labels(
        feat_df,
        close_col="close",
        momentum_col="trend_phase_m",
        accel_col="trend_phase_a",
        phase_col="trend_phase_label",
        ignition_col="trend_phase_ignition",
        expansion_col="trend_phase_expansion",
        saturation_col="trend_phase_saturation",
        decay_col="trend_phase_decay",
        exit_long_col="trend_phase_exit_long",
        exit_short_col="trend_phase_exit_short",
        write_phase_columns=True,
        use_hazard_exit_labels=False,
    )
    if "trend_phase_ret" in feat_df.columns:
        feat_df = feat_df.drop(columns=["trend_phase_ret"])
    return feat_df


class LiveGAXGBPredictor:
    _NONCAUSAL_FEATURE_PREFIXES: tuple[str, ...] = ("DPO_",)
    _NEUTRAL_PROBABILITY: float = 0.5

    def __init__(
        self,
        *,
        model_root: str | Path,
        feature_list_path: str | Path,
        include_pivot_probs: bool = True,
        include_tb_probs: bool = True,
        pivot_label_dir: str = "pivots",
        tb_label_dir: str = "tb",
    ) -> None:
        self._model_root = Path(model_root)
        self._feature_list = self._load_feature_list(Path(feature_list_path))
        self._include_pivot = bool(include_pivot_probs)
        self._include_tb = bool(include_tb_probs)

        self._pivot_long = None
        self._pivot_short = None
        self._tb_long = None
        self._tb_short = None

        if self._include_pivot:
            self._pivot_long = self._load_model("long", label_dir=pivot_label_dir)
            self._pivot_short = self._load_model("short", label_dir=pivot_label_dir)
        if self._include_tb:
            self._tb_long = self._load_model("long", label_dir=tb_label_dir)
            self._tb_short = self._load_model("short", label_dir=tb_label_dir)

        self._tb_guard_features = self._collect_noncausal_selected_features(
            self._tb_long,
            self._tb_short,
        )
        if self._tb_guard_features:
            preview = ", ".join(self._tb_guard_features[:6])
            if len(self._tb_guard_features) > 6:
                preview += ", ..."
            _warn_once(
                "[live] GA-XGB TB models selected non-causal features "
                f"({preview}); live rows missing them will be neutralized to 0.5."
            )

    @staticmethod
    def _load_feature_list(path: Path) -> list[str]:
        if not path.exists():
            raise FileNotFoundError(f"Missing GA-XGB feature list: {path}")
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]

    @classmethod
    def _is_noncausal_feature(cls, feature_name: str) -> bool:
        root = str(feature_name).split("__", 1)[0].upper()
        return any(root.startswith(prefix) for prefix in cls._NONCAUSAL_FEATURE_PREFIXES)

    def _collect_noncausal_selected_features(
        self,
        *artifacts: tuple[np.ndarray, xgb.Booster] | None,
    ) -> tuple[str, ...]:
        selected: set[str] = set()
        for artifact in artifacts:
            if artifact is None:
                continue
            mask, _model = artifact
            for feature_name, keep in zip(self._feature_list, mask):
                if keep and self._is_noncausal_feature(feature_name):
                    selected.add(feature_name)
        return tuple(sorted(selected))

    def _guard_rows_for_features(
        self,
        x_aligned: pd.DataFrame,
        guard_features: tuple[str, ...],
    ) -> np.ndarray:
        if x_aligned.empty or not guard_features:
            return np.zeros(len(x_aligned), dtype=bool)
        cols = [col for col in guard_features if col in x_aligned.columns]
        if not cols:
            return np.zeros(len(x_aligned), dtype=bool)
        return x_aligned.loc[:, cols].isna().any(axis=1).to_numpy(dtype=bool, copy=False)

    def _used_feature_mask(self) -> np.ndarray:
        """Features (over ``self._feature_list``) at least one loaded model selects."""
        used = np.zeros(len(self._feature_list), dtype=bool)
        for loaded in (self._pivot_long, self._pivot_short, self._tb_long, self._tb_short):
            if loaded is not None and len(loaded[0]) == len(used):
                used |= np.asarray(loaded[0], dtype=bool)
        return used

    def last_input_row(self) -> pd.Series | None:
        """The GA models' input row on the latest ``predict_frame`` call (None before one)."""
        return getattr(self, "_last_input_row", None)

    def _load_model(self, side: str, *, label_dir: str | None = None) -> tuple[np.ndarray, xgb.Booster]:
        candidates = []
        base_side = self._model_root / side.lower()
        if label_dir:
            candidates.append(base_side / label_dir)
            candidates.append(base_side / "probs" / label_dir)
        candidates.append(base_side)

        for candidate in candidates:
            mask_path = candidate / "best_mask.npy"
            model_path = candidate / "xgb_model.json"
            if mask_path.exists() and model_path.exists():
                mask = np.load(mask_path).astype(bool)
                model = xgb.Booster()
                model.load_model(str(model_path))
                return mask, model

        raise FileNotFoundError(
            f"Missing GA-XGB artifacts under {', '.join(str(c) for c in candidates)}"
        )

    def _predict_one(
        self,
        x_row: np.ndarray,
        mask: np.ndarray,
        model: xgb.Booster,
    ) -> float:
        if mask.size != x_row.shape[0]:
            _warn_once(
                "[live] GA-XGB feature mask width does not match the live feature vector; "
                "using neutral probability for that legacy model."
            )
            return float(self._NEUTRAL_PROBABILITY)
        x_sel = x_row[mask].reshape(1, -1)
        dmat = xgb.DMatrix(x_sel)
        return float(model.predict(dmat)[0])

    def _predict_many(
        self,
        x_mat: np.ndarray,
        mask: np.ndarray,
        model: xgb.Booster,
    ) -> np.ndarray:
        if mask.size != x_mat.shape[1]:
            _warn_once(
                "[live] GA-XGB feature mask width does not match the live feature matrix; "
                "using neutral probabilities for that legacy model."
            )
            return np.full(x_mat.shape[0], self._NEUTRAL_PROBABILITY, dtype=np.float32)
        x_sel = x_mat[:, mask]
        dmat = xgb.DMatrix(x_sel)
        return model.predict(dmat).astype(np.float32, copy=False)

    def predict_frame(self, x_df: pd.DataFrame) -> pd.DataFrame:
        if x_df.empty:
            return pd.DataFrame(index=x_df.index)

        x_aligned = x_df.reindex(columns=self._feature_list)
        x_mat = x_aligned.to_numpy(dtype=np.float32)
        if x_mat.ndim != 2:
            x_mat = np.atleast_2d(x_mat)
        # The last row's inputs, for the decision-state archive (the stacked p_* outputs
        # differed from the nightly rebuild on every 2026-11-25 row and could not be
        # attributed without them). Only the features some loaded model uses.
        self._last_input_row = pd.Series(x_mat[-1], index=x_aligned.columns)[self._used_feature_mask()]
        tb_guard_rows = self._guard_rows_for_features(x_aligned, self._tb_guard_features)

        out: dict[str, np.ndarray] = {}
        if self._include_pivot and self._pivot_long and self._pivot_short:
            mask, model = self._pivot_long
            out["p_pivot_long"] = self._predict_many(x_mat, mask, model)
            mask, model = self._pivot_short
            out["p_pivot_short"] = self._predict_many(x_mat, mask, model)
        if self._include_tb and self._tb_long and self._tb_short:
            mask, model = self._tb_long
            out["p_tb_long"] = self._predict_many(x_mat, mask, model)
            mask, model = self._tb_short
            out["p_tb_short"] = self._predict_many(x_mat, mask, model)
            if tb_guard_rows.any():
                out["p_tb_long"][tb_guard_rows] = np.float32(self._NEUTRAL_PROBABILITY)
                out["p_tb_short"][tb_guard_rows] = np.float32(self._NEUTRAL_PROBABILITY)
                _warn_once(
                    "[live] Neutralizing GA-XGB TB probabilities on live-edge rows with "
                    "missing non-causal DPO features. Retrain without DPO or run with --no-tb-probs "
                    "for a cleaner long-term fix."
                )

        if not out:
            return pd.DataFrame(index=x_aligned.index)
        return pd.DataFrame(out, index=x_aligned.index)

    def predict_row(
        self,
        x_df: pd.DataFrame,
        *,
        target_ts: pd.Timestamp | None = None,
    ) -> dict[str, float]:
        if x_df.empty:
            return {}

        if target_ts is not None and target_ts in x_df.index:
            row_df = x_df.loc[[target_ts]]
        else:
            row_df = x_df.tail(1)
        pred = self.predict_frame(row_df)
        if pred.empty:
            return {}
        return {k: float(v) for k, v in pred.iloc[-1].to_dict().items()}


class _LiveXGBArtifact:
    def __init__(self, side_dir: Path) -> None:
        self._side_dir = Path(side_dir)
        self.feature_cols = self._load_feature_cols(self._side_dir / "feature_columns.txt")
        meta = {}
        meta_path = self._side_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        constant_prob = meta.get("constant_prob")
        self.constant_prob = float(constant_prob) if constant_prob is not None else None
        self.model: xgb.Booster | None = None
        model_path = self._side_dir / "xgb_model.json"
        if model_path.exists():
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            self.model = booster

    @staticmethod
    def _load_feature_cols(path: Path) -> list[str]:
        if not path.exists():
            raise FileNotFoundError(f"Missing feature list: {path}")
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        if frame.empty:
            return np.asarray([], dtype=np.float32)
        if self.constant_prob is not None:
            return np.full(len(frame), float(self.constant_prob), dtype=np.float32)
        if self.model is None:
            raise FileNotFoundError(f"Missing xgb_model.json under {self._side_dir}")
        aligned = frame.reindex(columns=self.feature_cols)
        dmat = xgb.DMatrix(aligned.to_numpy(dtype=np.float32), missing=np.nan)
        return self.model.predict(dmat).astype(np.float32, copy=False)

    def predict_row(self, frame: pd.DataFrame, *, target_ts: pd.Timestamp | None = None) -> float:
        if frame.empty:
            return float("nan")
        if target_ts is not None and target_ts in frame.index:
            row_df = frame.loc[[target_ts]]
        else:
            row_df = frame.tail(1)
        preds = self.predict_frame(row_df)
        if preds.size == 0:
            return float("nan")
        return float(preds[-1])


class _LiveMulticlassXGBArtifact:
    def __init__(self, model_dir: Path) -> None:
        self._model_dir = Path(model_dir)
        self.feature_cols = self._load_feature_cols()
        self.classes = ["short", "neutral", "long"]
        meta_path = self._model_dir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                classes = meta.get("classes")
                if isinstance(classes, list) and classes:
                    self.classes = [str(item) for item in classes]
            except Exception as exc:
                _warn_once(f"[live] Could not read multiclass XGB metadata from {meta_path}: {exc}")
        model_path = self._model_dir / "xgb_model.json"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing xgb_model.json under {self._model_dir}")
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        self.model = booster

    def _load_feature_cols(self) -> list[str]:
        for name in ("selected_features.txt", "feature_columns.txt"):
            path = self._model_dir / name
            if path.exists():
                return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        raise FileNotFoundError(f"Missing selected_features.txt or feature_columns.txt under {self._model_dir}")

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(columns=self.classes, index=frame.index)
        aligned = frame.reindex(columns=self.feature_cols)
        dmat = xgb.DMatrix(aligned.to_numpy(dtype=np.float32), missing=np.nan)
        preds = np.asarray(self.model.predict(dmat), dtype=np.float32)
        if preds.ndim == 1:
            n_classes = max(1, len(self.classes))
            if preds.size % n_classes != 0:
                raise ValueError(
                    f"Unexpected multiclass prediction shape from {self._model_dir}: "
                    f"size={preds.size}, classes={n_classes}"
                )
            preds = preds.reshape((-1, n_classes))
        columns = list(self.classes)
        if len(columns) < preds.shape[1]:
            columns.extend(f"class_{i}" for i in range(len(columns), preds.shape[1]))
        return pd.DataFrame(preds, index=frame.index, columns=columns[: preds.shape[1]])

    def predict_row(self, frame: pd.DataFrame, *, target_ts: pd.Timestamp | None = None) -> pd.Series:
        if frame.empty:
            return pd.Series(dtype=np.float32)
        if target_ts is not None and target_ts in frame.index:
            row_df = frame.loc[[target_ts]]
        else:
            row_df = frame.tail(1)
        preds = self.predict_frame(row_df)
        if preds.empty:
            return pd.Series(dtype=np.float32)
        return preds.iloc[-1]


@dataclass
class _MetaTradeState:
    position: int = 0
    entry_price: float = np.nan
    entry_atr: float = np.nan
    bars_since_entry: int = 0
    favorable_anchor: float = np.nan
    adverse_anchor: float = np.nan
    tp_seen: bool = False


class LiveMetaXGBAgent:
    def __init__(
        self,
        *,
        model_root: str | Path,
        ga_model_root: str | None = None,
        ga_feature_list_path: str | None = None,
        include_pivot_probs: bool = True,
        include_tb_probs: bool = True,
        include_vix_features: bool = True,
        pivot_label_dir: str = "swing",
        tb_label_dir: str = "tb",
        tz: str | None = "America/New_York",
        assume_tz: str = "UTC",
        session_open: str = "09:30",
        session_close: str = "16:00",
        min_15m_bars: int = 20,
        fill_missing_prob: float = 0.0,
        resample_label: str = "left",
        resample_closed: str = "left",
        label_timeframe_rule: str = "10min",
        a_tp: float = 1.6,
        trail_activate_atr: float = 2.0,
        trail_atr: float = 1.0,
        trail_atr_after_tp: float = 0.8,
        use_tp_to_tighten_trail: bool = True,
        entry_threshold_override: float | None = None,
        entry_long_threshold_override: float | None = None,
        entry_short_threshold_override: float | None = None,
        exit_threshold_override: float | None = None,
        ga_probs_frame: pd.DataFrame | None = None,
        ga_probs_mode: str = "xgb",
        precomputed_base_frame: pd.DataFrame | None = None,
        precomputed_append_lookback_days: int = 120,
    ) -> None:
        self._model_root = Path(model_root)
        self._include_pivot_probs = bool(include_pivot_probs)
        self._include_tb_probs = bool(include_tb_probs)
        self._include_vix_features = bool(include_vix_features)
        self._tz = tz
        self._assume_tz = assume_tz
        self._session_open = session_open
        self._session_close = session_close
        self._min_bars = int(min_15m_bars)
        self._fill_missing_prob = float(fill_missing_prob)
        self._resample_label = resample_label
        self._resample_closed = resample_closed
        self._label_timeframe_rule = label_timeframe_rule
        self._a_tp = float(a_tp)
        self._trail_activate_atr = float(trail_activate_atr)
        self._trail_atr = float(trail_atr)
        self._trail_atr_after_tp = float(trail_atr_after_tp)
        self._use_tp_to_tighten_trail = bool(use_tp_to_tighten_trail)
        self._ga_probs_frame = ga_probs_frame
        self._ga_probs_mode = str(ga_probs_mode or "xgb").strip().lower()
        self._precomputed_base_frame = self._normalize_precomputed_base_frame(precomputed_base_frame)
        self._precomputed_append_lookback_days = max(1, int(precomputed_append_lookback_days))
        self._entry_threshold_override = (
            float(entry_threshold_override)
            if entry_threshold_override is not None and np.isfinite(entry_threshold_override)
            else None
        )
        self._entry_long_threshold_override = (
            float(entry_long_threshold_override)
            if entry_long_threshold_override is not None and np.isfinite(entry_long_threshold_override)
            else None
        )
        self._entry_short_threshold_override = (
            float(entry_short_threshold_override)
            if entry_short_threshold_override is not None and np.isfinite(entry_short_threshold_override)
            else None
        )
        self._exit_threshold_override = (
            float(exit_threshold_override)
            if exit_threshold_override is not None and np.isfinite(exit_threshold_override)
            else None
        )
        self._state = _MetaTradeState()
        self._last_probs: dict[str, float | None] | None = None
        self._last_prob_sources: dict[str, str | None] | None = None
        self._last_vix_status: dict[str, object] | None = None

        self._ga_predictor: LiveGAXGBPredictor | None = None
        if (self._include_pivot_probs or self._include_tb_probs) and ga_model_root and ga_feature_list_path:
            self._ga_predictor = LiveGAXGBPredictor(
                model_root=ga_model_root,
                feature_list_path=ga_feature_list_path,
                include_pivot_probs=self._include_pivot_probs,
                include_tb_probs=self._include_tb_probs,
                pivot_label_dir=pivot_label_dir,
                tb_label_dir=tb_label_dir,
            )

        self._entry_long = _LiveXGBArtifact(self._model_root / "entry" / "long")
        self._entry_short = _LiveXGBArtifact(self._model_root / "entry" / "short")
        self._exit_long = _LiveXGBArtifact(self._model_root / "exit" / "long")
        self._exit_short = _LiveXGBArtifact(self._model_root / "exit" / "short")
        self._entry_thresholds = self._load_thresholds(
            self._model_root / "entry" / "entry_thresholds.json",
            defaults={"enter_long": 0.8, "enter_short": 0.8},
        )
        self._exit_thresholds = self._load_thresholds(
            self._model_root / "exit" / "exit_thresholds.json",
            defaults={"exit_long": 0.8, "exit_short": 0.8},
        )
        if self._entry_threshold_override is not None:
            self._entry_thresholds["enter_long"] = float(self._entry_threshold_override)
            self._entry_thresholds["enter_short"] = float(self._entry_threshold_override)
        if self._entry_long_threshold_override is not None:
            self._entry_thresholds["enter_long"] = float(self._entry_long_threshold_override)
        if self._entry_short_threshold_override is not None:
            self._entry_thresholds["enter_short"] = float(self._entry_short_threshold_override)
        if self._exit_threshold_override is not None:
            self._exit_thresholds["exit_long"] = float(self._exit_threshold_override)
            self._exit_thresholds["exit_short"] = float(self._exit_threshold_override)

    @staticmethod
    def _load_thresholds(path: Path, *, defaults: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = dict(defaults)
        if not path.exists():
            print(f"[meta] Threshold file missing ({path}); using defaults: {defaults}")
            return out

        payload = json.loads(path.read_text(encoding="utf-8"))
        for old_key, new_key in (
            ("y_enter_long", "enter_long"),
            ("y_enter_short", "enter_short"),
            ("y_exit_long", "exit_long"),
            ("y_exit_short", "exit_short"),
        ):
            key = new_key if new_key in payload else old_key
            if key in payload and "threshold" in payload[key]:
                out[new_key] = float(payload[key]["threshold"])
        return out

    @staticmethod
    def _normalize_ts(ts: pd.Timestamp, *, assume_tz: str, tz: str | None) -> pd.Timestamp:
        if ts.tzinfo is None:
            ts = ts.tz_localize(assume_tz)
        if tz is not None:
            ts = ts.tz_convert(tz)
        return ts

    def _normalize_precomputed_base_frame(self, frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            return None
        out = frame.copy()
        if "timestamp" in out.columns:
            ts = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
            out = out.loc[ts.notna()].copy()
            out.index = ts[ts.notna()]
        elif not isinstance(out.index, pd.DatetimeIndex):
            return None
        if out.index.tz is None:
            out.index = out.index.tz_localize(self._assume_tz)
        if self._tz is not None:
            out.index = out.index.tz_convert(self._tz)
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out

    def _reset_trade_state(self) -> None:
        self._state = _MetaTradeState()

    def _remember_runtime_status(self, base_frame: pd.DataFrame) -> pd.DataFrame:
        self._last_vix_status = self._extract_vix_feature_status(base_frame)
        return base_frame

    def _set_trade_entry(self, *, position: int, row: pd.Series, entry_price: float | None = None) -> None:
        close = float(row.get("close", np.nan))
        atr = float(row.get("atr", np.nan))
        seed_entry = float(entry_price) if entry_price is not None and np.isfinite(entry_price) else close
        if not np.isfinite(seed_entry):
            seed_entry = close
        self._state = _MetaTradeState(
            position=int(position),
            entry_price=float(seed_entry),
            entry_atr=float(atr) if np.isfinite(atr) and atr > 0.0 else float("nan"),
            bars_since_entry=0,
            favorable_anchor=float(close),
            adverse_anchor=float(close),
            tp_seen=False,
        )

    def _build_base_frame(self, *, df_1m: pd.DataFrame,
                          x_tree: pd.DataFrame | None = None) -> pd.DataFrame:
        # `x_tree` belongs to `df_1m`. The append path below rebuilds from a
        # shorter tail, so it is only used on the full-build path.
        if isinstance(self._precomputed_base_frame, pd.DataFrame) and not self._precomputed_base_frame.empty:
            pre = self._precomputed_base_frame
            if df_1m is None or df_1m.empty:
                return self._remember_runtime_status(pre)

            if not isinstance(df_1m.index, pd.DatetimeIndex):
                if "timestamp" not in df_1m.columns:
                    return pre
                raw = df_1m.copy()
                raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
                raw = raw.dropna(subset=["timestamp"]).set_index("timestamp")
            else:
                raw = df_1m.copy()

            if raw.index.tz is None:
                raw.index = raw.index.tz_localize(self._assume_tz)
            if self._tz is not None:
                raw.index = raw.index.tz_convert(self._tz)
            raw = raw.sort_index()
            if raw.empty:
                return self._remember_runtime_status(pre)

            try:
                latest_base_ts = build_15m(
                    raw,
                    rule=self._label_timeframe_rule,
                    label=self._resample_label,
                    closed=self._resample_closed,
                    tz=self._tz,
                    assume_tz=self._assume_tz,
                ).index.max()
            except Exception:
                latest_base_ts = None

            cached_max = pre.index.max()
            if latest_base_ts is None or pd.isna(latest_base_ts) or latest_base_ts <= cached_max:
                return self._remember_runtime_status(pre)

            overlap_start = cached_max - pd.Timedelta(days=self._precomputed_append_lookback_days)
            raw_tail = raw.loc[raw.index >= overlap_start].copy()
            computed_tail = build_meta_feature_frame_from_1m(
                raw_tail,
                rule=self._label_timeframe_rule,
                label=self._resample_label,
                closed=self._resample_closed,
                tz=self._tz,
                assume_tz=self._assume_tz,
                include_pivot_probs=self._include_pivot_probs,
                include_tb_probs=self._include_tb_probs,
                include_vix_features=self._include_vix_features,
                fill_missing_prob=self._fill_missing_prob,
                session_open=self._session_open,
                session_close=self._session_close,
                ga_predictor=self._ga_predictor,
                ga_probs_frame=self._ga_probs_frame,
                ga_probs_mode=self._ga_probs_mode,
            )
            if computed_tail.empty:
                return self._remember_runtime_status(pre)
            # Append only what is new. The window is warm-up for the new rows,
            # not a rewrite of the old ones: every row at or before `cached_max`
            # was computed over full history and is strictly better than
            # anything a short window can produce. The old merge replaced the
            # whole window, so each bar overwrote months of full-history values
            # with short-history ones.
            #
            # Measured 2026-09-12 against a full 554,655-row build: with the
            # cached rows kept and the probability derivatives rebuilt below, a
            # 20-day window reproduces the newest row exactly for close, atr,
            # trend phase, trend strength and dist_to_pdh, and to ~1e-5 for the
            # pivot and trend probabilities. 40, 80 and 160 days were no better.
            fresh = computed_tail.loc[computed_tail.index > cached_max]
            # Only bars whose last minute is in the buffer. A bucket close fires when
            # the NEXT bucket's first minute arrives, so the buffer always ends one
            # minute into a forming bar; appending that row cached it, and rows at or
            # before `cached_max` are never recomputed. Every decision on 2026-11-20
            # scored its bar as it stood after one minute (decision-state parity,
            # 2026-11-23: archived OHLC == the bucket's first 1m bar, 28/29 bars).
            fresh = complete_rows_only(fresh, last_minute=raw.index.max(),
                                       rule=self._label_timeframe_rule)
            if fresh.empty:
                return self._remember_runtime_status(pre)
            if set(fresh.columns) != set(pre.columns):
                _warn_once(
                    "[live] cached meta matrix and freshly computed rows disagree on "
                    f"columns ({len(set(fresh.columns) - set(pre.columns))} new, "
                    f"{len(set(pre.columns) - set(fresh.columns))} missing); "
                    "aligning to the cached frame"
                )
                fresh = fresh.reindex(columns=pre.columns)
            fresh = continue_origin_relative_columns(pre, fresh)
            merged = pd.concat(
                [_copy_without_attrs(pre), _copy_without_attrs(fresh)],
                axis=0,
            ).sort_index()
            merged = merged[~merged.index.duplicated(keep="last")]
            merged = recompute_prob_derivatives(merged)
            _merge_frame_attrs(merged, pre, computed_tail)
            self._precomputed_base_frame = merged
            return self._remember_runtime_status(merged)
        return self._remember_runtime_status(build_meta_feature_frame_from_1m(
            df_1m,
            rule=self._label_timeframe_rule,
            label=self._resample_label,
            closed=self._resample_closed,
            tz=self._tz,
            assume_tz=self._assume_tz,
            include_pivot_probs=self._include_pivot_probs,
            include_tb_probs=self._include_tb_probs,
            include_vix_features=self._include_vix_features,
            fill_missing_prob=self._fill_missing_prob,
            session_open=self._session_open,
            session_close=self._session_close,
            ga_predictor=self._ga_predictor,
            ga_probs_frame=self._ga_probs_frame,
            ga_probs_mode=self._ga_probs_mode,
            x_tree=x_tree,
        ))

    @staticmethod
    def _extract_last_prob_sources(base_frame: pd.DataFrame, ts: pd.Timestamp) -> dict[str, str | None] | None:
        src_df = base_frame.attrs.get("ga_prob_sources")
        if not isinstance(src_df, pd.DataFrame) or src_df.empty:
            return None
        if ts not in src_df.index:
            return None
        row = src_df.loc[ts]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        out: dict[str, str | None] = {}
        for key in ("p_pivot_long", "p_pivot_short", "p_tb_long", "p_tb_short"):
            value = row.get(key)
            out[f"{key}_source"] = None if pd.isna(value) else str(value)
        return out

    @staticmethod
    def _extract_vix_feature_status(base_frame: pd.DataFrame) -> dict[str, object] | None:
        status = base_frame.attrs.get("vix_feature_status")
        if not isinstance(status, dict):
            return None
        return dict(status)

    def _annotate_current_context(self, row: pd.Series) -> pd.Series:
        out = row.copy()
        for side in ("long", "short"):
            out[f"in_{side}_trade"] = 0
            out[f"{side}_bars_since_entry"] = np.nan
            out[f"{side}_mfe_atr"] = np.nan
            out[f"{side}_mae_atr"] = np.nan
            out[f"{side}_tp_seen_run"] = 0
            out[f"{side}_trail_gap_atr"] = np.nan
            out[f"{side}_entry_price_ctx"] = np.nan
        if self._state.position == 0:
            return out

        entry = float(self._state.entry_price)
        atr_i = float(self._state.entry_atr)
        high = float(row.get("high", np.nan))
        low = float(row.get("low", np.nan))
        close = float(row.get("close", np.nan))
        if not np.isfinite(entry) or not np.isfinite(atr_i) or atr_i <= 0.0:
            return out

        side = "long" if self._state.position > 0 else "short"
        out[f"in_{side}_trade"] = 1
        out[f"{side}_bars_since_entry"] = float(self._state.bars_since_entry + 1)
        out[f"{side}_entry_price_ctx"] = entry

        if side == "long":
            favorable_anchor = max(float(self._state.favorable_anchor), high) if np.isfinite(high) else float(self._state.favorable_anchor)
            adverse_anchor = min(float(self._state.adverse_anchor), low) if np.isfinite(low) else float(self._state.adverse_anchor)
            tp = entry + self._a_tp * atr_i
            tp_seen = bool(self._state.tp_seen or (np.isfinite(high) and high >= tp))
            trail_active = (favorable_anchor - entry) >= self._trail_activate_atr * atr_i
            trail_dist = self._trail_atr * atr_i
            if tp_seen and self._use_tp_to_tighten_trail:
                trail_active = True
                trail_dist = min(trail_dist, max(self._trail_atr_after_tp, 1e-9) * atr_i)
            trail_level = favorable_anchor - trail_dist if trail_active else np.nan
            out["long_mfe_atr"] = (favorable_anchor - entry) / atr_i
            out["long_mae_atr"] = (entry - adverse_anchor) / atr_i
            out["long_tp_seen_run"] = int(tp_seen)
            out["long_trail_gap_atr"] = (
                (close - trail_level) / atr_i if np.isfinite(close) and np.isfinite(trail_level) else np.nan
            )
        else:
            favorable_anchor = min(float(self._state.favorable_anchor), low) if np.isfinite(low) else float(self._state.favorable_anchor)
            adverse_anchor = max(float(self._state.adverse_anchor), high) if np.isfinite(high) else float(self._state.adverse_anchor)
            tp = entry - self._a_tp * atr_i
            tp_seen = bool(self._state.tp_seen or (np.isfinite(low) and low <= tp))
            trail_active = (entry - favorable_anchor) >= self._trail_activate_atr * atr_i
            trail_dist = self._trail_atr * atr_i
            if tp_seen and self._use_tp_to_tighten_trail:
                trail_active = True
                trail_dist = min(trail_dist, max(self._trail_atr_after_tp, 1e-9) * atr_i)
            trail_level = favorable_anchor + trail_dist if trail_active else np.nan
            out["short_mfe_atr"] = (entry - favorable_anchor) / atr_i
            out["short_mae_atr"] = (adverse_anchor - entry) / atr_i
            out["short_tp_seen_run"] = int(tp_seen)
            out["short_trail_gap_atr"] = (
                (trail_level - close) / atr_i if np.isfinite(close) and np.isfinite(trail_level) else np.nan
            )
        return out

    def _decide_action(self, *, p_enter_long: float, p_enter_short: float, p_exit_long: float, p_exit_short: float) -> int:
        if self._state.position > 0:
            return 0 if np.isfinite(p_exit_long) and p_exit_long >= self._exit_thresholds["exit_long"] else 1
        if self._state.position < 0:
            return 0 if np.isfinite(p_exit_short) and p_exit_short >= self._exit_thresholds["exit_short"] else -1

        long_thr = self._entry_thresholds["enter_long"]
        short_thr = self._entry_thresholds["enter_short"]
        long_ready = np.isfinite(p_enter_long) and p_enter_long >= long_thr
        short_ready = np.isfinite(p_enter_short) and p_enter_short >= short_thr
        if long_ready and short_ready:
            long_margin = p_enter_long - long_thr
            short_margin = p_enter_short - short_thr
            if abs(long_margin - short_margin) <= 1e-9:
                return 0
            return 1 if long_margin > short_margin else -1
        if long_ready:
            return 1
        if short_ready:
            return -1
        return 0

    def _advance_state(self, *, action: int, row: pd.Series) -> None:
        high = float(row.get("high", np.nan))
        low = float(row.get("low", np.nan))
        close = float(row.get("close", np.nan))
        atr = float(row.get("atr", np.nan))

        if self._state.position != 0:
            self._state.bars_since_entry += 1
            if self._state.position > 0:
                if np.isfinite(high):
                    self._state.favorable_anchor = max(float(self._state.favorable_anchor), high)
                if np.isfinite(low):
                    self._state.adverse_anchor = min(float(self._state.adverse_anchor), low)
                tp = float(self._state.entry_price) + self._a_tp * float(self._state.entry_atr)
                if np.isfinite(high) and high >= tp:
                    self._state.tp_seen = True
            else:
                if np.isfinite(low):
                    self._state.favorable_anchor = min(float(self._state.favorable_anchor), low)
                if np.isfinite(high):
                    self._state.adverse_anchor = max(float(self._state.adverse_anchor), high)
                tp = float(self._state.entry_price) - self._a_tp * float(self._state.entry_atr)
                if np.isfinite(low) and low <= tp:
                    self._state.tp_seen = True

        if action == 0:
            self._reset_trade_state()
            return
        if self._state.position == action:
            return
        if not np.isfinite(close):
            return
        self._state = _MetaTradeState(
            position=int(action),
            entry_price=float(close),
            entry_atr=float(atr) if np.isfinite(atr) and atr > 0.0 else float("nan"),
            bars_since_entry=0,
            favorable_anchor=float(close),
            adverse_anchor=float(close),
            tp_seen=False,
        )

    def sync_live_position(
        self,
        *,
        desired_position: int,
        df_1m: pd.DataFrame,
        entry_price: float | None = None,
    ) -> dict[str, object]:
        side = 1 if int(desired_position) > 0 else (-1 if int(desired_position) < 0 else 0)
        if side == 0:
            self._reset_trade_state()
            return {"synced": True, "position": 0, "reason": "flat"}

        base_frame = self._build_base_frame(df_1m=df_1m)
        if base_frame.empty:
            self._reset_trade_state()
            self._state.position = side
            if entry_price is not None and np.isfinite(entry_price):
                self._state.entry_price = float(entry_price)
            return {"synced": False, "position": side, "reason": "empty_feature_frame"}

        side_probs = (
            self._entry_long.predict_frame(base_frame)
            if side > 0
            else self._entry_short.predict_frame(base_frame)
        )
        side_thr = self._entry_thresholds["enter_long"] if side > 0 else self._entry_thresholds["enter_short"]
        above = np.isfinite(side_probs) & (side_probs >= float(side_thr))
        rising = above.copy()
        if rising.size:
            rising[1:] = above[1:] & (~above[:-1])
        candidate_idx = np.flatnonzero(rising)
        if candidate_idx.size:
            start_idx = int(candidate_idx[-1])
            seed_mode = "threshold_cross"
        else:
            active_idx = np.flatnonzero(above)
            if active_idx.size:
                start_idx = int(active_idx[-1])
                seed_mode = "threshold_active"
            else:
                start_idx = int(len(base_frame) - 1)
                seed_mode = "latest_bar"

        seed_rows = base_frame.iloc[start_idx:]
        self._reset_trade_state()
        first = True
        for _, row in seed_rows.iterrows():
            if first:
                self._set_trade_entry(position=side, row=row, entry_price=entry_price)
                first = False
                continue
            self._advance_state(action=side, row=row)

        last_row = base_frame.iloc[-1].copy()
        self._last_prob_sources = self._extract_last_prob_sources(base_frame, last_row.name)
        p_enter_long = self._entry_long.predict_row(base_frame.tail(1), target_ts=last_row.name)
        p_enter_short = self._entry_short.predict_row(base_frame.tail(1), target_ts=last_row.name)
        last_row["p_enter_long_oof"] = p_enter_long
        last_row["p_enter_short_oof"] = p_enter_short
        exit_row = self._annotate_current_context(last_row)
        exit_df = pd.DataFrame([exit_row], index=[last_row.name])
        p_exit_long = self._exit_long.predict_row(exit_df, target_ts=last_row.name) if side > 0 else float("nan")
        p_exit_short = self._exit_short.predict_row(exit_df, target_ts=last_row.name) if side < 0 else float("nan")
        self._last_probs = {
            "p_pivot_long": float(last_row.get("p_pivot_long", np.nan)),
            "p_pivot_short": float(last_row.get("p_pivot_short", np.nan)),
            "p_tb_long": float(last_row.get("p_tb_long", np.nan)),
            "p_tb_short": float(last_row.get("p_tb_short", np.nan)),
            "p_enter_long": p_enter_long,
            "p_enter_short": p_enter_short,
            "p_exit_long": p_exit_long,
            "p_exit_short": p_exit_short,
        }
        for key, value in list(self._last_probs.items()):
            if not np.isfinite(value):
                self._last_probs[key] = None
        return {
            "synced": True,
            "position": side,
            "seed_mode": seed_mode,
            "seed_start_ts": str(seed_rows.index[0]),
            "bars_since_entry": int(self._state.bars_since_entry),
            "entry_price": float(self._state.entry_price) if np.isfinite(self._state.entry_price) else None,
        }

    def act(
        self,
        *,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        target_ts: pd.Timestamp | None = None,
    ) -> Optional[float]:
        del df_15m
        base_frame = self._build_base_frame(df_1m=df_1m)

        ts = target_ts
        if ts is not None:
            ts = self._normalize_ts(pd.to_datetime(ts, utc=True, errors="coerce"), assume_tz=self._assume_tz, tz=self._tz)
            if ts in base_frame.index:
                base_frame = base_frame.loc[:ts]
        if base_frame.empty or len(base_frame) < self._min_bars:
            return None
        row_df = base_frame.loc[[ts]] if ts is not None and ts in base_frame.index else base_frame.tail(1)
        row = row_df.iloc[-1].copy()
        self._last_prob_sources = self._extract_last_prob_sources(base_frame, row.name)

        p_enter_long = self._entry_long.predict_row(row_df, target_ts=row.name)
        p_enter_short = self._entry_short.predict_row(row_df, target_ts=row.name)
        row["p_enter_long_oof"] = p_enter_long
        row["p_enter_short_oof"] = p_enter_short
        self._last_feature_row = row  # the scored row, for the decision-state archive
        exit_row = self._annotate_current_context(row)
        exit_df = pd.DataFrame([exit_row], index=[row.name])
        p_exit_long = self._exit_long.predict_row(exit_df, target_ts=row.name) if self._state.position > 0 else float("nan")
        p_exit_short = self._exit_short.predict_row(exit_df, target_ts=row.name) if self._state.position < 0 else float("nan")

        action = self._decide_action(
            p_enter_long=p_enter_long,
            p_enter_short=p_enter_short,
            p_exit_long=p_exit_long,
            p_exit_short=p_exit_short,
        )
        self._last_probs = {
            "p_pivot_long": float(row.get("p_pivot_long", np.nan)),
            "p_pivot_short": float(row.get("p_pivot_short", np.nan)),
            "p_tb_long": float(row.get("p_tb_long", np.nan)),
            "p_tb_short": float(row.get("p_tb_short", np.nan)),
            "p_enter_long": p_enter_long,
            "p_enter_short": p_enter_short,
            "p_exit_long": p_exit_long,
            "p_exit_short": p_exit_short,
        }
        for key, value in list(self._last_probs.items()):
            if not np.isfinite(value):
                self._last_probs[key] = None
        self._advance_state(action=action, row=row)
        return float(action)

    def replay_warmup_actions(
        self,
        *,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        apply_ga_probs: bool = True,
    ) -> list[dict[str, object]]:
        del df_15m, apply_ga_probs
        base_frame = self._build_base_frame(df_1m=df_1m)
        if base_frame.empty or len(base_frame) < self._min_bars:
            return []
        entry_long_probs = self._entry_long.predict_frame(base_frame)
        entry_short_probs = self._entry_short.predict_frame(base_frame)
        out: list[dict[str, object]] = []
        self._reset_trade_state()
        for idx, (_, row) in enumerate(base_frame.iterrows()):
            p_enter_long = float(entry_long_probs[idx]) if idx < entry_long_probs.size else float("nan")
            p_enter_short = float(entry_short_probs[idx]) if idx < entry_short_probs.size else float("nan")
            row = row.copy()
            row["p_enter_long_oof"] = p_enter_long
            row["p_enter_short_oof"] = p_enter_short
            exit_row = self._annotate_current_context(row)
            exit_df = pd.DataFrame([exit_row], index=[row.name])
            p_exit_long = self._exit_long.predict_row(exit_df, target_ts=row.name) if self._state.position > 0 else float("nan")
            p_exit_short = self._exit_short.predict_row(exit_df, target_ts=row.name) if self._state.position < 0 else float("nan")
            action = self._decide_action(
                p_enter_long=p_enter_long,
                p_enter_short=p_enter_short,
                p_exit_long=p_exit_long,
                p_exit_short=p_exit_short,
            )
            self._last_probs = {
                "p_pivot_long": float(row.get("p_pivot_long", np.nan)),
                "p_pivot_short": float(row.get("p_pivot_short", np.nan)),
                "p_tb_long": float(row.get("p_tb_long", np.nan)),
                "p_tb_short": float(row.get("p_tb_short", np.nan)),
                "p_enter_long": p_enter_long,
                "p_enter_short": p_enter_short,
                "p_exit_long": p_exit_long,
                "p_exit_short": p_exit_short,
            }
            for key, value in list(self._last_probs.items()):
                if not np.isfinite(value):
                    self._last_probs[key] = None
            self._last_prob_sources = self._extract_last_prob_sources(base_frame, row.name)
            self._advance_state(action=action, row=row)
            out.append(
                {
                    "timestamp": row.name,
                    "action": float(action),
                    "close": float(row.get("close", np.nan)),
                    "p_pivot_long": self._last_probs.get("p_pivot_long") if self._last_probs else None,
                    "p_pivot_short": self._last_probs.get("p_pivot_short") if self._last_probs else None,
                    "p_tb_long": self._last_probs.get("p_tb_long") if self._last_probs else None,
                    "p_tb_short": self._last_probs.get("p_tb_short") if self._last_probs else None,
                    "p_enter_long": self._last_probs.get("p_enter_long") if self._last_probs else None,
                    "p_enter_short": self._last_probs.get("p_enter_short") if self._last_probs else None,
                    "p_exit_long": self._last_probs.get("p_exit_long") if self._last_probs else None,
                    "p_exit_short": self._last_probs.get("p_exit_short") if self._last_probs else None,
                    "thr_enter_long": float(self._entry_thresholds.get("enter_long", float("nan"))),
                    "thr_enter_short": float(self._entry_thresholds.get("enter_short", float("nan"))),
                    "thr_exit_long": float(self._exit_thresholds.get("exit_long", float("nan"))),
                    "thr_exit_short": float(self._exit_thresholds.get("exit_short", float("nan"))),
                }
            )
        return out

    def snapshot_state(self) -> dict[str, object]:
        return {
            "position": float(self._state.position),
            "entry_price": float(self._state.entry_price) if np.isfinite(self._state.entry_price) else None,
            "time_in_position": int(self._state.bars_since_entry),
            "last_probs": self._last_probs,
            "last_prob_sources": self._last_prob_sources,
            "last_vix_status": self._last_vix_status,
        }

    def last_feature_row(self) -> pd.Series | None:
        """The feature row the models scored on the latest decision (None before one)."""
        return getattr(self, "_last_feature_row", None)

    def last_probs(self) -> dict[str, float | None] | None:
        return self._last_probs

    def last_thresholds(self) -> dict[str, float] | None:
        return {
            "enter_long": float(self._entry_thresholds.get("enter_long", float("nan"))),
            "enter_short": float(self._entry_thresholds.get("enter_short", float("nan"))),
            "exit_long": float(self._exit_thresholds.get("exit_long", float("nan"))),
            "exit_short": float(self._exit_thresholds.get("exit_short", float("nan"))),
        }


class LiveIndependentMetaXGBAgent:
    """
    Replay-compatible independent long/short meta scorer for live use.

    This keeps separate long and short trade state so exit probabilities are
    computed the same way as the independent offline replay, instead of being
    tied to one signed position state.
    """

    def __init__(
        self,
        *,
        model_root: str | Path,
        ga_model_root: str | None = None,
        ga_feature_list_path: str | None = None,
        include_pivot_probs: bool = True,
        include_tb_probs: bool = True,
        include_vix_features: bool = True,
        pivot_label_dir: str = "swing",
        tb_label_dir: str = "tb",
        tz: str | None = "America/New_York",
        assume_tz: str = "UTC",
        session_open: str = "09:30",
        session_close: str = "16:00",
        min_15m_bars: int = 20,
        fill_missing_prob: float = 0.0,
        resample_label: str = "left",
        resample_closed: str = "left",
        label_timeframe_rule: str = "10min",
        a_tp: float = 1.6,
        trail_activate_atr: float = 2.0,
        trail_atr: float = 1.0,
        trail_atr_after_tp: float = 0.8,
        use_tp_to_tighten_trail: bool = True,
        entry_threshold_override: float | None = None,
        entry_long_threshold_override: float | None = None,
        entry_short_threshold_override: float | None = None,
        exit_threshold_override: float | None = None,
        ga_probs_frame: pd.DataFrame | None = None,
        ga_probs_mode: str = "xgb",
        precomputed_base_frame: pd.DataFrame | None = None,
        precomputed_append_lookback_days: int = 120,
        min_hold_bars: int = 2,
        exit_entry_delta: float = 0.15,
        soft_exit_confirm_bars: int = 2,
        urgent_exit_prob: float = 0.85,
        urgent_exit_delta: float = 0.30,
        profit_protect_enabled: bool = False,
        profit_protect_arm_atr: float = 2.0,
        profit_protect_giveback_atr_long: float = 0.75,
        profit_protect_giveback_atr_short: float = 1.0,
        entry_prob_source: str = "meta",
        swing_setup_single_model_dir: str | Path | None = None,
        competition_swing_model_dir: str | Path = "Data/models/ga_xgboost/10min/competition_20260619",
        swing_setup_probs_frame: pd.DataFrame | None = None,
        regime_probability_calibrator: RegimeProbabilityCalibrator | None = None,
        incremental_tree_frame: bool = True,
    ) -> None:
        common_kwargs = dict(
            model_root=model_root,
            ga_model_root=ga_model_root,
            ga_feature_list_path=ga_feature_list_path,
            include_pivot_probs=include_pivot_probs,
            include_tb_probs=include_tb_probs,
            include_vix_features=include_vix_features,
            pivot_label_dir=pivot_label_dir,
            tb_label_dir=tb_label_dir,
            tz=tz,
            assume_tz=assume_tz,
            session_open=session_open,
            session_close=session_close,
            min_15m_bars=min_15m_bars,
            fill_missing_prob=fill_missing_prob,
            resample_label=resample_label,
            resample_closed=resample_closed,
            label_timeframe_rule=label_timeframe_rule,
            a_tp=a_tp,
            trail_activate_atr=trail_activate_atr,
            trail_atr=trail_atr,
            trail_atr_after_tp=trail_atr_after_tp,
            use_tp_to_tighten_trail=use_tp_to_tighten_trail,
            entry_threshold_override=entry_threshold_override,
            entry_long_threshold_override=entry_long_threshold_override,
            entry_short_threshold_override=entry_short_threshold_override,
            exit_threshold_override=exit_threshold_override,
            ga_probs_frame=ga_probs_frame,
            ga_probs_mode=ga_probs_mode,
            precomputed_base_frame=precomputed_base_frame,
            precomputed_append_lookback_days=precomputed_append_lookback_days,
        )
        self._base_agent = LiveMetaXGBAgent(**common_kwargs)
        self._long_agent = LiveMetaXGBAgent(**common_kwargs)
        self._short_agent = LiveMetaXGBAgent(**common_kwargs)
        self._min_bars = int(self._base_agent._min_bars)
        self._min_hold_bars = max(0, int(min_hold_bars))
        self._exit_entry_delta = float(exit_entry_delta)
        self._soft_exit_confirm_bars = max(1, int(soft_exit_confirm_bars))
        self._urgent_exit_prob = float(urgent_exit_prob)
        self._urgent_exit_delta = float(urgent_exit_delta)
        self._profit_protect_enabled = bool(profit_protect_enabled)
        self._profit_protect_arm_atr = float(profit_protect_arm_atr)
        self._profit_protect_giveback_atr_long = float(profit_protect_giveback_atr_long)
        self._profit_protect_giveback_atr_short = float(profit_protect_giveback_atr_short)
        self._entry_thresholds = dict(self._base_agent._entry_thresholds)
        self._exit_thresholds = dict(self._base_agent._exit_thresholds)
        self._long_active = False
        self._short_active = False
        self._long_bars_held = -1
        self._short_bars_held = -1
        self._long_soft_exit_count = 0
        self._short_soft_exit_count = 0
        self._last_probs: dict[str, float | None] | None = None
        self._last_prob_sources: dict[str, str | None] | None = None
        self._last_processed_ts: pd.Timestamp | None = None
        self._entry_prob_source = str(entry_prob_source or "meta").strip().lower()
        self._swing_setup_single: _LiveMulticlassXGBArtifact | None = None
        self._competition_swing: CompetitionSwingRanker | None = None
        self._swing_setup_probs_frame = self._normalize_swing_setup_probs_frame(swing_setup_probs_frame)
        self._swing_setup_missing_warned = False
        self._swing_setup_annotated_cache: pd.DataFrame | None = None
        self._swing_setup_annotated_cache_key: tuple[int, object, object, int] | None = None
        self._regime_probability_calibrator = regime_probability_calibrator
        # Tree frame kept between decisions (see IncrementalTreeFrame). False restores the
        # whole-buffer rebuild on every decision.
        self._tree_frame: IncrementalTreeFrame | None = None
        if incremental_tree_frame:
            ba = self._base_agent
            self._tree_frame = IncrementalTreeFrame(
                label_timeframe=ba._label_timeframe_rule,
                resample_label=ba._resample_label,
                resample_closed=ba._resample_closed,
                tz=ba._tz,
                assume_tz=ba._assume_tz,
                include_vix_features=True,
            )
        self._tree_frame_used = False
        self._setup_score_cache: dict[str, pd.DataFrame] | None = None
        if self._entry_prob_source in {"swing_support_single", "competition_long_active_short"}:
            if swing_setup_single_model_dir is None:
                raise ValueError(
                    "swing_setup_single_model_dir is required for the active swing-support source"
                )
            self._swing_setup_single = _LiveMulticlassXGBArtifact(Path(swing_setup_single_model_dir))
        if self._entry_prob_source in {"competition_ranker", "competition_long_active_short"}:
            self._competition_swing = CompetitionSwingRanker(competition_swing_model_dir)
            if entry_threshold_override is None and entry_long_threshold_override is None:
                self._entry_thresholds["enter_long"] = (
                    0.85 if self._entry_prob_source == "competition_long_active_short" else 0.872
                )
            if (
                self._entry_prob_source == "competition_ranker"
                and entry_threshold_override is None
                and entry_short_threshold_override is None
            ):
                self._entry_thresholds["enter_short"] = 0.872
            elif (
                self._entry_prob_source == "competition_long_active_short"
                and entry_threshold_override is None
                and entry_short_threshold_override is None
            ):
                self._entry_thresholds["enter_short"] = 0.50
        if self._entry_prob_source not in {
            "meta",
            "swing_support_single",
            "competition_ranker",
            "competition_long_active_short",
        }:
            raise ValueError(
                f"Unsupported entry_prob_source={entry_prob_source!r}; "
                "expected 'meta', 'swing_support_single', 'competition_ranker', "
                "or 'competition_long_active_short'"
            )

    def _uses_direct_setup_probs(self) -> bool:
        return self._entry_prob_source in {
            "swing_support_single",
            "competition_ranker",
            "competition_long_active_short",
        }

    def _normalize_swing_setup_probs_frame(self, frame: pd.DataFrame | None) -> pd.DataFrame | None:
        if frame is None or frame.empty:
            return None
        out = frame.copy()
        if not isinstance(out.index, pd.DatetimeIndex):
            ts_col = None
            for candidate in ("timestamp", "date", "datetime", "index"):
                if candidate in out.columns:
                    ts_col = candidate
                    break
            if ts_col is None:
                return None
            out[ts_col] = pd.to_datetime(out[ts_col], utc=True, errors="coerce")
            out = out.dropna(subset=[ts_col]).set_index(ts_col)
        else:
            idx = pd.to_datetime(out.index, errors="coerce")
            out = out.loc[pd.notna(idx)].copy()
            out.index = pd.DatetimeIndex(idx[pd.notna(idx)])

        if out.empty:
            return None
        idx = pd.DatetimeIndex(out.index)
        if idx.tz is None:
            idx = idx.tz_localize(self._base_agent._assume_tz)
        if self._base_agent._tz is not None:
            idx = idx.tz_convert(self._base_agent._tz)
        out.index = idx
        out = out.sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out

    @staticmethod
    def _pick_swing_prob_column(frame: pd.DataFrame, side: str) -> str | None:
        side = str(side).strip().lower()
        candidates = [
            f"p_{side}_full",
            f"p_{side}_oof_train",
            f"p_{side}_test",
            f"p_swing_setup_{side}",
            f"p_enter_{side}" if side in {"long", "short"} else "",
            side,
        ]
        for col in candidates:
            if col and col in frame.columns:
                return col
        return None

    def _annotate_swing_setup_probs_from_frame(self, base_frame: pd.DataFrame) -> pd.DataFrame | None:
        probs_frame = self._swing_setup_probs_frame
        if probs_frame is None or base_frame.empty:
            return None
        short_col = self._pick_swing_prob_column(probs_frame, "short")
        neutral_col = self._pick_swing_prob_column(probs_frame, "neutral")
        long_col = self._pick_swing_prob_column(probs_frame, "long")
        if short_col is None or long_col is None:
            return None

        aligned = probs_frame.reindex(pd.DatetimeIndex(base_frame.index))
        out = base_frame.copy()
        out["p_swing_setup_short"] = pd.to_numeric(aligned[short_col], errors="coerce")
        if neutral_col is not None:
            out["p_swing_setup_neutral"] = pd.to_numeric(aligned[neutral_col], errors="coerce")
        else:
            out["p_swing_setup_neutral"] = np.nan
        out["p_swing_setup_long"] = pd.to_numeric(aligned[long_col], errors="coerce")

        has_any = out[["p_swing_setup_short", "p_swing_setup_long"]].notna().any(axis=1).any()
        return out if has_any else None

    def _reset_state(self) -> None:
        self._long_agent._reset_trade_state()
        self._short_agent._reset_trade_state()
        self._long_active = False
        self._short_active = False
        self._long_bars_held = -1
        self._short_bars_held = -1
        self._long_soft_exit_count = 0
        self._short_soft_exit_count = 0
        self._last_probs = None
        self._last_prob_sources = None
        self._last_processed_ts = None
        self._swing_setup_annotated_cache = None
        self._swing_setup_annotated_cache_key = None

    def _build_setup_feature_frame(self, *, df_1m: pd.DataFrame, base_frame: pd.DataFrame,
                                   x_tree: pd.DataFrame | None = None) -> pd.DataFrame:
        if base_frame.empty:
            return base_frame.copy()
        tree_frame = x_tree if x_tree is not None else build_tree_feature_frame_from_1m(
            df_1m,
            label_timeframe=self._base_agent._label_timeframe_rule,
            resample_label=self._base_agent._resample_label,
            resample_closed=self._base_agent._resample_closed,
            tz=self._base_agent._tz,
            assume_tz=self._base_agent._assume_tz,
            include_vix_features=self._base_agent._include_vix_features,
        )
        if tree_frame.empty:
            combined = pd.DataFrame(index=base_frame.index)
        else:
            combined = tree_frame.copy()
            if combined.columns.has_duplicates:
                combined = combined.loc[:, ~combined.columns.duplicated(keep="last")]
            combined = combined.reindex(base_frame.index)

        for col in base_frame.columns:
            if col not in combined.columns:
                combined[col] = base_frame[col]
        return combined

    def _score_setup_models(self, *, df_1m: pd.DataFrame, base_frame: pd.DataFrame,
                            x_tree: pd.DataFrame | None, models: dict[str, object]) -> dict[str, pd.DataFrame]:
        """Each model's probabilities for every row of ``base_frame``.

        With the cached tree frame an old row's inputs no longer change, so rows scored on an
        earlier decision keep their scores and only new rows are scored: on a setup frame of
        those rows plus ``SETUP_SCORE_CONTEXT_ROWS`` before them, which covers the competition
        ranker's own liquidity-zone look-back. Both models scored all ~24,000 rows on every
        decision before (10-36s on 2026-12-08).
        """
        cached = self._setup_score_cache if self._tree_frame_used else None
        start = 0
        if cached is not None and all(name in cached for name in models):
            known = cached[next(iter(models))].index
            is_new = ~base_frame.index.isin(known)
            if not is_new.any():
                return {name: cached[name].reindex(base_frame.index) for name in models}
            first_new = int(np.argmax(is_new))
            if bool(is_new[first_new:].all()):
                start = max(0, first_new - SETUP_SCORE_CONTEXT_ROWS)
            else:
                cached = None  # rows changed in the middle: score everything again
        else:
            cached = None
        rows = base_frame.iloc[start:]
        setup_frame = self._build_setup_feature_frame(df_1m=df_1m, base_frame=rows, x_tree=x_tree)
        out: dict[str, pd.DataFrame] = {}
        for name, model in models.items():
            probs = model.predict_frame(setup_frame)
            if cached is not None:
                old = cached[name]
                probs = pd.concat([
                    old.loc[old.index.isin(base_frame.index)],
                    probs.loc[~probs.index.isin(old.index)],
                ])
            out[name] = probs.reindex(base_frame.index)
        self._setup_score_cache = out
        return out

    def _annotate_swing_setup_probs(self, *, df_1m: pd.DataFrame, base_frame: pd.DataFrame,
                                    x_tree: pd.DataFrame | None = None) -> pd.DataFrame:
        if base_frame.empty:
            return base_frame
        cache_key = (
            int(len(base_frame)),
            base_frame.index[0],
            base_frame.index[-1],
            hash(tuple(str(col) for col in base_frame.columns)),
        )
        if (
            self._swing_setup_annotated_cache_key == cache_key
            and isinstance(self._swing_setup_annotated_cache, pd.DataFrame)
            and not self._swing_setup_annotated_cache.empty
        ):
            return self._swing_setup_annotated_cache

        frame_probs = self._annotate_swing_setup_probs_from_frame(base_frame)
        saved_complete_mask = None
        if frame_probs is not None:
            saved_required = ["p_swing_setup_short", "p_swing_setup_long"]
            saved_complete_mask = frame_probs[saved_required].notna().all(axis=1)
        if (
            self._entry_prob_source == "swing_support_single"
            and frame_probs is not None
            and bool(saved_complete_mask.all())
        ):
            self._swing_setup_annotated_cache = frame_probs
            self._swing_setup_annotated_cache_key = cache_key
            return frame_probs

        if self._entry_prob_source in {"competition_ranker", "competition_long_active_short"}:
            if self._competition_swing is None:
                return frame_probs if frame_probs is not None else base_frame
            saved_all = bool(
                frame_probs is not None and saved_complete_mask is not None and saved_complete_mask.all()
            )
            models: dict[str, object] = {"competition": self._competition_swing}
            if (
                self._entry_prob_source == "competition_long_active_short"
                and not saved_all
                and self._swing_setup_single is not None
            ):
                models["swing_support_single"] = self._swing_setup_single
            scores = self._score_setup_models(df_1m=df_1m, base_frame=base_frame, x_tree=x_tree, models=models)
            probs = scores["competition"]
            if self._entry_prob_source == "competition_long_active_short":
                active_probs = frame_probs if saved_all else scores.get("swing_support_single")
                out = base_frame.copy()
                out["p_swing_setup_long"] = probs["long"].reindex(out.index)
                out["p_swing_setup_short"] = (
                    active_probs["p_swing_setup_short"].reindex(out.index)
                    if active_probs is not None and "p_swing_setup_short" in active_probs.columns
                    else active_probs["short"].reindex(out.index)
                    if active_probs is not None and "short" in active_probs.columns
                    else np.nan
                )
                out["p_swing_setup_neutral"] = 1.0 - out[
                    ["p_swing_setup_long", "p_swing_setup_short"]
                ].max(axis=1)
                self._swing_setup_annotated_cache = out
                self._swing_setup_annotated_cache_key = cache_key
                return out
            out = base_frame.copy()
            out["p_swing_setup_short"] = probs["short"].reindex(out.index)
            out["p_swing_setup_neutral"] = probs["neutral"].reindex(out.index)
            out["p_swing_setup_long"] = probs["long"].reindex(out.index)
            self._swing_setup_annotated_cache = out
            self._swing_setup_annotated_cache_key = cache_key
            return out

        if self._swing_setup_single is None:
            return frame_probs if frame_probs is not None else base_frame
        setup_frame = self._build_setup_feature_frame(df_1m=df_1m, base_frame=base_frame, x_tree=x_tree)
        missing = [col for col in self._swing_setup_single.feature_cols if col not in setup_frame.columns]
        if missing and not self._swing_setup_missing_warned:
            preview = ", ".join(missing[:12])
            suffix = "..." if len(missing) > 12 else ""
            _warn_once(
                f"[live] swing_support_single setup model is missing {len(missing)} selected features "
                f"from the live feature frame: {preview}{suffix}"
            )
            self._swing_setup_missing_warned = True
        probs = self._swing_setup_single.predict_frame(setup_frame)
        out = base_frame.copy()
        out["p_swing_setup_short"] = probs["short"].reindex(out.index) if "short" in probs.columns else np.nan
        out["p_swing_setup_neutral"] = probs["neutral"].reindex(out.index) if "neutral" in probs.columns else np.nan
        out["p_swing_setup_long"] = probs["long"].reindex(out.index) if "long" in probs.columns else np.nan
        if frame_probs is not None and saved_complete_mask is not None and bool(saved_complete_mask.any()):
            saved_cols = ["p_swing_setup_short", "p_swing_setup_neutral", "p_swing_setup_long"]
            overlay_idx = saved_complete_mask[saved_complete_mask].index.intersection(out.index)
            out.loc[overlay_idx, saved_cols] = frame_probs.loc[overlay_idx, saved_cols]
        self._swing_setup_annotated_cache = out
        self._swing_setup_annotated_cache_key = cache_key
        return out

    def _build_independent_base_frame(self, *, df_1m: pd.DataFrame) -> pd.DataFrame:
        # One tree frame per bar, not two. The GA probability path inside
        # build_meta_feature_frame_from_1m and the swing-setup path below both
        # built it from this same df_1m with the same arguments: 49.5s each over
        # the 50,000-row live buffer on 2026-09-10, on a 10-minute decision
        # cadence. Shared only when this agent's VIX setting matches the GA
        # path's default, so the two callers can never silently diverge.
        ba = self._base_agent
        x_tree = None
        # The cached tree frame holds complete bars only. It serves the setup models; the
        # base frame ignores x_tree when it appends to its precomputed matrix, but its
        # full-build path scores every bar of x_tree, so that path keeps the whole build.
        self._tree_frame_used = bool(
            self._tree_frame is not None
            and isinstance(ba._precomputed_base_frame, pd.DataFrame)
            and not ba._precomputed_base_frame.empty
        )
        if (ba._ga_predictor is not None or self._uses_direct_setup_probs()) and ba._include_vix_features:
            with _timed_subphase("tree_frame_build", rows=len(df_1m)):
                if self._tree_frame_used:
                    x_tree = self._tree_frame.update(df_1m)
                else:
                    x_tree = build_tree_feature_frame_from_1m(
                        df_1m,
                        label_timeframe=ba._label_timeframe_rule,
                        resample_label=ba._resample_label,
                        resample_closed=ba._resample_closed,
                        tz=ba._tz,
                        assume_tz=ba._assume_tz,
                        include_vix_features=True,
                    )
        with _timed_subphase("base_frame_build", rows=len(df_1m)):
            base_frame = ba._build_base_frame(df_1m=df_1m, x_tree=x_tree)
        if self._uses_direct_setup_probs():
            with _timed_subphase("swing_setup_probs", rows=len(base_frame)):
                base_frame = self._annotate_swing_setup_probs(
                    df_1m=df_1m, base_frame=base_frame, x_tree=x_tree)
        if self._regime_probability_calibrator is not None and not base_frame.empty:
            try:
                with _timed_subphase("sticky_trend_regime", rows=len(base_frame)):
                    base_frame = add_sticky_trend_regime(
                        base_frame, config=StickyRegimeConfig())
            except Exception:
                pass
        return base_frame

    def _row_with_entries(self, base_frame: pd.DataFrame, row: pd.Series) -> tuple[pd.Series, float, float]:
        if self._uses_direct_setup_probs():
            p_enter_long = float(row.get("p_swing_setup_long", np.nan))
            p_enter_short = float(row.get("p_swing_setup_short", np.nan))
        else:
            p_enter_long = self._base_agent._entry_long.predict_row(base_frame, target_ts=row.name)
            p_enter_short = self._base_agent._entry_short.predict_row(base_frame, target_ts=row.name)
        work_row = row.copy()
        work_row["p_enter_long_oof"] = p_enter_long
        work_row["p_enter_short_oof"] = p_enter_short
        return work_row, float(p_enter_long), float(p_enter_short)

    def _score_row(self, base_frame: pd.DataFrame, row: pd.Series) -> tuple[pd.Series, dict[str, object]]:
        work_row, p_enter_long, p_enter_short = self._row_with_entries(base_frame, row)
        if self._uses_direct_setup_probs():
            p_exit_long = float("nan")
            p_exit_short = float("nan")
        else:
            if self._long_active:
                exit_row_long = self._long_agent._annotate_current_context(work_row)
                exit_df_long = pd.DataFrame([exit_row_long], index=[row.name])
                p_exit_long = float(self._base_agent._exit_long.predict_row(exit_df_long, target_ts=row.name))
            else:
                p_exit_long = float("nan")
            if self._short_active:
                exit_row_short = self._short_agent._annotate_current_context(work_row)
                exit_df_short = pd.DataFrame([exit_row_short], index=[row.name])
                p_exit_short = float(self._base_agent._exit_short.predict_row(exit_df_short, target_ts=row.name))
            else:
                p_exit_short = float("nan")
        probs = {
            "p_pivot_long": float(row.get("p_pivot_long", np.nan)),
            "p_pivot_short": float(row.get("p_pivot_short", np.nan)),
            "p_tb_long": float(row.get("p_tb_long", np.nan)),
            "p_tb_short": float(row.get("p_tb_short", np.nan)),
            "p_swing_setup_long": float(row.get("p_swing_setup_long", np.nan)),
            "p_swing_setup_short": float(row.get("p_swing_setup_short", np.nan)),
            "p_swing_setup_neutral": float(row.get("p_swing_setup_neutral", np.nan)),
            "p_enter_long": p_enter_long,
            "p_enter_short": p_enter_short,
            "p_exit_long": p_exit_long,
            "p_exit_short": p_exit_short,
        }
        if self._regime_probability_calibrator is not None:
            ann_row = row.copy()
            ann_row["p_enter_long"] = p_enter_long
            ann_row["p_enter_short"] = p_enter_short
            try:
                probs.update(self._regime_probability_calibrator.annotate_row(ann_row))
            except Exception:
                pass
        return work_row, probs

    def _advance_independent_state(self, *, work_row: pd.Series, probs: dict[str, float | None]) -> int:
        p_enter_long = float(probs.get("p_enter_long", np.nan))
        p_enter_short = float(probs.get("p_enter_short", np.nan))
        p_exit_long = float(probs.get("p_exit_long", np.nan))
        p_exit_short = float(probs.get("p_exit_short", np.nan))

        long_hold_ready = bool(self._long_active and self._long_bars_held >= self._min_hold_bars)
        short_hold_ready = bool(self._short_active and self._short_bars_held >= self._min_hold_bars)

        enter_long_thr = float(probs.get("regime_thr_enter_long", self._entry_thresholds["enter_long"]))
        enter_short_thr = float(probs.get("regime_thr_enter_short", self._entry_thresholds["enter_short"]))
        if not np.isfinite(enter_long_thr):
            enter_long_thr = float(self._entry_thresholds["enter_long"])
        if not np.isfinite(enter_short_thr):
            enter_short_thr = float(self._entry_thresholds["enter_short"])

        long_soft_exit_condition = bool(
            self._long_active
            and long_hold_ready
            and np.isfinite(p_enter_long)
            and p_enter_long < enter_long_thr
        )
        short_soft_exit_condition = bool(
            self._short_active
            and short_hold_ready
            and np.isfinite(p_enter_short)
            and p_enter_short < enter_short_thr
        )
        self._long_soft_exit_count = self._long_soft_exit_count + 1 if long_soft_exit_condition else 0
        self._short_soft_exit_count = self._short_soft_exit_count + 1 if short_soft_exit_condition else 0

        long_urgent_exit = bool(
            self._long_active
            and long_hold_ready
            and (
                (np.isfinite(p_exit_long) and p_exit_long >= self._urgent_exit_prob)
                or (
                    np.isfinite(p_exit_long)
                    and np.isfinite(p_enter_long)
                    and (p_exit_long - p_enter_long) >= self._urgent_exit_delta
                )
            )
        )
        short_urgent_exit = bool(
            self._short_active
            and short_hold_ready
            and (
                (np.isfinite(p_exit_short) and p_exit_short >= self._urgent_exit_prob)
                or (
                    np.isfinite(p_exit_short)
                    and np.isfinite(p_enter_short)
                    and (p_exit_short - p_enter_short) >= self._urgent_exit_delta
                )
            )
        )

        if self._profit_protect_enabled and self._profit_protect_arm_atr > 0.0:
            close = float(work_row.get("close", np.nan))
            high = float(work_row.get("high", np.nan))
            low = float(work_row.get("low", np.nan))
            if self._long_active:
                state = self._long_agent._state
                entry = float(state.entry_price)
                atr = float(state.entry_atr)
                favorable = max(float(state.favorable_anchor), high) if np.isfinite(high) else float(state.favorable_anchor)
                if np.isfinite(entry) and np.isfinite(atr) and atr > 0.0 and np.isfinite(favorable) and np.isfinite(close):
                    mfe_atr = (favorable - entry) / atr
                    realized_run_atr = (close - entry) / atr
                    giveback_atr = mfe_atr - realized_run_atr
                    if mfe_atr >= self._profit_protect_arm_atr and giveback_atr >= self._profit_protect_giveback_atr_long:
                        long_urgent_exit = True
            if self._short_active:
                state = self._short_agent._state
                entry = float(state.entry_price)
                atr = float(state.entry_atr)
                favorable = min(float(state.favorable_anchor), low) if np.isfinite(low) else float(state.favorable_anchor)
                if np.isfinite(entry) and np.isfinite(atr) and atr > 0.0 and np.isfinite(favorable) and np.isfinite(close):
                    mfe_atr = (entry - favorable) / atr
                    realized_run_atr = (entry - close) / atr
                    giveback_atr = mfe_atr - realized_run_atr
                    if mfe_atr >= self._profit_protect_arm_atr and giveback_atr >= self._profit_protect_giveback_atr_short:
                        short_urgent_exit = True

        do_exit_long = bool(long_urgent_exit or self._long_soft_exit_count >= self._soft_exit_confirm_bars)
        do_exit_short = bool(short_urgent_exit or self._short_soft_exit_count >= self._soft_exit_confirm_bars)
        do_entry_long = bool((not self._long_active) and np.isfinite(p_enter_long) and p_enter_long >= enter_long_thr)
        do_entry_short = bool((not self._short_active) and np.isfinite(p_enter_short) and p_enter_short >= enter_short_thr)

        next_long_active = bool((self._long_active and not do_exit_long) or do_entry_long)
        next_short_active = bool((self._short_active and not do_exit_short) or do_entry_short)

        self._long_agent._advance_state(action=1 if next_long_active else 0, row=work_row)
        self._short_agent._advance_state(action=-1 if next_short_active else 0, row=work_row)
        self._long_active = next_long_active
        self._short_active = next_short_active
        if do_entry_long:
            self._long_bars_held = 0
            self._long_soft_exit_count = 0
        elif self._long_active:
            self._long_bars_held = max(0, self._long_bars_held + 1)
        else:
            self._long_bars_held = -1
            self._long_soft_exit_count = 0
        if do_entry_short:
            self._short_bars_held = 0
            self._short_soft_exit_count = 0
        elif self._short_active:
            self._short_bars_held = max(0, self._short_bars_held + 1)
        else:
            self._short_bars_held = -1
            self._short_soft_exit_count = 0

        if self._long_active and not self._short_active:
            return 1
        if self._short_active and not self._long_active:
            return -1
        return 0

    def _process_rows(self, *, base_frame: pd.DataFrame, rows: pd.DataFrame) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for _, row in rows.iterrows():
            work_row, probs = self._score_row(base_frame, row)
            # Kept for the decision-state archive: the exact row the models scored.
            self._last_feature_row = work_row
            self._last_probs = {}
            for key, val in probs.items():
                try:
                    fval = float(val)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    self._last_probs[key] = val if val is not None else None
                    continue
                self._last_probs[key] = None if not np.isfinite(fval) else float(fval)
            self._last_prob_sources = self._base_agent._extract_last_prob_sources(base_frame, row.name)
            if self._last_prob_sources is None:
                self._last_prob_sources = {}
            if self._entry_prob_source == "competition_long_active_short":
                self._last_prob_sources["p_enter_long_source"] = "competition_ranker"
                self._last_prob_sources["p_enter_short_source"] = "swing_support_single"
            else:
                self._last_prob_sources["p_enter_long_source"] = self._entry_prob_source
                self._last_prob_sources["p_enter_short_source"] = self._entry_prob_source
            action = self._advance_independent_state(work_row=work_row, probs=probs)
            self._last_processed_ts = pd.Timestamp(row.name)
            out.append(
                {
                    "timestamp": row.name,
                    "action": float(action),
                    "close": float(row.get("close", np.nan)),
                    "p_pivot_long": self._last_probs.get("p_pivot_long") if self._last_probs else None,
                    "p_pivot_short": self._last_probs.get("p_pivot_short") if self._last_probs else None,
                    "p_tb_long": self._last_probs.get("p_tb_long") if self._last_probs else None,
                    "p_tb_short": self._last_probs.get("p_tb_short") if self._last_probs else None,
                    "p_swing_setup_long": self._last_probs.get("p_swing_setup_long") if self._last_probs else None,
                    "p_swing_setup_short": self._last_probs.get("p_swing_setup_short") if self._last_probs else None,
                    "p_swing_setup_neutral": self._last_probs.get("p_swing_setup_neutral") if self._last_probs else None,
                    "p_enter_long": self._last_probs.get("p_enter_long") if self._last_probs else None,
                    "p_enter_short": self._last_probs.get("p_enter_short") if self._last_probs else None,
                    "p_exit_long": self._last_probs.get("p_exit_long") if self._last_probs else None,
                    "p_exit_short": self._last_probs.get("p_exit_short") if self._last_probs else None,
                    "thr_enter_long": float(self._entry_thresholds.get("enter_long", float("nan"))),
                    "thr_enter_short": float(self._entry_thresholds.get("enter_short", float("nan"))),
                    "regime_thr_enter_long": self._last_probs.get("regime_thr_enter_long") if self._last_probs else None,
                    "regime_thr_enter_short": self._last_probs.get("regime_thr_enter_short") if self._last_probs else None,
                    "trend_regime": self._last_probs.get("trend_regime") if self._last_probs else None,
                    "p_enter_long_regime_pctile": self._last_probs.get("p_enter_long_regime_pctile") if self._last_probs else None,
                    "p_enter_short_regime_pctile": self._last_probs.get("p_enter_short_regime_pctile") if self._last_probs else None,
                    "thr_exit_long": float(self._exit_thresholds.get("exit_long", float("nan"))),
                    "thr_exit_short": float(self._exit_thresholds.get("exit_short", float("nan"))),
                }
            )
        return out

    def replay_warmup_actions(
        self,
        *,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        apply_ga_probs: bool = True,
    ) -> list[dict[str, object]]:
        del df_15m, apply_ga_probs
        base_frame = self._build_independent_base_frame(df_1m=df_1m)
        if base_frame.empty or len(base_frame) < self._min_bars:
            return []
        self._reset_state()
        return self._process_rows(base_frame=base_frame, rows=base_frame)

    def act(self, *, df_1m: pd.DataFrame, df_15m: pd.DataFrame, target_ts: pd.Timestamp | None = None) -> float | None:
        del df_15m
        base_frame = self._build_independent_base_frame(df_1m=df_1m)
        if base_frame.empty or len(base_frame) < self._min_bars:
            return None
        if target_ts is not None:
            ts = pd.to_datetime(target_ts, utc=True, errors="coerce")
            if pd.isna(ts) or ts not in base_frame.index:
                rows = base_frame.tail(1)
            else:
                rows = base_frame.loc[base_frame.index > self._last_processed_ts] if self._last_processed_ts is not None else base_frame
                rows = rows.loc[rows.index <= ts]
                if rows.empty:
                    rows = base_frame.loc[[ts]]
        else:
            rows = base_frame.loc[base_frame.index > self._last_processed_ts] if self._last_processed_ts is not None else base_frame.tail(1)
            if rows.empty:
                rows = base_frame.tail(1)
        with _timed_subphase("process_rows", rows=len(rows)):
            actions = self._process_rows(base_frame=base_frame, rows=rows)
        if not actions:
            return None
        return float(actions[-1]["action"])

    def snapshot_state(self) -> dict[str, object]:
        return {
            "position": float((1 if self._long_active else 0) + (-1 if self._short_active else 0)),
            "long_active": int(self._long_active),
            "short_active": int(self._short_active),
            "long_bars_held": int(self._long_bars_held),
            "short_bars_held": int(self._short_bars_held),
            "last_probs": self._last_probs,
            "last_prob_sources": self._last_prob_sources,
            "last_vix_status": self._base_agent._last_vix_status,
        }

    def last_feature_row(self) -> pd.Series | None:
        """The feature row the models scored on the latest decision (None before one)."""
        return getattr(self, "_last_feature_row", None)

    def last_probs(self) -> dict[str, float | None] | None:
        return self._last_probs

    def last_thresholds(self) -> dict[str, float] | None:
        return {
            "enter_long": float(self._entry_thresholds.get("enter_long", float("nan"))),
            "enter_short": float(self._entry_thresholds.get("enter_short", float("nan"))),
            "regime_enter_long": (
                float(self._last_probs["regime_thr_enter_long"])
                if self._last_probs and self._last_probs.get("regime_thr_enter_long") is not None
                else float("nan")
            ),
            "regime_enter_short": (
                float(self._last_probs["regime_thr_enter_short"])
                if self._last_probs and self._last_probs.get("regime_thr_enter_short") is not None
                else float("nan")
            ),
            "exit_long": float(self._exit_thresholds.get("exit_long", float("nan"))),
            "exit_short": float(self._exit_thresholds.get("exit_short", float("nan"))),
        }


@dataclass
class _PositionState:
    position: float = 0.0
    entry_price: float = np.nan
    time_in_pos: int = 0
    realized_pnl_today: float = 0.0
    unrealized_pnl: float = 0.0
    last_session_day: Optional[pd.Timestamp] = None


class LivePPOAgent:
    def __init__(
        self,
        *,
        model_path: str,
        deterministic: bool = True,
        device: str = "auto",
        include_pivot_probs: bool = True,
        include_tb_probs: bool = True,
        tz: str | None = "America/New_York",
        assume_tz: str = "UTC",
        session_open: str = "09:30",
        session_close: str = "16:00",
        min_15m_bars: int = 20,
        fill_missing_prob: float = 0.0,
        skip_on_nan: bool = True,
        ga_model_root: str | None = None,
        ga_feature_list_path: str | None = None,
        ga_pivot_label_dir: str = "pivots",
        ga_tb_label_dir: str = "tb",
        ga_probs_frame: pd.DataFrame | None = None,
        ga_probs_mode: str = "xgb",
        require_probs: bool = True,
        resample_label: str = "left",
        resample_closed: str = "left",
        label_timeframe_rule: str = "15min",
    ) -> None:
        ckpt = torch.load(model_path, map_location="cpu")
        feature_cols = ckpt.get("feature_cols")
        if not feature_cols:
            raise ValueError("Checkpoint missing feature_cols; cannot run live inference.")

        self._feature_cols = list(feature_cols)
        self._obs_dim = int(ckpt["obs_dim"])
        self._action_type = str(ckpt.get("action_type", "discrete")).strip().lower()
        self._hybrid_action = self._action_type in {"hybrid", "hybrid_dir_mag"}
        self._continuous_action = self._action_type in {
            "continuous",
            "continuous_tanh",
            "gaussian_tanh",
        } or self._hybrid_action
        self._n_actions = int(ckpt.get("n_actions", 3))
        self._action_dim = int(ckpt.get("action_dim", 1))
        self._action_low = float(ckpt.get("action_low", -1.0))
        self._action_high = float(ckpt.get("action_high", 1.0))
        self._action_deadband = max(0.0, float(ckpt.get("action_deadband", 1e-3)))
        self._deterministic = bool(deterministic)
        self._device = _resolve_device(device)
        self._tz = tz
        self._assume_tz = assume_tz
        self._session_open = session_open
        self._session_close = session_close
        self._include_pivot_probs = bool(include_pivot_probs)
        self._include_tb_probs = bool(include_tb_probs)
        self._min_15m_bars = int(min_15m_bars)
        self._fill_missing_prob = float(fill_missing_prob)
        self._skip_on_nan = bool(skip_on_nan)
        self._resample_label = resample_label
        self._resample_closed = resample_closed
        self._label_timeframe_rule = label_timeframe_rule
        self._ga_probs_frame = ga_probs_frame
        self._ga_probs_mode = str(ga_probs_mode or "xgb").strip().lower()
        self._require_probs = bool(require_probs)
        self._warned_ga_frame = False
        self._last_probs: dict[str, float | None] | None = None
        self._warned_missing_live_probs = False

        state_dict = ckpt["state_dict"]
        has_head_mlps = any(
            k.startswith("policy_mlp.") or k.startswith("value_mlp.")
            for k in state_dict
        )
        policy_head_mlp = bool(ckpt.get("policy_head_mlp", has_head_mlps))
        policy_hidden_size = int(ckpt.get("policy_hidden_size", 128))
        policy_layer_norm = bool(ckpt.get("policy_layer_norm", False))
        policy_dropout_p = float(ckpt.get("policy_dropout_p", 0.0))
        self._model = ActorCritic(
            obs_dim=self._obs_dim,
            n_actions=self._n_actions,
            action_type=self._action_type,
            action_dim=self._action_dim,
            hidden=policy_hidden_size,
            head_mlp=policy_head_mlp,
            use_layer_norm=policy_layer_norm,
            dropout_p=policy_dropout_p,
        )
        self._model.load_state_dict(state_dict)
        self._model.to(self._device)
        self._model.eval()

        self._add_time_features, self._add_position_features = self._infer_extra_flags()
        self._state = _PositionState()
        self._warned_missing_cols = False
        self._warned_ga_error = False

        self._ga_predictor: LiveGAXGBPredictor | None = None
        if (self._include_pivot_probs or self._include_tb_probs) and ga_model_root and ga_feature_list_path:
            self._ga_predictor = LiveGAXGBPredictor(
                model_root=ga_model_root,
                feature_list_path=ga_feature_list_path,
                include_pivot_probs=self._include_pivot_probs,
                include_tb_probs=self._include_tb_probs,
                pivot_label_dir=ga_pivot_label_dir,
                tb_label_dir=ga_tb_label_dir,
            )

    def _apply_ga_probs_frame(self, df_15m: pd.DataFrame) -> pd.DataFrame:
        frame = self._ga_probs_frame
        if frame is None or frame.empty:
            return df_15m
        df = df_15m.copy()
        idx = frame.index
        if not isinstance(idx, pd.DatetimeIndex):
            return df
        base = frame
        if idx.tz is None:
            base = base.copy()
            base.index = base.index.tz_localize(self._assume_tz)
        if self._tz is not None:
            base = base.copy()
            base.index = base.index.tz_convert(self._tz)
        aligned = base.reindex(df.index)
        if aligned.empty and not self._warned_ga_frame:
            print("[live] GA prob frame had no overlapping timestamps with replay bars.")
            self._warned_ga_frame = True
            return df
        cols = [c for c in ("p_pivot_long", "p_pivot_short", "p_tb_long", "p_tb_short") if c in aligned.columns]
        if not cols:
            return df
        for col in cols:
            if self._ga_probs_mode == "frame":
                df[col] = aligned[col].astype(float)
            else:
                # Hybrid: frame values override XGB where available.
                aligned_col = aligned[col].astype(float)
                if col in df.columns:
                    df[col] = df[col].where(aligned_col.isna(), aligned_col)
                else:
                    df[col] = aligned_col
            if col in df.columns:
                df[col] = df[col].fillna(self._fill_missing_prob)
        return df

    def _infer_extra_flags(self) -> tuple[bool, bool]:
        extra = self._obs_dim - len(self._feature_cols)
        if extra == 0:
            return False, False
        if extra == 2:
            return True, False
        if extra == 4:
            return False, True
        if extra == 6:
            return True, True
        raise ValueError(
            f"Obs dim {self._obs_dim} does not match feature_cols ({len(self._feature_cols)}) plus expected extras."
        )

    def _normalize_ts(self, ts: pd.Timestamp) -> pd.Timestamp:
        if ts.tzinfo is None:
            ts = ts.tz_localize(self._assume_tz)
        if self._tz is not None:
            ts = ts.tz_convert(self._tz)
        return ts

    def _is_flat(self, pos: float) -> bool:
        return abs(float(pos)) <= self._action_deadband

    def _action_to_exposure(self, action: float) -> float:
        if self._hybrid_action:
            if isinstance(action, (list, tuple, np.ndarray)):
                arr = np.asarray(action, dtype=np.float32).reshape(-1)
                out = float(arr[0]) if arr.size else 0.0
            else:
                try:
                    out = float(action)
                except (TypeError, ValueError):
                    out = 0.0
            if not np.isfinite(out):
                out = 0.0
            out = float(np.clip(out, self._action_low, self._action_high))
            if abs(out) <= self._action_deadband:
                return 0.0
            return out
        if self._continuous_action:
            try:
                out = float(action)
            except (TypeError, ValueError):
                out = 0.0
            if not np.isfinite(out):
                out = 0.0
            out = float(np.clip(out, self._action_low, self._action_high))
            if abs(out) <= self._action_deadband:
                return 0.0
            return out
        # Backward compatibility for discrete checkpoints.
        try:
            act = int(action)
        except (TypeError, ValueError):
            act = 0
        return 0.0 if act == 0 else (1.0 if act == 1 else -1.0)

    def _resolve_target_index(self, df: pd.DataFrame, target_ts: pd.Timestamp | None) -> pd.Timestamp:
        if target_ts is not None:
            ts = self._normalize_ts(pd.to_datetime(target_ts, utc=True, errors="coerce"))
            if ts in df.index:
                return ts
        return df.index[-1]

    def _update_day_state(self, ts: pd.Timestamp, price: float) -> None:
        day = ts.normalize()
        if self._state.last_session_day is None:
            self._state.last_session_day = day
            return
        if day != self._state.last_session_day:
            self._state.last_session_day = day
            self._state.realized_pnl_today = 0.0
            if (not self._is_flat(self._state.position)) and np.isfinite(self._state.entry_price):
                self._state.unrealized_pnl = (
                    price / self._state.entry_price - 1.0
                ) * float(self._state.position)
            else:
                self._state.unrealized_pnl = 0.0
                if self._is_flat(self._state.position):
                    self._state.time_in_pos = 0

    def _build_obs(self, features: np.ndarray, ts: pd.Timestamp) -> np.ndarray:
        parts = [features]
        if self._add_time_features:
            s, c = sincos_time_of_day(ts)
            parts.append(np.array([s, c], dtype=np.float32))
        if self._add_position_features:
            parts.append(
                np.array(
                    [
                        float(self._state.position),
                        float(self._state.time_in_pos),
                        float(self._state.unrealized_pnl),
                        float(self._state.realized_pnl_today),
                    ],
                    dtype=np.float32,
                )
            )
        obs = np.concatenate(parts, axis=0).astype(np.float32)
        if obs.shape[0] != self._obs_dim:
            raise RuntimeError(f"Obs dim mismatch: got {obs.shape[0]} expected {self._obs_dim}")
        return obs

    def _mark_to_market(self, price: float) -> None:
        if (not self._is_flat(self._state.position)) and np.isfinite(self._state.entry_price):
            self._state.unrealized_pnl = (
                price / self._state.entry_price - 1.0
            ) * float(self._state.position)
        else:
            self._state.unrealized_pnl = 0.0
            if self._is_flat(self._state.position):
                self._state.time_in_pos = 0

    def _select_row(self, df: pd.DataFrame, target_ts: pd.Timestamp | None) -> pd.Series:
        if target_ts is not None:
            ts = self._normalize_ts(pd.to_datetime(target_ts, utc=True, errors="coerce"))
            if ts in df.index:
                row = df.loc[ts]
                if isinstance(row, pd.DataFrame):
                    return row.iloc[-1]
                return row
        return df.iloc[-1]

    def _maybe_add_ga_probs(
        self,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        target_ts: pd.Timestamp | None,
    ) -> pd.DataFrame:
        if self._ga_probs_mode == "frame" and self._ga_probs_frame is not None:
            return self._apply_ga_probs_frame(df_15m)
        if self._ga_predictor is None:
            return self._apply_ga_probs_frame(df_15m)

        try:
            norm_target = None
            if target_ts is not None:
                norm_target = self._normalize_ts(
                    pd.to_datetime(target_ts, utc=True, errors="coerce")
                )
            x_tree = build_tree_feature_frame_from_1m(
                df_1m,
                label_timeframe=self._label_timeframe_rule,
                resample_label=self._resample_label,
                resample_closed=self._resample_closed,
                tz=self._tz,
                assume_tz=self._assume_tz,
            )
            if x_tree.empty:
                return df_15m
            probs_df = self._ga_predictor.predict_frame(x_tree)
            if probs_df.empty:
                return df_15m
            df = df_15m.copy()
            for key in probs_df.columns:
                df[key] = probs_df[key].reindex(df.index)
            for col in ("p_pivot_long", "p_pivot_short", "p_tb_long", "p_tb_short"):
                if col in df.columns:
                    df[col] = df[col].fillna(self._fill_missing_prob)
            return self._apply_ga_probs_frame(df)
        except Exception as exc:
            if not self._warned_ga_error:
                print(f"[live] GA-XGB inference failed: {exc}")
                self._warned_ga_error = True
            return self._apply_ga_probs_frame(df_15m)

    def act(
        self,
        *,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        target_ts: pd.Timestamp | None = None,
    ) -> Optional[float]:
        if df_15m.empty or len(df_15m) < self._min_15m_bars:
            return None

        df_15m = self._maybe_add_ga_probs(df_1m, df_15m, target_ts)

        feat_df = build_agent_feature_frame_from_15m(
            df_15m,
            include_pivot_probs=self._include_pivot_probs,
            include_tb_probs=self._include_tb_probs,
            tz=self._tz,
            assume_tz=self._assume_tz,
            session_open=self._session_open,
            session_close=self._session_close,
            fill_missing_prob=self._fill_missing_prob,
            include_state_placeholders=False,
        )
        if feat_df.empty:
            return None

        missing = [c for c in self._feature_cols if c not in feat_df.columns]
        if missing and not self._warned_missing_cols:
            print(f"[live] Missing {len(missing)} PPO feature columns: {missing}")
            self._warned_missing_cols = True

        for col in missing:
            feat_df[col] = 0.0

        row_full = self._select_row(feat_df, target_ts)
        price = float(row_full.get("close", np.nan))
        self._last_probs = {
            "p_pivot_long": float(row_full.get("p_pivot_long", np.nan)),
            "p_pivot_short": float(row_full.get("p_pivot_short", np.nan)),
            "p_tb_long": float(row_full.get("p_tb_long", np.nan)),
            "p_tb_short": float(row_full.get("p_tb_short", np.nan)),
        }
        for key, val in list(self._last_probs.items()):
            if not np.isfinite(val):
                self._last_probs[key] = None

        if self._require_probs:
            missing_prob_keys: list[str] = []
            if self._include_pivot_probs:
                if self._last_probs.get("p_pivot_long") is None:
                    missing_prob_keys.append("p_pivot_long")
                if self._last_probs.get("p_pivot_short") is None:
                    missing_prob_keys.append("p_pivot_short")
            if self._include_tb_probs:
                if self._last_probs.get("p_tb_long") is None:
                    missing_prob_keys.append("p_tb_long")
                if self._last_probs.get("p_tb_short") is None:
                    missing_prob_keys.append("p_tb_short")
            if missing_prob_keys:
                if not self._warned_missing_live_probs:
                    print(
                        "[live] Skipping decision: missing required probs "
                        f"for current bar: {sorted(set(missing_prob_keys))}"
                    )
                    self._warned_missing_live_probs = True
                return None
            self._warned_missing_live_probs = False

        row = row_full.reindex(self._feature_cols)
        if self._skip_on_nan and row.isna().any():
            return None

        features = row.to_numpy(dtype=np.float32)
        ts = row.name
        if not isinstance(ts, pd.Timestamp):
            ts = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")
        if ts is None or pd.isna(ts):
            return None
        ts = self._normalize_ts(ts)
        if not np.isfinite(price):
            return None

        self._update_day_state(ts, price)
        # Align observation state with current bar before action selection.
        self._mark_to_market(price)
        obs = self._build_obs(features, ts)
        x = torch.as_tensor(obs, dtype=torch.float32, device=self._device).unsqueeze(0)
        policy_out, _ = self._model(x)
        if self._hybrid_action:
            if self._deterministic:
                action_t, _logp, _entropy = self._model._sample_hybrid(  # noqa: SLF001
                    policy_out,
                    deterministic=True,
                )
            else:
                action_t, _logp, _entropy = self._model._sample_hybrid(  # noqa: SLF001
                    policy_out,
                    deterministic=False,
                )
            action = float(action_t[:, 0].squeeze().item())
        elif self._continuous_action:
            if self._deterministic:
                action_t = torch.tanh(policy_out)
            else:
                action_t, _logp, _entropy = self._model._sample_continuous(  # noqa: SLF001
                    policy_out,
                    deterministic=False,
                )
            action = float(action_t.squeeze().item())
        else:
            if self._deterministic:
                class_action = int(torch.argmax(policy_out, dim=-1).item())
            else:
                dist = torch.distributions.Categorical(logits=policy_out)
                class_action = int(dist.sample().item())
            action = self._action_to_exposure(float(class_action))

        self._apply_action(action, price)
        return action

    def _apply_action(self, action: float, price: float) -> None:
        prev_pos = float(self._state.position)
        desired_pos = self._action_to_exposure(action)
        trade_units = abs(desired_pos - prev_pos)

        if trade_units > self._action_deadband:
            if (not self._is_flat(prev_pos)) and np.isfinite(self._state.entry_price):
                same_sign = prev_pos * desired_pos > 0.0
                prev_abs = abs(prev_pos)
                desired_abs = abs(desired_pos)
                closed_units = max(0.0, prev_abs - desired_abs) if same_sign else prev_abs
                if closed_units > self._action_deadband:
                    move_per_unit = (price / self._state.entry_price - 1.0) * float(np.sign(prev_pos))
                    self._state.realized_pnl_today += move_per_unit * closed_units

            if self._is_flat(desired_pos):
                self._state.position = 0.0
                self._state.entry_price = np.nan
                self._state.time_in_pos = 0
            else:
                if self._is_flat(prev_pos) or (prev_pos * desired_pos <= 0.0) or (not np.isfinite(self._state.entry_price)):
                    self._state.entry_price = price
                    self._state.time_in_pos = 0
                else:
                    prev_abs = abs(prev_pos)
                    desired_abs = abs(desired_pos)
                    if desired_abs > prev_abs + self._action_deadband:
                        add_units = desired_abs - prev_abs
                        self._state.entry_price = (
                            (prev_abs * float(self._state.entry_price)) + (add_units * price)
                        ) / max(desired_abs, 1e-12)
                self._state.position = desired_pos

        if (not self._is_flat(self._state.position)) and np.isfinite(self._state.entry_price):
            self._state.time_in_pos += 1
        else:
            self._state.unrealized_pnl = 0.0
            self._state.time_in_pos = 0

    def replay_warmup_actions(
        self,
        *,
        df_1m: pd.DataFrame,
        df_15m: pd.DataFrame,
        apply_ga_probs: bool = True,
    ) -> list[dict[str, object]]:
        """
        Run a sequential warmup over prefilled 15m bars and return per-bar actions.
        This is optimized for startup seeding (single feature build, sequential state updates).
        """
        if df_15m.empty or len(df_15m) < self._min_15m_bars:
            return []

        if apply_ga_probs:
            df_15m = self._maybe_add_ga_probs(df_1m=df_1m, df_15m=df_15m, target_ts=None)
        feat_df = build_agent_feature_frame_from_15m(
            df_15m,
            include_pivot_probs=self._include_pivot_probs,
            include_tb_probs=self._include_tb_probs,
            tz=self._tz,
            assume_tz=self._assume_tz,
            session_open=self._session_open,
            session_close=self._session_close,
            fill_missing_prob=self._fill_missing_prob,
            include_state_placeholders=False,
        )
        if feat_df.empty:
            return []

        missing = [c for c in self._feature_cols if c not in feat_df.columns]
        for col in missing:
            feat_df[col] = 0.0

        out: list[dict[str, object]] = []
        for _, row_full in feat_df.iterrows():
            price = float(row_full.get("close", np.nan))
            self._last_probs = {
                "p_pivot_long": float(row_full.get("p_pivot_long", np.nan)),
                "p_pivot_short": float(row_full.get("p_pivot_short", np.nan)),
                "p_tb_long": float(row_full.get("p_tb_long", np.nan)),
                "p_tb_short": float(row_full.get("p_tb_short", np.nan)),
            }
            for key, val in list(self._last_probs.items()):
                if not np.isfinite(val):
                    self._last_probs[key] = None

            if self._require_probs:
                missing_prob_keys: list[str] = []
                if self._include_pivot_probs:
                    if self._last_probs.get("p_pivot_long") is None:
                        missing_prob_keys.append("p_pivot_long")
                    if self._last_probs.get("p_pivot_short") is None:
                        missing_prob_keys.append("p_pivot_short")
                if self._include_tb_probs:
                    if self._last_probs.get("p_tb_long") is None:
                        missing_prob_keys.append("p_tb_long")
                    if self._last_probs.get("p_tb_short") is None:
                        missing_prob_keys.append("p_tb_short")
                if missing_prob_keys:
                    continue

            row = row_full.reindex(self._feature_cols)
            if self._skip_on_nan and row.isna().any():
                continue

            ts = row.name
            if not isinstance(ts, pd.Timestamp):
                ts = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")
            if ts is None or pd.isna(ts) or (not np.isfinite(price)):
                continue
            ts = self._normalize_ts(ts)

            self._update_day_state(ts, price)
            self._mark_to_market(price)
            obs = self._build_obs(row.to_numpy(dtype=np.float32), ts)
            x = torch.as_tensor(obs, dtype=torch.float32, device=self._device).unsqueeze(0)
            policy_out, _ = self._model(x)
            if self._hybrid_action:
                if self._deterministic:
                    action_t, _logp, _entropy = self._model._sample_hybrid(  # noqa: SLF001
                        policy_out,
                        deterministic=True,
                    )
                else:
                    action_t, _logp, _entropy = self._model._sample_hybrid(  # noqa: SLF001
                        policy_out,
                        deterministic=False,
                    )
                action = float(action_t[:, 0].squeeze().item())
            elif self._continuous_action:
                if self._deterministic:
                    action_t = torch.tanh(policy_out)
                else:
                    action_t, _logp, _entropy = self._model._sample_continuous(  # noqa: SLF001
                        policy_out,
                        deterministic=False,
                    )
                action = float(action_t.squeeze().item())
            else:
                if self._deterministic:
                    class_action = int(torch.argmax(policy_out, dim=-1).item())
                else:
                    dist = torch.distributions.Categorical(logits=policy_out)
                    class_action = int(dist.sample().item())
                action = self._action_to_exposure(float(class_action))

            self._apply_action(action, price)
            out.append(
                {
                    "timestamp": ts,
                    "action": float(action),
                    "close": float(price),
                }
            )
        return out

    def snapshot_state(self) -> dict[str, object]:
        """
        Return a JSON-safe snapshot of the internal live position state.
        """
        last_day = self._state.last_session_day
        entry = self._state.entry_price
        return {
            "position": float(self._state.position),
            "entry_price": float(entry) if np.isfinite(entry) else None,
            "time_in_position": int(self._state.time_in_pos),
            "realized_pnl_today": float(self._state.realized_pnl_today),
            "unrealized_pnl": float(self._state.unrealized_pnl),
            "last_session_day": last_day.isoformat() if isinstance(last_day, pd.Timestamp) else None,
            "last_probs": self._last_probs,
        }

    def last_feature_row(self) -> pd.Series | None:
        """The feature row the models scored on the latest decision (None before one)."""
        return getattr(self, "_last_feature_row", None)

    def last_probs(self) -> dict[str, float | None] | None:
        return self._last_probs


class LiveInferenceEngine:
    """
    Wrapper for live inference on completed 15-minute bars.

    You can inject your own feature/predict functions, or attach a LivePPOAgent.
    """

    def __init__(
        self,
        *,
        feature_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        predict_fn: Optional[Callable[[pd.DataFrame], object]] = None,
        agent: Optional[object] = None,
        label: str = "left",
        closed: str = "left",
        rule: str = "15min",
        tz: str | None = None,
        assume_tz: str = "UTC",
    ) -> None:
        self._feature_fn = feature_fn
        self._predict_fn = predict_fn
        self._agent = agent
        self._label = label
        self._closed = closed
        self._rule = rule
        self._tz = tz
        self._assume_tz = assume_tz

    def on_15m_close(self, *, df_1m: pd.DataFrame, closed_bar: dict | None = None) -> object:
        target_ts = None
        if closed_bar and "timestamp" in closed_bar:
            target_ts = closed_bar["timestamp"]

        if self._agent is not None:
            if isinstance(self._agent, (LiveMetaXGBAgent, LiveIndependentMetaXGBAgent)):
                return self._agent.act(df_1m=df_1m, df_15m=pd.DataFrame(), target_ts=target_ts)
            df_15m = build_15m(
                df_1m,
                rule=self._rule,
                label=self._label,
                closed=self._closed,
                tz=self._tz,
                assume_tz=self._assume_tz,
            )
            if df_15m.empty:
                return None
            return self._agent.act(df_1m=df_1m, df_15m=df_15m, target_ts=target_ts)
        df_15m = build_15m(
            df_1m,
            rule=self._rule,
            label=self._label,
            closed=self._closed,
            tz=self._tz,
            assume_tz=self._assume_tz,
        )
        if df_15m.empty:
            return None
        if self._feature_fn is None or self._predict_fn is None:
            return None
        features = self._feature_fn(df_15m)
        return self._predict_fn(features)

    def last_feature_row(self) -> pd.Series | None:
        if self._agent is None:
            return None
        getter = getattr(self._agent, "last_feature_row", None)
        return getter() if getter is not None else None

    def last_probs(self) -> dict[str, float | None] | None:
        if self._agent is None:
            return None
        getter = getattr(self._agent, "last_probs", None)
        if getter is None:
            return None
        return getter()

    def last_thresholds(self) -> dict[str, float] | None:
        if self._agent is None:
            return None
        getter = getattr(self._agent, "last_thresholds", None)
        if getter is None:
            return None
        return getter()

    def snapshot_state(self) -> dict[str, object] | None:
        if self._agent is None:
            return None
        getter = getattr(self._agent, "snapshot_state", None)
        if getter is None:
            return None
        state = getter()
        return state if isinstance(state, dict) else None

    def last_prob_sources(self) -> dict[str, str | None] | None:
        state = self.snapshot_state()
        if not isinstance(state, dict):
            return None
        sources = state.get("last_prob_sources")
        return sources if isinstance(sources, dict) else None
