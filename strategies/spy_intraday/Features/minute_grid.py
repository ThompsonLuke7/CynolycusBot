"""SPY 1-minute decision grid: a complete 10-minute bar ending at EVERY minute of the session.

Why (user, 2026-12-01): the live model decides only when a clock-aligned 10-minute bar closes (09:40,
09:50, ...). A good entry that appears 5 minutes into a bar has to wait for it to close. Here the SAME
10-minute recipe is built 10 times, once per phase: phase k uses bars that start at 09:30+k, 09:40+k, ...
So every minute from 09:40 to the close is the end of a complete 10-minute bar, and gets a decision row
scored exactly like a bar close. One model trains on all phases. Live then scores the bar that ends at
the current minute, and the policy can enter at any minute.

Recipe, unchanged from the 10-minute matrix (`feature_matrix.build_feature_matrices`, "tree"):
  * base bars: every pandas-ta indicator, the custom set (TMO, RSI-LG, ATR swing state, VMD returns,
    S/R), date/time features, the LSTM-derived tree features, the VIXY suite on VIXY bars of the
    same phase;
  * higher timeframes 30m / 1h / 4h / 1d: clock-aligned (identical for every phase), shifted one HTF
    bar and forward-filled, so a row only sees HTF bars that closed before its own bar started;
  * liquidity-zone features on the base bars (`signals.location_features`, the export's parameters);
  * pivot labels (`add_fractal_pivots` + `add_all_labels`) on each phase's own bar series.

Changes from the 10-minute matrix, each deliberate:
  * Only COMPLETE bars inside the regular session: bars must start at or after 09:30 and end at or
    before the close (16:00, 13:00 on early closes). The old matrix had a 1-minute "bar" at 16:00 (the
    closing print); no phase gets one. The first k minutes of phase k's session are not in any bar.
  * Bid/ask and option open-interest-wall features are not rebuilt: their source files (a one-off 2026-06
    Drive download) are gone, and options were dropped (user, 2026-12-01).
  * Features come from the IEX feed (what the live stream shows on the free plan, so volume
    features match live). The trade-outcome prices come from the SIP tape (where fills happen).
    `--feature-feed sip` (user 2026-12-14, grid @2) builds the features from SIP minutes instead: live
    gets SIP-equivalent minutes from the Schwab level-one stream (research/live_feed_sip_vs_schwab_2026-12-14),
    and SIP history starts 2016-01 where IEX starts 2020-07.
  * No correlation-based column dropping: the feature list is fixed, the 10-minute matrix's list.

Outcome prices per row (SIP, regular session only; the decision is at the bar's end):
  px_fill        open of the decision minute (where a market order fills), or the session's last
                 regular-session close when the bar ends at the close;
  can_enter      the decision minute is before the close (an entry is possible the same session);
  px_exit_h{H}   open of the minute H minutes after the decision, or the session's last close if that
                 is at or after the close;
  px_session_close  the session's last regular-session close.

    PYTHONPATH=. .venv/bin/python -m strategies.spy_intraday.Features.minute_grid --out Data/processed/spy/minute_grid
"""
from __future__ import annotations

import argparse
import json
import time as time_mod
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

GRID_VERSION = "spy-minute-grid@1"          # IEX features (the default feed)
GRID_VERSIONS = {"iex": "spy-minute-grid@1", "sip": "spy-minute-grid@2"}
BAR_MINUTES = 10
PHASES = tuple(range(BAR_MINUTES))
TZ = "America/New_York"
HORIZONS_MIN = (20, 40, 60)
HTF_RULES = {"30m": "30min", "1h": "1h", "4h": "4h", "1d": "1d"}
# Where higher-timeframe bins are cut from: midnight of the grid's first session, written out so a
# build from any other start (a live buffer, a shorter history) cuts its 4h bars at the same clock
# times. pandas' default is midnight of the data's own first day, which moves the 4h cuts by an hour
# between a summer-time and a winter-time start. The grid built 2026-12-02 used this origin.
HTF_ORIGIN = pd.Timestamp("2020-07-27", tz=TZ)
LIQUIDITY_KW = {"lookback": 78, "swing_window": 18, "zone_width_pct": 0.0015, "volume_window": 39}

REPO = Path(__file__).resolve().parents[3]
IEX_DIR = REPO / "Data" / "research" / "minute_bars_iex_split"
SIP_DIR = REPO / "Data" / "research" / "minute_bars_sip_split"
FEATURE_DIRS = {"iex": IEX_DIR, "sip": SIP_DIR}
FEATURE_LIST = REPO / "Data" / "processed" / "spy" / "datasets" / "10min_shift1" / "features_X_10min_shift1_tree.txt"
OHLCV = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Minutes -> regular session -> phase bars
# ---------------------------------------------------------------------------

def load_minutes(root: Path, symbol: str) -> pd.DataFrame:
    """Every month file of one symbol, UTC-indexed OHLCV, chronological, duplicates refused."""
    files = sorted((Path(root) / symbol).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no minute files for {symbol} under {root}")
    df = pd.concat([pd.read_parquet(f, columns=["timestamp"] + OHLCV) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp")
    if df["timestamp"].duplicated().any():
        raise RuntimeError(f"{symbol}: duplicate minute timestamps across month files")
    return df.set_index("timestamp")


def regular_session(minutes: pd.DataFrame) -> pd.DataFrame:
    """Keep 09:30 <= t < close (exchange calendar; 13:00 on early closes). Adds `session` (YYYY-MM-DD),
    `m` (minute of the session, 0 = 09:30) and `session_len` (390 or 210)."""
    from core.calendar import session_close_time

    et = minutes.index.tz_convert(TZ)
    day = pd.Series(et.date, index=minutes.index)
    m = (et.hour * 60 + et.minute - (9 * 60 + 30)).to_numpy()
    days = pd.unique(day)
    close_min = {d: (session_close_time(d).hour * 60 + session_close_time(d).minute) - (9 * 60 + 30) for d in days}
    length = day.map(close_min).to_numpy()
    keep = (m >= 0) & (m < length)
    out = minutes.loc[keep].copy()
    out["session"] = pd.Series(day.to_numpy()[keep]).astype(str).to_numpy()
    out["m"] = m[keep]
    out["session_len"] = length[keep]
    return out


def phase_bars(rth: pd.DataFrame, phase: int, bar_minutes: int = BAR_MINUTES) -> pd.DataFrame:
    """Complete `bar_minutes` bars starting at 09:30+phase+j*bar_minutes, ending at or before the close.
    Index: bar START in America/New_York (the 10-minute matrix's left label). A bar is kept whenever
    its window is inside the session, even if some minutes had no trade (thin feeds)."""
    k = rth["m"].to_numpy() - phase
    ok = k >= 0
    start = phase + (k // bar_minutes) * bar_minutes
    ok &= start + bar_minutes <= rth["session_len"].to_numpy()
    sub = rth.loc[ok, OHLCV + ["session"]].copy()
    sub["start"] = start[ok]
    g = sub.groupby(["session", "start"], sort=True)
    bars = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                 volume=("volume", "sum")).reset_index()
    idx = (pd.to_datetime(bars["session"]) + pd.Timedelta(hours=9, minutes=30)
           + pd.to_timedelta(bars["start"], unit="min")).dt.tz_localize(TZ)
    bars.index = pd.DatetimeIndex(idx, name="timestamp")
    return bars.drop(columns=["start"]).assign(phase=phase)


# ---------------------------------------------------------------------------
# Outcome prices (SIP)
# ---------------------------------------------------------------------------

def outcome_prices(sip_rth: pd.DataFrame, bar_start: pd.DatetimeIndex, horizons=HORIZONS_MIN,
                   bar_minutes: int = BAR_MINUTES) -> pd.DataFrame:
    """Fill and exit prices for decisions at bar_start + bar_minutes (see the module docstring)."""
    o = sip_rth["open"]
    sess_close = sip_rth.groupby("session")["close"].last()
    sess_len = sip_rth.groupby("session")["session_len"].first()
    dec = bar_start + pd.Timedelta(minutes=bar_minutes)
    dec_utc = dec.tz_convert("UTC")
    session = pd.Index(bar_start.tz_convert(TZ).date).astype(str)
    dec_m = ((dec.hour * 60 + dec.minute) - (9 * 60 + 30)).to_numpy()
    length = sess_len.reindex(session).to_numpy()
    last_close = sess_close.reindex(session).to_numpy()
    out = pd.DataFrame(index=bar_start)
    out["session"] = session.to_numpy()
    out["decision_time"] = dec_utc
    can = dec_m < length
    at = o.reindex(dec_utc).to_numpy()
    out["can_enter"] = can
    out["px_fill"] = np.where(can, at, last_close)
    for h in horizons:
        ex = o.reindex(dec_utc + pd.Timedelta(minutes=h)).to_numpy()
        out[f"px_exit_h{h}"] = np.where(dec_m + h < length, ex, last_close)
    out["px_session_close"] = last_close
    # a regular-session minute with no SIP print would leave NaN: the SIP tape trades SPY every minute,
    # so any gap is a data problem
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _vix_suite_on(base: pd.DataFrame, vix_bars: pd.DataFrame) -> pd.DataFrame:
    """The 10-minute matrix's VIXY suite, on VIXY bars aligned to these base bars (same labels)."""
    from strategies.spy_intraday.Features.feature_matrix import VIX_SUITE_COLUMNS, _compute_vix_suite

    out = base.copy()
    if vix_bars is None or vix_bars.empty:
        for c in VIX_SUITE_COLUMNS:
            out[c] = np.nan
        return out
    suite = _compute_vix_suite(base_df=vix_bars, vix_ohlcv=vix_bars).reindex(out.index, method="ffill")
    suite["ret_1_x_vix"] = pd.to_numeric(out.get("ret_1"), errors="coerce") * suite["vix_close"]
    suite["atr_pct_x_vix"] = pd.to_numeric(out.get("atr_pct"), errors="coerce") * suite["vix_close"]
    for c in VIX_SUITE_COLUMNS:
        out[c] = suite.get(c)
    return out


def base_features(bars: pd.DataFrame, vix_bars: pd.DataFrame | None) -> pd.DataFrame:
    from strategies.spy_intraday.Features.feature_matrix import _add_feature_set, _add_lstm_features_for_tree

    f = _add_feature_set(bars[OHLCV].copy(), include_custom=True, include_date_features=True, verbose=False,
                         model="tree")
    f = _add_lstm_features_for_tree(f, include_time_features=True, tz=TZ)
    return _vix_suite_on(f, vix_bars)


def htf_feature_frames(spy_rth: pd.DataFrame, vix_rth: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """Clock-aligned higher-timeframe features, suffixed and shifted one bar (ready to forward-fill)."""
    from strategies.spy_intraday.Features.feature_matrix import (_add_feature_set, _add_lstm_features_for_tree,
                                                                 _add_vix_suite_to_frame)
    from strategies.spy_intraday.Features.multi_timeframe_features import resample_ohlcv

    spy_1m = spy_rth[OHLCV].copy()
    spy_1m.index = spy_1m.index.tz_convert(TZ)
    vix_1m = None
    if vix_rth is not None:
        vix_1m = vix_rth[OHLCV].copy()
        vix_1m.index = vix_1m.index.tz_convert(TZ)
    out = {}
    for label, rule in HTF_RULES.items():
        tf = resample_ohlcv(spy_1m, rule, label="left", closed="left", origin=HTF_ORIGIN)
        tf = _add_feature_set(tf, include_custom=True, include_date_features=False, verbose=False, model="tree")
        tf = _add_lstm_features_for_tree(tf, include_time_features=False, tz=TZ)
        tf = _add_vix_suite_to_frame(tf, vix_1m=vix_1m, timeframe_rule=rule, resample_label="left",
                                     resample_closed="left", resample_origin=HTF_ORIGIN)
        out[label] = tf.add_suffix(f"__{label}").shift(1)
    return out


def liquidity_features(bars: pd.DataFrame) -> pd.DataFrame:
    from signals.location_features import add_liquidity_zone_features

    enriched, feature_cols, _ = add_liquidity_zone_features(bars[OHLCV].copy(), **LIQUIDITY_KW)
    return enriched[feature_cols]


def pivot_labels(bars: pd.DataFrame) -> pd.DataFrame:
    from strategies.spy_intraday.Features.feature_matrix import _collect_label_columns
    from strategies.spy_intraday.Features.feature_sets.custom_indicators import add_fractal_pivots
    from strategies.spy_intraday.Features.label_generations import add_all_labels

    lab = add_all_labels(add_fractal_pivots(bars[OHLCV].copy()))
    return lab[_collect_label_columns(lab)]


def build_phase(spy_rth: pd.DataFrame, vix_rth: pd.DataFrame | None, sip_rth: pd.DataFrame,
                htf: dict[str, pd.DataFrame], phase: int, feature_list: list[str]) -> pd.DataFrame:
    """One phase: features (fixed list, float32), labels, outcome prices, bookkeeping."""
    bars = phase_bars(spy_rth, phase)
    vbars = phase_bars(vix_rth, phase) if vix_rth is not None else None
    f = base_features(bars, vbars)
    liq = liquidity_features(bars)
    frames = [f, liq.loc[:, [c for c in liq.columns if c not in f.columns]]]
    for frame in htf.values():
        frames.append(frame.reindex(bars.index, method="ffill"))
    feats = pd.concat(frames, axis=1)
    feats = feats.loc[:, ~feats.columns.duplicated()]
    X = feats.reindex(columns=feature_list).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    labels = pivot_labels(bars)
    px = outcome_prices(sip_rth, bars.index)
    meta = pd.DataFrame({"phase": np.int8(phase), "raw_open": bars["open"], "raw_high": bars["high"],
                         "raw_low": bars["low"], "raw_close": bars["close"], "raw_volume": bars["volume"]},
                        index=bars.index)
    out = pd.concat([meta, px, labels, X], axis=1)
    out.index = out.index.tz_convert("UTC")
    out.index.name = "timestamp"
    return out.reset_index()


def default_feature_list(htf_labels=tuple(HTF_RULES)) -> list[str]:
    """The 10-minute matrix's 1,541 features plus the liquidity-zone features."""
    from signals.location_features import add_liquidity_zone_features

    base = FEATURE_LIST.read_text().split()
    probe = pd.DataFrame({c: np.linspace(100, 101, 200) for c in OHLCV},
                         index=pd.date_range("2024-01-02 09:30", periods=200, freq="10min", tz=TZ))
    _, liq_cols, _ = add_liquidity_zone_features(probe, **LIQUIDITY_KW)
    return base + [c for c in liq_cols if c not in base]


def build_grid(out_dir: Path, *, phases=PHASES, iex_dir: Path | None = None, sip_dir: Path = SIP_DIR,
               start: str | None = None, end: str | None = None, feature_feed: str = "iex", log=print) -> dict:
    """Writes out_dir/phase_<k>.parquet (one file per phase) and grid_manifest.json.

    `feature_feed` picks the minutes the features (SPY and VIXY) are built from; `iex_dir` overrides its
    folder. Outcome prices always come from SIP (`sip_dir`).
    """
    if feature_feed not in FEATURE_DIRS:
        raise ValueError(f"feature_feed must be one of {sorted(FEATURE_DIRS)}, got {feature_feed!r}")
    feature_dir = Path(iex_dir) if iex_dir is not None else FEATURE_DIRS[feature_feed]
    t0 = time_mod.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def clip(df):
        if start:
            df = df[df.index >= pd.Timestamp(start, tz=TZ)]
        if end:
            df = df[df.index < pd.Timestamp(end, tz=TZ) + pd.Timedelta(days=1)]
        return df

    spy = regular_session(clip(load_minutes(feature_dir, "SPY")))
    vix = regular_session(clip(load_minutes(feature_dir, "VIXY")))
    sip = regular_session(clip(load_minutes(sip_dir, "SPY")))
    first = max(spy["session"].min(), sip["session"].min())
    last = min(spy["session"].max(), sip["session"].max())
    spy, vix, sip = (d[(d["session"] >= first) & (d["session"] <= last)] for d in (spy, vix, sip))
    missing_sip = sorted(set(spy["session"]) - set(sip["session"]))
    if missing_sip:
        raise RuntimeError(f"{len(missing_sip)} feature sessions have no SIP minutes (first {missing_sip[:3]})")
    feature_list = default_feature_list()
    log(f"minute grid: {spy['session'].nunique()} sessions {first}..{last}, {len(feature_list)} features")
    htf = htf_feature_frames(spy, vix)
    log(f"higher timeframes done ({time_mod.time() - t0:.0f}s)")
    rows, label_cols = {}, None
    for k in phases:
        part = build_phase(spy, vix, sip, htf, k, feature_list)
        part.to_parquet(out_dir / f"phase_{k}.parquet", index=False)
        rows[k] = int(len(part))
        label_cols = [c for c in part.columns if c.endswith("_label") or c.startswith("mfe_")]
        log(f"phase {k}: {len(part):,} rows ({time_mod.time() - t0:.0f}s)")
    coverage = {}
    probe = pd.read_parquet(out_dir / f"phase_{phases[0]}.parquet", columns=feature_list)
    coverage["all_nan_features"] = [c for c in feature_list if probe[c].isna().all()]
    manifest = {"version": GRID_VERSIONS[feature_feed], "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "sessions": [first, last], "phases": list(phases), "rows": rows,
                "features": feature_list, "label_columns": label_cols, "horizons_min": list(HORIZONS_MIN),
                "feature_feed": feature_feed, "feature_dir": str(feature_dir.relative_to(REPO)) if feature_dir.is_relative_to(REPO) else str(feature_dir),
                "outcome_feed": "sip", "adjustment": "split",
                "bar_minutes": BAR_MINUTES, "coverage": coverage, "seconds": round(time_mod.time() - t0, 1)}
    (out_dir / "grid_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "Data" / "processed" / "spy" / "minute_grid")
    ap.add_argument("--phases", type=int, nargs="+", default=list(PHASES))
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--feature-feed", choices=sorted(FEATURE_DIRS), default="iex")
    args = ap.parse_args()
    build_grid(args.out, phases=tuple(args.phases), start=args.start, end=args.end, feature_feed=args.feature_feed)


if __name__ == "__main__":
    main()
