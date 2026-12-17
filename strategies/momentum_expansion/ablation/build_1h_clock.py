"""1h-clock matrix for momentum and HTF (user 2026-12-01: "use 9:30 am to 4 split using 1hr").

One row per (security, hourly decision): the end of each regular-session 1h bar (10:00, 11:00, ...,
16:00; `core.session_bars` session-bars@2, bars that start at the 09:30 open). Built on the Stage 3
point-in-time recipe (`build_stage3_pit`: every common stock since 2016, delisted names included, one
SIP feed, lives kept apart), so the two differ only where the clock forces it:

  features  today's 4H recipe (`build_ticker_features_4h`, the 82 point-in-time features) computed on the
            NEW 4H session bars (09:30-14:00, 14:00-16:00) and joined AS OF THE LAST COMPLETE 4H BAR
            (bar_end <= decision), plus the hourly block (`features.hourly_block`: what happened today up
            to the decision). At 14:00 and 16:00 a row carries exactly what the 4H model sees.
  context   the shared context table (`signals.group_state.feature_block`, context-block@3): stock,
            sector and market scales, as of the previous session's 20:00 ET row (arm X only).
  labels    momentum: L2_20, the Stage 2 vol-neutral label (top quintile of the SPY-excess 20-session
            return within the same-decision vol decile), entry at the NEXT 1h bar's open, exit at the
            close 20 sessions later (`stage2_labels.ticker_forward` on the 1h bars).
            HTF: PIV, the Stage 2 all-rows swing-low zone from 4H pivots, taken from the 4H bar that ENDS
            AT OR AFTER the decision: at 14:00/16:00 the 4H model's own label for the bar just closed;
            in between, the same label for the bar in progress (predicted earlier, from part of it).
  universe  per decision time: lagged close >= $1, then the 1,500 largest lagged 20-session dollar
            volumes (the live momentum universe is ~1,300 names; 7 decisions a session x 3,000 names would
            be ~50M rows).
  sealed    the Stage 3 final test starts 2026-05-15 and stays sealed until ~2027-06: no row on or after
            it, and a label is blanked when its window reaches it (the exit session for returns, the
            pivot confirmation for PIV), so no sealed price enters any label.

Stages (resumable; research inputs read-only; writes under WORK / EXPORT_DIR):
  bars    per security life: the 1h and 4h session bars sliced to its life, zero-volume bars dropped
  rows    per security: features, labels, universe inputs, daily closes (for the replay's marks)
  matrix  per year: universe, SPY-relative targets, cross-sectional ranks, context join -> parquet parts

    .venv/bin/python -m strategies.momentum_expansion.ablation.build_1h_clock --stage all --workers 5
    .venv/bin/python -m strategies.momentum_expansion.ablation.build_1h_clock --stage all --limit 300 \\
        --work-dir /tmp/h1 --export-dir /tmp/h1/export          # smoke build
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from strategies.momentum_expansion.ablation.build_stage3_pit import (
    CONTEXT, DAILY_DIR, MIN_LAGGED_CLOSE, RESEARCH, XSEC_COLS, _read_daily, _session, data_end, pit_features,
    securities, valid_prices)
from strategies.momentum_expansion.ablation.export_stage2 import FINAL_TEST_START
from strategies.momentum_expansion.ablation.stage2_labels import add_arm_targets, flagged_sessions, ticker_forward
from strategies.momentum_expansion.config.momentum_config import MIN_4H_BARS, MODULE_ROOT
from strategies.momentum_expansion.features.feature_matrix_4h import (
    _PRECISION_SENSITIVE_COLS, _XSEC_RANK_SPECS, _add_cross_sectional_features, build_ticker_features_4h)
from strategies.momentum_expansion.features.hourly_block import FEATURES as HOURLY_FEATURES
from strategies.momentum_expansion.features.hourly_block import hourly_block

logger = logging.getLogger(__name__)

VERSION = "momentum-htf-1h@3"            # @2: context-block@2 (2017-01 start, training regime votes)
#                                          @3: context-block@3 (identity sectors), 2026-12-15
SESSION_BARS = RESEARCH / "session_bars_sip_adj"
WORK = MODULE_ROOT / "data" / "work_1h_clock"
EXPORT_DIR = MODULE_ROOT / "data" / "training_export_1h_clock"
START = pd.Timestamp("2017-01-01", tz="UTC")
UNIVERSE_SIZE = 1500
HORIZONS = (10, 20)               # HTF trade ~5-15 sessions (forward_min/max_bars 13/38 4H bars); momentum 20
PIV_CONFIRM_SESSIONS = 3          # pivot_right 3 + shift 1 + window 1 = 5 4H bars ~ 2.5 sessions
SEED = 20261201
OHLCV = ["open", "high", "low", "close", "volume"]
NY = "America/New_York"


def sealed_start() -> pd.Timestamp:
    """The earlier of the Stage 3 sealed test start and the point-in-time snapshot end."""
    snap = pd.Timestamp(_session([data_end()])[0])
    snap = snap.tz_localize(None) if snap.tz is not None else snap
    return min(pd.Timestamp(FINAL_TEST_START).normalize(), snap.normalize())   # a session date (naive)


# ---------------------------------------------------------------------------
# bars
# ---------------------------------------------------------------------------

def _read_session_bars(clock: str, symbol: str) -> pd.DataFrame | None:
    p = SESSION_BARS / clock / f"{symbol}.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p, columns=["timestamp", "bar_end", "session_date", *OHLCV])
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True)
    b["bar_end"] = pd.to_datetime(b["bar_end"], utc=True)
    return b


def life_slice(b: pd.DataFrame, first, last) -> pd.DataFrame:
    """One security's life (session dates inclusive), zero-volume bars dropped, indexed by bar start."""
    day = pd.to_datetime(b["session_date"])
    keep = (b["volume"] > 0).to_numpy()
    if first is not None and pd.notna(first):
        keep &= (day >= pd.Timestamp(first).tz_localize(None).normalize()).to_numpy()
    if last is not None and pd.notna(last):
        keep &= (day <= pd.Timestamp(last).tz_localize(None).normalize()).to_numpy()
    out = b[keep].set_index("timestamp").sort_index()
    return out[~out.index.duplicated(keep="last")]


def _bars_job(args: tuple) -> str:
    key, sym, first, last, work_s, force, is_ctx = args
    work = Path(work_s)
    dst = {c: work / f"bars_{c}" / ("_context" if is_ctx else "") / f"{key}.parquet" for c in ("1h", "4h")}
    if all(p.exists() for p in dst.values()) and not force:
        return "cached"
    out = {}
    for clock in ("1h", "4h"):
        b = _read_session_bars(clock, sym)
        if b is None:
            return "no_bars"
        s = life_slice(b, first, last)
        if s.empty:
            return "empty"
        if not valid_prices(s):
            return "bad_prices"
        out[clock] = s
    for clock, s in out.items():
        dst[clock].parent.mkdir(parents=True, exist_ok=True)
        s.to_parquet(dst[clock])
    return "written"


def build_bars(sec: pd.DataFrame, work: Path, *, workers: int, force: bool = False) -> dict[str, int]:
    jobs = [(sym, sym, None, None, str(work), force, True) for sym in CONTEXT]
    jobs += [(r.sec_id, r.symbol, r.first_bar, r.last_bar if r.stopped else None, str(work), force, False)
             for r in sec.itertuples()]
    counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for status in ex.map(_bars_job, jobs, chunksize=16):
            counts[status] = counts.get(status, 0) + 1
    if not (work / "bars_1h" / "_context" / "SPY.parquet").exists():
        raise FileNotFoundError("SPY session bars are missing; the calendar and SPY returns need them")
    logger.info("bars: %s", counts)
    return counts


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------

_CTX: dict[str, pd.DataFrame] = {}
_CAL: pd.DatetimeIndex | None = None


def _init_worker(work: Path) -> None:
    global _CAL
    _CTX.clear()
    for p in (work / "bars_4h" / "_context").glob("*.parquet"):
        _CTX[p.stem] = pd.read_parquet(p)[OHLCV]
    spy = pd.read_parquet(work / "bars_1h" / "_context" / "SPY.parquet")
    _CAL = pd.DatetimeIndex(sorted(set(_session(spy.index))))


_CLOSE_UTC: dict[int, np.ndarray] = {}


def _close_utc(cal: pd.DatetimeIndex) -> np.ndarray:
    """Each calendar session's close (16:00 or the early close) in UTC, computed once per calendar."""
    from core.calendar import session_close_time

    key = len(cal)
    if key not in _CLOSE_UTC:
        _CLOSE_UTC[key] = np.array([pd.Timestamp(datetime.combine(d.date(), session_close_time(d.date())), tz=NY)
                                    .tz_convert("UTC") for d in cal], dtype=object)
    return _CLOSE_UTC[key]


def entry_and_exit(b1: pd.DataFrame, cal: pd.DatetimeIndex, horizons=HORIZONS, *, last_sess: float | None = None
                   ) -> pd.DataFrame:
    """Per 1h bar (a decision at its end): the executable entry (the next 1h bar's open, same or next
    session, as `ticker_forward`), the entry session, and per horizon the exit session (decision session +
    h, clamped to a stopped security's last session) and its close time (UTC)."""
    s = pd.Series(np.arange(len(cal)), index=cal).reindex(_session(b1.index)).to_numpy(float)
    nxt = np.append(s[1:], np.nan)
    gap = nxt - s
    o = b1["open"].to_numpy(float)
    entry = np.where((gap == 0) | (gap == 1), np.append(o[1:], np.nan), np.nan)
    out = pd.DataFrame(index=b1.index)
    out["entry_px"] = np.where(entry > 0, entry, np.nan).astype("float32")
    ok = np.isfinite(out["entry_px"].to_numpy())
    cal_str = np.array([d.strftime("%Y-%m-%d") for d in cal])
    out["entry_session"] = np.where(ok, cal_str[np.nan_to_num(nxt, nan=0).astype(int).clip(0, len(cal) - 1)], None)
    for h in horizons:
        ex = s + h
        if last_sess is not None and np.isfinite(last_sess):
            ex = np.minimum(ex, last_sess)
        inside = ok & np.isfinite(ex) & (ex < len(cal))
        k = np.nan_to_num(ex, nan=0).astype(int).clip(0, len(cal) - 1)
        out[f"exit_session_{h}"] = np.where(inside, cal_str[k], None)
        out[f"exit_ts_{h}"] = pd.Series(pd.to_datetime(_close_utc(cal)[k], utc=True), index=b1.index).where(inside)
    return out


def security_rows(sec_id: str, stopped: bool, b1: pd.DataFrame, b4: pd.DataFrame, daily: pd.DataFrame | None,
                  ctx: dict[str, pd.DataFrame], cal: pd.DatetimeIndex, feats: list[str]
                  ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """One security's hourly decision rows and its daily closes."""
    if len(b4) < MIN_4H_BARS or daily is None or len(b1) < 50:
        return None
    f = build_ticker_features_4h(ticker=sec_id, df_4h=b4[OHLCV], df_1d=daily, ctx_4h=ctx, ticker_meta={})
    if f is None:
        return None
    own = [c for c in feats if c not in XSEC_COLS]
    sources = [c for c in [*_XSEC_RANK_SPECS, "dist_to_52w_high_atr"] if c not in own]
    f4 = f[own + sources].astype("float32")
    for c in _PRECISION_SENSITIVE_COLS & set(f4.columns):     # ranked later: float32 would tie them
        f4[c] = f[c].astype("float64")
    f4["bar_end_4h"] = b4["bar_end"].reindex(f4.index)
    flagged = flagged_sessions(daily)
    # labels: returns from the 1h decisions, pivots from the 4H bars
    fwd = ticker_forward(b1[OHLCV], cal, HORIZONS, flagged=flagged, exit_at_last_bar=stopped)
    for h in HORIZONS:
        if f"clamped_{h}" not in fwd:
            fwd[f"clamped_{h}"] = np.float32(0.0)
    # ticker_forward also returns pivots and the 25-bar MFE computed on the bars it is given: on 1h bars they
    # are NOT the HTF label (4H pivots, joined below) and would collide with it in the merge
    fwd = fwd.drop(columns=["piv_long", "l0_mfe"], errors="ignore")
    piv = ticker_forward(b4[OHLCV], cal, (1,), flagged=flagged, exit_at_last_bar=stopped)[["piv_long"]]
    piv["bar_end_4h"] = b4["bar_end"].reindex(piv.index)
    last_i = float(cal.get_indexer([_session(b1.index).max()])[0]) if stopped else None
    ex = entry_and_exit(b1, cal, last_sess=last_i)
    rows = pd.DataFrame({"timestamp": b1["bar_end"].to_numpy(), "session": b1["session_date"].astype(str).to_numpy()},
                        index=b1.index)
    rows = rows.join(fwd).join(ex)
    rows = rows.join(hourly_block(b1.reset_index(), daily).set_axis(b1.index))
    rows = rows.reset_index(drop=True).sort_values("timestamp")
    # 4H features as of the last COMPLETE 4H bar; PIV from the 4H bar ending at or after the decision
    f4s = f4.reset_index(drop=True).dropna(subset=["bar_end_4h"]).sort_values("bar_end_4h")
    rows = pd.merge_asof(rows, f4s, left_on="timestamp", right_on="bar_end_4h", direction="backward")
    rows = rows.rename(columns={"bar_end_4h": "features_asof"})
    ps = piv.reset_index(drop=True).dropna(subset=["bar_end_4h"]).sort_values("bar_end_4h")
    rows = pd.merge_asof(rows, ps.rename(columns={"bar_end_4h": "piv_bar_end"}), left_on="timestamp",
                         right_on="piv_bar_end", direction="forward")
    # universe inputs from the daily bars, lagged one session (known before the session opens)
    dv = (daily["close"] * daily["volume"]).rolling(20, min_periods=10).mean().shift(1)
    lag = pd.DataFrame({"adv20_lag": dv, "close_lag": daily["close"].shift(1)})
    lag.index = _session(lag.index).strftime("%Y-%m-%d")
    lag = lag[~lag.index.duplicated(keep="last")]
    for c in lag.columns:
        rows[c] = lag[c].reindex(rows["session"].to_numpy()).to_numpy("float32")
    rows["last_sess"] = np.float32(last_i) if last_i is not None else np.float32(np.nan)
    rows = rows[rows["timestamp"] >= START]
    closes = (b1.groupby(b1["session_date"].astype(str))["close"].last().rename("close").reset_index()
              .rename(columns={"session_date": "session"}))
    return (rows, closes) if len(rows) else None


def _rows_job(args: tuple) -> tuple[str, str]:
    sec_id, stopped, work_s, feats = args
    work = Path(work_s)
    done = work / "rows" / "_done" / sec_id
    if done.exists():
        return sec_id, "cached"
    p1, p4 = work / "bars_1h" / f"{sec_id}.parquet", work / "bars_4h" / f"{sec_id}.parquet"
    status = "no_bars"
    if p1.exists() and p4.exists():
        daily = _read_daily(DAILY_DIR / f"{sec_id}.parquet")
        if not valid_prices(daily):
            status = "bad_prices"
        else:
            res = security_rows(sec_id, stopped, pd.read_parquet(p1), pd.read_parquet(p4), daily, _CTX, _CAL, feats)
            status = "too_short"
            if res is not None:
                rows, closes = res
                rows.insert(1, "entity", sec_id)
                for year, part in rows.groupby(rows["timestamp"].dt.year):
                    d = work / "rows" / f"year={year}"
                    d.mkdir(parents=True, exist_ok=True)
                    part.to_parquet(d / f"{sec_id}.parquet", index=False)
                (work / "closes").mkdir(parents=True, exist_ok=True)
                closes.assign(entity=sec_id).to_parquet(work / "closes" / f"{sec_id}.parquet", index=False)
                status = "written"
    done.parent.mkdir(parents=True, exist_ok=True)
    done.touch()
    return sec_id, status


def build_rows(sec: pd.DataFrame, work: Path, *, workers: int, force: bool = False) -> dict[str, int]:
    if force:
        shutil.rmtree(work / "rows", ignore_errors=True)
        shutil.rmtree(work / "closes", ignore_errors=True)
    feats = pit_features()
    jobs = [(r.sec_id, bool(r.stopped), str(work), feats) for r in sec.itertuples()]
    counts: dict[str, int] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(work,)) as ex:
        for k, (_, status) in enumerate(ex.map(_rows_job, jobs, chunksize=8), 1):
            counts[status] = counts.get(status, 0) + 1
            if k % 500 == 0:
                logger.info("rows %d/%d %s (%.0fs)", k, len(jobs), counts, time.time() - t0)
    logger.info("rows: %s", counts)
    return counts


# ---------------------------------------------------------------------------
# matrix
# ---------------------------------------------------------------------------

def spy_forward(work: Path, cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """SPY over the same windows: forward returns per decision, entry per decision, close per session."""
    spy = pd.read_parquet(work / "bars_1h" / "_context" / "SPY.parquet")
    fwd = ticker_forward(spy[OHLCV], cal, HORIZONS)[[f"fret_{h}" for h in HORIZONS]]
    fwd = fwd.rename(columns={f"fret_{h}": f"spy_fret_{h}" for h in HORIZONS})
    fwd.index = pd.DatetimeIndex(spy["bar_end"].reindex(fwd.index).to_numpy())
    ex = entry_and_exit(spy, cal)
    entry = pd.Series(ex["entry_px"].to_numpy(float), index=pd.DatetimeIndex(spy["bar_end"].to_numpy()))
    s = pd.Series(np.arange(len(cal)), index=cal).reindex(_session(spy.index)).to_numpy(float)
    sess_close = pd.Series(spy["close"].to_numpy(float)).groupby(s).last().reindex(range(len(cal))).to_numpy()
    return fwd, entry, sess_close


def label_and_rank(df: pd.DataFrame, spy_fwd: pd.DataFrame, spy_entry: pd.Series, spy_close: np.ndarray,
                   sealed: pd.Timestamp, *, seed: int) -> pd.DataFrame:
    """Universe, SPY-relative inputs, sealed-window blanking, cross-sectional ranks and targets."""
    ok = df[(df["close_lag"] >= MIN_LAGGED_CLOSE) & df["adv20_lag"].notna()]
    rank = ok.groupby("timestamp")["adv20_lag"].rank(ascending=False, method="first")
    df = ok[rank <= UNIVERSE_SIZE].copy()
    df = df.merge(spy_fwd, left_on="timestamp", right_index=True, how="left")
    entry = spy_entry.reindex(pd.DatetimeIndex(df["timestamp"])).to_numpy()
    last = df["last_sess"].to_numpy()
    spy_at_last = np.full(len(df), np.nan)
    has = ~np.isnan(last)
    spy_at_last[has] = spy_close[last[has].astype(int)]
    seal = sealed.strftime("%Y-%m-%d")
    for h in HORIZONS:
        clamp = df[f"clamped_{h}"].to_numpy() == 1
        df[f"spy_fret_{h}"] = np.where(clamp, spy_at_last / entry - 1.0, df[f"spy_fret_{h}"].to_numpy())
        in_seal = df[f"exit_session_{h}"].fillna("9999").to_numpy() >= seal
        for c in (f"fret_{h}", f"fmfe_{h}", f"spy_fret_{h}"):
            df.loc[in_seal, c] = np.nan
    # PIV's zone is confirmed ~3 sessions after the bar: blank it when that reaches the sealed window
    sess = pd.to_datetime(df["session"])
    cal_cut = sealed - pd.tseries.offsets.BDay(PIV_CONFIRM_SESSIONS + 1)
    if "piv_long" not in df.columns:      # .loc would silently create an all-empty column
        raise KeyError("piv_long missing")
    df.loc[(sess >= cal_cut).to_numpy(), "piv_long"] = np.nan
    df["l0_mfe"] = np.nan                                     # the old deployed label: not used here
    df = df.set_index(["timestamp", "entity"])
    df = _add_cross_sectional_features(df).reset_index()
    df["adv_rank"] = df.groupby("timestamp")["adv20_lag"].rank(pct=True).astype("float32")
    return add_arm_targets(df, HORIZONS, seed=seed)


def join_context(df: pd.DataFrame, sec: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    from signals.group_state.feature_block import (MARKET_FEATURES, MARKET_FILE, STOCK_FEATURES, STOCK_FILE,
                                                   join_market_block, join_stock_block)

    sym = sec.set_index("sec_id")["symbol"]
    df["symbol"] = sym.reindex(df["entity"]).to_numpy()
    stock = pd.read_parquet(STOCK_FILE)
    market = pd.read_parquet(MARKET_FILE)
    js = join_stock_block(df[["timestamp", "symbol"]], stock, ticker_col="symbol")
    jm = join_market_block(df[["timestamp"]], market)
    for c in STOCK_FEATURES:
        df[c] = js[c].to_numpy("float32")
    for c in MARKET_FEATURES:
        df[c] = jm[c].to_numpy("float32")
    return df, STOCK_FEATURES + MARKET_FEATURES


def _block_version() -> str:
    from signals.group_state.feature_block import BLOCK_VERSION

    return BLOCK_VERSION


def build_matrix(work: Path, export_dir: Path, sec: pd.DataFrame) -> dict:
    feats = pit_features() + HOURLY_FEATURES
    spy = pd.read_parquet(work / "bars_1h" / "_context" / "SPY.parquet")
    cal = pd.DatetimeIndex(sorted(set(_session(spy.index))))
    spy_fwd, spy_entry, spy_close = spy_forward(work, cal)
    sealed = sealed_start()
    export_dir.mkdir(parents=True, exist_ok=True)
    for old in export_dir.glob("matrix_*.parquet"):
        old.unlink()
    meta_cols = ["timestamp", "entity", "symbol", "session", "entry_session", "entry_px", "can_enter",
                 *(f"exit_ts_{h}" for h in HORIZONS), *(f"exit_session_{h}" for h in HORIZONS), "features_asof",
                 "adv_rank", "adv20_lag"]
    label_cols = [*(f"y_L2_{h}" for h in HORIZONS), *(f"L2_{h}" for h in HORIZONS), *(f"y_L1_{h}" for h in HORIZONS),
                  *(f"fret_{h}" for h in HORIZONS), *(f"fmfe_{h}" for h in HORIZONS),
                  *(f"spy_fret_{h}" for h in HORIZONS), "y_PIV", "piv_long"]
    stats, ctx_cols, entities = {}, [], set()
    years = sorted(int(p.name.split("=")[1]) for p in (work / "rows").glob("year=*"))
    for year in years:
        df = ds.dataset(work / "rows" / f"year={year}", format="parquet").to_table().to_pandas()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df[df["timestamp"] < sealed.tz_localize(NY).tz_convert("UTC")]
        if df.empty:
            continue
        if "piv_long_y" in df.columns:        # rows built before the collision fix: _y is the 4H label
            df = df.drop(columns=["piv_long_x"], errors="ignore").rename(columns={"piv_long_y": "piv_long"})
        if df["piv_long"].isna().all():
            raise RuntimeError(f"{year}: the 4H pivot label is empty before ranking")
        df = label_and_rank(df, spy_fwd, spy_entry, spy_close, sealed, seed=SEED + year)
        df["can_enter"] = np.isfinite(df["entry_px"].to_numpy(float))
        df, ctx_cols = join_context(df, sec)
        keep = list(dict.fromkeys(meta_cols + feats + label_cols + ctx_cols))
        df = df[keep].sort_values(["timestamp", "entity"])
        num = [c for c in feats + label_cols + ctx_cols]
        df[num] = df[num].astype("float32")
        df.to_parquet(export_dir / f"matrix_{year}.parquet", index=False, row_group_size=200_000)
        names = df.groupby("timestamp")["entity"].size()
        stats[year] = {"rows": int(len(df)), "decision_times": int(len(names)), "median_names": float(names.median()),
                       "y_L2_20_rate": float(df["y_L2_20"].mean()), "y_PIV_rate": float(df["y_PIV"].mean()),
                       "ctx_stock_coverage": float(df[ctx_cols[0]].notna().mean())}
        entities.update(df["entity"].unique())
        logger.info("matrix %d: %s", year, stats[year])
        del df
    closes = pd.concat([pd.read_parquet(work / "closes" / f"{e}.parquet") for e in sorted(entities)
                        if (work / "closes" / f"{e}.parquet").exists()], ignore_index=True)
    closes[["entity", "session", "close"]].to_parquet(export_dir / "closes.parquet", index=False)
    manifest = {"version": VERSION, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "sealed_from": str(sealed.date()), "features": feats, "context_features": ctx_cols,
                "label_columns": label_cols, "horizons_sessions": list(HORIZONS), "universe_size": UNIVERSE_SIZE,
                "context_block": _block_version(),
                "years": stats, "entities": len(entities), "session_bars": "session-bars@2",
                "notes": "decision = 1h bar end; 4H features as of the last complete 4H bar (features_asof); "
                         "entry = next 1h bar open; returns exit at the close h sessions later; labels blanked "
                         "where their window reaches the sealed window."}
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["bars", "rows", "matrix", "all"], default="all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sec = securities(args.limit)
    if args.stage in ("bars", "all"):
        build_bars(sec, args.work_dir, workers=args.workers, force=args.force)
    if args.stage in ("rows", "all"):
        build_rows(sec, args.work_dir, workers=args.workers, force=args.force)
    if args.stage in ("matrix", "all"):
        build_matrix(args.work_dir, args.export_dir, securities())


if __name__ == "__main__":
    main()
