"""30m swing unit of the unified retrain (long and short rankers on the 30m multi-ticker universe).

User 2026-12-01: train every module in one notebook (the 30m deferral is lifted). Matrix: the 30m pipeline
rerun on the repaired raw bars with the gap-feature fix (`scripts/research_data/rebuild_swing_30m.py`;
the June 2026 matrix it replaces revealed the session's direction on 18% of rows through the gap feature).

Rows: one per (ticker, 30m bar); the decision is at the bar's END (timestamp + 30 min). Labels: the 30m swing
targets (2 = long swing, 0 = short swing) as pooled binary labels per side. Replay (fixed here, before any
run): 5 slots per side; entry at the next bar's open; fixed hold of 26 bars (2 sessions; the live policy's
cap is 48 bars) exiting at that bar's close; 10 bp round trip; marked at each session close.
Universe (@2, user 2026-12-03): the names live actually trades. @1 trained on the v3 list (212 tickers) while live
scores trading_universe.json tiers 1-2 (923 of 1,110), so ~940 listed names were never in training. @2 uses
trading_universe.json + v3 (1,152; `rebuild_swing_30m --universe live`). sector/market_cap_bucket stay "Unknown" as in
v3, so those encodings are unchanged. The export streams ticker chunks (the matrix is ~5x @1's 3.2M rows); Colab needs
a high-RAM runtime for this unit, like momentum.
Survivorship: still today's list, not point-in-time; delisted names are absent, so results lean optimistic. A PIT
universe would need 30m bars for the dead names (Alpaca keeps SIP bars for many delisted symbols).
Sealed: no row from 2026-10-01; labels and outcomes reaching it are blanked.
@3 (retrain audit 2026-12-14, research/retrain_audit_2026-12-14): the matrix is rebuilt with the gap fix
(gap_pct / gap_to_atr / overnight_ret were the previous BAR's change and blank on the 09:30 bar, so the label
builder's dropna removed every 10:00 decision; now the session's open vs the previous regular close), the
opening-gap fill rate (was always 0) and the 30m raw store caught up for the 238 names whose bars stopped
on 2026-04-14 / June (tier 3 and v3-only names; live only refreshes tiers 1-2). sector_id and
market_cap_bucket are dropped (always "Unknown"), plus feature hygiene and per-fold early stopping (xsec).
@4 (user 2026-12-15, checklist #51): arm X from context-block@3 (identity sectors: SEC SIC as of each filing,
not the monthly correlation pick; ctx_sector_margin gone). Same 30m matrix (IEX). The SIP rebuild is the next version.
@5 (user 2026-12-18: live SIP-quality bars come from the Schwab stream, so train on SIP): the same pipeline and
universe file rebuilt from the SIP 30m store (`Data/research/bars_30m_sip_split`, fetch_swing_30m_sip.py: same
rule as the IEX store, split adjustment, bar starts 09:30-16:00 ET; IEX carries 1-6% of SIP volume), and the
replay's entry/exit prices read from that same store (`raw_30m_dir`; export refuses a matrix built from another
store). Live must switch its 30m bars to the Schwab/SIP bars in the same release as this model (checklist #50).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from strategies.model_training.retrain import xsec
from strategies.model_training.retrain.common import (EARLY_STOPPING, HYGIENE_RULE, config_hash, feature_hygiene,
                                                       hygiene_rows, leak_screen, write_json)
from strategies.model_training.retrain.momentum_htf import CONTEXT_FEATURES

UNIT = "swing_30m"
HOLD_BARS = 26
CONFIG: dict[str, Any] = {
    "unit": UNIT,
    "version": "swing-30m-retrain@5",
    "context_block": "context-block@3",          # arm X columns; @2 votes complete from 2021; @3 identity sectors
    "source": "Data/research/swing_30m_sip_20261218",    # @5: SIP rebuild of @3's matrix (docstring)
    "raw_30m_dir": "Data/research/bars_30m_sip_split",   # bars behind the matrix AND the replay's prices
    "bundle_glob": "swing_*.parquet",
    "closes_file": "closes.parquet",
    "data_end": "2026-10-01",
    "hold_bars": HOLD_BARS,
    "labels": {
        "long": {"column": "y_long", "outcome": "ret_long", "report_label": "ret_long", "exit_col": "exit_ts",
                 "side": "long"},
        "short": {"column": "y_short", "outcome": "ret_short", "report_label": "ret_short", "exit_col": "exit_ts",
                  "side": "short"},
    },
    "model": {"objective": "binary:logistic", "tree_method": "hist", "learning_rate": 0.03, "max_depth": 6,
              "subsample": 0.75, "colsample_bytree": 0.7, "min_child_weight": 20, "gamma": 0.1, "reg_alpha": 0.1},
    "early_stopping": dict(EARLY_STOPPING),
    "hygiene": {**HYGIENE_RULE, "always_drop": ["sector_id", "market_cap_bucket"]},
    "seeds": {"long": 44, "short": 45},
    "folds": {"starts": ["2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01",
                         "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01"], "end": "2026-10-01",
              "embargo_sessions": 4},
    "selection_end": "2026-01-01",
    "policy": {"k": 5, "cost_bp": 10.0, "cadences": {"every_bar": None, "hourly": [f"{h}:00" for h in range(10, 17)]}},
    "leak_screen": {"clocks": ["11:00", "13:00"], "threshold": 0.25, "max_rows": 200_000},
    "report": {"top_frac": 0.025, "n_examples": 2, "example_bars": 65},
    "arms": {"base": [], "X": CONTEXT_FEATURES},
}


def _bar_outcomes(ticker: str, hold: int, raw_dir: Path) -> pd.DataFrame:
    """Per regular-session 30m bar (decision at its end): entry at the next bar's open (same or next session),
    exit at the close `hold` bars after the decision bar; daily closes for the marks."""
    from strategies.multi_ticker_swing.data.load_data import load_raw_30m

    b = load_raw_30m(ticker, raw_dir).sort_index()
    et = b.index.tz_convert("America/New_York")
    mins = et.hour * 60 + et.minute
    b = b[(mins >= 570) & (mins < 960)]                      # 09:30 <= start < 16:00 (no after-hours bar)
    b = b[~b.index.duplicated(keep="last")]
    et = b.index.tz_convert("America/New_York")
    sess = pd.Index(et.date).astype(str)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    n = len(b)
    i = np.arange(n)
    nxt = np.minimum(i + 1, n - 1)
    ex = i + hold
    ok = (i + 1 < n) & (ex < n)
    entry = np.where(ok, o[nxt], np.nan)
    exit_close = np.where(ok, c[np.minimum(ex, n - 1)], np.nan)
    bar_end = b.index + pd.Timedelta(minutes=30)
    out = pd.DataFrame({"ticker": ticker, "timestamp": b.index, "entry_px": entry,
                        "entry_session": np.where(ok, np.asarray(sess)[nxt], None),
                        "exit_ts": pd.Series(bar_end[np.minimum(ex, n - 1)]).where(ok).to_numpy(),
                        "ret_long": exit_close / entry - 1,
                        "session_close": pd.Series(c).groupby(np.asarray(sess)).transform("last").to_numpy(),
                        "bar_close": c})
    out["ret_short"] = -out["ret_long"]
    closes = pd.DataFrame({"entity": ticker, "session": np.asarray(sess), "close": c}).groupby(
        ["entity", "session"], as_index=False)["close"].last()
    return out, closes


def _location_features(m: pd.DataFrame, processed: Path) -> tuple[pd.DataFrame, list[str]]:
    """The live rankers' bar-location block (gap distances, liquidity zones, SPY's zones), built with the
    FIXED causal code (`signals.location_features`, 2026-11-26) from the rebuilt research features."""
    from strategies.multi_ticker_swing.models.export_for_colab import (_build_spy_location_context,
                                                                        _build_ticker_location_frame)

    cols_keep = ["open", "high", "low", "close", "volume", "atr_14", "ret_16", "market_regime_proxy"]

    def frame(t):
        f = pd.read_parquet(processed / f"{t.upper()}_features.parquet")
        f = f[[c for c in cols_keep if c in f.columns]].copy()
        f.index = pd.to_datetime(f.index, utc=True)
        return f.sort_index()

    loc = [_build_ticker_location_frame(t, g["timestamp"], frame(t)) for t, g in m.groupby("ticker")
           if (processed / f"{t.upper()}_features.parquet").exists()]
    loc = pd.concat([x for x in loc if len(x)], ignore_index=True)
    loc["timestamp"] = pd.to_datetime(loc["timestamp"], utc=True)
    cols = [c for c in loc.columns if c not in ("timestamp", "ticker")]
    m = m.merge(loc, on=["timestamp", "ticker"], how="left")
    if (processed / "SPY_features.parquet").exists():
        spy = _build_spy_location_context(pd.DatetimeIndex(m["timestamp"].unique()).sort_values(), frame("SPY"))
        spy["timestamp"] = pd.to_datetime(spy["timestamp"], utc=True)
        m = m.merge(spy, on="timestamp", how="left")
        cols += [c for c in spy.columns if c != "timestamp"]
    return m, cols


def _export_chunk(m: pd.DataFrame, src: Path, cfg: dict, feats0: list[str], ctx: tuple, raw_dir: Path) -> tuple:
    """One ticker chunk of the matrix -> (export frame, feature list, closes, leak-screen result)."""
    m = m.reset_index() if "timestamp" not in m.columns else m
    m["timestamp"] = pd.to_datetime(m["timestamp"], utc=True)
    feats = [c for c in feats0 if c in m.columns]
    m, loc_cols = _location_features(m, src / "processed_30m")
    feats += loc_cols
    parts, closes = [], []
    for t in sorted(m["ticker"].unique()):
        o, cl = _bar_outcomes(t, cfg["hold_bars"], raw_dir)
        parts.append(o)
        closes.append(cl)
    outc = pd.concat(parts, ignore_index=True)
    outc["timestamp"] = pd.to_datetime(outc["timestamp"], utc=True)
    df = m[["timestamp", "ticker", "target", *feats]].merge(outc, on=["ticker", "timestamp"], how="left")
    df["entity"] = df["ticker"]
    df["decision"] = df["timestamp"] + pd.Timedelta(minutes=30)
    et = df["timestamp"].dt.tz_convert("America/New_York")
    df["session"] = et.dt.strftime("%Y-%m-%d")
    end = pd.Timestamp(cfg["data_end"], tz="UTC")
    df = df[df["decision"] < end].reset_index(drop=True)
    df["y_long"] = np.where(df["target"].isna(), np.nan, (df["target"] == 2).astype(float))
    df["y_short"] = np.where(df["target"].isna(), np.nan, (df["target"] == 0).astype(float))
    # sealed window: blank outcomes whose exit reaches it, and labels within 5 sessions of it (pivot confirmation)
    late_exit = pd.to_datetime(df["exit_ts"], utc=True).isna() | (pd.to_datetime(df["exit_ts"], utc=True) >= end)
    df.loc[late_exit.to_numpy(), ["ret_long", "ret_short"]] = np.nan
    label_cut = end - pd.tseries.offsets.BDay(5)
    df.loc[(df["decision"] >= label_cut).to_numpy(), ["y_long", "y_short"]] = np.nan
    df["can_enter"] = np.isfinite(df["entry_px"].to_numpy(float))
    # re-check the June leak locally: features at fixed clocks vs the REST OF THE SESSION's move
    hh = df["decision"].dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    at = hh.isin(cfg["leak_screen"]["clocks"]).to_numpy()
    rest = pd.Series(df["session_close"].to_numpy(float)[at] / df["bar_close"].to_numpy(float)[at] - 1)
    scr = leak_screen(df.loc[at, feats].reset_index(drop=True).astype(float), rest, threshold=0.25)
    if scr["leaks"]:
        raise RuntimeError(f"30m features leak the rest of the session: {[x['feature'] for x in scr['leaks']]}")
    # context block (stock + sector + market), as of the previous session's 20:00 ET row
    join_stock_block, join_market_block, stock_ctx, market_ctx = ctx
    js = join_stock_block(df[["decision", "ticker"]], stock_ctx, ts_col="decision")
    jm = join_market_block(df[["decision"]], market_ctx, ts_col="decision")
    for c in CONTEXT_FEATURES:
        df[c] = (js[c] if c in js.columns else jm[c]).to_numpy("float32")
    out = df.drop(columns=["timestamp", "target", "session_close", "bar_close"]).rename(columns={"decision": "timestamp"})
    num = feats + CONTEXT_FEATURES + ["y_long", "y_short", "ret_long", "ret_short", "entry_px"]
    out[num] = out[num].astype("float32")
    return out, feats, closes, scr


def export_bundle(repo: Path, out_dir: Path, cfg: dict = CONFIG, chunk: int = 150) -> dict:
    """Stream the matrix in ticker chunks (each chunk: location features, outcomes, leak screen, context join),
    writing swing_<year>_<chunk>.parquet parts, so a ~16M-row matrix never sits in memory at once."""
    import pyarrow.parquet as pq

    from signals.group_state.feature_block import BLOCK_VERSION, MARKET_FILE, STOCK_FILE, join_market_block, \
        join_stock_block
    from strategies.multi_ticker_swing.config.pipeline_config import FEATURE_COLUMNS

    src = repo / cfg["source"]
    built = json.loads((src / "manifest.json").read_text())
    raw_dir = (repo / cfg["raw_30m_dir"]).resolve()
    built_raw = Path(built["raw_30m_dir"])
    if (built_raw if built_raw.is_absolute() else repo / built_raw).resolve() != raw_dir:
        raise RuntimeError(f"matrix {src} was built from {built['raw_30m_dir']}, the unit prices trades from "
                           f"{cfg['raw_30m_dir']}: features and replay prices must come from the same bars")
    mpath = src / "training_matrix.parquet"
    tickers = sorted(set(pq.read_table(mpath, columns=["ticker"]).column("ticker").to_pylist()))
    if BLOCK_VERSION != cfg["context_block"]:
        raise RuntimeError(f"context block is {BLOCK_VERSION}, the unit expects {cfg['context_block']}")
    ctx = (join_stock_block, join_market_block, pd.read_parquet(STOCK_FILE), pd.read_parquet(MARKET_FILE))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    rows, ents, lo, hi, ylong, yshort, ctx_cov, n_checked, max_rho = 0, set(), None, None, [], [], [], 0, 0.0
    feats, closes, samples = None, [], []
    for k in range(0, len(tickers), chunk):
        part_t = tickers[k:k + chunk]
        m = pd.read_parquet(mpath, filters=[("ticker", "in", part_t)])
        out, feats_k, cl, scr = _export_chunk(m, src, cfg, list(FEATURE_COLUMNS), ctx, raw_dir)
        if feats is None:
            feats = feats_k
        elif feats_k != feats:
            raise RuntimeError(f"feature list differs in ticker chunk {k // chunk}")
        closes += cl
        n_sample = -(-cfg["hygiene"]["sample_rows"] * len(part_t) // len(tickers))
        samples.append(hygiene_rows(out[["timestamp", *feats]], before=cfg["selection_end"], n=n_sample, seed=k))
        for year, part in out.groupby(out["timestamp"].dt.year):
            part.to_parquet(out_dir / f"swing_{year}_{k // chunk:02d}.parquet", index=False, row_group_size=200_000)
        rows += len(out)
        ents |= set(out["entity"].unique())
        lo = min(lo, out["timestamp"].min()) if lo is not None else out["timestamp"].min()
        hi = max(hi, out["timestamp"].max()) if hi is not None else out["timestamp"].max()
        ylong.append((out["y_long"].sum(), out["y_long"].notna().sum()))
        yshort.append((out["y_short"].sum(), out["y_short"].notna().sum()))
        ctx_cov.append((out[CONTEXT_FEATURES[0]].notna().sum(), len(out)))
        n_checked += scr["n_checked"]
        top = scr.get("top") or []
        max_rho = max(max_rho, max((abs(x["rho_rest_of_day"]) for x in top), default=0.0))
        del m, out
    pd.concat(closes, ignore_index=True).to_parquet(out_dir / cfg["closes_file"], index=False)
    hygiene = feature_hygiene(pd.concat(samples, ignore_index=True), feats, cfg["hygiene"])
    rate = lambda xs: float(sum(a for a, _ in xs) / max(sum(b for _, b in xs), 1))  # noqa: E731
    meta = {"unit": UNIT, "features": hygiene["kept"], "hygiene": hygiene, "arm_features": cfg["arms"],
            "config_hash": config_hash(cfg),
            "rows": int(rows), "tickers": len(ents), "span": [str(lo), str(hi)], "matrix_built": built,
            "local_rest_of_session_screen": {"n_checked": n_checked, "max_abs_rho": max_rho},
            "label_rates": {"long": rate(ylong), "short": rate(yshort)},
            "context_coverage": rate(ctx_cov)}
    write_json(out_dir / "bundle_manifest.json", meta)
    return {"rows": meta["rows"], "features": len(meta["features"]), "span": meta["span"]}


def run(bundle_dir: Path, out_dir: Path, **kw) -> dict[str, Any]:
    return xsec.run(bundle_dir, out_dir, cfg=CONFIG, **kw)
