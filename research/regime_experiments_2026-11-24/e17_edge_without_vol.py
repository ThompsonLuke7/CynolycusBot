"""E17: take volatility out — is the momentum model's edge different in volatile vs calm markets?

Pre-registered 2026-11-27 ~03:40 ET, before any result was computed. User: "volatility is something we
can model, but when we take that out there's no edge whatsoever, so what's the difference between a
volatile and a non-volatile state?"

Two scale-free measures, so bigger moves cannot masquerade as more edge:
  IC     per 4H bar, the rank correlation between the model's score and each name's 20-session
         forward return (1 = perfect ordering, 0 = none). Ranks ignore how big the moves are.
  SEL_z  per bar, (mean forward return of the top 10 - mean of all names) / cross-sectional SD of
         forward returns that bar: the selection gain in units of that bar's dispersion.
  DISP   cross-sectional SD of forward returns (how far apart winners and losers end up); this is the
         part that volatility DOES scale, and what turns a given IC into dollars.
Data: E7-M/E15's Stage 3 validation bars (momentum slot L2_20__pit, 2019-03..2026-04, sealed test never
loaded). Conditioning: Nasdaq-100 20-day realised vol tercile and the long-history vote state, both at
the last close strictly before the bar's session.
Test: high-vol tercile minus low-vol tercile, and RISK_OFF+CRISIS minus RISK_ON, for IC and SEL_z, with
E7-M's 4-week block bootstrap (1,000 draws). "Edge differs by state" only if the CI excludes 0.

    PYTHONPATH=.:research/regime_experiments_2026-11-24 .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e17_edge_without_vol.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_momentum_policy as e7  # noqa: E402
import regime_common as rc  # noqa: E402

from strategies.momentum_expansion.ablation import eval_stage2 as E  # noqa: E402
from strategies.momentum_expansion.ablation.export_stage2 import FINAL_TEST_START  # noqa: E402

SEED = 20261127
DRAWS = 1000
K = 10


def per_bar() -> pd.DataFrame:
    panel = E.load_panel(e7.RESULTS, e7.MATRIX, [e7.ARM])
    test_start = pd.Timestamp(FINAL_TEST_START, tz="UTC")
    p = E.before(panel, test_start - pd.Timedelta(days=E.embargo_days(e7.H)))
    del panel
    if p.bar_ts.max() >= test_start:
        raise RuntimeError("sealed test bars reached the analysis")
    score, fret = p.score[e7.ARM], p.col[f"fret_{e7.H}"].astype(np.float64)
    valid = np.isfinite(score) & np.isfinite(fret)
    rows = np.flatnonzero(valid)
    ic = E.bar_ic(p.bar, p.n_bars, np.where(valid, score, np.nan), np.where(valid, fret, np.nan))
    n = np.bincount(p.bar[rows], minlength=p.n_bars).astype(float)
    s1 = np.bincount(p.bar[rows], fret[rows], minlength=p.n_bars)
    s2 = np.bincount(p.bar[rows], fret[rows] ** 2, minlength=p.n_bars)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_all = s1 / n
        disp = np.sqrt(np.maximum(s2 / n - mean_all ** 2, 0))
    order, pos = E._positions(p.bar, score, valid)
    top = E._bar_mean(p.bar, p.n_bars, fret, order[pos < K])
    df = pd.DataFrame({"ic": ic, "disp": disp, "sel_z": (top - mean_all) / disp, "sel_raw": top - mean_all},
                      index=p.bar_ts)
    df["block"] = E._blocks(p.bar_ts, e7.H)
    df.loc[n < E.MIN_PAIRS, ["ic", "disp", "sel_z", "sel_raw"]] = np.nan
    return df.dropna()


def attach_states(df: pd.DataFrame) -> pd.DataFrame:
    fr, _ = rc.build_frame("ndx")
    fr = fr.loc[:, ~fr.columns.duplicated()]
    vol = (rc.rv20(fr["ndx"]) * np.sqrt(252)).dropna()
    st = fr["state"].dropna()
    sess = df.index.tz_convert("America/New_York").normalize().tz_localize(None)
    iv = np.searchsorted(vol.index.asi8, sess.asi8, side="left") - 1
    ist = np.searchsorted(st.index.asi8, sess.asi8, side="left") - 1
    df = df.assign(vol=np.where(iv >= 0, vol.to_numpy()[np.maximum(iv, 0)], np.nan),
                   state=np.where(ist >= 0, st.to_numpy()[np.maximum(ist, 0)], None))
    df["vol_t"] = pd.qcut(df["vol"], 3, labels=["low_vol", "mid_vol", "high_vol"])
    return df


def diff_ci(df: pd.DataFrame, a: pd.Series, b: pd.Series, col: str, rng) -> list[float]:
    blocks = np.unique(df["block"].to_numpy(), return_inverse=True)[1]
    groups = [np.flatnonzero(blocks == g) for g in range(blocks.max() + 1)]
    y, am, bm = df[col].to_numpy(), a.to_numpy(), b.to_numpy()
    est = y[am].mean() - y[bm].mean()
    out = np.empty(DRAWS)
    for k in range(DRAWS):
        m = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        ya, yb = y[m][am[m]], y[m][bm[m]]
        out[k] = ya.mean() - yb.mean() if len(ya) and len(yb) else np.nan
    return [float(est), float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def main() -> int:
    rng = np.random.default_rng(SEED)
    df = attach_states(per_bar())
    res = {"bars": int(len(df)), "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
           "overall": df[["ic", "sel_z", "sel_raw", "disp"]].mean().round(4).to_dict()}
    for key, col in (("by_vol_tercile", "vol_t"), ("by_state", "state")):
        res[key] = df.groupby(col, observed=True).agg(bars=("ic", "size"), ic=("ic", "mean"), sel_z=("sel_z", "mean"),
                                                      sel_raw=("sel_raw", "mean"), disp=("disp", "mean"),
                                                      share_ic_pos=("ic", lambda s: (s > 0).mean())).round(4).to_dict("index")
    hv, lv = df["vol_t"] == "high_vol", df["vol_t"] == "low_vol"
    off, on = df["state"].isin(["RISK_OFF", "CRISIS"]), df["state"] == "RISK_ON"
    res["tests"] = {f"{name}_{col}": diff_ci(df, a, b, col, rng)
                    for name, a, b in (("highvol_minus_lowvol", hv, lv), ("riskoff_minus_riskon", off, on))
                    for col in ("ic", "sel_z", "disp")}
    (rc.OUT / "e17_edge_without_vol_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
