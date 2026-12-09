"""EXPLORATORY, NOT PRE-REGISTERED (written after 07_tests.py ran): how much of each hold rate is the start position?

The outcome race starts at the touch bar's close M0, which usually sits on the approach side of the level, so the HOLD
line (D back) is nearer than the BREAK line (D through). For a driftless random walk the chance of reaching the HOLD
line first is p_rw = distance to BREAK / (distance to HOLD + distance to BREAK) (gambler's ruin). Excess hold =
HOLD indicator - p_rw. Group differences in excess hold use the same session bootstrap as 07_tests.py.

    .venv/bin/python research/es_book_levels_2026-12-06/08_mechanical_baseline.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t07", HERE / "07_tests.py")
t07 = importlib.util.module_from_spec(_spec)
sys.modules["t07"] = t07
_spec.loader.exec_module(t07)


def with_baseline(k: float) -> pd.DataFrame:
    ev = pd.read_parquet(t07.DATA / f"events_outcomes_k{int(round(k * 100)):03d}.parquet")
    m0 = []
    for r in ev.itertuples(index=False):
        bars = pd.read_parquet(t07.DATA / "es_sessions" / r.session / "bars.parquet", columns=["bar_end", "close"])
        m0.append(float(bars.set_index("bar_end").at[r.bar_end, "close"]))
    ev["m0"] = m0
    D = np.maximum(0.15, 1.5 * ev["k"]) * ev["atr_es"]
    to_hold = np.where(ev["s"] > 0, ev["m0"] - (ev["L"] - D), (ev["L"] + D) - ev["m0"])
    to_break = np.where(ev["s"] > 0, (ev["L"] + D) - ev["m0"], ev["m0"] - (ev["L"] - D))
    ev["p_rw"] = np.clip(to_break / (to_hold + to_break), 0, 1)
    ev["excess"] = ev["hold"].astype(float) - ev["p_rw"]
    return ev[ev["outcome"].isin(["HOLD", "BREAK"])]


def excess_diff(df: pd.DataFrame, a: pd.Series, b: pd.Series, W: np.ndarray, sessions: list[str]) -> dict:
    def sums(mask):
        g = df[mask].groupby("session")["excess"].agg(["sum", "count"]).reindex(sessions, fill_value=0)
        return g["sum"].to_numpy(float), g["count"].to_numpy(float)
    sa, na = sums(a)
    sb, nb = sums(b)
    A, Bn = W @ na, W @ nb
    ok = (A > 0) & (Bn > 0)
    d = (W @ sa)[ok] / A[ok] - (W @ sb)[ok] / Bn[ok]
    return {"excess_a": sa.sum() / na.sum(), "n_a": int(na.sum()), "excess_b": sb.sum() / nb.sum(), "n_b": int(nb.sum()),
            "diff": sa.sum() / na.sum() - sb.sum() / nb.sum(),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p_one_sided": float((d <= 0).mean())}


def main() -> None:
    ev = with_baseline(0.10)
    sessions = sorted(ev["session"].unique())
    W = t07._resamples(len(sessions))
    real, plc = ev[ev["set"] == "REAL"], ev[ev["set"] == "PLACEBO"]
    out = {"mean_p_rw": {"REAL": real["p_rw"].mean(), "PLACEBO": plc["p_rw"].mean()},
           "hold_rate": {"REAL": real["hold"].mean(), "PLACEBO": plc["hold"].mean()},
           "excess_hold": {"REAL": real["excess"].mean(), "PLACEBO": plc["excess"].mean()},
           "real_vs_placebo": excess_diff(ev, ev["set"] == "REAL", ev["set"] == "PLACEBO", W, sessions),
           "H1_wall": excess_diff(real, real["wall"], ~real["wall"], W, sessions),
           "H4b_3_vs_1_layers": excess_diff(real, real["layers"] == 3, real["layers"] == 1, W, sessions),
           "H5_chop_vs_trend": excess_diff(real, real["chop"], ~real["chop"], W, sessions),
           "OPT_vs_TA_anchor": excess_diff(real, real["layer"] == "OPT", real["layer"] == "TA", W, sessions)}
    (t07.OUT / "mechanical_baseline.json").write_text(json.dumps(t07._clean(out), indent=1, default=float))
    print(json.dumps(t07._clean(out), indent=1, default=float))


if __name__ == "__main__":
    main()
