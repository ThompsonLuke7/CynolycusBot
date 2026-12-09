"""Outcomes and every hypothesis of 03_preregistration.md (with Amendments 1-2). Run ONCE on all sessions.

Guards: refuses to run if the pre-registration's SHA-256 differs from FROZEN_SHA256, or if any of the 62 sessions lacks
events (unless it is listed as excluded by 06_events.py). `--self-test` exercises the outcome race and the statistics
on synthetic data only, so the code can be checked without computing a single real outcome.

Writes outputs/results.json, outputs/results.md, and Data/research/es_book_levels/events_outcomes_k{...}.parquet.

    .venv/bin/python research/es_book_levels_2026-12-06/07_tests.py --self-test
    .venv/bin/python research/es_book_levels_2026-12-06/07_tests.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "Data" / "research" / "es_book_levels"
OUT = HERE / "outputs"
PREREG = HERE / "03_preregistration.md"
FROZEN_SHA256 = "7855090679a5967e60f4bed5471c7c05a8453c2dc893d64e321f5d0ce08a3c50"   # after Amendment 2
SEED, B = 20261206, 2000
NS_MIN = 60_000_000_000
HORIZON = 30


# ---------------------------------------------------------------------------------------------------- outcomes
def race(closes: np.ndarray, L: float, s: int, D: float) -> str:
    """First close >= D back on the approach side (HOLD) or >= D through (BREAK); else TIMEOUT."""
    for c in closes:
        if (s > 0 and c <= L - D) or (s < 0 and c >= L + D):
            return "HOLD"
        if (s > 0 and c >= L + D) or (s < 0 and c <= L - D):
            return "BREAK"
    return "TIMEOUT"


def add_outcomes(ev: pd.DataFrame, bars_by_session: dict) -> pd.DataFrame:
    out = []
    for r in ev.itertuples(index=False):
        bars = bars_by_session[r.session]
        after = bars[(bars.index > r.bar_end) & (bars.index <= r.bar_end + HORIZON * NS_MIN)]
        D = max(0.15, 1.5 * r.k) * r.atr_es
        out.append(race(after["close"].to_numpy(), r.L, r.s, D))
    return ev.assign(outcome=out, hold=[o == "HOLD" for o in out])


# ---------------------------------------------------------------------------------------------------- statistics
def _counts(df: pd.DataFrame, sessions: list[str], mask: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    d = df[mask & df["outcome"].isin(["HOLD", "BREAK"])]
    g = d.groupby("session")["hold"].agg(["sum", "count"]).reindex(sessions, fill_value=0)
    return g["sum"].to_numpy(float), g["count"].to_numpy(float)


def _resamples(n_sessions: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n_sessions, np.full(n_sessions, 1 / n_sessions), size=B).astype(float)


def diff_test(df: pd.DataFrame, a: pd.Series, b: pd.Series, W: np.ndarray, sessions: list[str]) -> dict:
    """Pooled hold(a) - hold(b); session bootstrap (shared resample matrix W)."""
    ha, na = _counts(df, sessions, a)
    hb, nb = _counts(df, sessions, b)
    est = ha.sum() / na.sum() - hb.sum() / nb.sum() if na.sum() and nb.sum() else np.nan
    A, Bn = W @ na, W @ nb
    ok = (A > 0) & (Bn > 0)
    d = (W @ ha)[ok] / A[ok] - (W @ hb)[ok] / Bn[ok]
    return {"est": est, "n_a": int(na.sum()), "n_b": int(nb.sum()),
            "hold_a": ha.sum() / na.sum() if na.sum() else np.nan, "hold_b": hb.sum() / nb.sum() if nb.sum() else np.nan,
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [np.nan, np.nan],
            "p_one_sided": float((d <= 0).mean()) if len(d) else np.nan, "se": float(d.std()) if len(d) else np.nan,
            "mde80": float(2.80 * d.std()) if len(d) else np.nan, "dropped_resamples": int((~ok).sum()), "_boot": d, "_ok": ok}


def slope_test(df: pd.DataFrame, x: str, W: np.ndarray, sessions: list[str]) -> dict:
    d = df[df["outcome"].isin(["HOLD", "BREAK"])]
    agg = d.assign(y=d["hold"].astype(float), xy=d[x] * d["hold"], xx=d[x] ** 2).groupby("session").agg(
        n=("y", "size"), sx=(x, "sum"), sy=("y", "sum"), sxy=("xy", "sum"), sxx=("xx", "sum")).reindex(sessions, fill_value=0)

    def slope(n, sx, sy, sxy, sxx):
        return (sxy - sx * sy / n) / (sxx - sx ** 2 / n)

    est = slope(*(agg[c].sum() for c in ("n", "sx", "sy", "sxy", "sxx")))
    boot = slope(*(W @ agg[c].to_numpy(float) for c in ("n", "sx", "sy", "sxy", "sxx")))
    boot = boot[np.isfinite(boot)]
    return {"est": float(est), "n": int(agg["n"].sum()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_one_sided": float((boot <= 0).mean()), "se": float(boot.std()), "mde80": float(2.80 * boot.std())}


def shuffle_null(df: pd.DataFrame, label: str, observed: float) -> float:
    """Permute the label across all events (breaks any within-session link); p = share of permuted diffs >= observed."""
    d = df[df["outcome"].isin(["HOLD", "BREAK"])]
    y, lab = d["hold"].to_numpy(float), d[label].to_numpy(bool)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(B):
        p = rng.permutation(lab)
        if p.any() and (~p).any():
            diffs.append(y[p].mean() - y[~p].mean())
    return float((np.array(diffs) >= observed).mean())


def holm(ps: dict, alpha: float = 0.05) -> dict:
    order = sorted(ps, key=ps.get)
    out, stop = {}, False
    for i, k in enumerate(order):
        ok = (not stop) and ps[k] <= alpha / (len(order) - i)
        stop = stop or not ok
        out[k] = ok
    return out


def label_h1(t: dict) -> str:
    if t["ci"][0] > 0 and t["est"] >= 0.05:
        return "SUPPORTED"
    return "not measurable here (MDE80 > 10 pp)" if t["mde80"] > 0.10 else "no effect at this resolution"


def run_tests(ev: dict[float, pd.DataFrame]) -> dict:
    e = ev[0.10]
    sessions = sorted(e["session"].unique())
    W = _resamples(len(sessions))
    real, plc = e[e["set"] == "REAL"], e[e["set"] == "PLACEBO"]
    R = lambda df, col: (df[col].astype(bool), ~df[col].astype(bool))
    res: dict = {"sessions": len(sessions)}
    for name, df in (("real", real), ("placebo", plc)):
        res[f"outcomes_{name}"] = df["outcome"].value_counts().to_dict()
    h1 = diff_test(real, *R(real, "wall"), W, sessions)
    h1p = diff_test(plc, *R(plc, "wall"), W, sessions)
    ok = h1["_ok"] & h1p["_ok"]
    dd = h1["_boot"][ok[h1["_ok"]]] - h1p["_boot"][ok[h1p["_ok"]]] if ok.any() else np.array([])
    res["H1"] = {**h1, "label": label_h1(h1), "shuffle_p": shuffle_null(real, "wall", h1["est"]) if np.isfinite(h1["est"]) else np.nan,
                 "placebo": h1p,
                 "real_minus_placebo": {"est": h1["est"] - h1p["est"],
                                        "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))] if len(dd) else [np.nan, np.nan]},
                 "as_registered_wall": diff_test(real, *R(real, "wall_reg"), W, sessions),
                 "amendment1_wall": diff_test(real, *R(real, "wall_a1"), W, sessions)}
    for k in (0.05, 0.20):
        rk = ev[k][ev[k]["set"] == "REAL"]
        res["H1"][f"k={k}"] = diff_test(rk, *R(rk, "wall"), _resamples(len(sessions)), sessions)
    pre = real[real["prewall"]]
    res["H2"] = diff_test(pre, pre["held"], ~pre["held"], W, sessions)
    res["H3"] = diff_test(pre, pre["absorbed"], ~pre["absorbed"], W, sessions)
    res["H4a"] = slope_test(real, "S", W, sessions)
    res["H4b"] = diff_test(real, real["layers"] == 3, real["layers"] == 1, W, sessions)
    res["H5"] = diff_test(real, real["chop"], ~real["chop"], W, sessions)
    res["H5_secondary"] = {
        "agree_high_vs_low": diff_test(real, real["agree"] >= real["agree_cut"], real["agree"] < real["agree_cut"], W, sessions),
        "vix_high_vs_low": diff_test(real, real["vix_pct"] >= 0.5, real["vix_pct"] < 0.5, W, sessions),
        "vixy_up_vs_down": diff_test(real, real["vixy_ret"] > 0, real["vixy_ret"] <= 0, W, sessions),
        "regime_4plus_vs_0to3": diff_test(real, real["regime_votes"] >= 4, real["regime_votes"] <= 3, W, sessions)}
    res["holm"] = holm({h: res[h]["p_one_sided"] for h in ("H2", "H3", "H4a", "H5")})
    res["descriptive_not_preregistered"] = {
        "real_vs_placebo_hold": diff_test(e, e["set"] == "REAL", e["set"] == "PLACEBO", W, sessions),
        "hold_by_anchor_layer": real[real.outcome.isin(["HOLD", "BREAK"])].groupby("layer")["hold"].agg(["mean", "size"]).to_dict()}
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# ---------------------------------------------------------------------------------------------------- self-test
def self_test() -> None:
    assert race(np.array([100.0, 101.0, 98.4]), 100.0, 1, 1.5) == "HOLD"
    assert race(np.array([100.5, 101.6]), 100.0, 1, 1.5) == "BREAK"
    assert race(np.array([100.5, 99.0, 101.4]), 100.0, 1, 1.5) == "TIMEOUT"
    assert race(np.array([99.0, 101.6]), 100.0, -1, 1.5) == "HOLD"
    rng = np.random.default_rng(1)
    rows = []
    for si in range(40):
        for j in range(12):
            wall = rng.random() < 0.2
            rows.append({"session": f"S{si:02d}", "set": "REAL" if j < 10 else "PLACEBO", "wall": wall, "wall_reg": wall,
                         "wall_a1": wall, "prewall": rng.random() < 0.4, "held": rng.random() < 0.8, "absorbed": rng.random() < 0.3,
                         "S": rng.random() * 3, "layers": rng.integers(1, 4), "chop": rng.random() < 0.6,
                         "agree": rng.random(), "agree_cut": 0.5, "vix_pct": rng.random(), "vixy_ret": rng.normal(),
                         "regime_votes": rng.integers(0, 7), "layer": "OPT"})
    df = pd.DataFrame(rows)
    df["outcome"] = np.where(rng.random(len(df)) < 0.5 + 0.25 * df["wall"], "HOLD", "BREAK")
    df["hold"] = df["outcome"] == "HOLD"
    res = run_tests({0.10: df, 0.05: df, 0.20: df})
    h1 = res["H1"]
    assert h1["ci"][0] < h1["est"] < h1["ci"][1] and h1["est"] > 0.1, h1["est"]
    assert abs(res["H5"]["est"]) < 0.15 and res["H5"]["ci"][0] < 0 < res["H5"]["ci"][1]
    print("self-test passed:", json.dumps(_clean({"H1": {k: h1[k] for k in ("est", "ci", "mde80", "label", "shuffle_p")},
                                                  "H5": {k: res["H5"][k] for k in ("est", "ci")}}), default=float))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    sha = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if sha != FROZEN_SHA256:
        raise SystemExit(f"pre-registration changed: {sha} != frozen {FROZEN_SHA256}")
    summary = json.loads((DATA / "events_sessions.json").read_text())
    if summary["missing_es"]:
        raise SystemExit(f"{len(summary['missing_es'])} sessions have no ES data yet; the test runs once, on all sessions")
    ev = {k: pd.read_parquet(DATA / f"events_k{int(round(k * 100)):03d}.parquet") for k in (0.10, 0.05, 0.20)}
    bars = {s: pd.read_parquet(DATA / "es_sessions" / s / "bars.parquet").set_index("bar_end")
            for s in ev[0.10]["session"].unique()}
    for k in ev:
        ev[k] = add_outcomes(ev[k], bars)
        ev[k].to_parquet(DATA / f"events_outcomes_k{int(round(k * 100)):03d}.parquet", index=False)
    res = {"prereg_sha256": sha, "excluded": summary["excluded"], **run_tests(ev)}
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1, default=float))
    print(json.dumps(_clean(res), indent=1, default=float))


if __name__ == "__main__":
    main()
