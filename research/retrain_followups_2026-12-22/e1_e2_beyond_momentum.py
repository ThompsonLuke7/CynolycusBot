"""E1 (momentum / Meta beyond plain momentum) and E2 (HTF as timing inside momentum's top quintile).

Rules fixed in 00_preregistration.md before this ran. Rows: OOF scores at the 16:00 ET decisions with can_enter
(the same rows as the retrain review's replay). Baselines use only closes from prior sessions.
Writes outputs/e1_baselines.csv, outputs/e1_model_beyond_12_1.csv, outputs/e2_htf_timing.csv.

Run: .venv/bin/python -I research/retrain_followups_2026-12-22/e1_e2_beyond_momentum.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REVIEW = REPO / "research" / "retrain_review_2026-12-21"
sys.path.insert(0, str(REVIEW))
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from common import per_time_ic, unit_config, week_block_ci

OUT = HERE / "outputs"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REVIEW / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


charts = _load("charts", "02_charts.py")          # decision_rows: the review's 16:00 decision frame
score = _load("scorecard", "01_scorecard.py")      # replay_daily: the review's top-k replay marked daily


def baselines(closes: pd.DataFrame) -> pd.DataFrame:
    """entity, session -> momentum baselines known before that session (row shifts, as in 01_scorecard)."""
    c = closes.sort_values(["entity", "session"]).copy()
    g = c.groupby("entity", sort=False)["close"]
    c["mom_12_1"] = g.shift(22) / g.shift(253) - 1
    c["mom_6_1"] = g.shift(22) / g.shift(127) - 1
    prev = g.shift(1)
    c["hi52"] = prev / prev.groupby(c["entity"], sort=False).transform(lambda s: s.rolling(252, min_periods=200).max())
    ret = (c["close"] / prev - 1).groupby(c["entity"], sort=False).shift(22)   # returns of days t-22 and earlier
    win = 231                                                                  # days t-252 .. t-22
    gb = lambda x: x.groupby(c["entity"], sort=False).transform(lambda s: s.rolling(win, min_periods=200).sum())
    n = gb(ret.notna().astype(float))
    up, dn = gb((ret > 0).astype(float)), gb((ret < 0).astype(float))
    c["fip_id"] = np.sign(c["mom_12_1"]) * (dn - up) / n
    return c[["entity", "session", "mom_12_1", "mom_6_1", "hi52", "fip_id"]]


def rank_pct(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("timestamp")[col].rank(pct=True)


def residual_on(df: pd.DataFrame, y: str, x: str) -> pd.Series:
    """Within each decision: rank(y) minus its OLS fit on rank(x)."""
    ry, rx = rank_pct(df, y), rank_pct(df, x)
    t = df["timestamp"]
    mx, my = rx.groupby(t).transform("mean"), ry.groupby(t).transform("mean")
    cov = ((rx - mx) * (ry - my)).groupby(t).transform("sum")
    var = ((rx - mx) ** 2).groupby(t).transform("sum")
    return ry - my - (cov / var) * (rx - mx)


def ic_row(ic: pd.Series, sel: pd.Timestamp) -> dict:
    out = {}
    idx = pd.to_datetime(ic.index, utc=True)
    for name, part in (("selection", ic[idx < sel]), ("holdout", ic[idx >= sel])):
        lo, hi = week_block_ci(part)
        out.update({f"{name}_ic": part.mean(), f"{name}_lo": lo, f"{name}_hi": hi})
    by_year = ic[idx < sel].groupby(idx[idx < sel].year).mean()
    out["selection_years_positive"] = float((by_year > 0).mean())
    out["by_year"] = {int(k): round(float(v), 4) for k, v in ic.groupby(idx.year).mean().items()}
    return out


def gap_row(a: pd.Series, b: pd.Series, sel: str) -> dict:
    d = (a - b).dropna()
    out = {}
    for name, part in (("selection", d[d.index < sel]), ("holdout", d[d.index >= sel])):
        lo, hi = week_block_ci(part)
        out.update({f"{name}_gap_bp": part.mean() * 1e4, f"{name}_gap_lo_bp": lo * 1e4,
                    f"{name}_gap_hi_bp": hi * 1e4})
    return out


def frame_for(unit: str, variant: str, base: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    cfg = unit_config(unit)
    f, lab = charts.decision_rows(unit, variant, cfg)
    f = f[f["can_enter"].astype(bool)].merge(base, on=["entity", "session"], how="left")
    return f, lab, cfg


def e1(unit: str, variant: str, base: pd.DataFrame, closes: pd.DataFrame) -> tuple[list[dict], dict]:
    f, lab, cfg = frame_for(unit, variant, base)
    sel = pd.Timestamp(cfg["selection_end"], tz="UTC")
    label = lab["report_label"]
    rows_all = len(f)
    f = f.dropna(subset=["mom_12_1", "score", label]).copy()
    f["neg_fip"] = -f["fip_id"]
    f["frog"] = (rank_pct(f, "mom_12_1") + rank_pct(f, "neg_fip")) / 2
    base_rows = []
    for col in ("score", "control", "mom_12_1", "mom_6_1", "hi52", "neg_fip", "frog"):
        r = {"variant": variant, "score": col, "rows_kept_share": len(f) / rows_all}
        r.update(ic_row(per_time_ic(f, col, label), sel))
        base_rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    f["resid"] = residual_on(f, "score", "mom_12_1")
    f["blend"] = (rank_pct(f, "score") + rank_pct(f, "mom_12_1")) / 2
    res = {"variant": variant, "test": "E1b residual IC (score beyond mom_12_1)"}
    res.update(ic_row(per_time_ic(f, "resid", label), sel))
    res["works"] = bool(res["selection_lo"] > 0 and res["holdout_lo"] > 0 and res["selection_years_positive"] >= 2 / 3)
    side = -1 if lab.get("side") == "short" else 1
    daily = {c: score.replay_daily(f, c, lab["outcome"], closes, cfg, lab["exit_col"], side)
             for c in ("blend", "mom_12_1", "score")}
    blend = {"variant": variant, "test": "E1c blend(score, mom_12_1) top-10 vs mom_12_1 top-10"}
    blend.update(gap_row(daily["blend"], daily["mom_12_1"], cfg["selection_end"]))
    if blend["selection_gap_bp"] > 0 and blend["holdout_gap_bp"] > 0:
        blend["verdict"] = "Works" if blend["holdout_gap_lo_bp"] > 0 else "Can't tell yet"
    else:
        blend["verdict"] = "Doesn't work"
    for r in (res, blend):
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return base_rows, [res, blend]


def e2(base: pd.DataFrame, closes: pd.DataFrame) -> list[dict]:
    f, lab, cfg = frame_for("momentum_htf_1h", "htf_PIV", base)
    sel = pd.Timestamp(cfg["selection_end"], tz="UTC")
    label = lab["report_label"]
    f = f.dropna(subset=["mom_12_1"]).copy()
    f["mom_pct"] = rank_pct(f, "mom_12_1")
    sub = f[f["mom_pct"] >= 0.8]
    sub = sub[sub.groupby("timestamp")["entity"].transform("size") >= 25]
    rows = []
    for col in ("score", "control"):
        r = {"test": f"E2a IC inside mom_12_1 top quintile: {col}", "decisions": sub["timestamp"].nunique()}
        r.update(ic_row(per_time_ic(sub, col, label), sel))
        rows.append(r)
    rows[0]["works"] = bool(rows[0]["selection_lo"] > 0 and rows[0]["holdout_lo"] > 0
                            and rows[0]["selection_ic"] > rows[1]["selection_ic"]
                            and rows[0]["holdout_ic"] > rows[1]["holdout_ic"])
    f["htf_in_leaders"] = np.where(f["mom_pct"] >= 0.8, f["score"], np.nan)
    d_htf = score.replay_daily(f, "htf_in_leaders", lab["outcome"], closes, cfg, lab["exit_col"], 1)
    d_mom = score.replay_daily(f, "mom_12_1", lab["outcome"], closes, cfg, lab["exit_col"], 1)
    r = {"test": "E2b top-10 by HTF inside the leaders vs top-10 by mom_12_1 (10-session hold)"}
    r.update(gap_row(d_htf, d_mom, cfg["selection_end"]))
    rows.append(r)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = unit_config("momentum_htf_1h")
    closes = charts.closes_for("momentum_htf_1h", cfg)
    base = baselines(closes)
    b_all, t_all = [], []
    for unit, variant in (("momentum_htf_1h", "momentum_L2_20"), ("meta_ranker", "meta_L2_20")):
        b, t = e1(unit, variant, base, closes)
        b_all += b
        t_all += t
    pd.DataFrame(b_all).to_csv(OUT / "e1_baselines.csv", index=False)
    pd.DataFrame(t_all).to_csv(OUT / "e1_model_beyond_12_1.csv", index=False)
    pd.DataFrame(e2(base, closes)).to_csv(OUT / "e2_htf_timing.csv", index=False)
    print("wrote e1/e2 outputs")


if __name__ == "__main__":
    main()
