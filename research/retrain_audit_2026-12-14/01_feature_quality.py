"""Feature quality audit of the retrain kit bundles (pre-retrain audit, 2026-12-14).

Reads a row sample of one unit's bundle (exactly the columns the unit trains on) and writes, per feature:
null share (overall, first and last year), distinct values, share of the most common value (near-constant
check), and its strongest rank correlation with any other feature in the same unit. Per unit it also counts
groups of near-duplicate features (greedy, |Spearman| >= 0.95 and >= 0.90) and label rates by year.

Read-only on the bundles. Usage:
    .venv/bin/python research/retrain_audit_2026-12-14/01_feature_quality.py --unit spy_daytrader
Units: spy_daytrader, momentum_htf_1h, swing_30m, meta_ranker. Output: outputs/<unit>_features.csv and
outputs/<unit>_summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "Data/retrain_kit/cynolycus_retrain/bundles"
OUT = Path(__file__).resolve().parent / "outputs"
SEED = 0


def _read_sample(files: list[Path], cols: list[str], per_file: int, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for f in files:
        pf = pq.ParquetFile(f)
        have = [c for c in cols if c in pf.schema_arrow.names]
        groups = rng.choice(pf.metadata.num_row_groups, size=min(2, pf.metadata.num_row_groups), replace=False)
        d = pf.read_row_groups(sorted(groups.tolist()), columns=have).to_pandas()
        if len(d) > per_file:
            d = d.sample(per_file, random_state=SEED)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def load(unit: str) -> tuple[pd.DataFrame, list[str], list[str], dict[str, str]]:
    """Sample frame, base features, arm-X features, label columns (name -> column or rule)."""
    rng = np.random.default_rng(SEED)
    man = json.loads((KIT / unit / "bundle_manifest.json").read_text())
    feats = list(man["features"])
    arm = sorted({c for v in man.get("arm_features", {}).values() for c in v})
    if unit == "spy_daytrader":
        files = sorted((KIT / unit).glob("spy_grid_phase*.parquet"))[:2]          # phases 0 and 1
        labels = ["long_swing_label", "short_swing_label", "px_fill", "px_exit_h40", "can_enter"]
        df = pd.concat([pd.read_parquet(f, columns=["timestamp", *feats, *arm, *labels]) for f in files],
                       ignore_index=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df[df["timestamp"] >= pd.Timestamp("2020-12-18", tz="UTC")]            # the unit's data_start
        net_long = (df["px_exit_h40"] / df["px_fill"] - 1) * 1e4 - 2.0
        net_short = -(df["px_exit_h40"] / df["px_fill"] - 1) * 1e4 - 2.0
        ok = df["can_enter"].astype(bool) & np.isfinite(net_long)
        df["b_long"] = np.where(ok, (net_long > 0).astype(float), np.nan)
        df["b_short"] = np.where(ok, (net_short > 0).astype(float), np.nan)
        lab = {"a_long": "long_swing_label", "a_short": "short_swing_label", "b_long": "b_long", "b_short": "b_short"}
    elif unit == "momentum_htf_1h":
        files = sorted((KIT / unit).glob("matrix_*.parquet"))
        df = _read_sample(files, ["timestamp", *feats, *arm, "y_L2_20", "y_PIV"], 60_000, rng)
        lab = {"momentum_L2_20": "y_L2_20", "htf_PIV": "y_PIV"}
    elif unit == "swing_30m":
        files = sorted((KIT / unit).glob("swing_*_00.parquet")) + sorted((KIT / unit).glob("swing_*_03.parquet"))
        df = _read_sample(files, ["timestamp", *feats, *arm, "y_long", "y_short"], 40_000, rng)
        lab = {"long": "y_long", "short": "y_short"}
    elif unit == "meta_ranker":
        files = sorted((KIT / unit).glob("meta_*.parquet"))
        own = [c for c in feats if c not in man.get("stack_features", [])]     # stack feats join in the notebook
        df = pd.concat([pd.read_parquet(f, columns=["timestamp", *own, *arm, "y_L2_20", "y_L1_20"]) for f in files],
                       ignore_index=True)
        df = df.sample(min(len(df), 300_000), random_state=SEED)
        feats = own
        lab = {"meta_L2_20": "y_L2_20", "meta_L1_20": "y_L1_20"}
    else:
        raise SystemExit(f"unknown unit {unit}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.reset_index(drop=True), feats, arm, lab


def per_feature(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    year = df["timestamp"].dt.year
    y0, y1 = int(year.min()), int(year.max())
    rows = []
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        nn = v.dropna()
        top = float(nn.value_counts(normalize=True).iloc[0]) if len(nn) else np.nan
        rows.append({"feature": c, "null_share": float(v.isna().mean()),
                     f"null_{y0}": float(v[year == y0].isna().mean()), f"null_{y1}": float(v[year == y1].isna().mean()),
                     "n_unique": int(nn.nunique()), "top_value_share": top,
                     "nonzero_share": float((nn != 0).mean()) if len(nn) else np.nan})
    return pd.DataFrame(rows)


def redundancy(df: pd.DataFrame, cols: list[str], n: int = 20_000) -> tuple[pd.DataFrame, dict]:
    s = df[cols].sample(min(n, len(df)), random_state=SEED).apply(pd.to_numeric, errors="coerce")
    r = s.rank()
    r = r.fillna(r.mean())
    keep = r.std() > 0
    r = r.loc[:, keep]
    c = np.corrcoef(r.to_numpy(float), rowvar=False)
    np.fill_diagonal(c, 0.0)
    a = np.abs(np.nan_to_num(c))
    names = r.columns.to_numpy()
    best = a.argmax(1)
    part = pd.DataFrame({"feature": names, "max_abs_rho": a.max(1), "most_similar": names[best]})

    def groups(th: float) -> int:
        left, g = set(range(len(names))), 0
        order = np.argsort(-a.sum(1))                      # start from the most connected features
        for i in order:
            if i not in left:
                continue
            g += 1
            left -= {i, *np.flatnonzero(a[i] >= th).tolist()}
        return g

    return part, {"checked": int(len(names)), "constant_in_sample": int((~keep).sum()),
                  "groups_at_0.95": groups(0.95), "groups_at_0.90": groups(0.90),
                  "features_with_a_twin_0.95": int((a.max(1) >= 0.95).sum()),
                  "features_with_a_twin_0.99": int((a.max(1) >= 0.99).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats, arm, lab = load(args.unit)
    tab = per_feature(df, feats + arm)
    red, red_sum = redundancy(df, feats)
    tab = tab.merge(red, on="feature", how="left")
    tab["arm_X"] = tab["feature"].isin(arm)
    tab.to_csv(OUT / f"{args.unit}_features.csv", index=False)
    year = df["timestamp"].dt.year
    rates = {name: {int(y): float(pd.to_numeric(df.loc[year == y, col], errors="coerce").mean())
                    for y in sorted(year.unique())} for name, col in lab.items()}
    base = tab[~tab["arm_X"]]
    summary = {
        "unit": args.unit, "sample_rows": int(len(df)), "span": [str(df["timestamp"].min()), str(df["timestamp"].max())],
        "base_features": len(feats), "arm_X_features": len(arm),
        "all_null_in_sample": base.loc[base["null_share"] >= 0.999, "feature"].tolist(),
        "null_over_50pct": base.loc[(base["null_share"] > 0.5) & (base["null_share"] < 0.999), "feature"].tolist(),
        "null_over_5pct": int((base["null_share"] > 0.05).sum()),
        "constant": base.loc[base["n_unique"] <= 1, "feature"].tolist(),
        "near_constant_99pct": base.loc[(base["n_unique"] > 1) & (base["top_value_share"] >= 0.99), "feature"].tolist(),
        "era_gap_20pp": base.loc[(base.filter(like="null_2").max(1) - base.filter(like="null_2").min(1)) > 0.2,
                                 "feature"].tolist(),
        "redundancy": red_sum, "label_rate_by_year": rates,
    }
    (OUT / f"{args.unit}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) <= 30 else f"{len(v)} features")
                      for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
