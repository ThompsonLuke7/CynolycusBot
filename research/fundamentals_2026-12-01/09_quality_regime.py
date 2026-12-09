"""Experiment 07: is quality a signal only when the market is already falling? (regime known at decision time)

    .venv/bin/python research/fundamentals_2026-12-01/09_quality_regime.py > research/fundamentals_2026-12-01/09_results.txt

Why: experiment 04 found QMJ's IC higher in SPY down months (+0.076) than up months (+0.024), but those months were
identified AFTER the fact. The 2025 one-shot test reversed in a rebound. A usable rule must condition on something
known at the decision close.

Pre-registered (written 2026-12-03 before the first run). Validation decisions 2017-01..2024-12 (panel_monthly_v1).
  Regime (primary) DOWN = SPY's close below its 200-session moving average at the decision close.
  Regime (secondary) DOWN = SPY's trailing 63-session return below zero at the decision close.
  R1  IC(QMJ, next-month excess) in DOWN months minus in UP months > 0. Bootstrap: resample calendar
      half-years with replacement, recompute both means each draw (2,000 draws, seed 7).
  R2  IC(QMJ, next-month excess) in DOWN months > 0.
  Also reported, same tests: ROE, FCF margin, low beta (sign-flipped beta), and the 3-month horizon.
  Fresh data: decisions 2025-09..2026-03 have not been read for quality; DOWN months among them are counted and,
  if any, reported. 2025-01..08 is spent for quality (07) and is not used.
  Power: ~96 months, of which DOWN is expected in roughly 15-25; the difference test is weak and its MDE is reported.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from fstats import N_BOOT, SEED, ic_per_date

HERE = Path(__file__).resolve().parent
FD = HERE.parents[1] / "Data" / "research" / "fundamentals"


def _screen():
    spec = importlib.util.spec_from_file_location("screen", HERE / "04_quality_value_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def regimes(dates: pd.DatetimeIndex) -> pd.DataFrame:
    spy = pd.read_parquet(FD / "px_adj.parquet", columns=["SPY"])["SPY"].dropna()
    sma = spy.rolling(200, min_periods=200).mean()
    r63 = spy / spy.shift(63) - 1
    at = spy.index.searchsorted(dates, side="right") - 1          # last session on/before the decision date
    return pd.DataFrame({"below_200d": (spy.values[at] < sma.values[at]), "r63_neg": r63.values[at] < 0},
                        index=dates)


def diff_stats(ic: pd.Series, down: pd.Series) -> dict:
    ic = ic.dropna()
    d = down.reindex(ic.index).astype(bool)
    key = (ic.index.year * 2 + (ic.index.month > 6)).to_numpy()
    blocks = np.unique(key)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.choice(blocks, len(blocks), replace=True)
        idx = np.concatenate([np.flatnonzero(key == b) for b in pick])
        x, y = ic.to_numpy()[idx], d.to_numpy()[idx]
        if y.any() and (~y).any():
            draws.append((x[y].mean() - x[~y].mean(), x[y].mean()))
    draws = np.array(draws)
    est_diff, est_down = ic[d].mean() - ic[~d].mean(), ic[d].mean()
    se_d, se_dn = draws[:, 0].std(), draws[:, 1].std()
    return {"n_down": int(d.sum()), "n_up": int((~d).sum()), "down": est_down, "up": ic[~d].mean(),
            "diff": est_diff, "diff_ci": np.percentile(draws[:, 0], [2.5, 97.5]), "diff_mde": 2.8 * se_d,
            "down_ci": np.percentile(draws[:, 1], [2.5, 97.5]), "down_t": est_down / se_dn if se_dn > 0 else np.nan}


def main() -> None:
    scr = _screen()
    p = pd.read_parquet(FD / "panel_monthly_v1.parquet")
    u = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2017-01-01") & (p["date"] <= "2024-12-31")].copy()
    u = scr.add_composites(u)
    u["low_beta"] = -u["beta"]
    dates = pd.DatetimeIndex(sorted(u["date"].unique()))
    reg = regimes(dates)
    print(f"Validation 2017-01..2024-12: {len(dates)} month-ends; DOWN by SPY < 200d: {int(reg['below_200d'].sum())}, "
          f"by 63-session return < 0: {int(reg['r63_neg'].sum())}")
    print("DOWN (200d) months: " + " ".join(d.strftime("%y-%m") for d in dates[reg["below_200d"].to_numpy()]))
    for rcol, label in (("below_200d", "PRIMARY: SPY below its 200-session average"),
                        ("r63_neg", "SECONDARY: SPY 63-session return < 0")):
        print(f"\n=== {label} ===")
        for f in ("qmj", "roe", "fcf_margin", "low_beta"):
            for h in ("1m", "3m"):
                st = diff_stats(ic_per_date(u, f, f"xs_{h}"), reg[rcol])
                tag = " (R1/R2)" if f == "qmj" and h == "1m" else ""
                print(f"  {f:<10} {h}{tag}: DOWN {st['down']:+.3f} [{st['down_ci'][0]:+.3f}, {st['down_ci'][1]:+.3f}] "
                      f"t {st['down_t']:+.1f} (n {st['n_down']}) | UP {st['up']:+.3f} (n {st['n_up']}) | "
                      f"DOWN-UP {st['diff']:+.3f} [{st['diff_ci'][0]:+.3f}, {st['diff_ci'][1]:+.3f}] MDE {st['diff_mde']:.3f}")
    # fresh months (never read for quality): how many are DOWN?
    v2 = pd.read_parquet(FD / "panel_monthly_v2.parquet", columns=["date"])
    fresh = pd.DatetimeIndex(sorted(v2.loc[(v2["date"] >= "2025-09-01"), "date"].unique()))
    fr = regimes(fresh)
    print(f"\nFresh decisions 2025-09..2026-03: {len(fresh)} month-ends, DOWN by SPY < 200d: {int(fr['below_200d'].sum())}, "
          f"by 63-session return < 0: {int(fr['r63_neg'].sum())} -> "
          + ("too few DOWN months to test" if fr["below_200d"].sum() < 3 else "tested below"))


if __name__ == "__main__":
    main()
