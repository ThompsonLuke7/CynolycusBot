"""Part 11b: the quality filter on the sleeve ONLY when the market is already in a downtrend (2026-12-03)

    .venv/bin/python research/long_horizon_discount_2026-09-25/23_quality_regime_arm.py > research/long_horizon_discount_2026-09-25/23_results.txt

Part 11 (22_fundamentals_arms) found that dropping the bottom third of QMJ quality cut the sleeve's worst drawdown
(-57% -> -45%) but cost ~10%/yr, because it also removed the junk that drives the rebounds. The fundamentals study's
experiment 04 found quality's edge concentrated in down markets. So the filter is switched on only when SPY is below
its 200-session average at the decision close (known at decision time), and off otherwise.

Pre-registered (written 2026-12-03 before the first run). Same harness, windows and decision rule as 22:
  F1R regime_junk_out  at decisions where SPY's close < its 200-session average, drop the bottom third of QMJ within the
                       liquid-300 (unknown fundamentals kept); otherwise the plain top 20.
  Blend: F1R at 30% with 70% SPY against the fixed 70/30. Also shown: share of decisions in the DOWN regime.
  Validation = 2019-2024 returns (verdict), test = 2025-01-01..2026-04-30 (read once). Rule: paired active return > 0
  with the CI clear of zero, OR point >= 0 and the worst-offset max drawdown at least 5 points smaller.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fa = _load("fa", HERE / "22_fundamentals_arms.py")
an, ro, rb = fa.an, fa.ro, fa.rb
N_TOP, STEP, BLEND = fa.N_TOP, fa.STEP, fa.BLEND
ARMS = ["base", "F1R_regime_junk_out"]


def main() -> None:
    ctx = an.build_context()
    cal, col, O, C = ctx["cal"], ctx["col"], ctx["O"], ctx["C"]
    end = int(cal.searchsorted(fa.DATA_END, side="right")) - 1
    p = ctx["p"]
    p = p[p["date"] <= fa.DATA_END].copy()
    f = fa.fundamentals_for(p)
    p = p.merge(f[["date", "ticker", "qmj"]], on=["date", "ticker"], how="left")
    p["qmj_pct"] = p.groupby("date")["qmj"].rank(pct=True)
    spy = pd.Series(C[:, col["SPY"]], index=cal)
    sma = spy.rolling(200, min_periods=200).mean()
    down = (spy < sma)
    by_date = {d: x.sort_values("mom_12_1", ascending=False) for d, x in p.groupby("date")}
    dates = pd.DatetimeIndex(sorted(by_date))
    dates = dates[[int(cal.searchsorted(d, side="right")) <= end for d in dates]]
    is_down = {d: bool(down.loc[:d].iloc[-1]) for d in dates}

    def pick(arm: str, d) -> list[str]:
        x = by_date[d]
        if arm != "base" and is_down[d]:
            x = x[~(x["qmj_pct"] <= 1 / 3).fillna(False)]
        return x["ticker"].head(N_TOP).tolist()

    ew = {a: {d: {t: 1 / N_TOP for t in pick(a, d)} for d in dates} for a in ARMS}
    changed = np.mean([len(set(ew[ARMS[1]][d]) - set(ew["base"][d])) for d in dates])
    share_down = np.mean([is_down[d] for d in dates])
    print(f"=== Part 11b: quality filter only in a downtrend (SPY < 200d) | decisions {dates.min().date()}.."
          f"{dates.max().date()}, prices to {cal[end].date()} ===")
    print(f"decisions in the DOWN regime: {share_down:.0%}; names changed per rebalance (all decisions) {changed:.1f}; "
          f"DOWN decision months: " + " ".join(sorted({d.strftime('%y-%m') for d in dates if is_down[d]})))

    def blend(w: dict) -> dict:
        return {"SPY": 1 - BLEND, **{t: x * BLEND for t, x in w.items()}}

    rets: dict[str, list[pd.Series]] = {}
    for ph in range(STEP):
        ds = dates[ph::STEP]
        entries = [int(cal.searchsorted(d, side="right")) for d in ds]
        idx = cal[entries[0]:end + 1]
        plans = {a: [ew[a][d] for d in ds] for a in ARMS} | {f"b_{a}": [blend(ew[a][d]) for d in ds] for a in ARMS}
        for a, ws in plans.items():
            v, _ = ro.simulate(ws, entries, O, C, col, end)
            rets.setdefault(a, []).append(pd.Series(np.diff(np.r_[1.0, v]) / np.r_[1.0, v][:-1], index=idx))

    for label, (lo, hi), blk in (("VALIDATION 2019-2024 (verdict)", fa.VALID, 126),
                                 ("TEST 2025-01..2026-04 (read once; 21-session blocks)", fa.TEST, 21)):
        print(f"\n--- {label} ---")
        print(f"{'arm':24s} {'CAGR med':>9s} {'Sharpe med':>10s} {'MDD med / worst':>16s} {'vs own baseline /yr [95% CI]':>32s}")
        for group, baseline in ((ARMS, "base"), ([f"b_{a}" for a in ARMS], "b_base")):
            base_r = pd.concat(rets[baseline], axis=1).loc[lo:hi]
            for a in group:
                st = [fa.window_stats(r, lo, hi) for r in rets[a]]
                cagr, sh, mdd = (np.array(x) for x in zip(*st))
                r = pd.concat(rets[a], axis=1).loc[lo:hi]
                pair = (r - base_r).dropna().mean(axis=1)
                ci = rb.block_ci(pair, block=blk) if a != baseline else (0.0, 0.0)
                print(f"{a:24s} {np.median(cagr):+9.1%} {np.median(sh):10.2f} {np.median(mdd):+7.1%} / {mdd.min():+6.1%} "
                      f"{pair.mean() * 252:+12.1%} [{ci[0]:+6.1%}, {ci[1]:+6.1%}]")
            print()


if __name__ == "__main__":
    main()
