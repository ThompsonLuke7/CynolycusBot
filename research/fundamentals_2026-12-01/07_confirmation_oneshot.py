"""One-shot confirmation on data no earlier experiment read (validation-chosen signals only).

    .venv/bin/python research/fundamentals_2026-12-01/07_confirmation_oneshot.py > research/fundamentals_2026-12-01/07_results.txt

Pre-registered (written 2026-12-02, before panel_monthly_v2 was read for these dates):
  Q  Screen test set: decisions 2025-01..2025-08 (8 month-ends, held out by experiment 03). Signals = the three
     that passed on validation: qmj, roe, fcf_margin. Primary = 1-month rank IC with forward excess return (the
     screen's primary horizon); 3m secondary. 12m is NOT read: it would reach past 2026-04-30.
  C  Cyclical E/P, fresh decisions 2025-09..2026-03 (after everything experiments 01/02 read). 1m IC of E/P
     within cyclical industries (H < 0) and cyclical minus other (H < 0); 3m for decisions 2025-09..2026-01.
  Power, stated before the run: 8 (or 7) monthly ICs with a per-month SD of ~0.08 give an SE of ~0.03 and an MDE
  of ~0.08, about twice the validation effect (0.03-0.04 for quality, 0.055 for cyclical E/P at 3m). This is a
  SIGN check: "consistent" = same sign as validation; it cannot confirm or reject an effect of the validated
  size. Months with the expected sign are also reported.
  Data end: no price after 2026-04-30 (momentum/HTF's sealed test starts 2026-05-15).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from fstats import ic_per_date

HERE = Path(__file__).resolve().parent
PANEL = HERE.parents[1] / "Data" / "research" / "fundamentals" / "panel_monthly_v2.parquet"
VALID_IC = {"qmj": 0.038, "roe": 0.032, "fcf_margin": 0.033}


def _screen():
    spec = importlib.util.spec_from_file_location("screen", HERE / "04_quality_value_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summary(ic: pd.Series, sign: int) -> str:
    ic = ic.dropna()
    se = ic.std(ddof=1) / np.sqrt(len(ic)) if len(ic) > 1 else np.nan
    agree = int((np.sign(ic) == sign).sum())
    return (f"mean {ic.mean():+.3f}  SE {se:.3f}  MDE {2.8 * se:.3f}  months with expected sign {agree}/{len(ic)}  "
            f"[{'  '.join(f'{d:%y-%m}:{v:+.2f}' for d, v in ic.items())}]")


def main() -> None:
    p = pd.read_parquet(PANEL)
    print(f"panel {PANEL.name}: decisions {p['date'].min().date()}..{p['date'].max().date()}")

    print("\n=== Q: quality signals on the screen's held-out test decisions 2025-01..2025-08 ===")
    u = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2025-01-01") & (p["date"] <= "2025-08-31")].copy()
    u = _screen().add_composites(u)
    print(f"rows {len(u):,}, {u['date'].nunique()} month-ends")
    for f in ("qmj", "roe", "fcf_margin"):
        for h in ("1m", "3m"):
            print(f"  {f:<10} {h}  validation IC {VALID_IC[f]:+.3f} (1m) | test {summary(ic_per_date(u, f, f'xs_{h}'), +1)}")
    # top-third minus bottom-third of QMJ, mean excess per month (descriptive)
    t = u.dropna(subset=["qmj", "xs_1m"]).copy()
    t["b"] = t.groupby("date")["qmj"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    sp = t.groupby(["date", "b"])["xs_1m"].mean().unstack()
    print(f"  QMJ top third minus bottom third, 1m excess per month: {(sp[2] - sp[0]).mean():+.2%} "
          f"[{'  '.join(f'{d:%y-%m}:{v:+.1%}' for d, v in (sp[2] - sp[0]).items())}]")

    print("\n=== C: cyclical E/P on fresh decisions after 2025-08 ===")
    c = p[p["in_universe"] & p["mcap"].notna() & (p["date"] >= "2025-09-01") & (p["ep"] > 0)]
    cyc, oth = c[c["cyclical_sic"] == 1], c[c["cyclical_sic"] == 0]
    print(f"cyclical names per date (median) {cyc.groupby('date').size().median():.0f}")
    for h, last in (("1m", "2026-03-31"), ("3m", "2026-01-31")):
        ic_c = ic_per_date(cyc[cyc["date"] <= last], "ep", f"xs_{h}")
        ic_o = ic_per_date(oth[oth["date"] <= last], "ep", f"xs_{h}")
        print(f"  {h} IC(E/P) cyclical       {summary(ic_c, -1)}")
        print(f"  {h} IC(E/P) other          {summary(ic_o, 0)}")
        print(f"  {h} cyclical - other       {summary((ic_c - ic_o).dropna(), -1)}")


if __name__ == "__main__":
    main()
