"""Experiment 04: which companies hold up in corrections, and which are too weak to survive?

    .venv/bin/python research/fundamentals_2026-12-01/05_correction_resilience.py > research/fundamentals_2026-12-01/05_results.txt

Pre-registered (written 2026-12-01 before panel_monthly_v1 existed). Validation only: every outcome
window ends by 2024-12-31; the 2025 tariff drawdown is in the held-out test span and is not read.
  Episodes   SPY peak-to-trough declines of >= 10% (adjusted closes), detected mechanically. Features
             are taken from the last month-end STRICTLY BEFORE the peak (a real-time investor's view),
             universe = in_universe at that month-end with market cap known.
  C1  Peak-to-trough excess return (stock minus universe median) rises with QMJ quality, with the BUFFETT
      composite, and falls with beta: per-episode Spearman IC, mean across episodes. With ~5 episodes the
      CI is a t-interval over episodes, so this is descriptive unless all episodes agree.
  C2  Down-market months (SPY month return < 0, known only after the fact, so this describes
      resilience and is not a timing signal): IC(feature, next-month excess) - the same IC in up months > 0
      for qmj, profitability (gpa, cfoa), safety (altman_z; beta and lev with sign flipped) and
      buffett. Block bootstrap over dates (half-year blocks), decisions 2017-01..2024-11.
  C3  Survival: within 12 months, a distressed stop (bars end with last close < $2, < 20% of the 252-session
      high, or down > 50% in the last 5 sessions) is more frequent in the weakest-balance-sheet decile
      (lowest Altman Z) than in the rest, and for negative-FCF + above-median-leverage firms.
      Reported as rates with Wilson 95% intervals; rows are month-ends 2017-01..2023-12 (12m window <= 2024-12).
  Recovery (reported): trough to trough + 6 months excess return, same features as C1.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt, ic_per_date

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FD = REPO / "Data" / "research" / "fundamentals"
PANEL = FD / "panel_monthly_v1.parquet"
VALID_END = pd.Timestamp("2024-12-31")
FEATS = {"qmj": 1, "buffett": 1, "value": 1, "gpa": 1, "cfoa": 1, "altman_z": 1, "fscore": 1,
         "beta": -1, "lev": -1, "vol_1y": -1, "mom_12_1": 1}


def _screen_module():
    spec = importlib.util.spec_from_file_location("screen", HERE / "04_quality_value_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def episodes(spy: pd.Series, min_dd: float = 0.10) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(peak, trough) pairs of declines >= min_dd; an episode ends when SPY regains the peak."""
    out, peak_d, peak_v, trough_d, trough_v = [], spy.index[0], spy.iloc[0], None, None
    for d, v in spy.items():
        if v >= peak_v:
            if trough_v is not None and 1 - trough_v / peak_v >= min_dd:
                out.append((peak_d, trough_d))
            peak_d, peak_v, trough_d, trough_v = d, v, None, None
        elif trough_v is None or v < trough_v:
            trough_d, trough_v = d, v
    if trough_v is not None and 1 - trough_v / peak_v >= min_dd:
        out.append((peak_d, trough_d))
    return out


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return np.nan, np.nan, np.nan
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def main() -> None:
    scr = _screen_module()
    p = pd.read_parquet(PANEL)
    adj = pd.read_parquet(FD / "px_adj.parquet")
    spy = adj["SPY"].dropna()
    u_all = p[p["in_universe"] & p["mcap"].notna()].copy()
    u_all = scr.add_composites(u_all)

    eps = [(a, b) for a, b in episodes(spy[spy.index >= "2016-06-01"]) if b <= VALID_END]
    print("SPY corrections >= 10% (validation):")
    for a, b in eps:
        print(f"  peak {a.date()}  trough {b.date()}  decline {1 - spy[b] / spy[a]:.1%}")

    # ---- C1 / recovery: per-episode IC
    me = pd.DatetimeIndex(sorted(u_all["date"].unique()))
    adj_ff = adj.ffill()
    per = {f: {"dd": [], "rec": []} for f in FEATS}
    print("\nC1: per-episode Spearman IC with peak->trough excess return (recovery = trough -> +126 sessions)")
    for a, b in eps:
        d0 = me[me < a].max()
        snap = u_all[u_all["date"] == d0].set_index("sec_id")
        ids = [s for s in snap.index if s in adj_ff.columns]
        snap = snap.loc[ids]
        r_dd = adj_ff.loc[b, ids] / adj_ff.loc[a, ids] - 1
        rec_end = spy.index[min(spy.index.get_loc(b) + 126, len(spy) - 1)]
        r_rec = adj_ff.loc[rec_end, ids] / adj_ff.loc[b, ids] - 1
        snap["x_dd"] = r_dd - r_dd.median()
        snap["x_rec"] = r_rec - r_rec.median() if rec_end <= VALID_END else np.nan
        cells = []
        for f, sgn in FEATS.items():
            d = snap[[f, "x_dd", "x_rec"]].dropna(subset=[f])
            ic_dd = d[f].rank().corr(d["x_dd"].rank())
            ic_rec = d[f].rank().corr(d["x_rec"].rank()) if d["x_rec"].notna().any() else np.nan
            per[f]["dd"].append(ic_dd)
            per[f]["rec"].append(ic_rec)
            cells.append(f"{f} {ic_dd:+.2f}")
        print(f"  {a.date()} ({len(snap)} names, features from {d0.date()}): " + ", ".join(cells))
    print("  mean over episodes (t-interval over episodes):")
    for f, sgn in FEATS.items():
        for k, lab in (("dd", "peak->trough"), ("rec", "recovery 6m")):
            v = np.array([x for x in per[f][k] if pd.notna(x)])
            if len(v) < 2:
                continue
            se = v.std(ddof=1) / np.sqrt(len(v))
            agree = int((np.sign(v) == np.sign(sgn)).sum())
            print(f"    {f:<9} {lab:<13} {v.mean():+.3f}  [{v.mean() - 2.776 * se:+.3f}, {v.mean() + 2.776 * se:+.3f}]"
                  f"  expected-sign episodes {agree}/{len(v)}")

    # ---- C2: down vs up months
    u = u_all[(u_all["date"] >= "2017-01-01") & (u_all["date"] <= "2024-11-30")].copy()
    spy_me = spy.reindex(me, method="ffill")
    nxt = (spy_me.shift(-1) / spy_me - 1)
    down_dates = set(nxt[nxt < 0].index)
    print(f"\nC2: IC(feature, next-month excess) in SPY down months vs up months "
          f"({sum(d in down_dates for d in u['date'].unique())} down / {u['date'].nunique()} months)")
    for f, sgn in FEATS.items():
        ic = ic_per_date(u, f, "xs_1m") * sgn
        dn = ic[ic.index.isin(down_dates)]
        upm = ic[~ic.index.isin(down_dates)]
        print(fmt(f"  {f} (sign-adjusted) down months", block_stats(dn, "1m")))
        print(fmt(f"  {f} (sign-adjusted) up months", block_stats(upm, "1m")))
        st = block_stats(dn, "1m")
        su = block_stats(upm, "1m")
        print(f"  {'':<4}{f} down - up: {st['mean'] - su['mean']:+.3f}  (SE ~ {np.hypot(st['se'], su['se']):.3f})")

    # ---- C3: survival
    s = u_all[(u_all["date"] >= "2017-01-01") & (u_all["date"] <= "2023-12-31")].copy()
    s["dist_12m"] = s["delist_12m"] & s["distressed_stop"]
    s["any_stop_12m"] = s["delist_12m"]
    z_dec = s.groupby("date")["altman_z"].rank(pct=True) <= 0.1
    weak = (s["fcf_ttm"] < 0) & (s.groupby("date")["lev"].rank(pct=True) > 0.5)
    print("\nC3: distressed stop within 12 months (month-end rows 2017-2023, top-1000 universe)")
    for lab, m in (("lowest Altman Z decile", z_dec & s["altman_z"].notna()),
                   ("Altman Z other deciles", ~z_dec & s["altman_z"].notna()),
                   ("negative FCF + leverage above median", weak),
                   ("everyone else with FCF and leverage", ~weak & s["fcf_ttm"].notna() & s["lev"].notna()),
                   ("all rows", pd.Series(True, index=s.index))):
        k, n = int(s.loc[m, "dist_12m"].sum()), int(m.sum())
        r, lo, hi = wilson(k, n)
        k2 = int(s.loc[m, "any_stop_12m"].sum())
        print(f"  {lab:<40} distressed {k:5d}/{n:7d} = {r:.3%} [{lo:.3%}, {hi:.3%}]   any stop {k2 / max(n, 1):.2%}")
    names = s[s["dist_12m"]].drop_duplicates("sec_id")
    print(f"  distinct securities with a distressed stop: {len(names)}; examples: "
          + ", ".join(names.sort_values("date")["symbol"].astype(str).head(25)))


if __name__ == "__main__":
    main()
