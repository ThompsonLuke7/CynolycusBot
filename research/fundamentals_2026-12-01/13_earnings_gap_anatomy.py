"""Experiment 10: earnings gaps. How much of a stock's movement happens on report days, and what follows a gap?

    .venv/bin/python research/fundamentals_2026-12-01/13_earnings_gap_anatomy.py > research/fundamentals_2026-12-01/13_results.txt

User questions (2026-12-03), after experiment 09 showed new numbers move prices and known numbers do not:
  Q1  If the numbers are priced the moment they come out, why does a stock move between reports at all?
  Q2  By the time I can act (the next open after an after-close report) the stock has gapped. Am I just chasing?
      Big gap-ups seem to fall back a little. How far does the move go after the gap?

Descriptive; no rule is selected here. Fixed before the run:
  Events     Yahoo bulk earnings (signals/events/yahoo_earnings.py) with reported EPS and a BMO or AMC time.
             Reaction session R = available_date (the first session whose OPEN comes after the report).
             Sessions R in 2017-01-01..2025-12-31 (in practice ..2025-10: the liquidity panel ends 2025-08-29);
             every forward window ends by 2026-04-30 (fundamentals data stop,
             before momentum/HTF's sealed test from 2026-05-15).
  Universe   securities alive today (Yahoo is survivor-shaped: it has no dead companies) that were in the
             fundamentals panel's top-1,000 by liquidity at the last month-end BEFORE R.
  Prices     adjusted SIP daily bars (bars_1d_sip_adj_pit). Every return is the stock minus SPY over the same
             window ("excess"). No costs or slippage; an opening print on a gap day is not a guaranteed fill.
  Q1         Per stock-year (in the universe at the prior year-end, >= 200 sessions, >= 3 reaction sessions):
             share of the year's squared daily excess log returns that fall on reaction sessions R
             (close R-1 -> close R), vs the share of sessions they are.
  Q2         Gap = open(R) / close(R-1) - 1, excess. Buckets <= -10, -10..-5, -5..-2, -2..+2, +2..+5, +5..+10, >= +10 %.
             Per bucket: same-day open -> close (does the gap fade?), share closing below the open (gap-up) or above
             it (gap-down), and three entries: chase at open(R), buy at close(R), wait for open(R+1). Forward
             excess to close(R+h) / close(R+1+h), h = 5, 20, 60. Forward means are also shown minus the same-month
             mean of ALL events (07_earnings_reaction convention: removes the drift every stock shared that month).
             CIs: bootstrap over event months (2,000 draws).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BARS = REPO / "Data" / "research" / "bars_1d_sip_adj_pit"
PANEL = REPO / "Data" / "research" / "fundamentals" / "panel_monthly_v1.parquet"
EVENTS = REPO / "signals" / "news" / "data" / "processed" / "yahoo_earnings_events.parquet"
FIRST, LAST, DATA_STOP = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31"), pd.Timestamp("2026-04-30")
BUCKETS = [-np.inf, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, np.inf]
LABELS = ["<= -10%", "-10..-5%", "-5..-2%", "-2..+2%", "+2..+5%", "+5..+10%", ">= +10%"]
HS = (5, 20, 60)
SEED = 11


def load_bars(sid: str) -> pd.DataFrame | None:
    f = BARS / f"{sid}.parquet"
    if not f.exists():
        return None
    b = pd.read_parquet(f, columns=["timestamp", "open", "close"])
    b.index = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    b = b[~b.index.duplicated(keep="last")]
    return b[["open", "close"]].where(lambda x: x > 0)


def month_ci(x: pd.Series, months: pd.Series, n: int = 2000) -> tuple[float, float]:
    g = pd.DataFrame({"x": x.values, "m": months.values}).dropna().groupby("m")["x"].agg(["sum", "count"])
    if len(g) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    k = rng.integers(0, len(g), (n, len(g)))
    boots = g["sum"].values[k].sum(1) / g["count"].values[k].sum(1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def main() -> None:
    panel = pd.read_parquet(PANEL, columns=["sec_id", "date", "in_universe", "alive"])
    panel = panel[panel["in_universe"]]
    alive_ids = sorted(set(panel.loc[panel["alive"].fillna(False).astype(bool), "sec_id"]) - {"SPY"})
    spy = load_bars("SPY")
    cal = spy.index[(spy.index >= "2016-06-01") & (spy.index <= DATA_STOP)]
    O = pd.DataFrame({s: b["open"] for s in alive_ids if (b := load_bars(s)) is not None}).reindex(cal)
    C = pd.DataFrame({s: b["close"] for s in alive_ids if s in O.columns and (b := load_bars(s)) is not None}).reindex(cal)
    so, sc = spy["open"].reindex(cal).values, spy["close"].reindex(cal).values
    print(f"bars: {O.shape[1]} alive securities that were ever top-1000, sessions {cal[0].date()}..{cal[-1].date()}")

    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["timing"].isin(["bmo", "amc"]) & ev["reported_eps"].notna() & ev["ticker"].isin(O.columns)]
    ev = ev[(ev["available_date"] >= FIRST) & (ev["available_date"] <= LAST)]
    ev = ev.drop_duplicates(["ticker", "available_date"]).rename(columns={"available_date": "R"})
    # point-in-time liquidity: top-1000 at the last month-end strictly before R
    mem = panel[["sec_id", "date"]].rename(columns={"sec_id": "ticker", "date": "me"}).sort_values("me")
    ev = pd.merge_asof(ev.sort_values("R"), mem.assign(flag=True), left_on="R", right_on="me", by="ticker",
                       allow_exact_matches=False, direction="backward", tolerance=pd.Timedelta(days=35))
    ev = ev[ev["flag"].eq(True)].copy()
    ev["i"] = cal.get_indexer(ev["R"])
    ev = ev[ev["i"] >= 1]
    print(f"events: {len(ev):,} reports (BMO/AMC, reported EPS, top-1000 at the prior month-end), "
          f"{ev['ticker'].nunique():,} tickers, reaction sessions {ev['R'].min().date()}..{ev['R'].max().date()}; "
          f"timing {ev['timing'].value_counts().to_dict()}")

    Ov, Cv = O.to_numpy(), C.to_numpy()
    col = O.columns.get_indexer(ev["ticker"])
    i = ev["i"].to_numpy()

    def px(M: np.ndarray, rows: np.ndarray) -> np.ndarray:
        ok = (rows >= 0) & (rows < len(cal))
        out = np.full(len(rows), np.nan)
        out[ok] = M[rows[ok], col[ok]]
        return out

    def spx(v: np.ndarray, rows: np.ndarray) -> np.ndarray:
        ok = (rows >= 0) & (rows < len(cal))
        out = np.full(len(rows), np.nan)
        out[ok] = v[rows[ok]]
        return out

    c_prev, o_r, c_r, o_r1 = px(Cv, i - 1), px(Ov, i), px(Cv, i), px(Ov, i + 1)
    s_cprev, s_or, s_cr, s_or1 = spx(sc, i - 1), spx(so, i), spx(sc, i), spx(so, i + 1)
    ev["gap"] = (o_r / c_prev - 1) - (s_or / s_cprev - 1)
    ev["day"] = (c_r / o_r - 1) - (s_cr / s_or - 1)
    ev["react"] = (c_r / c_prev - 1) - (s_cr / s_cprev - 1)
    for h in HS:
        ch, s_ch = px(Cv, i + h), spx(sc, i + h)
        ch1, s_ch1 = px(Cv, i + 1 + h), spx(sc, i + 1 + h)
        ev[f"open_{h}"] = (ch / o_r - 1) - (s_ch / s_or - 1)          # chase at the reaction open
        ev[f"close_{h}"] = (ch / c_r - 1) - (s_ch / s_cr - 1)         # buy at the reaction close
        ev[f"next_{h}"] = (ch1 / o_r1 - 1) - (s_ch1 / s_or1 - 1)      # wait for the next open
    ev = ev[ev["gap"].notna() & ev["day"].notna()]
    wild = ev["react"].abs() > 1.0
    print(f"  usable gaps: {len(ev):,}; reaction moves beyond +-100% (kept, flagged): {int(wild.sum())}")
    ev["month"] = ev["R"].dt.to_period("M")
    ev["bucket"] = pd.cut(ev["gap"], BUCKETS, labels=LABELS)

    # ---------------- Q1: share of movement on report days
    print("\n== Q1. How much of a stock's yearly movement happens on its earnings reaction sessions? ==")
    lr = np.log(C).diff()
    slr = np.log(pd.Series(sc, index=cal)).diff()
    x = lr.sub(slr, axis=0)                                            # daily excess log return
    rmask = pd.DataFrame(False, index=cal, columns=C.columns)
    rmask.values[ev["i"].to_numpy(), O.columns.get_indexer(ev["ticker"])] = True
    ye = panel[panel["date"].dt.month == 12].assign(year=lambda d: d["date"].dt.year + 1)
    rows = []
    for y in range(FIRST.year, LAST.year + 1):
        yr = (cal.year == y)
        members = set(ye.loc[ye["year"] == y, "sec_id"]) & set(C.columns)
        for s in members:
            xs = x.loc[yr, s].dropna()
            if len(xs) < 200:
                continue
            m = rmask.loc[xs.index, s]
            if m.sum() < 3:
                continue
            tot = (xs ** 2).sum()
            rows.append({"year": y, "sec": s, "n_days": len(xs), "n_r": int(m.sum()),
                         "share_var": (xs[m] ** 2).sum() / tot if tot > 0 else np.nan,
                         "share_abs": xs[m].abs().sum() / xs.abs().sum(),
                         "med_abs_r": xs[m].abs().median(), "med_abs_other": xs[~m].abs().median()})
    q1 = pd.DataFrame(rows)
    day_share = (q1["n_r"] / q1["n_days"]).mean()
    print(f"  stock-years: {len(q1):,} ({q1['sec'].nunique():,} stocks), reaction sessions per year: "
          f"median {q1['n_r'].median():.0f} = {day_share:.1%} of sessions")
    print(f"  share of squared daily excess moves on reaction sessions: median {q1['share_var'].median():.1%}, "
          f"mean {q1['share_var'].mean():.1%} (IQR {q1['share_var'].quantile(.25):.1%}-{q1['share_var'].quantile(.75):.1%})")
    print(f"  share of summed absolute daily excess moves on reaction sessions: median {q1['share_abs'].median():.1%}")
    print(f"  typical (median) absolute excess move: reaction session {q1['med_abs_r'].median():.2%} "
          f"vs any other session {q1['med_abs_other'].median():.2%}")
    print("  by year (median share of squared moves): "
          + ", ".join(f"{y} {v:.0%}" for y, v in q1.groupby("year")["share_var"].median().items()))

    # ---------------- Q2: gap anatomy
    print("\n== Q2. What happens after the earnings gap? (excess vs SPY; no costs) ==")
    allmean = {c: ev.groupby("month")[c].transform("mean") for c in
               [f"{e}_{h}" for e in ("open", "close", "next") for h in HS]}
    tab = []
    for b in LABELS:
        g = ev[ev["bucket"] == b]
        up = b.startswith("+") or b.startswith(">=")
        fade = (g["day"] < 0).mean() if up else (g["day"] > 0).mean() if b != "-2..+2%" else np.nan
        tab.append({"gap": b, "events": len(g), "share": len(g) / len(ev), "median gap": g["gap"].median(),
                    "open->close mean": g["day"].mean(), "open->close median": g["day"].median(),
                    "fades same day": fade,
                    "keeps >= half of gap at close": ((g["react"] / g["gap"]) >= 0.5).mean() if b != "-2..+2%" else np.nan})
    t = pd.DataFrame(tab).set_index("gap")
    with pd.option_context("display.width", 220, "display.float_format", "{:+.3f}".format):
        print(t.to_string())
    print("  'fades same day' = gap-up closes below its open (gap-down: closes above). 'keeps >= half' = the reaction-day")
    print("  close keeps at least half of the opening gap.")

    for entry, lab in (("open", "CHASE at the reaction open"), ("close", "BUY at the reaction close"),
                       ("next", "WAIT for the next open")):
        print(f"\n  {lab}: mean excess to h sessions later, minus the same-month all-event mean [95% CI]; median raw")
        for b in LABELS:
            g = ev[ev["bucket"] == b]
            parts = []
            for h in HS:
                c = f"{entry}_{h}"
                adj = g[c] - allmean[c].loc[g.index]
                lo, hi = month_ci(adj, g["month"])
                parts.append(f"{h:>2}d {adj.mean():+.2%} [{lo:+.2%}, {hi:+.2%}] med {g[c].median():+.2%}")
            print(f"    {b:<9} n {len(g):5d}  " + "  ".join(parts))

    # how far does a big gap-up run after the open? best and worst close within 20 sessions vs the open (raw, not excess)
    for lab, g in (("gap >= +10%", ev[ev["gap"] >= 0.10]), ("gap <= -10%", ev[ev["gap"] <= -0.10])):
        ii, cc = g["i"].to_numpy(), O.columns.get_indexer(g["ticker"])
        path = np.column_stack([Cv[np.clip(ii + k, 0, len(cal) - 1), cc] for k in range(0, 21)]) / Ov[ii, cc][:, None] - 1
        print(f"\n  {lab} (n {len(g)}): closes over the next 20 sessions relative to the reaction OPEN (raw):"
              f" best median {np.nanmedian(np.nanmax(path, 1)):+.1%}, worst median {np.nanmedian(np.nanmin(path, 1)):+.1%},"
              f" day 20 median {np.nanmedian(path[:, 20]):+.1%}; share ever closing below the open"
              f" {np.mean(np.nanmin(path, 1) < 0):.0%}, above it {np.mean(np.nanmax(path, 1) > 0):.0%}")
    by_year = ev.assign(y=ev["R"].dt.year).groupby("y").apply(
        lambda g: pd.Series({"n": len(g), "gap>=+10 fade": (g.loc[g["gap"] >= 0.10, "day"] < 0).mean(),
                             "gap>=+5 open_20": g.loc[g["gap"] >= 0.05, "open_20"].mean(),
                             "gap<=-5 open_20": g.loc[g["gap"] <= -0.05, "open_20"].mean()}), include_groups=False)
    print("\n  by year (raw means, not month-adjusted):")
    with pd.option_context("display.float_format", "{:+.3f}".format):
        print(by_year.to_string())


if __name__ == "__main__":
    main()
