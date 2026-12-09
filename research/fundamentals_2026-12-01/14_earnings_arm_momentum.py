"""Experiment 11: earnings-reaction flags on the MOMENTUM unit's label, as filters and as a risk control.

    .venv/bin/python research/fundamentals_2026-12-01/14_earnings_arm_momentum.py > research/fundamentals_2026-12-01/14_results.txt

User (2026-12-04): "go ahead and test the other experiment and we can use this as risk controls for now."
The other experiment = section 17's next variant: the miss-and-shrug exclusion and the >= +10% gap-up cell on the
momentum unit's label, plus holding THROUGH a report as a risk question (report days carry ~12-16% of variance).

Pre-registered (written 2026-12-04 before the first run).
Rows   the momentum-unit approximation of experiment 06 (08_momentum_horizon_alignment.py): weekly decisions at the
       close of session D (every 5th session), top 1,500 by 20-session mean dollar volume among every PIT stock that
       traded within 5 sessions with raw close >= $1. Target y_rank = SPY-excess return close D -> close D+20, ranked
       within D's decile of 20-session realized volatility (L2_20's continuous form); y_L2 = top fifth (base 20%).
       Delisted names are held at their last close.
Windows VALIDATION decisions 2019-07..2024-12 (experiment 06's span). LATE decisions 2025-01..2026-03 with
       D+20 <= 2026-04-30 (before momentum's sealed test from 2026-05-15). Study 07 pooled 2017-2026 events, so LATE is
       not a clean holdout for the miss-and-shrug sign; it is reported separately.
Events Yahoo bulk earnings with reported EPS and a BMO/AMC time; reaction session R = first session whose open follows
       the report. A flag at D uses only reports with R <= D. Survivor-shaped: dead companies have no events, so they
       are never flagged.
       surprise = Yahoo's stored surprise_pct (final consensus, not point-in-time; the +-2% band as in study 07)
       reaction = close R / close R-1 - 1 minus SPY's;  gap = open R / close R-1 - 1 minus SPY's.
Flags  from the most recent report with R <= D:
       MISS_SHRUG  surprise < -2% and |reaction| <= 2%, and R within the last 63 sessions (D - R < 63)
       GAP_UP10    gap >= +10%, D - R < 60
       GAP_DN10    gap <= -10%, D - R < 60
       REPORT_AHEAD (point-in-time proxy) the name had a report with R in (D-252, D-232], i.e. in the same window a year
                   earlier, so it is expected to report inside the 20-session hold. Secondary: the realized next report
                   R in (D, D+20] (mild look-ahead: dates are usually announced 2-4 weeks ahead).
Tests  per-date mean of (flagged - unflagged), averaged over dates; half-year block bootstrap; MDE = 2.8 x SE.
       H1 MISS_SHRUG lowers y_rank: t <= -2 on VALIDATION (sign fixed by study 07 / long-horizon Part 4).
       H2 GAP_UP10 raises y_rank (exploratory: one cell of experiment 10).
       H3 GAP_DN10 two-sided (exploratory).
       R1 REPORT_AHEAD as risk: z = 20-session SPY-excess return / (rv20 * sqrt 20), the move in units of the volatility
          the system sees at D. Reported: std(z), P(z < -2), P(z > +2), 5% quantile, flagged vs unflagged (per-date
          paired where possible), and the y_rank difference (the return cost of avoiding reports).
Decisions (fixed now)
       MISS_SHRUG becomes an exclusion arm for the momentum retrain if H1 passes on VALIDATION and LATE has the same sign.
       REPORT_AHEAD becomes a risk-control candidate (no new entry, or half size, when a report is expected inside the
       hold) if P(z < -2) flagged >= 1.5x unflagged on VALIDATION and the y_rank difference CI includes 0 or is below 0.
       Nothing is wired live by this script.
Reported  the share of the top 50 by 12-1 momentum each flag hits, and those names' mean y_rank.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fstats import block_stats, fmt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FD = REPO / "Data" / "research" / "fundamentals"
BARS = REPO / "Data" / "research" / "bars_1d_sip_adj_pit"
EVENTS = REPO / "signals" / "news" / "data" / "processed" / "yahoo_earnings_events.parquet"
FIRST, VAL_END, LAST, DATA_STOP = (pd.Timestamp("2019-07-01"), pd.Timestamp("2024-12-31"),
                                   pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-30"))
H, STEP, TOP_N = 20, 5, 1500


def build_rows() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    adj = pd.read_parquet(FD / "px_adj.parquet").loc[:DATA_STOP]
    raw = pd.read_parquet(FD / "px_raw.parquet").loc[:DATA_STOP]
    dv = pd.read_parquet(FD / "px_dv.parquet").loc[:DATA_STOP]
    spy = adj["SPY"].dropna()
    cal = spy.index
    stocks = [c for c in adj.columns if c != "SPY"]
    adj, raw, dv = adj[stocks].reindex(cal), raw[stocks].reindex(cal), dv[stocks].reindex(cal)
    pos = np.arange(len(cal))
    dec = pos[(cal >= FIRST) & (cal <= LAST) & (pos + H < len(cal))][::STEP]
    adj_ff = adj.ffill()
    adv20 = dv.rolling(20, min_periods=10).mean()
    rv20 = np.log(adj / adj.shift(1)).rolling(20, min_periods=15).std()
    raw_ff5 = raw.ffill(limit=5)
    frames = []
    for i in dec:
        live = adj.iloc[max(i - 5, 0):i + 1].notna().any() & (raw_ff5.iloc[i] >= 1.0)
        ids = adv20.iloc[i].where(live).dropna().sort_values(ascending=False).head(TOP_N).index
        f = pd.DataFrame({"sec_id": ids, "date": cal[i], "i": i, "adj_d": adj_ff.iloc[i][ids].values,
                          "rv20": rv20.iloc[i][ids].values})
        f["xret"] = adj_ff.iloc[i + H][ids].values / f["adj_d"].values - 1 - (spy.iloc[i + H] / spy.iloc[i] - 1)
        f["mom_12_1"] = adj_ff.iloc[i - 21][ids].values / adj_ff.iloc[max(i - 252, 0)][ids].values - 1
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    rows["vdec"] = rows.groupby("date")["rv20"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    rows["y_rank"] = rows.groupby(["date", "vdec"])["xret"].rank(pct=True)
    rows["y_L2"] = (rows["y_rank"] > 0.8).astype(float).where(rows["y_rank"].notna())
    rows["z"] = rows["xret"] / (rows["rv20"] * np.sqrt(H))
    return rows, cal


def load_bars(sid: str) -> pd.DataFrame | None:
    f = BARS / f"{sid}.parquet"
    if not f.exists():
        return None
    b = pd.read_parquet(f, columns=["timestamp", "open", "close"])
    b.index = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return b[~b.index.duplicated(keep="last")][["open", "close"]].where(lambda x: x > 0)


def build_events(tickers: set[str], cal: pd.DatetimeIndex) -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["timing"].isin(["bmo", "amc"]) & ev["reported_eps"].notna() & ev["ticker"].isin(tickers)]
    ev = ev.drop_duplicates(["ticker", "available_date"]).rename(columns={"available_date": "R"})
    ev["Ri"] = cal.get_indexer(ev["R"])
    ev = ev[ev["Ri"] >= 1].copy()
    spy = load_bars("SPY").reindex(cal)
    out = []
    for t, g in ev.groupby("ticker"):
        b = load_bars(t)
        if b is None:
            continue
        b = b.reindex(cal)
        ri = g["Ri"].to_numpy()
        o, c, cp = b["open"].to_numpy()[ri], b["close"].to_numpy()[ri], b["close"].to_numpy()[ri - 1]
        so, sc, scp = spy["open"].to_numpy()[ri], spy["close"].to_numpy()[ri], spy["close"].to_numpy()[ri - 1]
        out.append(g.assign(gap=(o / cp - 1) - (so / scp - 1), reaction=(c / cp - 1) - (sc / scp - 1)))
    ev = pd.concat(out, ignore_index=True).dropna(subset=["gap", "reaction"])
    ev["miss_shrug"] = (ev["surprise_pct"] < -2) & (ev["reaction"].abs() <= 0.02)
    return ev


def add_flags(rows: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    e = ev[["ticker", "Ri", "miss_shrug", "gap"]].rename(columns={"ticker": "sec_id"}).sort_values("Ri")
    r = rows.sort_values("i").copy()
    last = pd.merge_asof(r[["sec_id", "i"]].reset_index(), e, left_on="i", right_on="Ri", by="sec_id",
                         direction="backward", allow_exact_matches=True).set_index("index").reindex(r.index)
    age = r["i"] - last["Ri"]
    r["MISS_SHRUG"] = last["miss_shrug"].eq(True) & (age < 63)
    r["GAP_UP10"] = (last["gap"] >= 0.10) & (age < 60)
    r["GAP_DN10"] = (last["gap"] <= -0.10) & (age < 60)
    yr = pd.merge_asof(r[["sec_id", "i"]].assign(j=r["i"] - 232).sort_values("j").reset_index(), e[["sec_id", "Ri"]],
                       left_on="j", right_on="Ri", by="sec_id", direction="backward",
                       allow_exact_matches=True).set_index("index").reindex(r.index)
    r["REPORT_AHEAD"] = (yr["Ri"] > r["i"] - 252).fillna(False)
    nxt = pd.merge_asof(r[["sec_id", "i"]].reset_index(), e[["sec_id", "Ri"]], left_on="i", right_on="Ri", by="sec_id",
                        direction="forward", allow_exact_matches=False).set_index("index").reindex(r.index)
    r["REPORT_IN_HOLD"] = (nxt["Ri"] - r["i"] <= H).fillna(False)
    r["has_events"] = r["sec_id"].isin(set(e["sec_id"]))
    return r.sort_index()


def diff_per_date(d: pd.DataFrame, flag: str, col: str) -> pd.Series:
    g = d.groupby(["date", flag])[col].mean().unstack()
    if True not in g.columns or False not in g.columns:
        return pd.Series(dtype=float)
    return (g[True] - g[False]).dropna()


def report_flag(d: pd.DataFrame, flag: str, label: str) -> None:
    for win, w in (("VALIDATION", d[d["date"] <= VAL_END]), ("LATE", d[d["date"] > VAL_END])):
        st = block_stats(diff_per_date(w, flag, "y_rank"), "1m")
        hit_f, hit_u = w.loc[w[flag], "y_L2"].mean(), w.loc[~w[flag], "y_L2"].mean()
        xf, xu = w.loc[w[flag], "xret"].mean(), w.loc[~w[flag], "xret"].mean()
        print(fmt(f"  {label} {win} y_rank diff", st, 44)
              + f"  | rows {w[flag].mean():.2%}, L2 hit {hit_f:.1%} vs {hit_u:.1%}, 20d excess {xf:+.2%} vs {xu:+.2%}")


def tail(z: pd.Series) -> str:
    z = z.dropna()
    return (f"std {z.std():.2f}  P(z<-2) {np.mean(z < -2):.1%}  P(z>+2) {np.mean(z > 2):.1%}  "
            f"q05 {z.quantile(0.05):+.2f}  q95 {z.quantile(0.95):+.2f}  n {len(z):,}")


def main() -> None:
    rows, cal = build_rows()
    ev = build_events(set(rows["sec_id"]), cal)
    rows = add_flags(rows, ev)
    print(f"rows: {rows['date'].nunique()} weekly decisions {rows['date'].min().date()}..{rows['date'].max().date()}, "
          f"{len(rows):,} rows; names with any Yahoo event {rows['has_events'].mean():.0%}")
    print(f"events: {len(ev):,}; miss-and-shrug {ev['miss_shrug'].mean():.1%} of events; gap >= +10% "
          f"{(ev['gap'] >= .1).mean():.1%}; gap <= -10% {(ev['gap'] <= -.1).mean():.1%}")
    for f in ("MISS_SHRUG", "GAP_UP10", "GAP_DN10", "REPORT_AHEAD", "REPORT_IN_HOLD"):
        print(f"  {f:<15} flags {rows[f].mean():.2%} of rows")
    agree = rows.loc[rows["has_events"]]
    print(f"  REPORT_AHEAD proxy vs realized REPORT_IN_HOLD (names with events): precision "
          f"{agree.loc[agree['REPORT_AHEAD'], 'REPORT_IN_HOLD'].mean():.0%}, recall "
          f"{agree.loc[agree['REPORT_IN_HOLD'], 'REPORT_AHEAD'].mean():.0%}")

    print("\n== H1-H3: flagged minus unflagged, label = 20d SPY-excess return ranked within vol decile (0.5 = average) ==")
    report_flag(rows, "MISS_SHRUG", "H1 MISS_SHRUG")
    report_flag(rows, "GAP_UP10", "H2 GAP_UP10 ")
    report_flag(rows, "GAP_DN10", "H3 GAP_DN10 ")

    print("\n== R1: holding through a report. z = 20d excess move in units of the volatility seen at D ==")
    for win, w in (("VALIDATION", rows[rows["date"] <= VAL_END]), ("LATE", rows[rows["date"] > VAL_END])):
        ev_names = w[w["has_events"]]
        for flag in ("REPORT_AHEAD", "REPORT_IN_HOLD"):
            print(f"  {win:<10} {flag:<14} flagged     {tail(ev_names.loc[ev_names[flag], 'z'])}")
            print(f"  {win:<10} {flag:<14} not flagged {tail(ev_names.loc[~ev_names[flag], 'z'])}")
            st = block_stats(diff_per_date(ev_names, flag, "y_rank"), "1m")
            dz = block_stats(diff_per_date(ev_names.assign(lt=(ev_names["z"] < -2).astype(float)), flag, "lt"), "1m")
            print(fmt(f"     y_rank diff (cost of avoiding)", st, 44))
            print(fmt(f"     P(z<-2) diff, per-date paired", dz, 44))
    v = rows[(rows["date"] <= VAL_END) & rows["has_events"]]
    byv = v.groupby(["vdec", "REPORT_AHEAD"])["z"].apply(lambda s: np.mean(s < -2)).unstack()
    byv.columns = ["not_ahead" if not c else "ahead" for c in byv.columns]
    print("  VALIDATION P(z<-2) by volatility decile (0 = calmest), report ahead / not: "
          + "  ".join(f"d{int(k)} {r['ahead']:.1%}/{r['not_ahead']:.1%}" for k, r in byv.iterrows()))

    print("\n== Top 50 by 12-1 momentum (a proxy for the momentum module's picks) ==")
    rows["mrank"] = rows.groupby("date")["mom_12_1"].rank(ascending=False)
    top = rows[rows["mrank"] <= 50]
    for f in ("MISS_SHRUG", "GAP_UP10", "GAP_DN10", "REPORT_AHEAD"):
        print(f"  {f:<13} hits {top[f].mean():.1%} of top-50 picks; their mean y_rank {top.loc[top[f], 'y_rank'].mean():.3f} "
              f"vs {top.loc[~top[f], 'y_rank'].mean():.3f}; P(z<-2) {np.mean(top.loc[top[f], 'z'] < -2):.1%} "
              f"vs {np.mean(top.loc[~top[f], 'z'] < -2):.1%}")
    print("\n  by year, MISS_SHRUG y_rank diff:", "  ".join(
        f"{y}:{s.mean():+.3f}" for y, s in diff_per_date(rows, "MISS_SHRUG", "y_rank").groupby(
            lambda d: pd.Timestamp(d).year)))


if __name__ == "__main__":
    main()
