"""Did low P/E use to work? 75 years of US portfolios sorted on E/P (2026-12-18).

    .venv/bin/python research/pe_forward_history_2026-12-18/01_long_history.py > research/pe_forward_history_2026-12-18/01_results.txt

Everything below this header (periods, statistics, verdict rules) was written BEFORE the first run.

Question (user, 2026-12-18): our own data (2017-2026) says trailing P/E does not separate winners from losers.
Value investing is said to have had a bad decade or more. Pull a longer history: did a low P/E USED to work,
and has it stopped?

Data: Kenneth R. French Data Library, "Portfolios Formed on Earnings/Price" (built from CRSP and Compustat by
Fama and French; file created from the 202610 CRSP database; saved raw by 00_fetch_raw.py). Every NYSE, AMEX
and NASDAQ common stock with positive earnings is sorted at the end of each June into deciles of E/P =
earnings before extraordinary items for the last fiscal year ending in the prior calendar year / market cap at
the end of that December. Breakpoints use NYSE stocks only. Returns run July..June. Loss-makers (E <= 0) form a
separate portfolio. Both value-weighted (big companies dominate; the investable version) and equal-weighted
(small companies dominate) returns. Only months through 2026-04 are used, matching this study's data stop.

Signal: cheapest-minus-dearest = Hi 10 (highest E/P, lowest P/E) minus Lo 10 (lowest E/P, highest P/E), monthly.
Also quintiles (Hi 20 - Lo 20). Positive = low P/E beat high P/E. No costs (a once-a-year rebalance of a decile
book costs well under 1%/yr; the question is whether the premium exists at all).

Periods (fixed before the run)
  P0 1951-07..1963-06  before Compustat covers most firms; flagged: back-filled data can inflate value premiums
                       (Kothari, Shanken & Sloan 1995), so it is shown but not used in the verdicts
  P1 1963-07..1976-12  the classic sample, before Basu (1977) published the low-P/E effect
  P2 1977-01..2006-12  after publication, before value's recent drought
  P3 2007-01..2026-04  recent: the period people call value's lost decade(s)
  CLASSIC = P1 + P2 (1963-07..2006-12)
  The 2007 break is the commonly cited start of value's slump (Israel, Laursen & Richardson 2021; Arnott et al.
  2021), chosen from known history, not discovered here, so "P3 is worse" describes a known episode. The real
  question is whether the data can tell a lasting change from bad luck.

Statistics: annualised mean (12 x monthly mean); t from a block bootstrap over months (12-month blocks, 2,000
draws, seed 7; pestats.bstats); CAPM alpha (OLS on the market excess return); Sharpe ratio; share of calendar
years with a positive spread; rolling 10-year annualised mean; decade table. The smallest premium a period can
reliably detect = 2.8 x its standard error (80% power, 5% two-sided). Years needed to detect a premium of size
p = (2.8 x annual volatility / p)^2.

Pre-registered questions and verdict rules (value-weighted decile spread is primary; equal-weighted is shown)
  L1  Did low P/E beat high P/E in CLASSIC?            WORKS if t >= 3; HINT 2..3; else no.
  L2  Has it since 2007 (P3)?                          WORKS if t >= 3; HINT 2..3; DOESN'T WORK if t < 2 and the
                                                       period could reliably detect the CLASSIC premium (its
                                                       detectable size <= the CLASSIC estimate); else CAN'T
                                                       TELL YET with the years it would need.
  L3  Is P3's premium lower than CLASSIC's (has it stopped)?  difference of means, t from the two bootstrap SEs:
                                                       WORKS (it really fell) if t <= -3; HINT if -3 < t <= -2;
                                                       CAN'T TELL YET otherwise when the difference test could
                                                       not reliably detect a drop the size of the whole CLASSIC
                                                       premium; DOESN'T WORK (no drop) if it could.
  L4  Publication effect (McLean & Pontiff 2016): P2 vs P1, same rules as L3. Exploratory.
  Context lines: the same periods for the Fama-French HML (book-to-market) factor from 1926-07, and the
  loss-makers portfolio minus the market.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "pe_study_2026-12-17"))
from pestats import bstats  # noqa: E402

RAW = REPO / "Data" / "raw" / "french_library"
OUT = HERE / "outputs"
LAST_MONTH = 202604
PERIODS = {
    "P0 1951-07..1963-06 (backfill risk)": (195107, 196306),
    "P1 1963-07..1976-12 (pre-Basu)": (196307, 197612),
    "P2 1977-01..2006-12": (197701, 200612),
    "P3 2007-01..2026-04 (recent)": (200701, 202604),
    "CLASSIC 1963-07..2006-12": (196307, 200612),
    "FULL 1963-07..2026-04": (196307, 202604),
}
HURDLE = 3.0


def read_zip_csv(prefix: str) -> list[str]:
    z = sorted(RAW.glob(f"{prefix}_*.zip"))[-1]
    with zipfile.ZipFile(z) as f:
        name = f.namelist()[0]
        return io.TextIOWrapper(f.open(name), encoding="latin-1").read().splitlines(), z.name


def section(lines: list[str], title: str) -> pd.DataFrame:
    """The monthly table that follows a title line, up to the next blank line."""
    i = next(k for k, s in enumerate(lines) if s.strip() == title)
    header = [c.strip() for c in lines[i + 1].split(",")]
    rows = []
    for s in lines[i + 2:]:
        if not s.strip():
            break
        parts = [p.strip() for p in s.split(",")]
        if len(parts[0]) != 6:
            break
        rows.append(parts)
    df = pd.DataFrame(rows, columns=["yyyymm", *header[1:]]).set_index("yyyymm")
    df.index = df.index.astype(int)
    df = df.apply(pd.to_numeric).replace([-99.99, -999], np.nan) / 100
    return df[df.index <= LAST_MONTH]


def month_index(idx: pd.Index) -> pd.DatetimeIndex:
    return pd.to_datetime(idx.astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)


def period_stats(s: pd.Series, mkt: pd.Series, a: int, b: int) -> dict:
    x = s[(s.index >= a) & (s.index <= b)].dropna()
    st = bstats(pd.Series(x.values, index=month_index(x.index)), block_months=12)
    m = mkt.reindex(x.index)
    X = np.column_stack([np.ones(len(x)), m.values])
    beta, res, *_ = np.linalg.lstsq(X, x.values, rcond=None)
    resid = x.values - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var(ddof=2)
    yrs = x.groupby(x.index // 100).apply(lambda r: (1 + r).prod() - 1)
    vol = x.std() * np.sqrt(12)
    return dict(months=len(x), ann=12 * st["mean"], se_ann=12 * st["se"], t=st["t"], lo=12 * st["lo"],
                hi=12 * st["hi"], mde_ann=12 * st["mde"], vol=vol, sharpe=x.mean() / x.std() * np.sqrt(12),
                alpha_ann=12 * beta[0], alpha_t=beta[0] / np.sqrt(cov[0, 0]), mkt_beta=beta[1],
                years_pos=float((yrs > 0).mean()), n_years=len(yrs))


def years_needed(vol: float, prem: float) -> float:
    return (2.8 * vol / prem) ** 2 if prem > 0 else np.inf


def diff_verdict(new: dict, old: dict) -> tuple[str, float, float]:
    d = new["ann"] - old["ann"]
    se = np.hypot(new["se_ann"], old["se_ann"])
    t = d / se
    if t <= -HURDLE:
        return "WORKS: the premium really fell", d, t
    if t <= -2:
        return "HINT it fell, not proven (-3 < t <= -2)", d, t
    if t >= 2:
        return "the premium ROSE", d, t
    if 2.8 * se > old["ann"]:
        return (f"CAN'T TELL YET: the test cannot reliably see even a drop to zero "
                f"(detectable drop {2.8 * se:.1%}/yr vs the whole old premium {old['ann']:.1%}/yr)"), d, t
    return "DOESN'T WORK: no drop, and the test could have seen one", d, t


def level_verdict(st: dict, ref: float | None) -> str:
    if st["t"] >= HURDLE:
        return "WORKS (low P/E beat high P/E)"
    if st["t"] <= -HURDLE:
        return "WORKS, REVERSED (high P/E beat low P/E)"
    if abs(st["t"]) >= 2:
        return "HINT, not proven (2 <= |t| < 3)" + (" - reversed" if st["t"] < 0 else "")
    if ref is None:
        return "no"
    if st["mde_ann"] <= ref:
        return "DOESN'T WORK (it could have detected the classic premium)"
    return f"CAN'T TELL YET (needs ~{years_needed(st['vol'], ref):.0f} years to see the classic premium; has {st['months'] / 12:.0f})"


def fmt(name: str, st: dict) -> str:
    return (f"  {name:<40} {st['ann']:+6.1%}/yr [{st['lo']:+6.1%}, {st['hi']:+6.1%}]  t {st['t']:+5.1f}  "
            f"vol {st['vol']:5.1%}  Sharpe {st['sharpe']:+.2f}  CAPM alpha {st['alpha_ann']:+6.1%} (t {st['alpha_t']:+.1f}, "
            f"beta {st['mkt_beta']:+.2f})  yrs>0 {st['years_pos']:.0%}  detectable {st['mde_ann']:.1%}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ep_lines, ep_name = read_zip_csv("Portfolios_Formed_on_E-P_CSV")
    ff_lines, ff_name = read_zip_csv("F-F_Research_Data_Factors_CSV")
    print(f"inputs: {ep_name}, {ff_name}; months through {LAST_MONTH}")
    print("  " + ep_lines[0].strip())
    vw = section(ep_lines, "Value Weight Returns -- Monthly")
    ew = section(ep_lines, "Equal Weight Returns -- Monthly")
    nf = section(ep_lines, "Number of Firms in Portfolios") * 100
    i = next(k for k, s in enumerate(ff_lines) if s.startswith(",Mkt-RF"))
    rows = []
    for s in ff_lines[i + 1:]:
        p = [q.strip() for q in s.split(",")]
        if len(p) < 5 or len(p[0]) != 6:
            break
        rows.append(p)
    ff = pd.DataFrame(rows, columns=["yyyymm", "MKT_RF", "SMB", "HML", "RF"]).set_index("yyyymm")
    ff.index = ff.index.astype(int)
    ff = ff.apply(pd.to_numeric) / 100
    ff = ff[ff.index <= LAST_MONTH]
    mkt = ff["MKT_RF"]
    print(f"  E/P portfolios {vw.index.min()}..{vw.index.max()} ({len(vw)} months); factors {ff.index.min()}..{ff.index.max()}")
    print(f"  firms per decile (median, positive-E stocks): {nf[[c for c in nf.columns if 'Dec' in c or c in ('Lo 10', 'Hi 10')]].median(axis=1).median():.0f}; "
          f"loss-makers median {nf['<= 0'].median():.0f}; missing values {int(vw.isna().sum().sum())}")

    spreads = {
        "VW decile (Hi10-Lo10)": vw["Hi 10"] - vw["Lo 10"],
        "EW decile (Hi10-Lo10)": ew["Hi 10"] - ew["Lo 10"],
        "VW quintile (Hi20-Lo20)": vw["Hi 20"] - vw["Lo 20"],
        "EW quintile (Hi20-Lo20)": ew["Hi 20"] - ew["Lo 20"],
        "VW loss-makers minus market": vw["<= 0"] - (mkt + ff["RF"]).reindex(vw.index),
        "HML (book-to-market factor)": ff["HML"],
    }
    tab = []
    print("\n== Cheapest-minus-dearest by period (positive = low P/E won) ==")
    for sname, s in spreads.items():
        print(f"\n{sname}")
        for pname, (a, b) in PERIODS.items():
            if s.dropna().index.min() > b:
                continue
            st = period_stats(s, mkt, a, b)
            print(fmt(pname, st))
            tab.append({"spread": sname, "period": pname, **st})
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT / "long_history_periods.csv", index=False)
    ex = spreads["HML (book-to-market factor)"]
    for pname, (a, b) in {"HML 1926-07..1963-06": (192607, 196306)}.items():
        st = period_stats(ex, mkt, a, b)
        print(fmt(pname, st))

    print("\n== Pre-registered verdicts ==")
    for sname in ("VW decile (Hi10-Lo10)", "EW decile (Hi10-Lo10)"):
        g = tab[tab["spread"] == sname].set_index("period")
        cl, p1, p2, p3 = (g.loc[k].to_dict() for k in ("CLASSIC 1963-07..2006-12", "P1 1963-07..1976-12 (pre-Basu)",
                                                       "P2 1977-01..2006-12", "P3 2007-01..2026-04 (recent)"))
        print(f"\n{sname}{'  [PRIMARY]' if sname.startswith('VW') else ''}")
        print(f"  L1 CLASSIC: {cl['ann']:+.1%}/yr, t {cl['t']:+.1f} -> {level_verdict(cl, None)}")
        print(f"  L2 since 2007: {p3['ann']:+.1%}/yr, t {p3['t']:+.1f} -> {level_verdict(p3, cl['ann'])}")
        v, d, t = diff_verdict(p3, cl)
        print(f"  L3 P3 minus CLASSIC: {d:+.1%}/yr, t {t:+.1f} -> {v}")
        v, d, t = diff_verdict(p2, p1)
        print(f"  L4 (exploratory) P2 minus P1 (after vs before Basu 1977): {d:+.1%}/yr, t {t:+.1f} -> {v}")
        print(f"  years of data needed to detect the CLASSIC premium ({cl['ann']:.1%}/yr) at its CLASSIC volatility "
              f"({cl['vol']:.1%}): {years_needed(cl['vol'], cl['ann']):.0f}; at P3's volatility ({p3['vol']:.1%}): "
              f"{years_needed(p3['vol'], cl['ann']):.0f}")

    print("\n== By decade (annualised mean spread; t from 12-month blocks) ==")
    dec = []
    for sname in ("VW decile (Hi10-Lo10)", "EW decile (Hi10-Lo10)", "HML (book-to-market factor)"):
        s = spreads[sname]
        line = []
        for d0 in range(1950, 2030, 10):
            a, b = max(d0 * 100 + 1, 195107 if "HML" not in sname else 192607), (d0 + 9) * 100 + 12
            x = s[(s.index >= a) & (s.index <= b)].dropna()
            if len(x) < 24:
                continue
            st = bstats(pd.Series(x.values, index=month_index(x.index)), block_months=12)
            dec.append({"spread": sname, "decade": f"{d0}s", "months": len(x), "ann": 12 * st["mean"], "t": st["t"]})
            line.append(f"{d0}s {12 * st['mean']:+.1%} (t {st['t']:+.1f})")
        print(f"  {sname:<30} " + "  ".join(line))
    pd.DataFrame(dec).to_csv(OUT / "long_history_decades.csv", index=False)

    roll = pd.DataFrame({k: spreads[k] for k in ("VW decile (Hi10-Lo10)", "EW decile (Hi10-Lo10)", "HML (book-to-market factor)")})
    roll = roll[roll.index >= 195107]
    r10 = roll.rolling(120, min_periods=120).mean() * 12
    r10.index = month_index(r10.index)
    r10.to_csv(OUT / "long_history_rolling10y.csv")
    cum = (1 + roll.fillna(0)).cumprod()
    cum.index = month_index(cum.index)
    cum.to_csv(OUT / "long_history_cumulative.csv")
    last = r10.dropna()
    print("\n== Rolling 10-year annualised spread ==")
    for c in r10.columns:
        x = r10[c].dropna()
        print(f"  {c:<30} min {x.min():+.1%} ({x.idxmin():%Y-%m})  max {x.max():+.1%} ({x.idxmax():%Y-%m})  "
              f"latest {x.iloc[-1]:+.1%} ({x.index[-1]:%Y-%m})  share of windows < 0: {(x < 0).mean():.0%}")
    print(f"\nwrote {OUT}/long_history_*.csv")


if __name__ == "__main__":
    main()
