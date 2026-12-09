"""Leakage-proof point-in-time fundamental features (fundamentals-block@1).

One implementation for the research panel (research/fundamentals_2026-12-01/02_build_panel.py), the long-term
momentum sleeve study and any later live path, so research and live compute the same numbers.

Inputs: Data/research/fundamentals/sec_pit_facts.parquet (signals.events.sec_fundamentals --extract-pit:
as first reported, available_at = SEC filed date) and pit_security_cik_map.parquet (sec_ticker_history).

Time rules (each is enforced here and covered by signals/fundamentals/tests):
  1. As first reported: restated values never replace the original (done in sec_fundamentals).
  2. A quarter becomes visible at `row_avail` = the filing date that first carries its core numbers
     (revenue, net income, assets, equity, CFO), cumulative max over quarters. A value first reported more
     than LATE_DAYS after that filing (a comparative in a later filing) is dropped, never back-filled.
  3. A filing dated D is usable only by decisions on dates AFTER D (`asof_join` uses strict <). EDGAR
     accepts filings into the evening, so a same-day decision could precede the filing.
  4. No row older than STALE_DAYS is used: a filer that went quiet has no fundamentals, not stale ones.
  5. Market cap = shares from the visible filing x raw close on the first session on/after its filing date
     x (adjusted close at the decision / adjusted close at that session). Filings restate share counts for
     earlier splits; the adjusted ratio carries later ones. The decision's own close is used, so a
     decision made BEFORE that close must pass the previous session's prices (`anchor_market_cap` takes
     whatever price row the caller supplies).
  6. Cross-sectional ranks (QMJ etc.) are computed by the caller within each decision's universe only.
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FDIR = REPO / "Data" / "research" / "fundamentals"
FACTS = FDIR / "sec_pit_facts.parquet"
CIK_MAP = FDIR / "pit_security_cik_map.parquet"
VERSION = "fundamentals-block@1"

ORIGIN, SLOT_DAYS = pd.Timestamp("2000-01-01"), 91.31
CORE = ("revenue", "net_income", "total_assets", "equity", "cfo")
LATE_DAYS = 7
STALE_DAYS = 400         # a quarter older than this at the decision is not used (filer went quiet)
# Fixed before any result was seen: SIC 2-digit/4-digit ranges counted as cyclical industries
# (commodity, capital-goods, durable and travel businesses whose earnings swing with the cycle).
CYCLICAL_SIC = [(1000, 1499), (1520, 1549), (2400, 2499), (2600, 2699), (2800, 2829), (2860, 2899),
                (2900, 2999), (3270, 3299), (3300, 3399), (3520, 3537), (3559, 3559), (3670, 3679),
                (3710, 3716), (3720, 3729), (4011, 4013), (4400, 4499), (4510, 4513), (7011, 7011)]
DEFENSIVE_SIC = [(2000, 2099), (2100, 2199), (2830, 2836), (2840, 2844), (4900, 4999), (5400, 5499),
                 (5900, 5912), (8000, 8099)]


# ---------------------------------------------------------------- quarterly fundamentals per filer
def _c(val: pd.DataFrame, name: str) -> pd.Series:
    return val[name] if name in val else pd.Series(np.nan, index=val.index)


def cik_quarterly(g: pd.DataFrame) -> pd.DataFrame | None:
    g = g.copy()
    g["slot"] = ((g["period_end"] - ORIGIN).dt.days / SLOT_DAYS).round().astype(int)
    # stable sort with an explicit tie-break, so reruns pick the same row (earliest filing, then earliest period)
    g = g.sort_values(["available_at", "period_end"], kind="mergesort").drop_duplicates(["slot", "metric"], keep="first")
    val = g.pivot(index="slot", columns="metric", values="value")
    av = g.pivot(index="slot", columns="metric", values="available_at")
    full = range(int(val.index.min()), int(val.index.max()) + 1)
    val, av = val.reindex(full), av.reindex(full)
    core = av[[c for c in CORE if c in av]] if any(c in av for c in CORE) else av
    main = core.min(axis=1).fillna(av.min(axis=1))
    late = av.gt(main + pd.Timedelta(days=LATE_DAYS), axis=0)
    val, av = val.mask(late), av.mask(late)
    row_avail = av.max(axis=1).cummax()

    ttm = lambda s: s.rolling(4, min_periods=4).sum()  # noqa: E731
    rev, ni, oi, cfo = (ttm(_c(val, m)) for m in ("revenue", "net_income", "operating_income", "cfo"))
    gp_q = _c(val, "gross_profit").fillna(_c(val, "revenue") - _c(val, "cost_of_revenue"))
    gp = ttm(gp_q)
    capex, dna, div, bb, iss, intx = (ttm(_c(val, m)) for m in
                                      ("capex", "dna", "dividends_paid", "buybacks", "stock_issued",
                                       "interest_expense"))
    ta, tl, eq, cash = (_c(val, m) for m in ("total_assets", "total_liabilities", "equity", "cash"))
    ca, cl, ltd, stb, re_ = (_c(val, m) for m in ("current_assets", "current_liabilities", "lt_debt",
                                                  "st_borrowings", "retained_earnings"))
    sh = _c(val, "shares_diluted").fillna(_c(val, "shares_basic"))
    debt = ltd + stb.fillna(0)
    fcf = cfo - capex
    pos = lambda s: s.where(s > 0)  # noqa: E731
    roa = ni / pos(ta)
    lev = debt / pos(ta)
    cur = ca / pos(cl)
    gmar = gp / pos(rev)
    turn = rev / pos(ta)
    ni_q = _c(val, "net_income")
    d4 = ni_q - ni_q.shift(4)
    issuance = np.log(pos(sh) / pos(sh.shift(4)))
    opm_q = (_c(val, "operating_income") / pos(_c(val, "revenue"))).clip(-1, 1)

    f = pd.DataFrame({
        "row_avail": row_avail, "period_end": g.groupby("slot")["period_end"].max().reindex(full),
        "n_q": _c(val, "net_income").notna().cumsum(),
        "rev_ttm": rev, "gp_ttm": gp, "oi_ttm": oi, "ni_ttm": ni, "cfo_ttm": cfo, "capex_ttm": capex,
        "fcf_ttm": fcf, "dna_ttm": dna, "div_ttm": div, "bb_ttm": bb, "iss_ttm": iss, "int_ttm": intx,
        "ta": ta, "tl": tl, "eq": eq, "cash": cash, "debt": debt, "shares": sh,
        "ni_norm": ni_q.rolling(20, min_periods=16).mean() * 4,
        "opm_vs_mid": opm_q.rolling(4, min_periods=4).mean() - opm_q.rolling(20, min_periods=16).mean(),
        # profitability (QMJ / Novy-Marx / Ball et al.)
        "gpa": gp / pos(ta), "roa": roa, "roe": ni / pos((eq + eq.shift(4)) / 2), "cfoa": cfo / pos(ta),
        "gmar": gmar, "accruals": (ni - cfo) / pos(ta), "fcf_margin": fcf / pos(rev),
        "roic": oi / pos(eq + debt - cash.fillna(0)),
        # growth
        "g_gp3y": (gp - gp.shift(12)) / pos(ta.shift(12)), "rev_g": rev / pos(rev.shift(4)) - 1,
        "sue_ni": d4 / d4.rolling(8, min_periods=6).std().where(lambda s: s > 0),
        # safety
        "lev": lev, "evol": roa.rolling(12, min_periods=8).std(),
        "wc_ta": (ca - cl) / pos(ta), "re_ta": re_ / pos(ta), "ebit_ta": oi / pos(ta), "sales_ta": turn,
        # payout / investment
        "issuance": issuance, "asset_g": ta / pos(ta.shift(4)) - 1,
    })
    # Piotroski F-score: 9 binary signals on TTM year-over-year changes; >= 7 available, scaled to 9.
    comps = pd.DataFrame({
        "roa_pos": roa > 0, "cfo_pos": cfo > 0, "d_roa": roa > roa.shift(4), "accrual": cfo > ni,
        "d_lev": lev < lev.shift(4), "d_cur": cur > cur.shift(4), "no_iss": issuance <= 0.005,
        "d_gmar": gmar > gmar.shift(4), "d_turn": turn > turn.shift(4),
    })
    avail = pd.DataFrame({"roa_pos": roa, "cfo_pos": cfo, "d_roa": roa.shift(4), "accrual": cfo * ni,
                          "d_lev": lev.shift(4), "d_cur": cur.shift(4), "no_iss": issuance,
                          "d_gmar": gmar.shift(4), "d_turn": turn.shift(4)}).notna()
    n_av = avail.sum(axis=1)
    f["fscore"] = (comps & avail).sum(axis=1) * 9 / n_av.where(n_av >= 7)
    f["cik"] = g["cik"].iloc[0]
    return f.dropna(subset=["row_avail"]).reset_index(drop=True)


def quarterly_all(facts_path: Path = FACTS, workers: int = 6, ciks: set[str] | None = None) -> pd.DataFrame:
    """cik_quarterly for every filer in the PIT facts file (optionally a subset of CIKs)."""
    facts = pd.read_parquet(facts_path, filters=[("cik", "in", sorted(ciks))] if ciks else None)
    groups = [g for _, g in facts.groupby("cik")]
    with Pool(workers) as pool:
        out = [q for q in pool.imap_unordered(cik_quarterly, groups, chunksize=16) if q is not None]
    return pd.concat(out, ignore_index=True).sort_values(["cik", "period_end"], kind="mergesort").reset_index(drop=True)


def asof_join(rows: pd.DataFrame, q: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Attach each row's latest visible quarter: row_avail strictly before the decision date, <= STALE_DAYS old."""
    q = q.copy()
    q["row_avail"] = q["row_avail"].astype("datetime64[ns]")
    rows = rows.copy()
    rows[date_col] = rows[date_col].astype("datetime64[ns]")
    # Several quarters can share a row_avail (a late filer catching up). merge_asof takes the LAST tied row, so
    # sort stably by (row_avail, period_end): the latest period wins, deterministically.
    q = q.sort_values(["row_avail", "period_end"], kind="mergesort")
    return pd.merge_asof(rows.sort_values(date_col, kind="mergesort"), q, left_on=date_col,
                         right_on="row_avail", by="cik", allow_exact_matches=False, direction="backward",
                         tolerance=pd.Timedelta(days=STALE_DAYS))


def anchor_market_cap(p: pd.DataFrame, adj: pd.DataFrame, raw: pd.DataFrame, price_col: str = "adj_d") -> pd.Series:
    """Rule 5. adj/raw: session x sec_id close matrices; p needs sec_id, row_avail, shares and price_col
    (the adjusted close the decision may use)."""
    cal = adj.index
    pos = cal.searchsorted(p["row_avail"].fillna(pd.Timestamp("2100-01-01")).values.astype("datetime64[ns]"))
    ok = pos < len(cal)
    anchor = pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
    anchor[ok] = cal[pos[ok]]
    # the anchor must lie inside the security's own life; a renamed ticker's series starts after the filing
    first_bar = adj.apply(pd.Series.first_valid_index)
    anchor = pd.Series(np.maximum(anchor.values, p["sec_id"].map(first_bar).values.astype("datetime64[ns]")),
                       index=p.index)
    r_i = cal.get_indexer(anchor)
    c_i = adj.columns.get_indexer(p["sec_id"])
    okp = (r_i >= 0) & (c_i >= 0)
    rc_bf, adj_bf = raw.bfill(limit=5).values, adj.bfill(limit=5).values   # first trade within 5 sessions
    raw_a = np.where(okp, rc_bf[np.maximum(r_i, 0), np.maximum(c_i, 0)], np.nan)
    adj_a = np.where(okp, adj_bf[np.maximum(r_i, 0), np.maximum(c_i, 0)], np.nan)
    mcap = p["shares"] * raw_a * p[price_col] / adj_a
    return mcap.where(mcap > 0)


def valuation_ratios(p: pd.DataFrame) -> pd.DataFrame:
    """Market-based ratios from mcap and the joined quarter (adds columns in place and returns p)."""
    m = p["mcap"]
    ev = m + p["debt"].fillna(0) - p["cash"].fillna(0)
    p["ev"] = ev
    p["ep"] = p["ni_ttm"] / m
    p["ep_norm"] = p["ni_norm"] / m
    p["bm"] = p["eq"] / m
    p["sp"] = p["rev_ttm"] / m
    p["cfp"] = p["cfo_ttm"] / m
    p["fcfp"] = p["fcf_ttm"] / m
    p["ebit_ev"] = p["oi_ttm"] / ev.where(ev > 0)
    p["shy"] = (p["div_ttm"].fillna(0) + p["bb_ttm"].fillna(0) - p["iss_ttm"].fillna(0)) / m
    p["altman_z"] = (1.2 * p["wc_ta"] + 1.4 * p["re_ta"] + 3.3 * p["ebit_ta"]
                     + 0.6 * m / p["tl"].where(p["tl"] > 0) + 1.0 * p["sales_ta"])
    p["ln_mcap"] = np.log(m)
    return p


def industry_flags(sic: pd.Series) -> pd.DataFrame:
    """sic2, cyclical and defensive flags (NaN where SIC is unknown). SIC is the filer's CURRENT code."""
    s = pd.to_numeric(sic, errors="coerce")
    inr = lambda rngs: np.logical_or.reduce([(s >= a) & (s <= b) for a, b in rngs])  # noqa: E731
    return pd.DataFrame({
        "sic2": s // 100,
        "cyclical_sic": np.where(s.isna(), np.nan, inr(CYCLICAL_SIC).astype(float)),
        "defensive_sic": np.where(s.isna(), np.nan, inr(DEFENSIVE_SIC).astype(float)),
    }, index=sic.index)
