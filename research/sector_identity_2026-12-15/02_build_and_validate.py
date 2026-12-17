"""Build the PIT identity-sector table (SEC SIC as of each filing) and check it can answer the question.

    .venv/bin/python research/sector_identity_2026-12-15/02_build_and_validate.py > research/sector_identity_2026-12-15/02_results.txt

Writes Data/research/sector_identity/sector_identity_pit.parquet (+ _changes.parquet). The label
(sector_etf) is the SEC SIC sector of the time by one rule for every company; securities with no SEC
filer take the monthly correlation sector; Yahoo's sector is an information column only
(identity_sectors.monthly_identity). Checks, on the
context block's own liquid universe (top 1,500 by 60-session median dollar volume, as of each month):
  1. coverage by year and how the SIC was found (filing / first_filing / current): a source share that
     drifts with the year would be an era marker
  2. members per sector per month, against the block's 20-member floor, incl. Apr-Sep 2020
  3. SIC sector vs Yahoo's sector (an independent business classification) on today's names
  3b. survival neutrality: label provenance and missing labels for names alive today vs dead today
  4. how often the identity sector changes (should be rare: pivots), and the changes among liquid names
  5. agreement with the monthly correlation sector, by month (the squeeze shows up there, not here)
  6. a few large names across time
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from signals.group_state import feature_block as FB  # noqa: E402
from signals.group_state.identity_sectors import (  # noqa: E402
    CIK_MAP, CORRELATION_SECTORS, OUT, VERSION, YAHOO_SECTOR_ETF, load_sic_history, modern_labels, monthly_identity, sector_changes)
from signals.group_state.mechanical import SECTOR_ETFS  # noqa: E402
from themes.dynamic_theme.profiles import load_profiles  # noqa: E402

YAHOO = YAHOO_SECTOR_ETF
CORR_MIN_MARGIN = 0.05          # context-block@2's confident-member rule (correlation margin), for section 5


def liquid_lists(start: str = "2017-01-01") -> dict[pd.Timestamp, list[str]]:
    """The block's monthly liquid universe, by its own functions and bars."""
    bars, _, _ = FB.load_research_bars((pd.Timestamp(start) - pd.Timedelta(days=330)).strftime("%Y-%m-%d"))
    close = pd.DataFrame({t: b["close"] for t, b in bars.items()})
    dvol = pd.DataFrame({t: b["close"] * b["volume"] for t, b in bars.items()})
    sessions = close.index
    months = pd.date_range(start, sessions[-1], freq="MS")
    seasoned = close.notna().cumsum() >= FB.MIN_BARS
    return FB.monthly_liquid(close, dvol, months, seasoned)


def main() -> None:
    cik_map = pd.read_parquet(CIK_MAP)
    hist = load_sic_history()
    print(f"{VERSION}: SIC history {len(hist):,} filings, {hist['cik'].nunique():,} filers, "
          f"{hist['filed'].min().date()}..{hist['filed'].max().date()}")
    prof_all = load_profiles()
    snap = pd.to_datetime(prof_all["snapshot_date"], errors="coerce", utc=True)
    print(f"Yahoo profile snapshot dates {snap.min().date()}..{snap.max().date()} ({len(prof_all):,} tickers)")
    modern = modern_labels(prof_all, cik_map)
    print(f"modern labels for {len(modern):,} SEC filers")
    corr = pd.read_parquet(CORRELATION_SECTORS)
    ident = monthly_identity(cik_map, hist, modern=modern, fallback=corr)
    changes = sector_changes(ident)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ident.to_parquet(OUT, index=False)
    changes.to_parquet(OUT.with_name(OUT.stem + "_changes.parquet"), index=False)
    print(f"wrote {OUT.relative_to(REPO)}: {len(ident):,} security-months, {ident['sec_id'].nunique():,} securities")

    liq = liquid_lists()
    lq = pd.DataFrame([(m, s) for m, ns in liq.items() for s in ns], columns=["snapshot_month", "sec_id"])
    lq = lq.merge(ident, on=["snapshot_month", "sec_id"], how="left")
    lq["year"] = lq["snapshot_month"].dt.year

    print("\n=== 1. coverage on the block's liquid universe (top 1,500 a month) ===")
    cov = lq.groupby("year").agg(
        names=("sec_id", "size"),
        has_cik=("cik", lambda s: s.notna().mean()),
        has_sector=("sector_etf", lambda s: s.notna().mean()),
        src_filing=("sic_source", lambda s: (s == "filing").mean()),
        src_first=("sic_source", lambda s: (s == "first_filing").mean()),
        src_current=("sic_source", lambda s: (s == "current").mean()),
        label_sic=("label_source", lambda s: (s == "sic").mean()),
        label_corr=("label_source", lambda s: (s == "correlation").mean()))
    print((cov.assign(names=cov["names"] // 12)).round(3).to_string())
    miss = lq[lq["sector_etf"].isna()]
    why = np.where(miss["sic"].notna(), "SIC with no sector (shell/nonclassifiable)",
                   np.where(miss["cik"].isna(), "no SEC filer and no correlation row", "no SIC, no correlation row"))
    print("why no sector (security-months):", pd.Series(why).value_counts().to_dict())

    print("\n=== 2. members per sector per month (liquid names; the block needs >= 20) ===")
    cnt = lq.dropna(subset=["sector_etf"]).groupby(["snapshot_month", "sector_etf"]).size().unstack().reindex(
        columns=list(SECTOR_ETFS))
    print("min over months:", cnt.min().astype(int).to_dict())
    print("median:", cnt.median().astype(int).to_dict())
    print("Apr-Sep 2020 min:", cnt.loc["2020-04":"2020-09"].min().astype(int).to_dict())
    low = cnt[(cnt < 20).any(axis=1)]
    print("months with any sector < 20:", len(low), "of", len(cnt), low.astype(int).to_dict("index"))

    print("\n=== 3. agreement with Yahoo sector (today's names; Yahoo is independent of SIC) ===")
    prof = load_profiles()[["ticker", "sector", "industry"]].dropna(subset=["sector"])
    prof["yahoo_etf"] = prof["sector"].map(YAHOO)
    last = ident.sort_values("snapshot_month").drop_duplicates("sec_id", keep="last")
    last = last.merge(cik_map[["sec_id", "symbol", "alive", "peak_dv", "sic_description"]], on="sec_id")
    j = last[last["alive"] & last["label_source"].eq("sic")].merge(prof, left_on="symbol", right_on="ticker")
    j = j.dropna(subset=["sector_etf", "yahoo_etf"])
    agree = j["sector_etf"] == j["yahoo_etf"]
    w = j["peak_dv"].clip(lower=0)
    print(f"names {len(j):,}: agree {agree.mean():.1%} (dollar-volume weighted {np.average(agree, weights=w):.1%})")
    top = j.sort_values("peak_dv", ascending=False).head(300)
    print(f"top 300 by liquidity: agree {(top['sector_etf'] == top['yahoo_etf']).mean():.1%}")
    print("by identity sector (agree share, n):")
    print(j.assign(a=agree).groupby("sector_etf")["a"].agg(["mean", "size"]).round(3).to_string())
    pairs = j.loc[~agree].groupby(["sector_etf", "yahoo_etf"]).size().sort_values(ascending=False).head(10)
    print("largest disagreement cells (SIC sector -> Yahoo sector):", pairs.to_dict())
    dis = top.loc[top["sector_etf"] != top["yahoo_etf"], ["symbol", "sic", "sic_description", "sector_etf",
                                                           "yahoo_etf", "industry"]]
    print("disagreements among the 300 most liquid:")
    print(dis.to_string(index=False))

    print("\n=== 3b. survival neutrality (liquid security-months; alive = still trading at the data end) ===")
    lq2 = lq.merge(cik_map[["sec_id", "alive"]], on="sec_id", how="left")
    lq2["state"] = np.where(lq2["alive"].fillna(False).astype(bool), "alive today", "dead today")
    sv = lq2.groupby("state").agg(rows=("sec_id", "size"),
                                  no_sector=("sector_etf", lambda s: s.isna().mean()),
                                  label_sic=("label_source", lambda s: (s == "sic").mean()),
                                  label_corr=("label_source", lambda s: (s == "correlation").mean()))
    print(sv.round(4).to_string())
    print("(a code that is missing, or from a different source, mainly for dead names would tell a model who dies)")

    print("\n=== 4. stability: SEC-based sector changes ===")
    n_months = ident.dropna(subset=["sector_etf"]).groupby("sec_id").size().sum()
    print(f"sector changes: {len(changes):,} over {n_months:,} security-months "
          f"({len(changes) / n_months:.3%} a month); securities ever changing "
          f"{changes['sec_id'].nunique():,} of {ident['sec_id'].nunique():,}")
    liq_ch = changes.merge(lq[["snapshot_month", "sec_id"]], on=["snapshot_month", "sec_id"])
    liq_ch = liq_ch.merge(cik_map[["sec_id", "symbol"]], on="sec_id")
    print(f"changes among liquid names: {len(liq_ch)}")
    print(liq_ch[["symbol", "snapshot_month", "from_sic", "sic", "from_sector", "sector_etf"]]
          .assign(snapshot_month=lambda d: d["snapshot_month"].dt.strftime("%Y-%m")).to_string(index=False))

    print("\n=== 5. agreement with the monthly correlation sector (liquid names) ===")
    corr = corr[["sec_id", "snapshot_month", "sector_etf", "correlation", "runner_up_corr"]]
    corr = corr.rename(columns={"sector_etf": "corr_etf"})
    corr["confident"] = corr["correlation"] - corr["runner_up_corr"].fillna(-1) >= CORR_MIN_MARGIN
    c = lq[lq["label_source"].eq("sic")].merge(corr, on=["snapshot_month", "sec_id"]).dropna(subset=["sector_etf", "corr_etf"])
    c["agree"] = c["sector_etf"] == c["corr_etf"]
    by = c.groupby(c["snapshot_month"].dt.to_period("Q")).agg(agree=("agree", "mean"),
                                                               confident=("confident", "mean"))
    print(f"all: agree {c['agree'].mean():.1%}; confident rows {c.loc[c['confident'], 'agree'].mean():.1%}; "
          f"non-confident {c.loc[~c['confident'], 'agree'].mean():.1%}")
    print(by.round(3).T.to_string())

    print("\n=== 6. large names across time: identity vs correlation (months in each sector) ===")
    for t in ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "HD", "LLY", "JPM", "XOM", "V", "MSTR", "MARA", "NFLX"):
        sid = cik_map.loc[cik_map["symbol"] == t, "sec_id"]
        if sid.empty:
            continue
        i = ident[ident["sec_id"] == sid.iloc[0]]
        k = corr[corr["sec_id"] == sid.iloc[0]]
        print(f"{t:6s} identity {i['sector_etf'].value_counts().to_dict()}  correlation {k['corr_etf'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
