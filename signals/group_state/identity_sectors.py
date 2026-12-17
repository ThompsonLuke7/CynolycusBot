"""Identity sectors: what a company DOES, from SEC SIC codes as of each filing (point-in-time).

Three groupings answer three different questions and are kept apart on purpose:
  identity  this module. The business a company is in. It changes only when SEC re-codes the filer,
            which in practice means a pivot (MicroStrategy: software 7372 -> finance services 6199).
  theme     narrative baskets (themes/): cross-industry stories such as AI power; dated, curated.
  exposure  how a name trades right now (correlation sectors in research/sector_history_2026-11-27,
            factor betas). It is meant to move with the regime; in a crash it collapses to market beta.

Before 2026-12-15 the context block's "sector" was the exposure kind (best 120-day correlation with a
sector ETF, re-done monthly). AAPL got 6 different sectors over 118 months, and after the 2020 crash
too few names were confidently placed for the block's sector columns to exist (checklist #51).

SIC source: the SUB table of SEC's Financial Statement Data Sets. Its ``sic`` is the code SEC assigned
"as of the filing date". Raw files: Data/raw/sec_fsds_sub/{YYYYqN}.sub.txt.gz
(research/sector_identity_2026-12-15/01_fetch_fsds_sub.py). Security -> CIK comes from
Data/research/fundamentals/pit_security_cik_map.parquet (signals/events/sec_ticker_history.py).

Point-in-time rule, per security and month: the SIC of the filer's latest filing made BEFORE the month
starts. Before its first filing in the data, the first filing's SIC is used (``first_filing``); a
filer with no XBRL filing at all uses its current SEC code (``current``, flagged). SPAC shells (6770)
and non-classifiable codes have no sector (a point-in-time fact).

Survival neutrality (``sector_etf`` is what models see): the same rule for every company, alive or dead.
  * A security SEC cannot be mapped to (97% of them are dead today, vs 33% of mapped ones) would make
    "no sector" mean "will delist". Those take the monthly correlation sector instead (``fallback=``,
    PIT and computed for every stock); ``label_source`` says which.
  * Yahoo's modern sector exists only for companies still trading, so it is carried as an
    information column (``modern_sector``, ``modern_industry``: for inspection, news mapping and live
    grouping of today's names) and never replaces ``sector_etf``: survivor-only labels would make
    sector groups survivor-enriched in history.

SIC -> sector: SIC_RULES, a fixed table written before any return result; the first matching range
wins. Sectors are named by the 11 SPDR sector ETFs (GICS). Some SIC codes straddle GICS sectors (7370
holds both software and internet media, 7389 holds payment networks and staffing); the table takes the
usual member's sector and never patches single names. Rev 2026-12-15 (labels only, after the Yahoo
cross-check, before any return result): four codes where >= 80% of >= 8 current filers sit in one other
sector were moved for everyone: 3533 -> XLE, 3559 -> XLK, 3823 -> XLK, 7900 -> XLC.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FSDS_SUB_DIR = REPO / "Data" / "raw" / "sec_fsds_sub"
CIK_MAP = REPO / "Data" / "research" / "fundamentals" / "pit_security_cik_map.parquet"
OUT = REPO / "Data" / "research" / "sector_identity" / "sector_identity_pit.parquet"
# the monthly best-correlation sector (context-block@1/@2's input): the fallback for names SEC has no filer for
CORRELATION_SECTORS = REPO / "Data" / "research" / "sector_history_pit" / "sector_assignments_pit.parquet"
VERSION = "identity-sectors@1"

YAHOO_SECTOR_ETF = {"Technology": "XLK", "Communication Services": "XLC", "Consumer Cyclical": "XLY",
                    "Consumer Defensive": "XLP", "Financial Services": "XLF", "Healthcare": "XLV",
                    "Energy": "XLE", "Industrials": "XLI", "Basic Materials": "XLB", "Real Estate": "XLRE",
                    "Utilities": "XLU"}

# (lo, hi, sector). Specific ranges first; the first match wins. None = no business sector.
SIC_RULES: list[tuple[int, int, str | None]] = [
    # --- exceptions inside broader groups
    (800, 899, "XLB"),        # forestry
    (1520, 1531, "XLY"),      # residential / operative builders (homebuilders)
    (2451, 2452, "XLY"),      # mobile and prefabricated homes
    (2710, 2741, "XLC"),      # newspapers, periodicals, books, misc publishing
    (2830, 2836, "XLV"),      # drugs, biological products
    (2840, 2844, "XLP"),      # soaps, cleaners, cosmetics
    (3011, 3011, "XLY"),      # tires
    (3533, 3533, "XLE"),      # oil and gas field machinery (rev: 91% of current filers are energy)
    (3559, 3559, "XLK"),      # special industry machinery: semiconductor equipment (rev: 80% tech)
    (3570, 3579, "XLK"),      # computers, storage, peripherals
    (3630, 3639, "XLY"),      # household appliances
    (3651, 3652, "XLY"),      # household audio and video, records
    (3661, 3679, "XLK"),      # communications equipment, electronic components, semiconductors
    (3711, 3711, "XLY"),      # motor vehicles
    (3714, 3714, "XLY"),      # motor vehicle parts
    (3716, 3716, "XLY"),      # motor homes
    (3751, 3751, "XLY"),      # motorcycles, bicycles
    (3790, 3799, "XLY"),      # misc transportation equipment (RVs, trailers)
    (3823, 3823, "XLK"),      # industrial measurement / display instruments (rev: 80% tech)
    (3825, 3825, "XLK"),      # electrical test and measurement instruments
    (3826, 3826, "XLV"),      # laboratory analytical instruments (life-science tools)
    (3827, 3827, "XLK"),      # optical instruments and lenses
    (3840, 3851, "XLV"),      # medical, surgical, dental, ophthalmic goods
    (3861, 3861, "XLK"),      # photographic equipment
    (3873, 3873, "XLY"),      # watches and clocks
    (4600, 4699, "XLE"),      # pipelines
    (4700, 4729, "XLY"),      # travel agencies, tour operators
    (4922, 4922, "XLE"),      # natural gas transmission
    (4950, 4959, "XLI"),      # sanitary services, refuse systems
    (5045, 5045, "XLK"),      # computer and peripheral wholesale
    (5047, 5047, "XLV"),      # medical and hospital equipment wholesale
    (5065, 5065, "XLK"),      # electronic parts wholesale
    (5122, 5122, "XLV"),      # drug wholesale
    (5140, 5149, "XLP"),      # grocery wholesale
    (5171, 5172, "XLE"),      # petroleum products wholesale
    (5180, 5182, "XLP"),      # beer, wine, liquor wholesale
    (5310, 5311, "XLY"),      # department stores
    (5330, 5399, "XLP"),      # variety stores, warehouse clubs, misc general merchandise
    (5400, 5499, "XLP"),      # food stores
    (5912, 5912, "XLP"),      # drug stores
    (6324, 6324, "XLV"),      # hospital and medical service plans (managed care)
    (6500, 6599, "XLRE"),     # real estate
    (6770, 6770, None),       # blank checks (SPAC shells)
    (6792, 6792, "XLE"),      # oil royalty traders
    (6795, 6795, "XLE"),      # mineral royalty traders
    (6798, 6798, "XLRE"),     # real estate investment trusts
    (7310, 7319, "XLC"),      # advertising
    (7370, 7379, "XLK"),      # software, programming, data processing
    (7900, 7900, "XLC"),      # amusement and recreation services: entertainment (rev: 88% comm.)
    (8731, 8731, "XLV"),      # commercial physical and biological research
    (9000, 9999, None),       # public administration, non-classifiable
    # --- major groups
    (100, 999, "XLP"),        # agriculture, fishing
    (1000, 1099, "XLB"),      # metal mining
    (1200, 1399, "XLE"),      # coal, oil and gas
    (1400, 1499, "XLB"),      # nonmetallic minerals
    (1500, 1799, "XLI"),      # construction
    (2000, 2199, "XLP"),      # food, tobacco
    (2200, 2399, "XLY"),      # textiles, apparel
    (2400, 2499, "XLB"),      # lumber, wood
    (2500, 2599, "XLY"),      # furniture
    (2600, 2699, "XLB"),      # paper
    (2700, 2799, "XLI"),      # commercial printing
    (2800, 2899, "XLB"),      # chemicals
    (2900, 2999, "XLE"),      # petroleum refining
    (3000, 3099, "XLB"),      # rubber, plastics
    (3100, 3199, "XLY"),      # leather
    (3200, 3399, "XLB"),      # stone, clay, glass, primary metals
    (3400, 3599, "XLI"),      # fabricated metal, industrial machinery
    (3600, 3699, "XLI"),      # electrical equipment
    (3700, 3799, "XLI"),      # aerospace, ships, rail equipment
    (3800, 3899, "XLI"),      # instruments
    (3900, 3999, "XLY"),      # jewelry, toys, sporting goods
    (4000, 4799, "XLI"),      # rail, transit, trucking, water, air, transport services
    (4800, 4899, "XLC"),      # communications
    (4900, 4999, "XLU"),      # utilities
    (5000, 5199, "XLI"),      # wholesale
    (5200, 5999, "XLY"),      # retail
    (6000, 6799, "XLF"),      # finance, insurance
    (7000, 7299, "XLY"),      # hotels, personal services
    (7300, 7399, "XLI"),      # business services
    (7500, 7699, "XLI"),      # auto rental and repair, misc repair
    (7800, 7899, "XLC"),      # motion pictures, video
    (7900, 7999, "XLY"),      # amusement, recreation, casinos
    (8000, 8099, "XLV"),      # health services
    (8100, 8199, "XLI"),      # legal services
    (8200, 8299, "XLY"),      # education
    (8300, 8399, "XLV"),      # social services
    (8600, 8999, "XLI"),      # engineering, accounting, research, management
]


def sic_sector(sic) -> str | None:
    """Sector ETF for one SIC code, or None (unknown, shell or unmapped)."""
    try:
        s = int(float(sic))
    except (TypeError, ValueError):
        return None
    for lo, hi, sector in SIC_RULES:
        if lo <= s <= hi:
            return sector
    return None


def load_sic_history(raw_dir: Path = FSDS_SUB_DIR) -> pd.DataFrame:
    """One row per (cik, filed date): the SIC SEC assigned as of that filing. Fails if no raw files."""
    files = sorted(raw_dir.glob("*.sub.txt.gz"))
    if not files:
        raise FileNotFoundError(f"no FSDS SUB files in {raw_dir}; run 01_fetch_fsds_sub.py")
    frames = []
    for f in files:
        with gzip.open(f, "rt", encoding="latin-1") as fh:
            d = pd.read_csv(fh, sep="\t", dtype=str, usecols=["cik", "sic", "filed", "accepted"])
        frames.append(d)
    h = pd.concat(frames, ignore_index=True)
    h["cik"] = h["cik"].str.zfill(10)
    h["sic"] = pd.to_numeric(h["sic"], errors="coerce")
    h["filed"] = pd.to_datetime(h["filed"], format="%Y%m%d")
    h = h.dropna(subset=["sic"]).sort_values(["cik", "filed", "accepted"])
    h = h.drop_duplicates(["cik", "filed"], keep="last")[["cik", "filed", "sic"]]
    h["sic"] = h["sic"].astype(int)
    return h.reset_index(drop=True)


def modern_labels(profiles: pd.DataFrame, cik_map: pd.DataFrame) -> pd.DataFrame:
    """cik -> modern sector ETF + industry, from a dated profile snapshot (columns ticker, sector,
    industry, quoteType) joined on today's trading symbols. A filer whose share classes disagree is left out."""
    alive = cik_map[cik_map["alive"].fillna(False).astype(bool) & cik_map["valid"].fillna(False).astype(bool)]
    p = profiles.copy()
    p["ticker"] = p["ticker"].astype(str).str.upper()
    if "quoteType" in p:
        p = p[p["quoteType"].fillna("EQUITY").eq("EQUITY")]
    p["modern_sector"] = p["sector"].map(YAHOO_SECTOR_ETF)
    j = alive[["symbol", "cik"]].merge(p[["ticker", "modern_sector", "industry"]], left_on="symbol",
                                       right_on="ticker").dropna(subset=["modern_sector"])
    j["cik"] = j["cik"].astype(str).str.zfill(10)
    ok = j.groupby("cik")["modern_sector"].transform("nunique") == 1
    out = j[ok].drop_duplicates("cik")[["cik", "modern_sector", "industry"]]
    return out.rename(columns={"industry": "modern_industry"}).reset_index(drop=True)


def _security_months(cik_map: pd.DataFrame, start: str) -> pd.DataFrame:
    """One row per security and month of its trading life (from ``start``), with its CIK if valid."""
    m = cik_map.copy()
    ok = m["valid"].fillna(False).astype(bool) & m["cik"].notna()
    m["cik"] = np.where(ok, m["cik"].astype(str).str.zfill(10), None)
    m["current_sic"] = np.where(ok, pd.to_numeric(m["sic"], errors="coerce"), np.nan)
    first_m = pd.to_datetime(m["first_bar"]).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    last_m = pd.to_datetime(m["last_bar"]).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    first_m = first_m.clip(lower=pd.Timestamp(start))
    keep = last_m >= first_m
    m, first_m, last_m = m[keep], first_m[keep], last_m[keep]
    months = [pd.date_range(a, b, freq="MS") for a, b in zip(first_m, last_m)]
    n = [len(x) for x in months]
    return pd.DataFrame({
        "sec_id": np.repeat(m["sec_id"].to_numpy(), n),
        "cik": np.repeat(m["cik"].to_numpy(), n),
        "current_sic": np.repeat(m["current_sic"].to_numpy(dtype=float), n),
        "snapshot_month": np.concatenate([x.to_numpy() for x in months]) if months else np.array([], "M8[ns]"),
    })


def monthly_identity(cik_map: pd.DataFrame, history: pd.DataFrame, start: str = "2016-01-01",
                     modern: pd.DataFrame | None = None, fallback: pd.DataFrame | None = None) -> pd.DataFrame:
    """(sec_id, snapshot_month) -> sector_etf over each security's trading life, with its provenance:
    cik, sic, sic_source, label_source (sic / correlation) and the info-only modern_sector/_industry.

    The SIC for a month is the latest filing made before the month starts (no same-day or later filing).
    ``fallback`` (sec_id, snapshot_month, sector_etf: the correlation table) labels securities that have no
    SEC filer or no SIC. ``modern`` (from modern_labels) only adds information columns.
    """
    rows = _security_months(cik_map, start).sort_values("snapshot_month").reset_index(drop=True)
    has_cik = rows["cik"].notna()
    h = history[history["cik"].isin(set(rows.loc[has_cik, "cik"]))].sort_values("filed")
    # latest filing strictly before the month start: merge_asof on (filed + 1 day) <= month start
    h = h.assign(usable_from=h["filed"] + pd.Timedelta(days=1))
    asof = pd.merge_asof(rows[has_cik], h[["cik", "usable_from", "sic"]], left_on="snapshot_month",
                         right_on="usable_from", by="cik", direction="backward")
    asof = pd.concat([asof, rows[~has_cik].assign(sic=np.nan)], ignore_index=True)
    first = history.sort_values("filed").drop_duplicates("cik", keep="first").set_index("cik")["sic"]
    asof["sic_source"] = np.where(asof["sic"].notna(), "filing", None)
    back = asof["sic"].isna() & asof["cik"].isin(first.index)
    asof.loc[back, "sic"] = asof.loc[back, "cik"].map(first)
    asof.loc[back, "sic_source"] = "first_filing"
    cur = asof["sic"].isna() & asof["current_sic"].notna()
    asof.loc[cur, "sic"] = asof.loc[cur, "current_sic"]
    asof.loc[cur, "sic_source"] = "current"
    asof["sector_etf"] = asof["sic"].map(sic_sector)
    asof["label_source"] = np.where(asof["sector_etf"].notna(), "sic",
                                    np.where(asof["sic"].notna(), "sic_no_sector", None))
    if fallback is not None and len(fallback):
        fb = fallback[["sec_id", "snapshot_month", "sector_etf"]].rename(columns={"sector_etf": "_fb"})
        fb = fb.assign(snapshot_month=pd.to_datetime(fb["snapshot_month"]))
        asof = asof.merge(fb, on=["sec_id", "snapshot_month"], how="left")
        use = asof["sic"].isna() & asof["_fb"].notna()      # no SEC label possible (not shells)
        asof.loc[use, "sector_etf"] = asof.loc[use, "_fb"]
        asof.loc[use, "label_source"] = "correlation"
        asof = asof.drop(columns="_fb")
    if modern is not None and len(modern):
        asof = asof.merge(modern, on="cik", how="left")
    else:
        asof["modern_sector"] = asof["modern_industry"] = None
    out = asof[["sec_id", "snapshot_month", "cik", "sic", "sic_source", "label_source", "sector_etf",
                "modern_sector", "modern_industry"]]
    return out.sort_values(["sec_id", "snapshot_month"]).reset_index(drop=True)


def sector_changes(identity: pd.DataFrame) -> pd.DataFrame:
    """Months where a security's SEC-based sector changed (a dated re-coding by SEC). Correlation
    fallback rows are left out: they move monthly by design."""
    d = identity[identity["label_source"].eq("sic")].sort_values(["sec_id", "snapshot_month"])
    prev = d.groupby("sec_id")[["sector_etf", "sic"]].shift(1)
    ch = d[prev["sector_etf"].notna() & (prev["sector_etf"] != d["sector_etf"])].copy()
    ch["from_sector"], ch["from_sic"] = prev.loc[ch.index, "sector_etf"], prev.loc[ch.index, "sic"]
    return ch.reset_index(drop=True)
