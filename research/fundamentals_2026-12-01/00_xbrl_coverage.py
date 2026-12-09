"""00: feasibility scan (2026-12-01): which fundamental concepts are present, point-in-time, in cached SEC companyfacts.

For each concept group (tags merged), per CIK, per calendar year of period end, record whether the company
has (a) a 3-month duration fact, (b) only year-to-date durations (6/9/12-month, quarter derivable by
differencing), (c) an instant (balance-sheet) fact. Denominator per year = CIKs filing net income or
revenue that year (active filers). Also reports filed-lag by form.

    .venv/bin/python research/fundamentals_2026-12-01/00_xbrl_coverage.py > research/fundamentals_2026-12-01/00_results.txt
"""
import gzip, json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

RAW = Path("/home/luket/repos/CynolycusBot/Data/raw/sec_companyfacts")
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}

GROUPS = {
    # income statement (duration)
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit_or_cogs": ["GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "rnd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "income_tax": ["IncomeTaxExpenseBenefit"],
    "pretax_income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    # cash flow (duration, usually YTD in 10-Qs)
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "dna": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
    "dividends_paid": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    # balance sheet (instant)
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "inventory": ["InventoryNet"],
    "receivables": ["AccountsReceivableNetCurrent"],
    "lt_debt": ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "goodwill": ["Goodwill"],
    "ppe_net": ["PropertyPlantAndEquipmentNet"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "deferred_revenue": ["ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent"],
    # shares
    "shares_diluted_wavg": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
DEI_SHARES = "EntityCommonStockSharesOutstanding"


def scan(path: Path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            cf = json.load(fh)
    except Exception:
        return None
    gaap = cf.get("facts", {}).get("us-gaap", {})
    dei = cf.get("facts", {}).get("dei", {})
    out = []  # (group, year, kind)
    lags = []
    for group, tags in GROUPS.items():
        seen = set()
        for tag in tags:
            for unit, vals in gaap.get(tag, {}).get("units", {}).items():
                for v in vals:
                    if v.get("form") not in FORMS or "end" not in v:
                        continue
                    end = pd.Timestamp(v["end"])
                    yr = end.year
                    if "start" in v:
                        days = (end - pd.Timestamp(v["start"])).days
                        kind = "q3m" if 80 <= days <= 100 else ("ytd" if days > 100 else "other")
                    else:
                        kind = "instant"
                    seen.add((group, yr, kind))
                    if group in ("revenue", "total_assets", "cfo") and v.get("filed"):
                        lag = (pd.Timestamp(v["filed"]) - end).days
                        if 0 <= lag <= 400:
                            lags.append((group, v["form"][:4], lag))
        out.extend(seen)
    seen = set()
    for unit, vals in dei.get(DEI_SHARES, {}).get("units", {}).items():
        for v in vals:
            if v.get("form") in FORMS and "end" in v:
                seen.add(("dei_shares_outstanding", pd.Timestamp(v["end"]).year, "instant"))
    out.extend(seen)
    return path.stem, out, lags


def main():
    files = sorted(RAW.glob("CIK*.json.gz"))
    with Pool(8) as pool:
        res = [r for r in pool.imap_unordered(scan, files, chunksize=8) if r]
    rows = [(cik, g, y, k) for cik, out, _ in res for (g, y, k) in out]
    df = pd.DataFrame(rows, columns=["cik", "group", "year", "kind"])
    lags = pd.DataFrame([l for _, _, ls in res for l in ls], columns=["group", "form", "lag"])
    active = df[df.group.isin(["revenue", "net_income"])].groupby("year").cik.nunique()
    years = [2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024, 2025]
    print(f"CIKs scanned: {len(res)}; active filers by year: " + ", ".join(f"{y}:{active.get(y,0)}" for y in years))
    print("\nShare of active filers with the concept (any form of fact), by period-end year:")
    any_cov = df.groupby(["group", "year"]).cik.nunique().unstack("year").reindex(columns=years)
    pct = (any_cov / active.reindex(years)).mul(100).round(0)
    print(pct.to_string())
    print("\nFlow items: share of (CIK, year) cells that have ANY 3-month fact vs only YTD (quarters must be differenced):")
    flows = [g for g in GROUPS if g in ("revenue", "net_income", "operating_income", "cfo", "capex", "dna", "sbc",
                                          "buybacks", "dividends_paid", "rnd", "sga", "interest_expense")]
    cell = df[df.group.isin(flows)].groupby(["group", "cik", "year"]).kind.agg(set)
    summ = cell.groupby("group").agg(
        has_q3m=lambda s: round(100 * s.map(lambda k: "q3m" in k).mean()),
        ytd_only=lambda s: round(100 * s.map(lambda k: "q3m" not in k and "ytd" in k).mean()))
    print(summ.to_string())
    print("\nFiled lag after period end (days), by concept and form:")
    print(lags.groupby(["group", "form"]).lag.describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]].round(0).to_string())
    df.to_parquet(RAW.parents[1] / "research" / "fundamentals" / "xbrl_coverage_cells.parquet", index=False)


if __name__ == "__main__":
    main()
