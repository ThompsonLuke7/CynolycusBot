"""Time-correctness tests for the point-in-time fundamentals block."""
import numpy as np
import pandas as pd

from signals.fundamentals.pit_features import anchor_market_cap, asof_join, cik_quarterly

CIK = "0000000001"


def _facts(quarters, extra=()):
    """quarters: list of (period_end, filed); every core metric gets value 100 * (i + 1)."""
    rows = []
    for i, (end, filed) in enumerate(quarters):
        for m in ("revenue", "net_income", "total_assets", "equity", "cfo", "shares_diluted"):
            rows.append({"cik": CIK, "metric": m, "period_end": pd.Timestamp(end), "value": 100.0 * (i + 1),
                         "available_at": pd.Timestamp(filed)})
    rows += [{"cik": CIK, "metric": m, "period_end": pd.Timestamp(e), "value": v, "available_at": pd.Timestamp(f)}
             for m, e, v, f in extra]
    return pd.DataFrame(rows)


Q = [("2023-03-31", "2023-05-01"), ("2023-06-30", "2023-08-01"), ("2023-09-30", "2023-11-01"),
     ("2023-12-31", "2024-02-15"), ("2024-03-31", "2024-05-01")]


def test_filing_is_not_visible_on_its_own_date_only_after():
    q = cik_quarterly(_facts(Q))
    rows = pd.DataFrame({"cik": CIK, "date": pd.to_datetime(["2024-05-01", "2024-05-02"])})
    out = asof_join(rows, q).set_index("date")
    assert out.loc["2024-05-01", "rev_ttm"] == 100 + 200 + 300 + 400          # Q1 2024 not yet visible
    assert out.loc["2024-05-02", "rev_ttm"] == 200 + 300 + 400 + 500
    assert out.loc["2024-05-02", "row_avail"] == pd.Timestamp("2024-05-01")


def test_ttm_needs_four_consecutive_quarters():
    q = cik_quarterly(_facts([Q[0], Q[1], Q[3], Q[4]]))                       # 2023-Q3 missing
    rows = pd.DataFrame({"cik": CIK, "date": [pd.Timestamp("2024-06-01")]})
    assert np.isnan(asof_join(rows, q)["rev_ttm"].iloc[0])


def test_late_comparative_is_dropped_and_does_not_delay_the_quarter():
    # capex for 2024-Q1 first appears a year later (a comparative); the quarter stays visible from May 2024
    late = [("capex", "2023-03-31", 1.0, "2023-05-01"), ("capex", "2023-06-30", 1.0, "2023-08-01"),
            ("capex", "2023-09-30", 1.0, "2023-11-01"), ("capex", "2023-12-31", 1.0, "2024-02-15"),
            ("capex", "2024-03-31", 9.0, "2025-05-01")]
    q = cik_quarterly(_facts(Q, late))
    row = asof_join(pd.DataFrame({"cik": CIK, "date": [pd.Timestamp("2024-05-02")]}), q).iloc[0]
    assert row["row_avail"] == pd.Timestamp("2024-05-01")
    assert np.isnan(row["capex_ttm"])                                          # never back-filled


def test_stale_quarter_is_not_used():
    q = cik_quarterly(_facts(Q))
    row = asof_join(pd.DataFrame({"cik": CIK, "date": [pd.Timestamp("2025-07-01")]}), q).iloc[0]
    assert np.isnan(row["rev_ttm"])                                            # last filing 426 days earlier


def test_market_cap_anchor_survives_a_later_split():
    cal = pd.bdate_range("2024-05-01", "2024-07-31")
    raw = pd.Series(50.0, index=cal)
    raw[cal >= "2024-06-17"] = 25.0                                            # 2:1 split, price unchanged in value
    adj = raw.copy()
    adj[cal < "2024-06-17"] = 25.0                                             # back-adjusted history
    p = pd.DataFrame({"sec_id": ["X"], "row_avail": [pd.Timestamp("2024-05-01")], "shares": [100.0],
                      "adj_d": [25.0]})
    mcap = anchor_market_cap(p, adj.to_frame("X"), raw.to_frame("X"))
    assert mcap.iloc[0] == 100 * 50.0                                          # pre-split shares x pre-split price


def test_quarters_sharing_a_filing_date_resolve_to_the_latest_period_deterministically():
    # a late filer files 2023-Q3 and 2023-Q4 on the same day; the decision after it must see Q4
    late = [("2023-03-31", "2023-05-01"), ("2023-06-30", "2023-08-01"), ("2023-09-30", "2024-03-01"),
            ("2023-12-31", "2024-03-01")]
    q = cik_quarterly(_facts(late))
    for order in (q, q.iloc[::-1]):                                            # input order must not matter
        row = asof_join(pd.DataFrame({"cik": CIK, "date": [pd.Timestamp("2024-03-04")]}), order).iloc[0]
        assert row["period_end"] == pd.Timestamp("2023-12-31")
        assert row["rev_ttm"] == 100 + 200 + 300 + 400
