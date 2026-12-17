import gzip

import pandas as pd
import pytest

from signals.group_state.identity_sectors import (
    SIC_RULES,
    load_sic_history,
    modern_labels,
    monthly_identity,
    sector_changes,
    sic_sector,
)
from signals.group_state.mechanical import SECTOR_ETFS


@pytest.mark.parametrize("sic,sector", [
    (3571, "XLK"),   # AAPL electronic computers
    (3674, "XLK"),   # semiconductors
    (7372, "XLK"),   # prepackaged software
    (6199, "XLF"),   # finance services
    (6021, "XLF"),   # national banks
    (6324, "XLV"),   # managed care, not insurance
    (2834, "XLV"),   # pharma, not chemicals
    (2821, "XLB"),   # plastics materials
    (2844, "XLP"),   # cosmetics, not chemicals
    (1311, "XLE"),   # crude petroleum
    (4911, "XLU"),   # electric services
    (4953, "XLI"),   # refuse systems, not utilities
    (4922, "XLE"),   # gas transmission
    (5211, "XLY"),   # home improvement retail
    (5331, "XLP"),   # variety stores (WMT)
    (5961, "XLY"),   # catalog / mail order (AMZN)
    (3711, "XLY"),   # motor vehicles
    (3721, "XLI"),   # aircraft
    (4813, "XLC"),   # telephone communications
    (7841, "XLC"),   # video rental (NFLX)
    (6798, "XLRE"),  # REITs
    (1531, "XLY"),   # operative builders
    (6770, None),    # SPAC shell
    (9995, None),    # non-operating
    (None, None),
    ("x", None),
])
def test_sic_sector(sic, sector):
    assert sic_sector(sic) == sector


def test_rules_only_name_known_sectors():
    assert {s for _, _, s in SIC_RULES if s is not None} <= set(SECTOR_ETFS)
    assert all(lo <= hi for lo, hi, _ in SIC_RULES)


def _cik_map(rows):
    return pd.DataFrame(rows, columns=["sec_id", "cik", "sic", "first_bar", "last_bar", "valid"])


def test_monthly_identity_is_point_in_time():
    # software until a filing on 2024-03-15 re-codes the filer as finance services
    hist = pd.DataFrame({"cik": ["0000000001"] * 3,
                         "filed": pd.to_datetime(["2023-11-01", "2024-03-15", "2024-08-01"]),
                         "sic": [7372, 6199, 6199]})
    cm = _cik_map([("MSTR", "1", 6199, "2023-01-03", "2024-06-28", True)])
    out = monthly_identity(cm, hist, start="2023-01-01").set_index("snapshot_month")
    # before the first filing: the first filing's code, flagged
    assert out.loc["2023-06-01", "sic"] == 7372 and out.loc["2023-06-01", "sic_source"] == "first_filing"
    assert out.loc["2023-12-01", "sic_source"] == "filing"
    # the re-coding filing (03-15) counts only from the next month start, never the month it was filed
    assert out.loc["2024-03-01", "sector_etf"] == "XLK"
    assert out.loc["2024-04-01", "sector_etf"] == "XLF"
    ch = sector_changes(out.reset_index())
    assert len(ch) == 1 and ch.loc[0, "from_sector"] == "XLK" and ch.loc[0, "sector_etf"] == "XLF"


def test_filing_on_month_start_waits_a_day():
    hist = pd.DataFrame({"cik": ["0000000002"] * 2, "filed": pd.to_datetime(["2023-01-10", "2023-05-01"]),
                         "sic": [3674, 2834]})
    cm = _cik_map([("X", "2", 2834, "2023-01-03", "2023-06-30", True)])
    out = monthly_identity(cm, hist, start="2023-01-01").set_index("snapshot_month")
    assert out.loc["2023-05-01", "sic"] == 3674      # filed 05-01: not yet usable on 05-01
    assert out.loc["2023-06-01", "sic"] == 2834


def test_no_filing_falls_back_to_current_and_unmapped_rows_stay_unlabelled():
    hist = pd.DataFrame({"cik": ["0000000009"], "filed": pd.to_datetime(["2020-01-01"]), "sic": [1311]})
    cm = _cik_map([("ADR", "3", 3674, "2023-01-03", "2023-02-28", True),
                   ("BAD", "4", 3674, "2023-01-03", "2023-02-28", False)])
    out = monthly_identity(cm, hist, start="2023-01-01").set_index("sec_id")
    adr = out.loc["ADR"]
    assert (adr["sic_source"] == "current").all() and (adr["sector_etf"] == "XLK").all()
    bad = out.loc["BAD"]                       # kept (no silent drop), unlabelled without a fallback table
    assert bad["sector_etf"].isna().all() and bad["label_source"].isna().all() and bad["cik"].isna().all()


def test_load_sic_history_reads_raw_and_fails_without_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sic_history(tmp_path)
    txt = "adsh\tcik\tsic\tfiled\taccepted\n1\t42\t7372\t20240102\t2024-01-02 16:00:00.0\n" \
          "2\t42\t\t20240103\t2024-01-03 16:00:00.0\n"
    with gzip.open(tmp_path / "2024q1.sub.txt.gz", "wt") as f:
        f.write(txt)
    h = load_sic_history(tmp_path)
    assert h.to_dict("records") == [{"cik": "0000000042", "filed": pd.Timestamp("2024-01-02"), "sic": 7372}]


def test_modern_label_is_information_only_and_fallback_covers_unmapped_names():
    """Yahoo labels exist only for survivors, and unmapped securities are mostly dead: neither may
    decide sector_etf in a survivor-dependent way."""
    hist = pd.DataFrame({"cik": ["0000000006", "0000000007"], "filed": pd.to_datetime(["2021-05-01"] * 2),
                         "sic": [7389, 6770]})
    cm = pd.DataFrame({"sec_id": ["V", "DEAD", "SPAC"], "symbol": ["V", "DEAD", "SPAC"],
                       "cik": ["6", None, "7"], "sic": [7389, None, 6770],
                       "first_bar": ["2021-06-01"] * 3, "last_bar": ["2021-08-31"] * 3,
                       "valid": [True, False, True], "alive": [True, False, False]})
    prof = pd.DataFrame({"ticker": ["V"], "sector": ["Financial Services"], "industry": ["Credit Services"],
                         "quoteType": ["EQUITY"]})
    corr = pd.DataFrame({"sec_id": ["DEAD", "DEAD", "SPAC", "V"],
                         "snapshot_month": pd.to_datetime(["2021-06-01", "2021-07-01", "2021-06-01", "2021-06-01"]),
                         "sector_etf": ["XLE", "XLB", "XLF", "XLK"]})
    out = monthly_identity(cm, hist, start="2021-06-01", modern=modern_labels(prof, cm), fallback=corr)
    out = out.set_index(["sec_id", "snapshot_month"])
    v = out.loc["V"]
    assert (v["sector_etf"] == "XLI").all() and (v["label_source"] == "sic").all()   # SIC rule, not Yahoo
    assert (v["modern_sector"] == "XLF").all()                                        # carried as info
    assert out.loc[("DEAD", "2021-06-01"), "sector_etf"] == "XLE"
    assert out.loc[("DEAD", "2021-07-01"), "label_source"] == "correlation"
    assert pd.isna(out.loc[("DEAD", "2021-08-01"), "sector_etf"])                     # no fallback row
    # a shell has a PIT SEC code with no sector: not filled from correlation
    assert out.loc["SPAC", "sector_etf"].isna().all()
    assert (out.loc["SPAC", "label_source"] == "sic_no_sector").all()
    assert sector_changes(out.reset_index()).empty                                     # fallback churn excluded


def test_modern_labels_skip_dead_names_and_split_share_classes():
    cm = pd.DataFrame({"sec_id": ["A", "B1", "B2", "DEAD"], "symbol": ["A", "B1", "B2", "DEAD"],
                       "cik": ["1", "2", "2", "3"], "alive": [True, True, True, False], "valid": [True] * 4})
    prof = pd.DataFrame({"ticker": ["A", "B1", "B2", "DEAD"],
                         "sector": ["Technology", "Energy", "Utilities", "Energy"],
                         "industry": ["x", "y", "z", "w"], "quoteType": ["EQUITY"] * 4})
    m = modern_labels(prof, cm)
    assert m.to_dict("records") == [{"cik": "0000000001", "modern_sector": "XLK", "modern_industry": "x"}]
