from signals.events.sec_ticker_history import pick_entity


def _b(name, cik, n):
    return {"key": f"{name}  (CIK {cik})", "doc_count": n}


def test_dominant_entity_accepted():
    out = pick_entity([_b("TWITTER, INC.", "0001418091", 28), _b("GREENLIGHT RE", "0001385613", 2)])
    assert out["cik"] == "0001418091" and out["reason"] == "ok"


def test_common_word_symbol_without_dominance_rejected():
    out = pick_entity([_b("A CORP", "0000000001", 10), _b("B CORP", "0000000002", 6)])
    assert out["cik"] is None and out["reason"] == "ambiguous"


def test_too_few_documents_rejected_and_no_hits_handled():
    assert pick_entity([_b("TINY", "0000000003", 2)])["cik"] is None
    assert pick_entity([])["reason"] == "no_hits"


# --- resolve_candidates: stop-filing / rename rule -------------------------------------------------
import pandas as pd  # noqa: E402

from signals.events.sec_ticker_history import resolve_candidates  # noqa: E402

LAST = pd.Timestamp("2019-11-20")


def test_still_filing_top_candidate_rejected_for_one_that_stopped():
    # CELG shape: a still-filing foreign utility has the most hits; Celgene stopped filing after the buyout.
    spans = {"A": (pd.Timestamp("2010-01-01"), pd.Timestamp("2026-04-30"), True),
             "B": (pd.Timestamp("2010-01-01"), pd.Timestamp("2019-11-05"), True)}
    assert resolve_candidates([("A", 9), ("B", 7)], LAST, spans, set()) == ("B", "stopped_filing")


def test_rename_to_alive_ticker_accepted():
    spans = {"M": (pd.Timestamp("2012-07-31"), pd.Timestamp("2026-07-30"), True)}
    assert resolve_candidates([("M", 40)], LAST, spans, {"M"}) == ("M", "rename")


def test_filer_that_began_after_the_last_bar_rejected():
    spans = {"N": (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-05-01"), False)}
    assert resolve_candidates([("N", 30)], LAST, spans, set()) == (None, "no_candidate_fits")
    assert resolve_candidates([], LAST, spans, set()) == (None, "no_candidates")


def test_recent_stop_needs_dominant_top_candidate_and_name_must_agree():
    recent_last = pd.Timestamp("2026-08-27")
    spans = {"NTRA": (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-08-01"), True)}
    # a still-filing filer passes the stop window trivially for a recent stop; without dominance it is rejected
    assert resolve_candidates([("NTRA", 10), ("X", 8)], recent_last, spans, set(), recent=True)[0] is None
    assert resolve_candidates([("NTRA", 30), ("X", 8)], recent_last, spans, set(), recent=True)[0] == "NTRA"
    names = {"NTRA": {"natera"}}
    assert resolve_candidates([("NTRA", 30)], recent_last, spans, set(), recent=True,
                              names=names, want={"birks"})[0] is None


def test_sec_ticker_list_match_accepted_even_without_dominance():
    spans = {"EA": (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-08-01"), True)}
    out = resolve_candidates([("EA", 73), ("X", 51)], pd.Timestamp("2026-09-01"), spans, set(),
                             recent=True, ticker_ok={"EA"})
    assert out == ("EA", "sec_ticker")


def test_recent_stop_top_candidate_accepted_when_filer_went_quiet():
    seen = pd.Timestamp("2026-12-01")
    spans = {"EA": (pd.Timestamp("2015-01-01"), pd.Timestamp("2026-08-03"), True, seen),
             "CCL": (pd.Timestamp("2012-01-30"), pd.Timestamp("2026-09-29"), True, seen)}
    out = resolve_candidates([("EA", 73), ("CCL", 51)], pd.Timestamp("2026-08-04"), spans, set(), recent=True)
    assert out == ("EA", "stopped_filing")
    # a still-filing top candidate without dominance stays rejected
    assert resolve_candidates([("CCL", 60), ("EA", 51)], pd.Timestamp("2026-08-04"), spans, set(),
                              recent=True)[0] is None
