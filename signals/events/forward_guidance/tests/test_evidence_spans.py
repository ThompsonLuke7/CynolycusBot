from signals.events.forward_guidance.features.evidence_spans import locate_quote


def test_quote_locates_original_whitespace_and_keeps_ambiguous_matches():
    source = "EPS guidance\nwas $2.10. EPS guidance  was $2.10."
    spans = locate_quote(source, "EPS guidance was $2.10.")
    assert [source[a:b] for a, b in spans] == ["EPS guidance\nwas $2.10.", "EPS guidance  was $2.10."]


def test_quote_rejects_invented_text_or_empty_evidence():
    assert locate_quote("Revenue increased 5%.", "Revenue increased 6%.") == []
    assert locate_quote("Revenue increased 5%.", "   ") == []
