"""Audit cached language results and point-in-time availability for arms E and F."""
from collections import Counter
import json
from pathlib import Path

import pandas as pd

RESEARCH = Path(__file__).resolve().parents[1]
AUDIT = RESEARCH / "earnings_ml_2026-12-04" / "label_audit"


def read(path):
    return json.loads(path.read_text())


def run():
    predictions = {(p["ticker"], p["accession"]): p for p in
                   map(read, sorted((AUDIT / "predictions").glob("*.json")))}
    baseline = {r["ticker"]: r for r in read(AUDIT / "review.json")}
    refs = read(AUDIT / "reference.json")
    counts = Counter()
    for ref in refs:
        r = baseline[ref["ticker"]]
        pred = predictions[(ref["ticker"], ref["accession"])]
        claim = pred["claims"][r["matched_claim_index"]]
        expected = "initial_or_unknown" if ref["direction"] == "initial" else ref["direction"]
        counts["matched target direction"] += int(claim["direction"] == expected)
        counts["exact target quote"] += int(claim["claim_quote_exact"])
        counts["rule document label agrees"] += int(r["baseline_document_label"] == expected)
    print("E. Archived predictions", len(predictions), "human target claims", len(refs), dict(counts))
    print("E. All claims", sum(len(p["claims"]) for p in predictions.values()),
          "exact quotes", sum(c["claim_quote_exact"] for p in predictions.values() for c in p["claims"]))
    # The artifacts identify a model and source hash, with no scoring and
    # publication timestamps recorded at the 2018–2022 decisions.
    usable = []
    for pred in predictions.values():
        fields = ("event_id", "scored_at", "visible_at")
        if any(not pred.get(field) for field in fields):
            continue
        scored = pd.Timestamp(pred["scored_at"])
        visible = pd.Timestamp(pred["visible_at"])
        if scored.tzinfo is None or visible.tzinfo is None or scored > visible:
            raise ValueError("invalid frozen language-output clock")
        usable.append(pred)
    print("F. Cached outputs with event identity and observed timestamps", len(usable))


if __name__ == "__main__":
    run()
