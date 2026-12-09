"""Score frozen metric claims against manually matched predictions."""
import gzip
import json
from html import unescape
from pathlib import Path

from signals.events.forward_guidance.features.guidance_language import classify_guidance

HERE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
# Matched after predictions by metric, fiscal period, and accounting basis.
MATCHED = {"ANGO": 2, "AVY": 0, "BE": 0, "CDP": 2, "EVRG": 1, "GOLF": 0, "HLF": 0,
           "HSY": 5, "LNG": 0, "LUMN": 0, "MTZ": 0, "PFE": 0, "PRGO": 2, "TTC": 0}
rows = []
for reference in json.loads((HERE / "reference.json").read_text()):
    ticker = reference["ticker"]
    pred = json.loads((HERE / "predictions" / f"{ticker}_{reference['accession']}.json").read_text())
    chosen = pred["claims"][MATCHED[ticker]]
    with gzip.open(RAW / ticker / f"{reference['accession']}.txt.gz", "rt", encoding="utf-8") as f:
        source = unescape(f.read())
    rule, _ = classify_guidance(source)
    expected = "initial_or_unknown" if reference["direction"] == "initial" else reference["direction"]
    rows.append({"ticker": ticker, "reference_metric": reference["metric"], "reference_direction": expected,
                 "reference_evidence": reference["evidence"], "matched_claim_index": MATCHED[ticker],
                 "claude_metric": chosen["metric"], "claude_direction": chosen["direction"],
                 "claude_correct": chosen["direction"] == expected,
                 "claim_quote_exact": chosen["claim_quote_exact"], "reason_quote_exact": chosen["reason_quote_exact"],
                 "baseline_document_label": rule})
with (HERE / "review.json").open("x") as f:
    json.dump(rows, f, indent=2)
print(f"Manual target-claim matches: {sum(r['claude_correct'] for r in rows)}/{len(rows)}")
print(f"Exact claim quotes: {sum(r['claim_quote_exact'] for r in rows)}/{len(rows)}")
