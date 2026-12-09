"""Resolve saved predictions back to immutable SEC text and record all matching offsets."""
import gzip
import hashlib
import json
from html import unescape
from pathlib import Path

from signals.events.forward_guidance.features.evidence_spans import locate_quote

HERE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
rows = []
for path in sorted((HERE / "predictions").glob("*.json")):
    result = json.loads(path.read_text())
    with gzip.open(RAW / result["ticker"] / f"{result['accession']}.txt.gz", "rt", encoding="utf-8") as f:
        source = unescape(f.read())
    if hashlib.sha256(source.encode()).hexdigest() != result["text_sha256"]:
        raise ValueError(f"{path.name}: source differs from the extraction input")
    for index, claim in enumerate(result["claims"]):
        record = {"ticker": result["ticker"], "accession": result["accession"], "claim_index": index}
        for field in ("claim_quote", "reason_quote"):
            quote = claim.get(field)
            spans = locate_quote(source, quote) if quote else []
            record[field + "_spans"] = spans
            record[field + "_unique"] = len(spans) == 1
        rows.append(record)
with (HERE / "evidence_spans.json").open("x") as f:
    json.dump(rows, f, indent=2)
print("claims", len(rows), "with matched source span", sum(bool(r["claim_quote_spans"]) for r in rows),
      "with unique match", sum(r["claim_quote_unique"] for r in rows))
