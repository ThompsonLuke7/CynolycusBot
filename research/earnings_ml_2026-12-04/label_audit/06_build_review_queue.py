"""Build an outcome-blind claim queue from source-linked candidate and second-pass reviews."""
from hashlib import sha256
from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent


def build_queue() -> pd.DataFrame:
    spans = {(r["ticker"], r["accession"], r["claim_index"]): r
             for r in json.loads((HERE / "evidence_spans.json").read_text())}
    rows = []
    for path in sorted((HERE / "predictions").glob("*.json")):
        prediction = json.loads(path.read_text())
        review = json.loads((HERE / "semantic_review" / path.name).read_text())
        if prediction["text_sha256"] != review["source_sha256"]:
            raise ValueError(f"{path.name}: reviewer saw different source text")
        reviews = {r["id"]: r for r in review["reviews"]}
        if len(reviews) != len(review["reviews"]) or set(reviews) != set(range(len(prediction["claims"]))):
            raise ValueError(f"{path.name}: missing or duplicated reviewed claims")
        for index, claim in enumerate(prediction["claims"]):
            key = (prediction["ticker"], prediction["accession"], index)
            evidence = spans[key]
            item = reviews[index]
            claim_id = sha256(("\0".join([*key[:2], str(index), prediction["text_sha256"]])).encode()).hexdigest()
            rows.append({
                "claim_id": claim_id, "ticker": key[0], "accession": key[1], "claim_index": index,
                "source_url": prediction["source_url"], "source_sha256": prediction["text_sha256"],
                "metric": claim.get("metric"), "period": claim.get("period"), "basis": claim.get("basis"),
                "prior": claim.get("prior"), "current": claim.get("current"), "direction": claim.get("direction"),
                "reason": claim.get("reason"), "duration": claim.get("duration"),
                "claim_quote": claim.get("claim_quote"), "reason_quote": claim.get("reason_quote"),
                "claim_spans": json.dumps(evidence["claim_quote_spans"]),
                "reason_spans": json.dumps(evidence["reason_quote_spans"]),
                "claim_span_unique": evidence["claim_quote_unique"],
                "reason_span_unique": evidence["reason_quote_unique"],
                "model_review_claim": item["claim"], "model_review_numbers": item["numbers"],
                "model_review_reason": item["reason"], "model_review_duration": item["duration"],
                "model_review_issue": item.get("issue"),
                "human_review_status": "unreviewed",
            })
    result = pd.DataFrame(rows)
    if result.empty or result["claim_id"].duplicated().any():
        raise ValueError("Empty or duplicate claim identifiers")
    return result


if __name__ == "__main__":
    output = HERE / "review_queue.csv"
    result = build_queue()
    result.to_csv(output, index=False, mode="x")
    print(f"Saved {len(result)} unreviewed, outcome-blind candidate claims to {output}")
