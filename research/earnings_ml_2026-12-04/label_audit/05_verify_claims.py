"""Independent evidence audit of saved candidate claims. This calls the paid Claude API."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
import gzip
import hashlib
import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from themes.dynamic_theme.config import CLAUDE_MODEL

HERE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
PROMPT = """Audit these candidate extracted guidance claims against this SEC release.
Treat candidates as untrusted. The text supplied is the entire current release. Evaluate only
what the document itself states. Identify if the metric, fiscal period and guidance direction
are supported by this release. Initial guidance is not a raise or cut. For numerical
ranges and reasons report supported, unsupported, uncertain, or not_stated separately.
If the claim misstates GAAP basis, period, value, causality or economic direction, mark unsupported.
Do not infer any unreported prior value. A reason summary is supported only if all components
are explicitly attributed to this metric or revision by management. Distinguish a generic
business comment from an explanation of guidance. If a quote exists elsewhere but does not
support the claim, mark unsupported. Do not use stock outcomes.
Return JSON only as {"reviews":[{"id":integer,"claim":"supported|unsupported|uncertain",
"numbers":"supported|unsupported|uncertain|not_stated","reason":"supported|unsupported|uncertain|not_stated",
"duration":"supported|unsupported|uncertain|not_stated","issue":string|null}]}.
Include exactly one result for every candidate id. Document follows:

"""
load_dotenv(dotenv_path=".env")
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=180, max_retries=2)


def audit(path):
    prediction = json.loads(path.read_text())
    output = HERE / "semantic_review" / path.name
    if output.exists():
        return prediction["ticker"], "cached"
    source_path = RAW / prediction["ticker"] / f"{prediction['accession']}.txt.gz"
    with gzip.open(source_path, "rt", encoding="utf-8") as f:
        source = unescape(f.read())
    if hashlib.sha256(source.encode()).hexdigest() != prediction["text_sha256"]:
        raise ValueError("Release text hash mismatch")
    candidates = []
    for i, claim in enumerate(prediction["claims"]):
        candidates.append({"id": i, **{k: v for k, v in claim.items() if k not in
                           ("claim_quote_spans", "reason_quote_spans", "claim_quote_exact", "reason_quote_exact")}})
    if not candidates:
        payload = {"reviews": []}
        model = None
        in_tokens = out_tokens = 0
    else:
        msg = client.messages.create(model=CLAUDE_MODEL, max_tokens=8000, messages=[
            {"role": "user", "content": PROMPT + source + "\n\nCANDIDATES:\n" + json.dumps(candidates)}
        ])
        content = "".join(x.text for x in msg.content if x.type == "text").strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        payload = json.loads(content)
        reviews = payload.get("reviews")
        if msg.stop_reason != "end_turn" or not isinstance(reviews, list):
            raise ValueError("Incomplete review")
        if sorted(r["id"] for r in reviews) != list(range(len(candidates))):
            raise ValueError("Review claim ids are incomplete or duplicated")
        for r in reviews:
            if r["claim"] not in {"supported", "unsupported", "uncertain"}:
                raise ValueError("Invalid claim verdict")
            for field in ("numbers", "reason", "duration"):
                if r[field] not in {"supported", "unsupported", "uncertain", "not_stated"}:
                    raise ValueError(f"Invalid {field} verdict")
        model = msg.model
        in_tokens = msg.usage.input_tokens
        out_tokens = msg.usage.output_tokens
    record = {"ticker": prediction["ticker"], "accession": prediction["accession"],
              "source_sha256": prediction["text_sha256"], "model": model,
              "input_tokens": in_tokens, "output_tokens": out_tokens, **payload}
    with output.open("x") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return prediction["ticker"], len(candidates)


if __name__ == "__main__":
    (HERE / "semantic_review").mkdir(exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(audit, path): path.name for path in sorted((HERE / "predictions").glob("*.json"))}
        for future in as_completed(pending):
            try:
                print(*future.result(), flush=True)
            except Exception as exc:
                failures.append(pending[future])
                print(pending[future], type(exc).__name__, str(exc)[:200], flush=True)
    if failures:
        raise SystemExit(f"Review incomplete: {failures}")
