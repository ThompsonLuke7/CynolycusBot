"""Test revised extraction on second-pass flagged claims. Makes paid Claude API calls."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
import gzip
import hashlib
import json
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from signals.events.forward_guidance.features.evidence_spans import locate_quote
from themes.dynamic_theme.config import CLAUDE_MODEL

HERE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
load_dotenv(dotenv_path=".env")
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=180, max_retries=2)
PROMPT = """Review these flagged extraction candidates using the complete SEC release.
Correct the metric, period, accounting basis, previous/current values, direction and management's
reason if the filing supports a correction. Preserve uncertainty when an interpretation or reason
is not explicitly supported. For narrowed ranges record both old and new endpoints and the
numeric midpoint change. "Duration" concerns stated duration of the attributed reason, not
the forecast horizon. Do not classify management assumptions as guidance where the document
says they are not guidance. Do not list individual withdrawn metrics without source support.
Return JSON only: {"revisions":[{"id":integer,"decision":"retain|correct|abstain",
"metric":string,"direction":string,"prior":string|null,"current":string|null,"reason":string|null,
"duration":"temporary|persistent|unstated","claim_quote":string|null,"reason_quote":string|null,
"explanation":string}]}. Include each supplied id exactly once, and use literal source quotations.
Do not use price outcomes.

SOURCE:
"""


def run(path):
    prediction = json.loads(path.read_text())
    second = json.loads((HERE / "semantic_review" / path.name).read_text())
    flagged = [r for r in second["reviews"] if any(
        r[k] in {"unsupported", "uncertain"} for k in ("claim", "numbers", "reason", "duration"))]
    if not flagged:
        return prediction["ticker"], 0
    dest = HERE / "revised" / path.name
    if dest.exists():
        return prediction["ticker"], "cached"
    with gzip.open(RAW / prediction["ticker"] / f"{prediction['accession']}.txt.gz",
                   "rt", encoding="utf-8") as f:
        source = unescape(f.read())
    if hashlib.sha256(source.encode()).hexdigest() != prediction["text_sha256"]:
        raise ValueError("Source hash mismatch")
    candidates = []
    for review in flagged:
        claim = prediction["claims"][review["id"]]
        candidates.append({"id": review["id"], "candidate": claim, "review": review})
    msg = client.messages.create(model=CLAUDE_MODEL, max_tokens=5000, messages=[
        {"role": "user", "content": PROMPT + source + "\n\nFLAGGED CANDIDATES:\n" + json.dumps(candidates)}
    ])
    content = "".join(x.text for x in msg.content if x.type == "text").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    result = json.loads(content)
    revisions = result.get("revisions")
    if msg.stop_reason != "end_turn" or not isinstance(revisions, list):
        raise ValueError("Incomplete revision")
    if sorted(x["id"] for x in revisions) != sorted(x["id"] for x in flagged):
        raise ValueError("Incorrect revision IDs")
    for item in revisions:
        for key in ("claim_quote", "reason_quote"):
            item[key + "_spans"] = locate_quote(source, item.get(key) or "")
    with dest.open("x") as f:
        json.dump({"ticker": prediction["ticker"], "accession": prediction["accession"],
                   "source_sha256": prediction["text_sha256"], "model": msg.model,
                   "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens,
                   "revisions": revisions}, f, indent=2, ensure_ascii=False)
    return prediction["ticker"], len(revisions)


if __name__ == "__main__":
    (HERE / "revised").mkdir(exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run, p): p.name for p in sorted((HERE / "predictions").glob("*.json"))}
        for job in as_completed(jobs):
            try:
                ticker, count = job.result()
                if count:
                    print(ticker, count, flush=True)
            except Exception as exc:
                errors.append(jobs[job])
                print(jobs[job], type(exc).__name__, str(exc)[:200], flush=True)
    if errors:
        raise SystemExit(f"Revision incomplete: {errors}")
