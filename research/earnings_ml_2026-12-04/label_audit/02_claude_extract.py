"""Run an outcome-blind Claude extraction on frozen SEC releases. This incurs API charges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from html import unescape
from pathlib import Path

import anthropic
from dotenv import load_dotenv
import pandas as pd

from signals.events.forward_guidance.features.evidence_spans import locate_quote
from themes.dynamic_theme.config import CLAUDE_MODEL

BASE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
PROMPT = """Extract management's financial forecast revisions from this SEC earnings release.
Use the entire supplied text. Do not infer a change from actual results, a target versus prior-year
actuals, a share-price move, or a change in accounting guidance. For each distinct forecast metric,
identify the fiscal horizon, accounting basis, previous and current guidance, revision type and
management's stated reason. If no previous guidance is stated and no revision explicitly stated,
mark direction initial_or_unknown. Reaffirmations and withdrawals are distinct. Do not invent reasons
or classify duration without explicit language. An increase in a cost is numerically raised even if
economically unfavorable. Include the exact, contiguous source quote for the claim and separately
the exact quote for its reason when present. You may omit routine reconciliation fields if they are
not management forecasts. Return JSON only, as {"claims":[{"metric":string,"period":string|null,
"basis":string|null,"prior":string|null,"current":string|null,"direction":"raised"|"lowered"|
"reaffirmed"|"withdrawn"|"initial_or_unknown"|"mixed","reason":string|null,
"duration":"temporary"|"persistent"|"unstated","claim_quote":string,"reason_quote":string|null}]}.
If no forecasts exist, return {"claims":[]}. Text follows:

"""
load_dotenv(dotenv_path=".env")
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=150, max_retries=2)


def run(row):
    packed = row.release_source.split("/")[-2]
    accession = f"{packed[:10]}-{packed[10:12]}-{packed[12:]}"
    dest = BASE / "predictions" / f"{row.ticker}_{accession}.json"
    if dest.exists():
        return row.ticker, "cached"
    with gzip.open(RAW / row.ticker / f"{accession}.txt.gz", "rt", encoding="utf-8") as f:
        source = unescape(f.read())
    message = client.messages.create(model=CLAUDE_MODEL, max_tokens=7000,
                                     messages=[{"role": "user", "content": PROMPT + source}])
    response = "".join(block.text for block in message.content if block.type == "text").strip()
    if response.startswith("```"):
        response = response.split("\n", 1)[1].rsplit("```", 1)[0]
    result = json.loads(response)
    if message.stop_reason != "end_turn" or not isinstance(result.get("claims"), list):
        raise ValueError(f"{row.ticker}: incomplete response or invalid schema")
    for claim in result["claims"]:
        for field in ("claim_quote", "reason_quote"):
            quote = claim.get(field)
            claim[field + "_exact"] = bool(quote) and quote in source
            claim[field + "_spans"] = locate_quote(source, quote) if quote else []
    record = {"ticker": row.ticker, "accession": accession, "source_url": row.release_source,
              "text_sha256": hashlib.sha256(source.encode()).hexdigest(), "model": message.model,
              "stop_reason": message.stop_reason, "input_tokens": message.usage.input_tokens,
              "output_tokens": message.usage.output_tokens, **result}
    with dest.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    return row.ticker, str(len(result["claims"])) + " claims"


if __name__ == "__main__":
    (BASE / "predictions").mkdir(exist_ok=True)
    sample = pd.read_csv(BASE / "sample.csv")
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run, row): row.ticker for row in sample.itertuples()}
        for future in as_completed(futures):
            try:
                ticker, status = future.result()
                print(ticker, status, flush=True)
            except Exception as exc:
                print(f"{futures[future]} failed: {type(exc).__name__}: {str(exc)[:250]}", flush=True)
                failures.append(futures[future])
    if failures:
        raise SystemExit(f"Extraction failed for {len(failures)} reports: {failures}")
