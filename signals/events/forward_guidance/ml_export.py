"""Export a CPU/Colab earnings-event panel from the existing SEC/SIP research replay."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from dataclasses import asdict
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

from signals.events.forward_guidance.features.management_reasons import management_reasons, reason_features
from signals.events.forward_guidance.reversal_watch import BARS_DIR, HORIZONS, RAW_DIR
from signals.events.yahoo_earnings import NY

INPUT_COLUMNS = ["ticker", "report_ts", "timing", "reaction_session", "reaction_at", "price_status",
                 "release_available_at", "release_source", "text_status", "guidance_direction",
                 "guidance_evidence", "annual_guidance_revisions", "reaction_pct",
                 "reaction_vs_spy_pp", "reaction_vol_units", "pre_report_close", "reaction_close",
                 "outcome_sessions_observed",
                 *[f"outcome_recovered_by_{h}d" for h in HORIZONS]]
CONTEXT = re.compile(
    r"\b(?:guidance|outlook|expect\w*|forecast\w*|revenue|demand|margin\w*|cash flow|financ\w*|"
    r"capital expendit\w*|inventor\w*|backlog|restructur\w*|impairment|one[- ]time|competiti\w*|"
    r"foreign exchange|currency|tariffs?|headwinds?|earnings per share)\b", re.I,
)
BOILERPLATE = re.compile(r"\b(?:forward[- ]looking statements and|this (?:press )?release contains|"
                         r"about (?:this press release|forward[- ]looking statements))\b", re.I)


def release_context(text: str) -> str:
    """Select short result/outlook passages from the originally published release."""
    body = BOILERPLATE.split(unescape(text), maxsplit=1)[0]
    chunks = re.split(r"[\n;•]+|(?<=[.!?])\s+", body)
    relevant = [" ".join(c.split()) for c in chunks if CONTEXT.search(c)]
    # Retain guidance terms later in the release even when results fill the first part.
    outlook = [c[:500] for c in relevant if re.search(r"\b(?:guidance|outlook|forecast)\b", c, re.I)][:12]
    other = [c[:400] for c in relevant][:26]
    return "\n".join(dict.fromkeys(outlook + other))[:9000]


def load_bars(path: Path) -> pd.DataFrame:
    bars = pd.read_parquet(path, columns=["timestamp", "open", "close", "volume"])
    day = bars.pop("timestamp").dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    if day.duplicated().any():
        raise ValueError(f"Duplicate daily bars in {path}")
    return bars.set_index(day).sort_index().where(lambda d: np.isfinite(d) & d.gt(0))


def price_inputs(stock: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    s = stock.reindex(benchmark.index)
    b = benchmark
    prior = s.close.shift()
    spy_prior = b.close.shift()
    return pd.DataFrame({
        "open_gap": s.open / prior - 1,
        "open_gap_xs": s.open / prior - b.open / spy_prior,
        "spy_gap": b.open / spy_prior - 1,
        "intraday_xs": s.close / s.open - b.close / b.open,
        "prior_ret_5": prior / s.close.shift(6) - spy_prior / b.close.shift(6),
        "prior_ret_20": prior / s.close.shift(21) - spy_prior / b.close.shift(21),
        "prior_vol_20": (np.log(s.close).diff() - np.log(b.close).diff()).shift().rolling(20).std(),
        "prior_log_dollar_volume": np.log((s.close * s.volume).shift().rolling(20).median()),
        "sip_prior_close": prior,
        "sip_reaction_close": s.close,
    })


def read_release_inputs(symbol: str, url: str, raw_dir: Path) -> dict:
    packed = url.split("/")[-2]
    if len(packed) != 18 or not packed.isdecimal():
        raise ValueError(f"Invalid SEC accession in {url}")
    accession = f"{packed[:10]}-{packed[10:12]}-{packed[12:]}"
    with gzip.open(raw_dir / symbol / f"{accession}.txt.gz", "rt", encoding="utf-8") as f:
        text = f.read()
    evidence = management_reasons(text)
    return {"release_text": release_context(text), **reason_features(evidence),
            "management_reason_evidence": json.dumps([asdict(item) for item in evidence], ensure_ascii=False)}


def add_release_inputs(panel: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    rows = [read_release_inputs(row.ticker, row.release_source, raw_dir) for row in panel.itertuples(index=False)]
    return panel.drop(columns="release_text", errors="ignore").join(pd.DataFrame(rows, index=panel.index))


def guidance_features(evidence_json: str, revisions_json: str) -> dict:
    evidence = json.loads(evidence_json)
    revisions = json.loads(revisions_json)
    out = {f"guidance_{period}_{direction}": int(any(x["period"] == period and x["direction"] == direction
                                                      for x in evidence))
           for period in ("quarter", "full_year") for direction in ("raised", "lowered", "reaffirmed", "withdrawn")}
    for metric in ("eps", "revenue_millions"):
        matched = [r["midpoint_change_pct"] for r in revisions if r["metric"] == metric]
        out[f"guidance_{metric}_delta_pct"] = matched[0] if len(matched) == 1 else np.nan
    return out


def export(replay: Path, bars_dir: Path, raw_dir: Path) -> pd.DataFrame:
    panel = pd.read_csv(replay, usecols=INPUT_COLUMNS, low_memory=False)
    panel = panel[panel.price_status.eq("ok") & panel.text_status.eq("ok")].copy()
    panel["reaction_session"] = pd.to_datetime(panel.reaction_session)
    panel = panel[panel.reaction_session.between("2018-01-01", "2025-12-31")]
    panel["open_at"] = (panel.reaction_session + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(NY).dt.tz_convert("UTC")
    for column in ("report_ts", "reaction_at", "release_available_at"):
        panel[column] = pd.to_datetime(panel[column], format="mixed", utc=True)
    if panel.duplicated(["ticker", "report_ts"]).any() or panel.duplicated(["ticker", "reaction_session"]).any():
        raise ValueError("Earnings rows have ambiguous event keys")
    benchmark = load_bars(bars_dir / "SPY.parquet")
    priced = []
    for symbol, group in panel.groupby("ticker", sort=False):
        prices = price_inputs(load_bars(bars_dir / f"{symbol}.parquet"), benchmark)
        priced.append(group.join(prices, on="reaction_session", validate="many_to_one"))
    panel = pd.concat(priced, ignore_index=True)
    for before, after in (("pre_report_close", "sip_prior_close"), ("reaction_close", "sip_reaction_close")):
        if not np.allclose(panel[before], panel[after], rtol=1e-8, atol=0):
            raise ValueError(f"{before} disagrees with the research replay. Supply its original price snapshot.")
    panel = panel.loc[panel.prior_log_dollar_volume.ge(np.log(5_000_000)) & panel.open_gap_xs.notna(), :].copy()
    panel = add_release_inputs(panel, raw_dir)
    structured = pd.DataFrame([guidance_features(r.guidance_evidence, r.annual_guidance_revisions
                                                if pd.notna(r.annual_guidance_revisions) else "[]")
                               for r in panel.itertuples()], index=panel.index)
    panel = panel.join(structured)
    for h in HORIZONS:
        label = f"outcome_recovered_by_{h}d"
        panel[label] = panel[label].map({True: 1, False: 0}).astype("Int8")
        panel[f"label_end_{h}d"] = panel.reaction_session.map(pd.Series(benchmark.index, index=benchmark.index).shift(-h))
    return panel.drop(columns=["sip_prior_close", "sip_reaction_close", "price_status", "text_status",
                               "annual_guidance_revisions", "guidance_evidence"]).sort_values(["reaction_session", "ticker"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bars-dir", default=BARS_DIR, type=Path)
    parser.add_argument("--raw-dir", default=RAW_DIR, type=Path)
    args = parser.parse_args()
    data = export(args.replay, args.bars_dir, args.raw_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        data.to_parquet(f, index=False)
    print(f"{len(data):,} events with original release and price inputs written to {args.output}")


if __name__ == "__main__":
    main()
