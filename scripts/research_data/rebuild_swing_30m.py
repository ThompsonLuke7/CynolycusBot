"""Rebuild the 30m swing training matrix into a research copy (retrain 2026-12-01).

The production matrix (strategies/multi_ticker_swing/data/processed/training_matrix.parquet, 2026-06-05)
predates the gap-feature look-ahead fix (11-26) and the 30m bar repairs (11-23/24). This reruns the same
pipeline functions on the repaired raw bars with the fixed feature code, writing ONLY under OUT, so the
June artifacts and anything the live module reads stay as they are.

    PYTHONPATH=. .venv/bin/python -m scripts.research_data.rebuild_swing_30m
    PYTHONPATH=. .venv/bin/python -m scripts.research_data.rebuild_swing_30m --universe live   # 2026-12-03

--universe live (user 2026-12-03, "should it not do as many as the 4H modules"): train on the names live
actually trades. The v3 CSV holds 212 tickers while live scores trading_universe.json tiers 1-2 (923 of 1,110).
The live universe is trading_universe.json (all tiers, 1,110) plus the v3 names (1,152); every one has repaired raw
30m bars from 2021-01. sector and market_cap_bucket stay "Unknown" for every name, as in v3, so the encodings and those
(constant) features are unchanged. type comes from the shared universe. Still today's names, not point-in-time.
Features, labels and the matrix are streamed one ticker at a time, so ~16M rows build within memory.

--raw-dir / --universe-csv (user 2026-12-14, "update ... swing 30min to the full sip feed"): build from another raw
30m store, e.g. the SIP store Data/research/bars_30m_sip_split (scripts/research_data/fetch_swing_30m_sip.py), on a
fixed universe file (the IEX matrix's own universe.csv, so the two matrices differ only by feed):

    PYTHONPATH=. .venv/bin/python -m scripts.research_data.rebuild_swing_30m --raw-dir Data/research/bars_30m_sip_split \
        --universe-csv Data/research/swing_30m_wide_20261214/universe.csv --out Data/research/swing_30m_sip_20261215
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "Data" / "research" / "swing_30m_rebuild_20261201"
OUT_LIVE = REPO / "Data" / "research" / "swing_30m_wide_20261203"


def live_universe_csv(out: Path) -> Path:
    """trading_universe.json (all tiers) + the v3 names; sector/cap 'Unknown' as in v3; type from the shared universe."""
    import pandas as pd

    from strategies.multi_ticker_swing.config.pipeline_config import UNIVERSE_CSV

    v3 = pd.read_csv(UNIVERSE_CSV)
    live = list(json.loads((REPO / "strategies" / "multi_ticker_swing" / "config" / "trading_universe.json").read_text()))
    shared = pd.read_csv(REPO / "Data" / "shared" / "universe" / "shared_universe.csv", usecols=["ticker", "type"])
    kind = dict(zip(shared["ticker"], shared["type"]))
    new = sorted(set(live) - set(v3["ticker"]))
    add = pd.DataFrame({"ticker": new, "sector": "Unknown", "market_cap_bucket": "Unknown",
                        "type": [kind.get(t, "Stock") if kind.get(t) in ("Stock", "ETF") else "Stock" for t in new]})
    u = pd.concat([v3, add], ignore_index=True)
    path = out / "universe.csv"
    out.mkdir(parents=True, exist_ok=True)
    u.to_csv(path, index=False)
    logging.info("live universe: %d tickers (%d v3 + %d added; ETFs %d)", len(u), len(v3), len(add), int((u["type"] == "ETF").sum()))
    return path


def main() -> None:
    from strategies.multi_ticker_swing.config.pipeline_config import RAW_30M_DIR, UNIVERSE_CSV
    from strategies.multi_ticker_swing.features.build_features import build_all_features
    from strategies.multi_ticker_swing.labels.build_labels import build_all_labels, build_training_matrix

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--universe", choices=["v3", "live"], default="v3")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--raw-dir", type=Path, default=RAW_30M_DIR, help="raw 30m store (default: the live IEX store)")
    ap.add_argument("--universe-csv", type=Path, default=None, help="use this universe file as is (overrides --universe)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = args.out or (OUT_LIVE if args.universe == "live" else OUT)
    if args.universe_csv is not None:
        universe_csv = args.universe_csv
    else:
        universe_csv = live_universe_csv(out) if args.universe == "live" else UNIVERSE_CSV
    raw_dir = args.raw_dir
    paths = {"processed_30m_dir": out / "processed_30m", "features": out / "features_30m.parquet",
             "labels_dir": out / "labels", "labels": out / "labels_30m.parquet", "matrix": out / "training_matrix.parquet"}
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    build_all_features(universe_csv=universe_csv, raw_30m_dir=raw_dir, processed_30m_dir=paths["processed_30m_dir"],
                       combined_path=paths["features"], force=args.force)
    logging.info("features done (%.0fs)", time.time() - t0)
    build_all_labels(universe_csv=universe_csv, processed_30m_dir=paths["processed_30m_dir"],
                     processed_lbl_dir=paths["labels_dir"], combined_path=paths["labels"], force=args.force)
    logging.info("labels done (%.0fs)", time.time() - t0)
    m = build_training_matrix(features_path=paths["features"], labels_path=paths["labels"], output_path=paths["matrix"],
                              processed_30m_dir=paths["processed_30m_dir"], processed_lbl_dir=paths["labels_dir"],
                              universe_csv=universe_csv, force=args.force)
    rows = None if m is None else int(len(m))
    (out / "manifest.json").write_text(json.dumps({
        "built_utc": datetime.now(timezone.utc).isoformat(), "rows": rows, "seconds": round(time.time() - t0),
        "raw_30m_dir": str(raw_dir), "universe_csv": str(universe_csv),
        "universe": "file" if args.universe_csv is not None else args.universe,
        "why": ("gap-feature fix 2026-11-26 + 30m bar repairs 2026-11-23/24; June matrix untouched"
                + ("; universe widened to the live list (2026-12-03)" if args.universe == "live" else "")
                + (f"; raw 30m store {raw_dir} (feed change)" if raw_dir != RAW_30M_DIR else "")),
        "paths": {k: str(v) for k, v in paths.items()}}, indent=2))
    logging.info("matrix: %s rows (%.0fs)", rows, time.time() - t0)


if __name__ == "__main__":
    main()
