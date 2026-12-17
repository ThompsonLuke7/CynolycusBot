"""Fetch the SUB table of SEC's Financial Statement Data Sets: one row per XBRL filing with the filer's
SIC code AS OF THE FILING DATE (SEC's field definition), so a company's industry is point-in-time.

    .venv/bin/python research/sector_identity_2026-12-15/01_fetch_fsds_sub.py [--start 2016q1] [--end 2026q3]

Each quarterly zip (~50-100 MB, mostly the NUM table) is held in memory; only sub.txt is kept, gzipped and
immutable, under Data/raw/sec_fsds_sub/{YYYYqN}.sub.txt.gz. Existing files are never overwritten.
Source: https://www.sec.gov/dera/data/financial-statement-data-sets (SEC, Division of Economic and Risk Analysis).
"""
from __future__ import annotations

import argparse
import gzip
import io
import logging
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from signals.events.forward_guidance.data.sec_client import SecClient  # noqa: E402

RAW = REPO / "Data" / "raw" / "sec_fsds_sub"
URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"
logger = logging.getLogger(__name__)


def quarters(start: str, end: str) -> list[str]:
    y0, q0 = int(start[:4]), int(start[-1])
    y1, q1 = int(end[:4]), int(end[-1])
    out = []
    y, q = y0, q0
    while (y, q) <= (y1, q1):
        out.append(f"{y}q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default="2016q1")
    ap.add_argument("--end", default="2026q3")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    RAW.mkdir(parents=True, exist_ok=True)
    client = SecClient(min_interval_s=0.5)
    for q in quarters(args.start, args.end):
        out = RAW / f"{q}.sub.txt.gz"
        if out.exists():
            continue
        try:
            blob = client._request_bytes(URL.format(q=q), host_header="www.sec.gov")
        except Exception as exc:  # a quarter not yet published is reported, not fatal
            logger.warning("%s: %s", q, exc)
            continue
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            sub = z.read("sub.txt")
        with gzip.open(out, "wb") as f:
            f.write(sub)
        logger.info("%s: %.0f MB zip -> sub.txt %.1f MB", q, len(blob) / 1e6, len(sub) / 1e6)


if __name__ == "__main__":
    main()
