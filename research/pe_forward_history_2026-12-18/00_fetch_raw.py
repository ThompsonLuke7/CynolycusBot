"""Fetch the two raw inputs this study adds (2026-12-18). Raw files are immutable: existing files are never re-written.

    .venv/bin/python research/pe_forward_history_2026-12-18/00_fetch_raw.py > research/pe_forward_history_2026-12-18/00_fetch_log.txt

1. Kenneth R. French Data Library (Tuck School of Business, Dartmouth), public CSV zips:
     Portfolios_Formed_on_E-P_CSV.zip   value/equal-weighted returns of US portfolios sorted on E/P, monthly from 1951-07
     F-F_Research_Data_Factors_CSV.zip  market, SMB, HML, risk-free rate, monthly from 1926-07
   saved as Data/raw/french_library/<name>_<download date>.zip
2. Older pages of SEC EDGAR company submissions (data.sec.gov/submissions/CIK..-submissions-NNN.json) for every
   filer in the P/E panel whose cached main page (Data/raw/sec_submissions/) starts after 2016-01-01, so that
   8-K item 2.02 (results of operations) release times reach back to 2016 for heavy filers too. Only pages whose
   filings run past 2015-10-01 are fetched. Saved as Data/raw/sec_submissions_files/<page name>.gz.
   A generic User-Agent is sent (no personal details); the request rate stays under SEC's 10/s limit.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FRENCH_DIR = REPO / "Data" / "raw" / "french_library"
SUB_DIR = REPO / "Data" / "raw" / "sec_submissions"
FILES_DIR = REPO / "Data" / "raw" / "sec_submissions_files"
PANEL = REPO / "Data" / "research" / "pe_study" / "daily_panel_v1.parquet"
CMAP = REPO / "Data" / "research" / "fundamentals" / "pit_security_cik_map.parquet"
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = ["Portfolios_Formed_on_E-P_CSV.zip", "F-F_Research_Data_Factors_CSV.zip"]
UA = "pe-research-script admin@example.com"
NEED_FROM = "2016-01-01"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        if r.headers.get("Content-Encoding", "").lower() == "gzip":
            data = gzip.decompress(data)
    return data


def fetch_french() -> None:
    FRENCH_DIR.mkdir(parents=True, exist_ok=True)
    for name in FRENCH_FILES:
        have = sorted(FRENCH_DIR.glob(name.replace(".zip", "_*.zip")))
        if have:
            print(f"french: {have[-1].name} already saved")
            continue
        out = FRENCH_DIR / name.replace(".zip", f"_{date.today():%Y%m%d}.zip")
        out.write_bytes(get(FRENCH_BASE + name))
        print(f"french: saved {out.name} ({out.stat().st_size:,} bytes)")


def panel_ciks() -> list[int]:
    secs = pd.read_parquet(PANEL, columns=["sec_id"])["sec_id"].unique()
    cm = pd.read_parquet(CMAP)
    cm = cm[cm["sec_id"].isin(secs)].copy()
    cm.loc[(cm["method"] == "fulltext") & ~cm["valid"].fillna(False).astype(bool), "cik"] = None
    return sorted(cm["cik"].dropna().astype(int).unique())


def fetch_sec_pages() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    todo = []
    for cik in panel_ciks():
        d = json.load(gzip.open(SUB_DIR / f"CIK{cik:010d}.json.gz"))
        recent_min = min(d["filings"]["recent"]["filingDate"], default="9999")
        if recent_min <= NEED_FROM:
            continue
        for f in d["filings"].get("files", []):
            if f["filingTo"] >= "2015-10-01" and not (FILES_DIR / f"{f['name']}.gz").exists():
                todo.append(f["name"])
    print(f"sec: {len(todo)} older submission pages to fetch")
    fails, t_last = [], 0.0
    for i, name in enumerate(todo, 1):
        wait = 0.15 - (time.monotonic() - t_last)
        if wait > 0:
            time.sleep(wait)
        try:
            data = get(f"https://data.sec.gov/submissions/{name}")
            json.loads(data)                      # must parse before it is kept
            (FILES_DIR / f"{name}.gz").write_bytes(gzip.compress(data))
        except Exception as exc:  # noqa: BLE001
            fails.append((name, str(exc)[:80]))
        t_last = time.monotonic()
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    print(f"sec: fetched {len(todo) - len(fails)}, failed {len(fails)}")
    for f in fails[:20]:
        print("  fail", *f)
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    fetch_french()
    fetch_sec_pages()
