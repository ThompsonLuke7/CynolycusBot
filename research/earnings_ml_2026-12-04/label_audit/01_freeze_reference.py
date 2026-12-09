"""Freeze manually reviewed target claims before model predictions; price outcomes are not read."""
import gzip
import hashlib
import json
from html import unescape
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = Path("Data/raw/sec_earnings_releases")
# These reference claims were transcribed while reading the release text. A report may contain
# additional claims; the evaluation is limited to the specified target metric and period.
REFERENCE = {
    "ANGO": ("adjusted_eps", "lowered", "Due to the macroeconomic pressures on gross margin", "labor and inflation pressure on gross margin"),
    "AVY": ("reported_eps", "raised", "FY19 reported EPS guidance increased", "lower than expected pension settlement charges"),
    "BE": ("revenue", "reaffirmed", "Bloom reaffirms outlook for the full-year 2022", None),
    "CDP": ("adjusted_ffo_per_share", "raised", "2021 Guidance Management is increasing its full-year guidance", None),
    "EVRG": ("adjusted_eps", "initial", "Evergy issued 2021 GAAP EPS guidance", None),
    "GOLF": ("overall_guidance", "withdrawn", "the Company has withdrawn all previously issued fiscal 2020 guidance", "COVID-19 uncertainty"),
    "HLF": ("net_sales", "raised", "Raising FY 2021 net sales guidance", None),
    "HSY": ("adjusted_eps", "reaffirmed", "The outlook for adjusted earnings per share-diluted", None),
    "LNG": ("adjusted_ebitda", "raised", "Raising full year 2022 Consolidated Adjusted EBITDA", "increased volumes and sustained higher LNG margins"),
    "LUMN": ("adjusted_ebitda", "reaffirmed", "We are reiterating all of our full year outlook measures", None),
    "MTZ": ("revenue", "raised", "Increasing 2018 Annual Guidance for Revenue", None),
    "PFE": ("revenue", "reaffirmed", "Pfizer reaffirmed its previous 2022 revenue guidance", "foreign exchange impact"),
    "PRGO": ("adjusted_eps", "reaffirmed", "Reaffirms Fiscal 2020 Adjusted Diluted EPS Guidance", None),
    "TTC": ("net_sales", "raised", "The company is increasing its full-year fiscal 2021 guidance", "strong demand and productivity initiatives"),
}
sample = pd.read_csv(BASE / "sample.csv")
out = []
for row in sample.itertuples():
    if row.ticker not in REFERENCE:
        continue
    metric, direction, needle, reason = REFERENCE[row.ticker]
    packed = row.release_source.split("/")[-2]
    accession = f"{packed[:10]}-{packed[10:12]}-{packed[12:]}"
    with gzip.open(RAW / row.ticker / f"{accession}.txt.gz", "rt", encoding="utf-8") as handle:
        source = unescape(handle.read())
    start = source.find(needle)
    if start < 0:
        raise ValueError(f"Missing reference passage for {row.ticker}: {needle}")
    out.append({"ticker": row.ticker, "accession": accession, "report_ts": row.report_ts,
                "source_url": row.release_source, "text_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "metric": metric, "direction": direction, "reason_note": reason,
                "evidence": needle, "evidence_start": start})
with (BASE / "reference.json").open("x") as handle:
    json.dump(out, handle, indent=2)
print(f"Frozen {len(out)} reference claims. Remaining sampled documents require further review.")
