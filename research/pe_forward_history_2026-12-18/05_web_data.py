"""Data file for the public summary page (web/index.html): monthly cheapest-minus-most-expensive E/P decile returns.

    .venv/bin/python research/pe_forward_history_2026-12-18/05_web_data.py

Reads outputs/long_history_cumulative.csv (written by 01_long_history.py from the Kenneth R. French Data Library
file) and writes web/spreads.json: {"start": "1951-07", "vw": [...], "ew": [...]}, monthly returns in decimals
(value-weighted and equal-weighted Hi 10 minus Lo 10), through 2026-04. Prints the start-year results the page
quotes, so every number on the page can be checked here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLS = {"vw": "VW decile (Hi10-Lo10)", "ew": "EW decile (Hi10-Lo10)"}


def main() -> None:
    cum = pd.read_csv(HERE / "outputs" / "long_history_cumulative.csv", index_col=0, parse_dates=True)
    out = {"start": f"{cum.index[0]:%Y-%m}", "end": f"{cum.index[-1]:%Y-%m}",
           "source": "Kenneth R. French Data Library, Portfolios Formed on Earnings/Price (202610 CRSP), Hi 10 - Lo 10"}
    rets = {}
    for k, c in COLS.items():
        r = cum[c] / cum[c].shift(1) - 1
        r.iloc[0] = cum[c].iloc[0] - 1
        rets[k] = r
        out[k] = [round(float(x), 5) for x in r.values]
    (HERE / "web").mkdir(exist_ok=True)
    (HERE / "web" / "spreads.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote web/spreads.json: {len(out['vw'])} months {out['start']}..{out['end']}")
    for a, b in (("1963-07", "2006-12"), ("2007-01", "2026-04"), ("1990-01", "2026-04"), ("2016-05", "2026-04")):
        line = []
        for k in COLS:
            x = rets[k][a:b]
            mult = float(np.prod(1 + x.values))
            yrs = len(x) / 12
            line.append(f"{k}: $1 -> ${mult:.2f} ({mult ** (1 / yrs) - 1:+.1%}/yr compounded)")
            line.append(f"worst month {x.min():+.1%}")
        print(f"  {a}..{b} ({len(x)} months): " + "; ".join(line))


if __name__ == "__main__":
    main()
