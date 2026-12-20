"""Derivative-vs-underlying sanity check for the fetched option bars (AGENTS.md rule).

For a sample of contracts, correlate 1-minute option returns (bar VWAP) with the
underlying's 1-minute returns on the alert day, over minutes where both printed.
Calls should be strongly positive, puts strongly negative; near zero means the
option series is not tracking value and no P&L may be built on it. Index options
use the ETF as the underlying proxy (SPXW/SPX/XSP -> SPY, NDXP/NDX -> QQQ).
Underlying: Alpaca SIP 1-minute stock bars (historical; raw prices).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient  # noqa: E402

PROXY = {"SPXW": "SPY", "SPX": "SPY", "XSP": "SPY", "NDXP": "QQQ", "NDX": "QQQ"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--since", help="only contracts first alerted on/after this date (YYYY-MM-DD)")
    a = ap.parse_args()
    res = pd.read_json(a.raw / "option_bars/_resolution.jsonl", lines=True, convert_dates=False, dtype=False)
    res = res[res.symbol.notna()].drop_duplicates("symbol")
    if a.since:
        res = res[res.posted >= a.since]
    res = res.sample(min(a.n, len(res)), random_state=a.seed)
    client = AlpacaOptionsClient()
    rows = []
    for r in res.itertuples():
        root = re.match(r"^([A-Z]+)\d{6}", r.symbol).group(1)
        und = PROXY.get(root, root)
        b = pd.DataFrame(json.loads((a.raw / "option_bars" / f"{r.symbol}.json").read_text()))
        b["t"] = pd.to_datetime(b.t, utc=True)
        day = r.posted
        b = b[b.t.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d") == day].set_index("t")
        resp = client.get_stock_bars(symbols=und, timeframe="1Min", start=f"{day}T13:30:00Z",
                                     end=f"{day}T21:00:00Z", feed="sip")
        u = pd.DataFrame((resp.get("bars") or {}).get(und) or [])
        if u.empty or len(b) < 20:
            rows.append({"symbol": r.symbol, "underlying": und, "day": day, "opt_bars": len(b), "corr": None})
            continue
        u["t"] = pd.to_datetime(u.t, utc=True)
        u = u.set_index("t")
        j = pd.concat([b.vw.rename("o"), u.c.rename("u")], axis=1).dropna()
        ro, ru = np.log(j.o).diff(), np.log(j.u).diff()
        ok = ro.notna() & ru.notna()
        corr = float(np.corrcoef(ro[ok], ru[ok])[0, 1]) if ok.sum() >= 20 else None
        rows.append({"symbol": r.symbol, "underlying": und, "right": r.right, "day": day,
                     "opt_bars": len(b), "aligned": int(ok.sum()), "corr": corr,
                     "signed_corr": None if corr is None else (corr if r.right == "C" else -corr)})
    out = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_json(a.out / "sanity_underlying.jsonl", orient="records", lines=True)
    s = out.signed_corr.dropna()
    print(out.sort_values("signed_corr").to_string(index=False))
    print(f"\nsigned corr (call +, put -): n={len(s)} median={s.median():.2f} "
          f"p10={s.quantile(.1):.2f} share>0.5={(s > 0.5).mean():.2f}")


if __name__ == "__main__":
    main()
