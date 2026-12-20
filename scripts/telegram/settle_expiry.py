"""Sensitivity: value hold-to-expiry callout trades at settlement instead of the last print.

score_callouts.py R2 exits at the LAST trade print of the final day. On thin single-stock options
that print can be hours before the close (KR 71P 12/04: last print 14:36 at $1.08, settlement
value $0.70) or a late-reported trade after the close (MU 800C 12/16: $7.10 at 16:10 with MU
settling at $801.16, value $1.16). Both directions occur; the README flagged the bias as being
in the callers' favour.

Rule: for ideas whose follow-all exit is R2 AND whose R2 exit day is the contract's expiry, the
exit value becomes intrinsic value at the underlying's official close that day (Alpaca SIP 1Day
bar, raw/unadjusted, matching the listed strike). Settlement has no spread, so the conservative
return uses the same exit with the conservative fill. Index options (SPXW/SPX/NDXP/NDX/XSP) keep
their last print: Alpaca has no index bars, they trade until 16:15 ET and are liquid. Every other
idea keeps its R4 value. Output: <run>/ideas_settled.jsonl (adds r4s_mid, r4s_cons, settle_*).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient  # noqa: E402

INDEX_ROOTS = {"SPXW", "SPX", "NDXP", "NDX", "XSP"}
ET = "America/New_York"


def intrinsic(right: str, strike: float, spot: float) -> float:
    return max(0.0, spot - strike) if right == "C" else max(0.0, strike - spot)


def official_close(client: AlpacaOptionsClient, symbol: str, day: str) -> float | None:
    d = date.fromisoformat(day)
    resp = client.get_stock_bars(symbols=symbol, timeframe="1Day", start=f"{d}T00:00:00Z",
                                 end=f"{d + timedelta(days=1)}T00:00:00Z", feed="sip", adjustment="raw")
    bars = (resp.get("bars") or {}).get(symbol) or []
    bars = [b for b in bars if pd.Timestamp(b["t"]).tz_convert(ET).date() == d]
    return float(bars[0]["c"]) if bars else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--closes", type=Path, required=True, help="JSON cache of {ROOT|YYYY-MM-DD: close}")
    a = ap.parse_args()
    s = pd.read_json(a.run / "ideas_scored.jsonl", lines=True, convert_dates=False)
    exit_day = pd.to_datetime(s.r2_exit_t, utc=True).dt.tz_convert(ET).dt.date.astype(str)
    settle = (s.r4_rule == "R2") & (exit_day == s.expiry.astype(str)) & ~s.root.isin(INDEX_ROOTS)
    cache = json.loads(a.closes.read_text()) if a.closes.exists() else {}
    client = None
    for root, day in sorted(set(zip(s.root[settle], s.expiry[settle].astype(str)))):
        key = f"{root}|{day}"
        if key not in cache:
            client = client or AlpacaOptionsClient()
            cache[key] = official_close(client, root, day)
    a.closes.write_text(json.dumps(cache, indent=0, sort_keys=True))
    s["settle_spot"] = [cache.get(f"{r}|{d}") if ok else None
                        for r, d, ok in zip(s.root, s.expiry.astype(str), settle)]
    s["settle_value"] = [intrinsic(rt, k, sp) if ok and pd.notna(sp) else None
                         for rt, k, sp, ok in zip(s.right, s.strike, s.settle_spot, settle)]
    use = settle & s.settle_value.notna()
    s["r4s_mid"] = s.r4_mid.where(~use, s.settle_value / s.fill_mid - 1)
    s["r4s_cons"] = s.r4_cons.where(~use, s.settle_value / s.fill_cons - 1)
    s["settled"] = use
    s.to_json(a.run / "ideas_settled.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"ideas={len(s)} held to expiry (non-index)={int(settle.sum())} settled={int(use.sum())} "
          f"missing close={int((settle & ~use).sum())}")


if __name__ == "__main__":
    main()
