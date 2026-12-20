"""Fetch real 1-minute option trade bars for every contract in a callout table.

Source: Alpaca /v1beta1/options/bars (OPRA trade prints; expired contracts only, which
is every contract here once its expiry has passed; index options SPXW/NDXP/XSP included).
Bars are TRADE bars, not marks: a minute with no trade has no bar. Liquidity is recorded
per contract (bars, trades) so scoring can refuse stale prints.

Contract resolution (no guessing of prices, only of the listed symbol):
* root aliases: SPX -> SPXW then SPX; NDX -> NDXP then NDX (weekly PM-settled roots first);
* expiry stated -> that expiry; "nDTE" -> n trading days then n calendar days; none stated ->
  every trading day from the post day to +7 calendar days, nearest first;
* a candidate is accepted when it has at least one bar on the alert day.
Window: alert day through min(expiry, alert day + 15 trading days).

Raw bars are written once per contract to <out>/option_bars/<OCC>.json and never
overwritten; <out>/option_bars/_resolution.jsonl maps each callout key to its symbol.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient  # noqa: E402
from core.calendar.us_market_calendar import is_trading_day, next_trading_day  # noqa: E402

ALIASES = {"SPX": ["SPXW", "SPX"], "SPXW": ["SPXW", "SPX"], "NDX": ["NDXP", "NDX"], "NDXP": ["NDXP", "NDX"]}
MAX_HOLD_TDAYS = 15


def occ(root: str, expiry: date, right: str, strike: float) -> str:
    return f"{root}{expiry:%y%m%d}{right}{round(strike * 1000):08d}"


def add_tdays(d: date, n: int) -> date:
    for _ in range(n):
        d = next_trading_day(d)
    return d


def expiry_candidates(posted: date, expiry: str | None, dte_hint: float | None) -> list[date]:
    if expiry:
        return [date.fromisoformat(expiry)]
    if dte_hint is not None and dte_hint == dte_hint:
        n = int(dte_hint)
        cal = posted + timedelta(days=n)
        out = [add_tdays(posted, n)]
        return out + ([cal] if cal != out[0] and is_trading_day(cal) else [])
    days = [posted + timedelta(days=i) for i in range(8)]
    return [d for d in days if is_trading_day(d)]


class Unexpired(Exception):
    """Alpaca refuses currently-listed contracts: HTTP 403 'OPRA agreement is not signed'."""


def fetch_bars(client: AlpacaOptionsClient, symbol: str, start: date, end: date, sleep: float) -> list[dict]:
    bars, token = [], None
    while True:
        params = {"symbols": symbol, "timeframe": "1Min", "start": f"{start}T08:00:00Z",
                  "end": f"{end + timedelta(days=1)}T02:00:00Z", "limit": 10000}
        if token:
            params["page_token"] = token
        for attempt in range(5):
            try:
                resp = client._request("GET", client._data_base + "/v1beta1/options/bars", params=params)
                break
            except Exception as exc:  # noqa: BLE001 - transient HTTP errors: back off, then re-raise
                if "OPRA agreement" in str(exc) or "403" in str(exc):
                    raise Unexpired(symbol) from exc
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        time.sleep(sleep)
        bars += (resp.get("bars") or {}).get(symbol) or []
        token = resp.get("next_page_token")
        if not token:
            return bars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("callouts", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="raw dir (option_bars/ is created inside)")
    ap.add_argument("--sleep", type=float, default=0.15)
    a = ap.parse_args()

    df = pd.read_json(a.callouts, lines=True)
    df = df[df.strike.notna() & df.right.notna() & df.kind.isin(["entry", "close", "claim"])]
    df["posted"] = pd.to_datetime(df.alert_utc, utc=True).dt.tz_convert("America/New_York").dt.date
    keys = (df[["root", "strike", "right", "expiry", "dte_hint", "posted"]]
            .astype({"expiry": object, "dte_hint": object}).drop_duplicates())
    bar_dir = a.out / "option_bars"
    bar_dir.mkdir(parents=True, exist_ok=True)
    res_path = bar_dir / "_resolution.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.open():
            r = json.loads(line)
            k = (r["root"], r["strike"], r["right"], r["expiry"], r["dte_hint"], r["posted"])
            # A key refused only because a candidate was still listed (403) is retried once it may
            # have expired; the scorer reads the LAST resolution line per key.
            if r["symbol"] is None and r.get("unexpired_403"):
                done.discard(k)
            else:
                done.add(k)
    client = AlpacaOptionsClient()
    todo = [k for k in keys.itertuples(index=False)
            if (k.root, float(k.strike), k.right, k.expiry if k.expiry == k.expiry else None,
                k.dte_hint if k.dte_hint == k.dte_hint else None, str(k.posted)) not in done]
    print(f"{len(keys)} callout keys, {len(todo)} to resolve", flush=True)
    with res_path.open("a") as res:
        for i, k in enumerate(todo):
            expiry = k.expiry if isinstance(k.expiry, str) else None
            dte = k.dte_hint if k.dte_hint == k.dte_hint else None
            found, tried, unexpired = None, [], []
            for exp in expiry_candidates(k.posted, expiry, dte):
                if exp < k.posted:
                    continue
                for root in ALIASES.get(k.root, [k.root]):
                    sym = occ(root, exp, k.right, float(k.strike))
                    tried.append(sym)
                    path = bar_dir / f"{sym}.json"
                    if path.exists():
                        bars = json.loads(path.read_text())
                    else:
                        end = min(exp, add_tdays(k.posted, MAX_HOLD_TDAYS))
                        try:
                            bars = fetch_bars(client, sym, k.posted, end, a.sleep)
                        except Unexpired:
                            unexpired.append(sym)
                            continue
                        if bars:
                            path.write_text(json.dumps(bars))
                    if any(pd.Timestamp(b["t"]).tz_convert("America/New_York").date() == k.posted for b in bars):
                        found = sym
                        break
                if found:
                    break
            res.write(json.dumps({"root": k.root, "strike": float(k.strike), "right": k.right, "expiry": expiry,
                                  "dte_hint": dte, "posted": str(k.posted), "symbol": found,
                                  "tried": tried, "unexpired_403": unexpired}) + "\n")
            res.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)} {k.root} {k.strike}{k.right} -> {found}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
