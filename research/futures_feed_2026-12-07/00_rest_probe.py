"""Read-only Schwab REST probe for futures coverage: which futures roots, explicit contracts and market-internals
index symbols the quotes endpoint answers, and whether price history serves futures bars (a free backfill would
change what the recorder has to capture). Market data only; no order or account endpoints are called beyond the
token refresh the client does itself.

Usage: .venv/bin/python research/futures_feed_2026-12-07/00_rest_probe.py <out.json>
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.API.Schwab_API.schwab_client import SchwabClient  # noqa: E402

ROOTS = ["/ES", "/NQ", "/RTY", "/YM", "/MES", "/MNQ", "/M2K", "/MYM", "/EMD", "/NKD",
         "/ZT", "/ZF", "/ZN", "/TN", "/ZB", "/UB", "/SR3",
         "/6E", "/6J", "/6B", "/6A", "/6C", "/DX",
         "/CL", "/MCL", "/NG", "/RB", "/HO", "/BZ",
         "/GC", "/MGC", "/SI", "/HG", "/PL",
         "/BTC", "/MBT", "/ETH", "/VX", "/VXM", "/ZC", "/ZS", "/ZW"]
CONTRACTS = ["/ESZ26", "/ESH27", "/NQZ26", "/NQH27", "/VXZ26", "/VXF27", "/VXG27", "/ZNH27", "/CLF27", "/CLG27"]
INDICES = ["$SPX", "$NDX", "$RUT", "$DJI", "$COMPX", "$VIX", "$VIX9D", "$VIX3M", "$VVIX",
           "$TICK", "$TICKQ", "$ADD", "$ADDQ", "$TRIN", "$TRINQ", "$VOLD", "$VOLDQ", "$UVOL", "$DVOL"]
KEEP = ("assetMainType", "symbol", "description", "futureActiveSymbol", "futureExpirationDate", "lastPrice",
        "bidPrice", "askPrice", "totalVolume", "openInterest", "tradeTime", "quoteTime", "exchangeName",
        "futureMultiplier", "tick", "securityStatus", "closePrice")


def flatten(entry: dict) -> dict:
    out = {"assetMainType": entry.get("assetMainType"), "realtime": entry.get("realtime")}
    for part in ("quote", "reference", "regular"):
        for k, v in (entry.get(part) or {}).items():
            if k in KEEP and k not in out:
                out[k] = v
    return out


def main() -> None:
    out_path = Path(sys.argv[1])
    sc = SchwabClient()
    result: dict = {"probed_at": datetime.now().astimezone().isoformat(), "quotes": {}, "missing": [], "errors": {}}
    for group in (ROOTS, CONTRACTS, INDICES):
        for i in range(0, len(group), 20):
            chunk = group[i:i + 20]
            try:
                data = sc.get_quotes(chunk)
            except Exception as exc:
                result["errors"][",".join(chunk)] = f"{type(exc).__name__}: {exc}"
                continue
            for sym in chunk:
                entry = data.get(sym)
                if entry is None or "errors" in data and sym in json.dumps(data.get("errors")):
                    result["missing"].append(sym)
                if entry is not None:
                    result["quotes"][sym] = flatten(entry)
            if "errors" in data:
                result["errors"][",".join(chunk)] = data["errors"]
    # Price history: does Schwab serve futures minute/daily bars?
    hist = {}
    end = datetime.now()
    for sym in ("/ES", "/ESZ26", "$TICK", "$ADD"):
        for label, call in (
            ("minute", lambda s: sc.client.get_price_history_every_minute(s, start_datetime=end - timedelta(days=3),
                                                                          end_datetime=end)),
            ("daily", lambda s: sc.client.get_price_history_every_day(s, start_datetime=end - timedelta(days=30),
                                                                      end_datetime=end)),
        ):
            try:
                r = call(sym)
                body = r.json() if r.content else {}
                candles = body.get("candles") or []
                hist[f"{sym} {label}"] = {"status": r.status_code, "candles": len(candles),
                                          "empty": body.get("empty"),
                                          "first": candles[0] if candles else None,
                                          "last": candles[-1] if candles else None,
                                          "error": None if r.status_code == 200 else r.text[:300]}
            except Exception as exc:
                hist[f"{sym} {label}"] = {"error": f"{type(exc).__name__}: {exc}"}
    result["price_history"] = hist
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, default=str))
    print("answered:", sorted(result["quotes"]))
    print("missing:", result["missing"])
    print("errors:", json.dumps(result["errors"])[:1500])
    for k, v in hist.items():
        print(k, {kk: v.get(kk) for kk in ("status", "candles", "empty", "error")})


if __name__ == "__main__":
    main()
