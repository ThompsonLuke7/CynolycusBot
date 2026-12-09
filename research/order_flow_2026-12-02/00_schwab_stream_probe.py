"""Read-only Schwab streaming entitlement probe (LEVELONE_EQUITIES, NASDAQ_BOOK, NYSE_BOOK,
LEVELONE_FUTURES). Market data only; no order or account endpoints are touched.
Usage: .venv/bin/python research/order_flow_2026-12-02/00_schwab_stream_probe.py <out.json> [seconds]"""
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.API.Schwab_API.schwab_client import SchwabClient  # noqa: E402
from schwab.streaming import StreamClient  # noqa: E402

OUT = sys.argv[1]
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 45
EQ = ["SPY", "QQQ", "NVDA", "AAPL", "IBM"]
FUT = ["/ES", "/NQ"]

counts: Counter = Counter()
samples: dict = {}
errors: list = []


def handler(name):
    def _h(msg):
        n = len(msg.get("content", []) or [])
        counts[name] += n
        counts[name + "_msgs"] += 1
        if name not in samples:
            samples[name] = msg
        else:
            # keep the richest sample
            if len(json.dumps(msg)) > len(json.dumps(samples[name])):
                samples[name] = msg
    return _h


async def main():
    sc = SchwabClient()
    acct = sc.get_stream_account_id()
    stream = StreamClient(sc.client, account_id=acct)
    await stream.login()
    stream.add_level_one_equity_handler(handler("LEVELONE_EQUITIES"))
    stream.add_nasdaq_book_handler(handler("NASDAQ_BOOK"))
    stream.add_nyse_book_handler(handler("NYSE_BOOK"))
    stream.add_level_one_futures_handler(handler("LEVELONE_FUTURES"))
    for name, coro in [
        ("LEVELONE_EQUITIES", stream.level_one_equity_subs(EQ)),
        ("NASDAQ_BOOK", stream.nasdaq_book_subs(EQ)),
        ("NYSE_BOOK", stream.nyse_book_subs(EQ)),
        ("LEVELONE_FUTURES", stream.level_one_futures_subs(FUT)),
    ]:
        try:
            await coro
        except Exception as exc:  # record entitlement refusals
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    t_end = time.time() + SECONDS
    while time.time() < t_end:
        try:
            await asyncio.wait_for(stream.handle_message(), timeout=max(0.1, t_end - time.time()))
        except asyncio.TimeoutError:
            break
    try:
        await stream.logout()
    except Exception:
        pass


asyncio.run(main())
with open(OUT, "w") as f:
    json.dump({"counts": counts, "errors": errors, "samples": samples}, f, indent=1, default=str)
print("counts", dict(counts))
print("errors", errors)
