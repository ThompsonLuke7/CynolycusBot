"""Read-only Schwab STREAM probe for futures: does the streamer serve a futures order book or futures time and
sales, and does every root/contract/index in scripts/stream_recorder/futures.py actually stream?

Asks for FUTURES_BOOK and TIMESALE_FUTURES with raw requests (TD Ameritrade's old streamer documented both; Schwab's
streamer guide lists neither), CHART_FUTURES for /ES /NQ, LEVELONE_FUTURES for the whole universe plus the explicit
/ES /NQ front and next contracts, and LEVELONE_EQUITIES for the index symbols. Records every response code and every
data message. Market data only.

Schwab allows ONE stream per account: stop the book recorder first (a second login closes the first stream).
Usage: .venv/bin/python research/futures_feed_2026-12-07/01_stream_probe.py <out.json> [seconds]
"""
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.API.Schwab_API.schwab_client import SchwabClient  # noqa: E402
from schwab.streaming import StreamClient  # noqa: E402
from scripts.stream_recorder.futures import FUTURES_ROOTS, MARKET_INDICES, calendar_contracts  # noqa: E402

OUT = Path(sys.argv[1])
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 75
RAW_PROBES = [("FUTURES_BOOK", ["/ES"], "0,1,2,3"), ("TIMESALE_FUTURES", ["/ES"], "0,1,2,3,4")]

responses: list = []
data_counts: Counter = Counter()
first_by_key: dict = defaultdict(dict)
unknown_service_data: list = []


async def main() -> None:
    sc = SchwabClient()
    contracts = calendar_contracts(sc.client)
    stream = StreamClient(sc.client, account_id=sc.get_stream_account_id())
    await stream.login()
    original_receive = stream._receive

    async def spy():
        msg = await original_receive()
        for r in msg.get("response", []) or []:
            responses.append({k: r.get(k) for k in ("service", "command", "requestid", "content")})
        for d in msg.get("data", []) or []:
            service = d.get("service")
            for item in d.get("content", []) or []:
                key = item.get("key") if isinstance(item, dict) else None
                data_counts[f"{service} {key}"] += 1
                first_by_key[service].setdefault(key, item)
            if service not in ("LEVELONE_FUTURES", "LEVELONE_EQUITIES", "CHART_FUTURES"):
                unknown_service_data.append(d)
        return msg

    stream._receive = spy
    errors: dict = {}

    async def attempt(name, coro):
        try:
            await asyncio.wait_for(coro, timeout=20)
            errors[name] = None
        except Exception as exc:  # the refusal itself is the evidence
            errors[name] = f"{type(exc).__name__}: {exc}"

    await attempt("LEVELONE_FUTURES", stream.level_one_futures_subs([*FUTURES_ROOTS, *contracts]))
    await attempt("LEVELONE_EQUITIES", stream.level_one_equity_subs(list(MARKET_INDICES)))
    await attempt("CHART_FUTURES", stream.chart_futures_subs(["/ES", "/NQ"]))
    for service, keys, fields in RAW_PROBES:
        request, request_id = stream._make_request(service=service, command="SUBS",
                                                   parameters={"keys": ",".join(keys), "fields": fields})

        async def raw(request=request, request_id=request_id, service=service):
            async with stream._lock:
                await stream._send({"requests": [request]})
                await stream._await_response(request_id, service, "SUBS")

        await attempt(service, raw())
    t_end = time.time() + SECONDS
    late: list = []
    while time.time() < t_end:
        try:
            await asyncio.wait_for(stream.handle_message(), timeout=max(0.1, t_end - time.time()))
        except asyncio.TimeoutError:
            break
        except Exception as exc:  # late responses (e.g. a refusal arriving after its command)
            late.append(f"{type(exc).__name__}: {exc}")
            if "ConnectionClosed" in type(exc).__name__ or len(late) > 50:
                break
    try:
        await stream.logout()
    except Exception:
        pass
    want = [*FUTURES_ROOTS, *contracts]
    seen_fut = set(first_by_key.get("LEVELONE_FUTURES", {}))
    seen_idx = set(first_by_key.get("LEVELONE_EQUITIES", {}))
    summary = {
        "subscribe_errors": errors, "late_errors": late, "explicit_contracts": contracts,
        "futures_missing": [s for s in want if s not in seen_fut],
        "indices_missing": [s for s in MARKET_INDICES if s not in seen_idx],
        "futures_snapshot": {k: {f: v.get(f) for f in ("delayed", "FUTURE_ACTIVE_SYMBOL", "DESCRIPTION",
                                                         "EXCHANGE_NAME", "SECURITY_STATUS", "BID_SIZE", "ASK_SIZE")}
                             for k, v in first_by_key.get("LEVELONE_FUTURES", {}).items()},
        "indices_snapshot": first_by_key.get("LEVELONE_EQUITIES", {}),
        "chart_futures_first": first_by_key.get("CHART_FUTURES", {}),
        "unknown_service_data": unknown_service_data[:5],
        "responses": responses, "data_counts": dict(data_counts), "seconds": SECONDS,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=1, default=str))
    print("subscribe:", json.dumps(errors, indent=1))
    print("late:", late)
    print("futures missing:", summary["futures_missing"], "| indices missing:", summary["indices_missing"])
    print("CHART_FUTURES first:", json.dumps(summary["chart_futures_first"])[:400])
    print("unknown-service data messages:", len(unknown_service_data))


asyncio.run(main())
