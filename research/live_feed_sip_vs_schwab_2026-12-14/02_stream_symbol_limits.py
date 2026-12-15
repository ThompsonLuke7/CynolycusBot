"""How many stocks can the one Schwab streamer connection carry on top of what the recorder already streams?

Schwab allows one streamer connection per user (a second login closes the first, measured 2026-12-05), so live
minute data from Schwab has to ride on the book recorder's connection. This probe logs in with the recorder's
production load (books + level one for its 16 equities and 16 indices, 31 futures, and the ~2,850 option contracts
it streamed today), then ADDs LEVELONE_EQUITIES symbols in chunks until Schwab refuses or a ceiling is reached, then
does the same for CHART_EQUITY. It records each response and counts which symbols actually delivered data.

Run ONLY while the book recorder is stopped (otherwise the two logins close each other), outside market hours.
Read-only market data; no order or account endpoints. Writes out/stream_symbol_limits.json.
Usage: PYTHONPATH=. .venv/bin/python research/live_feed_sip_vs_schwab_2026-12-14/02_stream_symbol_limits.py
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out" / "stream_symbol_limits.json"
ET = ZoneInfo("America/New_York")
OPTIONS_TODAY = REPO / "Data" / "stream_recordings" / "schwab" / datetime.now(ET).strftime("%Y-%m-%d") / "LEVELONE_OPTIONS.jsonl"
CHUNK = 250
OPTIONS_IN_PRODUCTION = 2848
CEILING = 6000          # stop adding past this many equities per service
LISTEN_SECONDS = 25


def option_symbols_streamed_today(n_lines: int = 6000) -> list[str]:
    tail = subprocess.run(["tail", "-n", str(n_lines), str(OPTIONS_TODAY)], capture_output=True, text=True,
                          check=True).stdout.splitlines()
    keys: dict[str, None] = {}
    for line in tail:
        for c in json.loads(line).get("content", []):
            if c.get("key"):
                keys[c["key"]] = None
    return list(keys)


def equity_candidates() -> list[str]:
    """Live 1d cache names, plain tickers only, with the recorder's own 16 removed."""
    from scripts.stream_recorder.schwab_book_recorder import DEFAULT_EQUITIES

    names = sorted(p.stem for p in (REPO / "Data" / "shared" / "bars" / "1d").glob("*.parquet"))
    own = set(DEFAULT_EQUITIES)
    return [n for n in names if n.isalpha() and n.isupper() and n not in own]


async def probe() -> dict:
    from core.API.Schwab_API.schwab_client import SchwabClient
    from schwab.streaming import StreamClient, UnexpectedResponse
    from scripts.stream_recorder.futures import FUTURES_ROOTS, MARKET_INDICES
    from scripts.stream_recorder.schwab_book_recorder import DEFAULT_EQUITIES, OPTION_FIELDS

    seen: dict[str, set] = defaultdict(set)
    sc = SchwabClient()
    stream = StreamClient(sc.client, account_id=sc.get_stream_account_id())
    # websockets' default 1 MiB message cap closed the socket (1009) on the snapshot after ~2,300 symbols in the
    # previous run; that is our client's limit, not Schwab's
    await stream.login(websocket_connect_args={"max_size": 64 * 2 ** 20})

    def handler(service):
        def on(msg):
            for c in msg.get("content", []):
                if c.get("key"):
                    seen[service].add(c["key"])
        return on

    stream.add_nasdaq_book_handler(handler("NASDAQ_BOOK"))
    stream.add_nyse_book_handler(handler("NYSE_BOOK"))
    stream.add_level_one_equity_handler(handler("LEVELONE_EQUITIES"))
    stream.add_level_one_futures_handler(handler("LEVELONE_FUTURES"))
    stream.add_level_one_option_handler(handler("LEVELONE_OPTIONS"))
    stream.add_chart_equity_handler(handler("CHART_EQUITY"))

    res: dict = {"started_et": datetime.now(ET).isoformat(), "production_load": {}, "steps": []}
    eq, idx = list(DEFAULT_EQUITIES), list(MARKET_INDICES)
    await stream.nasdaq_book_subs(eq)
    await stream.nyse_book_subs(eq)
    await stream.level_one_equity_subs([*eq, *idx])
    await stream.level_one_futures_subs(list(FUTURES_ROOTS))
    # the recorder streamed 2,848 contracts at its last refresh (status file); the tail of the day holds more
    # because contracts were swapped during the day, so take the same count, under the 3,000 cap
    opts = option_symbols_streamed_today()[:OPTIONS_IN_PRODUCTION]
    fields = [getattr(StreamClient.LevelOneOptionFields, n) for n in OPTION_FIELDS]
    n_opt, opt_error = 0, None
    for i in range(0, len(opts), CHUNK):
        try:
            if i == 0:
                await stream.level_one_option_subs(opts[i:i + CHUNK], fields=fields)
            else:
                await stream.level_one_option_add(opts[i:i + CHUNK], fields=fields)
            n_opt += len(opts[i:i + CHUNK])
        except Exception as exc:
            opt_error = f"{type(exc).__name__}: {exc}"
            break
    print("options subscribed", n_opt, opt_error, flush=True)
    res["production_load"] = {"books": len(eq), "level_one_equities": len(eq) + len(idx),
                              "futures_roots": len(FUTURES_ROOTS), "options_subscribed": n_opt,
                              "options_error": opt_error}

    # only what a live minute builder needs: price, quote, cumulative volume and their times
    eq_fields = [getattr(StreamClient.LevelOneEquityFields, n) for n in
                 ("SYMBOL", "BID_PRICE", "ASK_PRICE", "LAST_PRICE", "BID_SIZE", "ASK_SIZE", "TOTAL_VOLUME",
                  "LAST_SIZE", "QUOTE_TIME_MILLIS", "TRADE_TIME_MILLIS")]
    cands = equity_candidates()
    res["candidates"] = len(cands)
    for service, add in (("LEVELONE_EQUITIES", stream.level_one_equity_add),
                         ("CHART_EQUITY", None)):
        total = len(eq) + len(idx) if service == "LEVELONE_EQUITIES" else 0
        for i in range(0, min(len(cands), CEILING), CHUNK):
            chunk = cands[i:i + CHUNK]
            t0 = time.monotonic()
            try:
                if service == "CHART_EQUITY":
                    await (stream.chart_equity_subs(chunk) if i == 0 else stream.chart_equity_add(chunk))
                else:
                    await add(chunk, fields=eq_fields)
                total += len(chunk)
                res["steps"].append({"service": service, "requested_total": total, "ok": True,
                                     "seconds": round(time.monotonic() - t0, 2)})
                print(res["steps"][-1], flush=True)
            except UnexpectedResponse as exc:   # reply out of order (no code): Schwab took or refused it; go on
                total += len(chunk)
                res["steps"].append({"service": service, "requested_total": total, "ok": None,
                                     "error": f"{type(exc).__name__}: {exc}"[:400]})
                print(res["steps"][-1], flush=True)
                continue
            except Exception as exc:
                res["steps"].append({"service": service, "requested_total": total + len(chunk), "ok": False,
                                     "error": f"{type(exc).__name__}: {exc}"[:400]})
                print(res["steps"][-1], flush=True)
                break
    t_end = time.monotonic() + LISTEN_SECONDS
    while time.monotonic() < t_end:
        try:
            await asyncio.wait_for(stream.handle_message(), timeout=2)
        except asyncio.TimeoutError:
            pass
        except UnexpectedResponse as exc:   # a late "... command succeeded" reply, as in the recorder
            res.setdefault("late_responses", []).append(str(exc)[:200])
    res["symbols_with_data"] = {k: len(v) for k, v in seen.items()}
    res["finished_et"] = datetime.now(ET).isoformat()
    try:
        await stream.logout()
    except Exception as exc:
        res["logout_error"] = f"{type(exc).__name__}: {exc}"
    return res


def main() -> None:
    pid_file = Path("/tmp/cynolycus_schwab_book_recorder.pid")
    if pid_file.exists():
        pid = pid_file.read_text().strip()
        if Path(f"/proc/{pid}").exists():
            raise SystemExit(f"book recorder is running (pid {pid}); stop it first or the logins close each other")
    res = asyncio.run(probe())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}, indent=1))
    for s in res["steps"]:
        if not s["ok"] or s["requested_total"] % 1000 < CHUNK:
            print(s)


if __name__ == "__main__":
    main()
