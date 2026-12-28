"""How much of the real option tape the Schwab LEVELONE_OPTIONS recording caught, for one session (read-only).

Run after the close; Alpaca's tape is complete about 15 minutes after the last trade. The reference tape runs
07:30-16:30 ET, so it includes the early-morning (07:30-09:25) and after-hours (16:00-16:15) option sessions of the
designated underliers; the stream's cumulative volume counts those trades too. For each underlying:

* volume: the stream's final cumulative volume vs Alpaca's summed prints, per contract;
* events: the share of tape volume that shows up as live flow events (baselines and gaps lose some);
* big prints: the session's top-1% prints by premium; a print is caught when the first live event in the
  same contract whose exchange trade time (Schwab TRADE_TIME_MILLIS) is at or after the print's is at least
  as large; "exact" when that event is a single trade of the same size. Matching is on exchange time, not
  local receive time: the WSL clock runs up to ~1 s off exchange time (2026-12-07: receive minus trade time
  p10 -1.1 s, p50 +0.1 s), and an earlier receive-time window (0-10 s) reported MU/NVDA/QQQ at 44/58/67% caught
  when the first event after the print held it 91/95/98% of the time;
* delay: event receive time minus the print's trade time, for caught prints (includes that clock offset).

Side (ask/bid) is not checked here: Alpaca has no historical option quotes on our plan. The research
check in research/options_flow_unusual_2026-12-08 compares the reader's side with the recorded quote in
force at each print's own time.

    .venv/bin/python -m scripts.stream_recorder.check_option_stream --day 2026-12-07 [--symbols QQQ,NVDA,AMD]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, time
from pathlib import Path

import numpy as np

from UI.amethyst_live_flow import ET, RECORDINGS, LiveOptionFlow

CANCEL_CODES = set("ACEG")
TAPE_START, TAPE_END = time(7, 30), time(16, 30)  # early-morning option session to past the after-hours close


def alpaca_prints(client, symbols: list[str], day: date) -> dict[str, list[tuple[int, float, int]]]:
    """OCC symbol -> [(trade ms, price, size)] for the session, cancels removed."""
    start = datetime.combine(day, TAPE_START, tzinfo=ET)
    out: dict[str, list] = defaultdict(list)
    for i in range(0, len(symbols), 100):
        token = None
        while True:
            response = client._request("GET", f"{client._data_base}/v1beta1/options/trades", params={
                "symbols": ",".join(symbols[i:i + 100]), "start": start.isoformat(),
                "end": datetime.combine(day, TAPE_END, tzinfo=ET).isoformat(), "limit": 10000, "page_token": token})
            for name, trades in (response.get("trades") or {}).items():
                for t in trades:
                    if t["c"] not in CANCEL_CODES:
                        ms = int(np.datetime64(t["t"].rstrip("Z"), "ms").astype(np.int64))
                        out[name].append((ms, float(t["p"]), int(t["s"])))
            token = response.get("next_page_token")
            if not token:
                break
    return out


def check(flow: LiveOptionFlow, prints: dict[str, list], symbol: str) -> dict:
    under = flow._under[symbol]
    cols = under.columns()
    occ = {s: s.replace(" ", "") for s, *_ in under.contracts}
    final = {occ[s]: st["vol"] for s, st in flow._state.items() if st["under"] == symbol and st["vol"] is not None}
    tape_vol = {k: sum(p[2] for p in v) for k, v in prints.items() if k in final}
    ratios = [final[k] / v for k, v in tape_vol.items() if v >= 500]
    event_contracts = float(sum(row[0] + row[1] for row in under.minutes.values()))
    premiums = np.array([p * s * 100 for v in prints.values() for _, p, s in v])
    top1 = float(np.percentile(premiums, 99)) if len(premiums) else float("inf")
    by_contract = defaultdict(list)
    for j, cid in enumerate(cols["contract"].astype(int)):
        by_contract[occ[under.contracts[cid][0]]].append(j)
    caught = exact = total = 0
    delays = []
    for name, trades in prints.items():
        rows = sorted(by_contract.get(name, []), key=lambda h: cols["trade_ms"][h])
        times = cols["trade_ms"][rows] if rows else np.array([])
        for ms, price, size in trades:
            if price * size * 100 < top1:
                continue
            total += 1
            k = int(np.searchsorted(times, ms - 5))  # 5 ms slack for timestamp rounding
            if k < len(rows) and cols["size"][rows[k]] >= size:
                j = rows[k]
                caught += 1
                exact += bool(cols["single"][j]) and cols["size"][j] == size
                delays.append((cols["recv_ms"][j] - ms) / 1000)
    return {
        "symbol": symbol, "contracts": len(final),
        "volume_ratio_median": float(np.median(ratios)) if ratios else None,
        "volume_ratio_min": float(min(ratios)) if ratios else None,
        "event_share_of_tape": event_contracts / max(1, sum(tape_vol.values())),
        "top1_from": top1, "big_prints": total, "caught": caught / total if total else None,
        "exact": exact / total if total else None,
        "delay_median_s": float(np.median(delays)) if delays else None,
        "delay_p90_s": float(np.percentile(delays, 90)) if delays else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--day", required=True, type=date.fromisoformat)
    ap.add_argument("--symbols", default="QQQ,NVDA,AMD")
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    args = ap.parse_args()
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

    end = datetime.combine(args.day, time(23, 59), tzinfo=ET)
    flow = LiveOptionFlow(root=args.root, status_path=args.root / "_none.json", clock=lambda: end)
    while not flow.query(symbol="SPY")["status"]["caught_up"]:
        pass
    client = AlpacaOptionsClient(env_file=".env", timeout_sec=30)
    for symbol in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        if symbol not in flow._under:
            print(f"{symbol}: not in the recording")
            continue
        names = [s.replace(" ", "") for s, *_ in flow._under[symbol].contracts]
        result = check(flow, alpaca_prints(client, names, args.day), symbol)
        print(" ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in result.items()))


if __name__ == "__main__":
    main()
