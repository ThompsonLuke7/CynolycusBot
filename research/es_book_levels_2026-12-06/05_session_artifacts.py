"""Per-session ES products from the MBO rebuild (derived data; raw DBN files are never modified).

For each session with an MBO file, writes Data/research/es_book_levels/es_sessions/{day}/:
  marks.parquet          mark (UTC ns, every minute 09:30..16:00 ET), bb, ba, mid
  book.parquet           mark, side (B/A), price, size: every level within ±60 points of mid at each mark
  bars.parquet           bar_end (UTC ns), open, high, low, close, volume: 1-minute ES bars from trades, 09:30-16:00
                         (close = last trade; a minute without trades carries the previous close, flagged no_trade)
  aggr_volume.parquet    bar_end, price, side (B = buyer-initiated, A = seller-initiated), size: regular session
  session.json           rebuild stats (01_pilot_checks.rebuild), overnight high/low [00:00 UTC, 09:30 ET), contract
Existing sessions are skipped.

    .venv/bin/python research/es_book_levels_2026-12-06/05_session_artifacts.py
"""
from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pilot01", HERE / "01_pilot_checks.py")
p01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p01)

OUT = p01.ROOT / "Data" / "research" / "es_book_levels" / "es_sessions"
MANIFEST = p01.ROOT / "Data" / "research" / "databento" / "manifest.jsonl"


def build(day: date) -> dict:
    out = OUT / day.isoformat()
    marks = p01.minute_marks(day)
    trades: list = []
    stats, snaps = p01.rebuild(p01.MBO_DIR / f"{day.isoformat()}.dbn.zst", marks, trades=trades)
    if stats["marks_missed"]:
        raise RuntimeError(f"{day}: {stats['marks_missed']} minute marks missed")
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: s[k] for k in ("mark", "bb", "ba", "mid")} for s in snaps]).to_parquet(tmp / "marks.parquet", index=False)
    pd.DataFrame([(s["mark"], side, p, sz) for s in snaps for side, p, sz in s["levels"]],
                 columns=["mark", "side", "price", "size"]).to_parquet(tmp / "book.parquet", index=False)

    t = pd.DataFrame(trades, columns=["ts", "price", "size", "side"])
    t["price"] = t["price"] / p01.SCALE
    t["side"] = t["side"].map(lambda b: b.decode())
    on = t[t.ts < marks[0]]
    rth = t[(t.ts >= marks[0]) & (t.ts < marks[-1])].copy()
    rth["bar_end"] = marks[np.searchsorted(marks, rth.ts.to_numpy(), side="right")]
    g = rth.groupby("bar_end")["price"]
    bars = pd.DataFrame({"open": g.first(), "high": g.max(), "low": g.min(), "close": g.last(),
                         "volume": rth.groupby("bar_end")["size"].sum()}).reindex(marks[1:])
    bars["no_trade"] = bars["close"].isna()
    bars["close"] = bars["close"].ffill()
    for c in ("open", "high", "low"):
        bars[c] = bars[c].fillna(bars["close"])
    bars["volume"] = bars["volume"].fillna(0).astype(int)
    bars.index.name = "bar_end"
    bars.reset_index().to_parquet(tmp / "bars.parquet", index=False)
    (rth.groupby(["bar_end", "price", "side"])["size"].sum().reset_index()
     .to_parquet(tmp / "aggr_volume.parquet", index=False))

    contract = next((json.loads(l)["contract"] for l in MANIFEST.read_text().splitlines()
                     if json.loads(l)["session"] == day.isoformat() and json.loads(l)["schema"] == "mbo"), None)
    info = {"session": day.isoformat(), "contract": contract, "onh": float(on.price.max()), "onl": float(on.price.min()),
            "rth_bars_without_trade": int(bars["no_trade"].sum()), **{k: v for k, v in stats.items() if k != "first_records"}}
    (tmp / "session.json").write_text(json.dumps(info, indent=1, default=str))
    tmp.rename(out)
    return info


def main() -> None:
    days = [date.fromisoformat(x) for x in (HERE / "level_days.txt").read_text().split()]
    for d in days:
        if (OUT / d.isoformat()).exists() or not (p01.MBO_DIR / f"{d.isoformat()}.dbn.zst").exists():
            continue
        info = build(d)
        print(f"{d} {info['contract']} bars without trade {info['rth_bars_without_trade']} "
              f"unknown cancels {info['cancel_unknown']} ONH {info['onh']} ONL {info['onl']}", flush=True)


if __name__ == "__main__":
    main()
