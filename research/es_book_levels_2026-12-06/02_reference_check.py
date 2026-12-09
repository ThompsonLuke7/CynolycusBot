"""Exact reference check of the MBO book rebuild against Databento's own derived schemas (same CME feed).

C2b  bbo-1s, 2026-09-14 09:30-16:00 ET: rebuilt best bid/ask prices and sizes at each one-second record.
C2c  mbp-10, 2026-09-14 11:00-11:10 ET: rebuilt top 10 levels per side (prices and sizes) at every book event.
Reference slices are fetched once (billed: $0.03 + $0.05 quoted by get_cost on 2026-12-06) and kept as raw files:
    Data/research/databento/GLBX.MDP3/{bbo-1s|mbp-10}/ES.v.0/2026-09-14_{window}.dbn.zst
Sampling: a reference record stamped ts_recv = T is compared with the rebuilt book after every MBO record with
ts_recv <= T (mark T + 1 ns); where several reference records share T, the last one is used.

    .venv/bin/python research/es_book_levels_2026-12-06/02_reference_check.py
"""
from __future__ import annotations

import heapq
import importlib.util
import json
import sys
from datetime import date, datetime, time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.research_data.fetch_databento import load_key  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot01", HERE / "01_pilot_checks.py")
p01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p01)

DAY = date(2026, 9, 14)
REF = ROOT / "Data" / "research" / "databento" / "GLBX.MDP3"
SLICES = {"bbo-1s": (time(9, 30), time(16, 0)), "mbp-10": (time(11, 0), time(11, 10))}


def fetch_slice(schema: str) -> Path:
    t0, t1 = SLICES[schema]
    path = REF / schema / "ES.v.0" / f"{DAY.isoformat()}_{t0:%H%M}-{t1:%H%M}.dbn.zst"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.unlink(missing_ok=True)
        db.Historical(load_key()).timeseries.get_range(
            dataset="GLBX.MDP3", symbols=["ES.v.0"], stype_in="continuous", schema=schema,
            start=datetime.combine(DAY, t0, p01.ET), end=datetime.combine(DAY, t1, p01.ET), path=part)
        part.rename(path)
    return path


def top_n(n: int):
    def snap(book, mark, ts):
        b = heapq.nlargest(n, book[b"B"].items())
        a = heapq.nsmallest(n, book[b"A"].items())
        return {"mark": mark, "bid": [(px / p01.SCALE, sz) for px, sz in b], "ask": [(px / p01.SCALE, sz) for px, sz in a]}
    return snap


def compare(ref: pd.DataFrame, n: int) -> dict:
    ref = ref.groupby("ts_recv").tail(1)
    marks = ref["ts_recv"].to_numpy(np.int64) + 1
    _, snaps = p01.rebuild(p01.MBO_DIR / f"{DAY.isoformat()}.dbn.zst", marks, snap=top_n(n))
    got = {s["mark"]: s for s in snaps}
    px_ok = sz_ok = total = 0
    for row in ref.itertuples(index=False):
        s = got.get(int(row.ts_recv) + 1)
        if s is None:
            continue
        for side in ("bid", "ask"):
            for k in range(n):
                rpx, rsz = getattr(row, f"{side}_px_{k:02d}"), getattr(row, f"{side}_sz_{k:02d}")
                if not np.isfinite(rpx) or rsz == 0:
                    continue
                mpx, msz = s[side][k] if k < len(s[side]) else (np.nan, 0)
                total += 1
                px_ok += mpx == rpx
                sz_ok += (mpx == rpx) and (msz == rsz)
    return {"reference_records": len(ref), "compared_marks": len(got), "level_slots": total,
            "price_match_pct": round(100 * px_ok / max(1, total), 3),
            "price_and_size_match_pct": round(100 * sz_ok / max(1, total), 3)}


def main() -> None:
    out = {}
    for schema, n in (("bbo-1s", 1), ("mbp-10", 10)):
        ref = db.DBNStore.from_file(fetch_slice(schema)).to_df(pretty_ts=False).reset_index()
        out[schema] = compare(ref, n)
        print(schema, out[schema])
        if schema == "mbp-10":  # the book is valid only at F_LAST; other records are mid-event states
            flags = ref["flags"].map(int)
            out["mbp-10_F_LAST_only"] = compare(ref[(flags & p01.F_LAST) > 0], n)
            print("mbp-10_F_LAST_only", out["mbp-10_F_LAST_only"])
    (p01.OUT / "reference_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
