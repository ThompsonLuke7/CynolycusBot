"""Diagnostic for README section 2: rebuilt ES best bid/ask vs Schwab /ES at every second of 2026-12-03 regular
session, with the Schwab clock shifted -3..+3 s (best fit +0.5 s: exact 66%, mid within one tick 95%).

    .venv/bin/python research/es_book_levels_2026-12-06/02b_schwab_alignment.py
"""
import importlib.util, numpy as np, pandas as pd
from datetime import date
from pathlib import Path
spec = importlib.util.spec_from_file_location("p", str(Path(__file__).resolve().parent / "01_pilot_checks.py"))
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
day = date(2026, 12, 3)
m = p.minute_marks(day)
secs = np.arange(m[0], m[-1] + 1, 1_000_000_000, dtype=np.int64)
p._snapshot = lambda book, mark, ts: {"mark": mark, "bb": max(book[b"B"]) / p.SCALE, "ba": min(book[b"A"]) / p.SCALE, "levels": []}
_, snaps = p.rebuild(p.MBO_DIR / "2026-12-03.dbn.zst", secs)
es = pd.DataFrame(snaps).set_index("mark")
for shift_ms in (-3000, -2000, -1000, -500, 0, 500, 1000, 2000, 3000):
    sw = p.schwab_l1(day, "LEVELONE_FUTURES", "/ES", secs + shift_ms * 1_000_000)
    sw["mark"] = secs
    j = es.join(sw.set_index("mark"), how="inner").dropna()
    exact = ((j.bb == j.bid) & (j.ba == j.ask)).mean()
    d = ((j.bb + j.ba) / 2 - (j.bid + j.ask) / 2).abs() / p.TICK
    print(f"schwab shifted {shift_ms:+5d} ms: exact {100*exact:5.1f}%  mid<=1 tick {100*(d<=1).mean():5.1f}%  p99 {d.quantile(.99):.1f} ticks  n={len(j)}")
sw = p.schwab_l1(day, "LEVELONE_FUTURES", "/ES", secs); sw["mark"] = secs
j = es.join(sw.set_index("mark"), how="inner").dropna()
j["d"] = ((j.bb + j.ba) / 2 - (j.bid + j.ask) / 2).abs() / p.TICK
big = j[j.d > 4]
print("seconds with >4 tick gap:", len(big), "at ET:", pd.to_datetime(big.index, utc=True).tz_convert("America/New_York").strftime("%H:%M:%S").tolist()[:12])
