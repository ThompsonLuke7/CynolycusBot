"""SPY premarket 1-minute SIP bars (04:00-09:30 ET) for the 815 history sessions (premarket high/low levels).

Same client and layout as research/level_noise_2026-12-08/01_fetch_inputs.py:
Data/research/level_noise/premarket/{day}.parquet (raw, never overwritten).

    .venv/bin/python research/level_scope_2026-12-09/00_fetch_premarket.py
"""
from __future__ import annotations

import importlib.util
from datetime import date, datetime, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("fi", REPO / "research/level_noise_2026-12-08/01_fetch_inputs.py")
fi = importlib.util.module_from_spec(_s)
_s.loader.exec_module(fi)


def main() -> None:
    days = [date.fromisoformat(d) for d in (REPO / "research/options_levels_2026-12-08/history_days.txt").read_text().split()]
    c = fi.f04.Client()
    out = fi.OUT / "premarket"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in days:
        p = out / f"{d}.parquet"
        if p.exists():
            continue
        df = c.bars(["SPY"], "1Min", datetime.combine(d, time(4, 0), fi.ET), datetime.combine(d, time(9, 30), fi.ET))
        fi.save(df[df.ts < datetime.combine(d, time(9, 30), fi.ET)], p)
        n += 1
        if n % 100 == 0:
            print(f"  {n} fetched", flush=True)
    print(f"done: {n} new, {len(list(out.glob('*.parquet')))} premarket files")


if __name__ == "__main__":
    main()
