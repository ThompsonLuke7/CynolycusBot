"""Inputs for the level noise-filter study (raw Alpaca SIP, cached, never overwritten).

    Data/research/level_noise/premarket/{day}.parquet   SPY 1-minute bars 04:00-09:30 ET (premarket high/low)
    Data/research/level_noise/regular/{day}.parquet     SPY 1-minute bars 09:30-16:00 ET (only days not already in
                                                        Data/research/es_book_levels/minute_bars, e.g. 2026-12-08)
    Data/research/level_noise/spy_daily_raw.parquet     SPY daily bars 2021-12..today (PDH/PDL/PDC, ATR14)
Days: the 62 ES-study level days (all have live ladders) plus 2026-12-08 (today's chart review).

    .venv/bin/python research/level_noise_2026-12-08/01_fetch_inputs.py
"""
from __future__ import annotations

import importlib.util
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("f04", REPO / "research/es_book_levels_2026-12-06/04_fetch_inputs.py")
f04 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f04)
ET = ZoneInfo("America/New_York")
OUT = REPO / "Data" / "research" / "level_noise"
DAYS = sorted({date.fromisoformat(d) for d in (REPO / "research/es_book_levels_2026-12-06/level_days.txt").read_text().split()}
              | {date(2026, 12, 8)})


def save(df, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(path)


def main() -> None:
    c = f04.Client()
    for sub in ("premarket", "regular"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    daily = OUT / "spy_daily_raw.parquet"
    if not daily.exists():
        save(c.bars(["SPY"], "1Day", datetime(2021, 12, 1, tzinfo=ET), datetime.now(ET) - timedelta(minutes=20)), daily)  # SIP refuses the last 15 min
    for d in DAYS:
        p = OUT / "premarket" / f"{d}.parquet"
        if not p.exists():
            df = c.bars(["SPY"], "1Min", datetime.combine(d, time(4, 0), ET), datetime.combine(d, time(9, 30), ET))
            save(df[df.ts < datetime.combine(d, time(9, 30), ET)], p)
        if not (REPO / "Data/research/es_book_levels/minute_bars" / f"{d}.parquet").exists():
            p = OUT / "regular" / f"{d}.parquet"
            if not p.exists():
                df = c.bars(["SPY"], "1Min", datetime.combine(d, time(9, 30), ET), datetime.combine(d, time(16, 0), ET))
                save(df[df.ts < datetime.combine(d, time(16, 0), ET)], p)
    print(f"{len(DAYS)} days; premarket files {len(list((OUT / 'premarket').glob('*.parquet')))}; "
          f"regular extra {[x.stem for x in (OUT / 'regular').glob('*.parquet')]}")


if __name__ == "__main__":
    main()
