"""How SPY traded on five war/strike headline days (pre-retrain audit 2026-12-14, the user's Iran example).

Dates and news timing are from public reporting (README, Sources). Prices: Alpaca SIP daily bars,
Data/research/bars_1d_sip_adj/SPY.parquet (adjusted; returns only, no price levels quoted). Read-only.
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EVENTS = {  # session: what broke, and when (ET)
    "2020-01-03": "US strike kills Soleimani (news overnight)",
    "2022-02-24": "Russia invades Ukraine (news overnight)",
    "2024-10-01": "Iran fires ~180-200 missiles at Israel (during the session)",
    "2025-06-13": "Israel strikes Iran (news overnight)",
    "2025-06-23": "First session after US strikes on Iran; Iran fires at Al Udeid (during the session)",
}
d = pd.read_parquet(REPO / "Data/research/bars_1d_sip_adj/SPY.parquet")
d["session"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
d = d.set_index("session").sort_index()
prev_close = d["close"].shift(1)
tr = pd.concat([d["high"] - d["low"], (d["high"] - prev_close).abs(), (d["low"] - prev_close).abs()], axis=1).max(1)
atr20 = tr.rolling(20).mean().shift(1)                       # known before the session
rows = []
for s, what in EVENTS.items():
    i = d.index.get_loc(s)
    r = d.iloc[i]
    pc = prev_close.iloc[i]
    rows.append({"session": s, "event": what,
                 "gap_%": 100 * (r["open"] / pc - 1),
                 "open_to_low_%": 100 * (r["low"] / r["open"] - 1),
                 "open_to_close_%": 100 * (r["close"] / r["open"] - 1),
                 "day_%": 100 * (r["close"] / pc - 1),
                 "next_5_sessions_%": 100 * (d["close"].iloc[i + 5] / r["close"] - 1),
                 "range_vs_20d_avg": tr.iloc[i] / atr20.iloc[i]})
out = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(out.round(2).to_string(index=False))
out.round(3).to_csv(Path(__file__).parent / "outputs" / "war_headline_days.csv", index=False)
