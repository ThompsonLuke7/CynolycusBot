"""Exploratory: do alerts reach +50% / +100% (peak trade print after the fill) more often than a
random entry minute in the same contract on the same day? Free-channel clock, last 2 months.

Alert: peak = max bar high after the follower's fill through the R2 exit, over the fill VWAP.
Control: every minute 09:35-15:45 ET on the alert day with a print; entry = that bar's VWAP,
peak = max high of later bars through the same R2 exit. Per idea, control share = mean over minutes.
t-statistic on per-day mean differences (alert minus control). Rule chosen after the 12-19 recent cut
was seen (to answer "it worked on the chart"), so exploratory, not certified.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BARS = HERE.parent / "telegram_callouts_2026-12-02" / "raw" / "option_bars"
ET = "America/New_York"


def main() -> None:
    s = pd.read_json(HERE / "run_04_seen" / "ideas_settled.jsonl", lines=True, convert_dates=False)
    s["day"] = pd.to_datetime(s.day).dt.date.astype(str)
    s = s[(s.day >= "2026-10-19") & s.fill_mid.notna() & s.r2_exit_t.notna()]
    rows = []
    for r in s.itertuples():
        b = pd.DataFrame(json.loads((BARS / f"{r.symbol}.json").read_text()))
        b["t"] = pd.to_datetime(b.t, utc=True)
        b = b[b.t <= pd.Timestamp(r.r2_exit_t)].reset_index(drop=True)
        et = b.t.dt.tz_convert(ET)
        later_max = b.h[::-1].cummax()[::-1].shift(-1)  # best high strictly after each bar
        ok = (et.dt.strftime("%Y-%m-%d") == r.day) & (et.dt.strftime("%H:%M") >= "09:35") & \
             (et.dt.strftime("%H:%M") <= "15:45") & later_max.notna()
        ctrl = later_max[ok] / b.vw[ok] - 1
        if len(ctrl) < 5:
            continue
        rows.append({"day": r.day, "a50": r.mfe >= 0.5, "a100": r.mfe >= 1.0,
                     "c50": float((ctrl >= 0.5).mean()), "c100": float((ctrl >= 1.0).mean())})
    d = pd.DataFrame(rows)
    out = {"ideas": len(d)}
    for k in ["50", "100"]:
        diff = (d[f"a{k}"].astype(float) - d[f"c{k}"]).groupby(d.day).mean()
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        out[f"peak>={k}%"] = {"alert": float(d[f"a{k}"].mean()), "random_entry": float(d[f"c{k}"].mean()),
                              "diff": float(diff.mean()), "t": float(diff.mean() / se), "mde": float(2.8 * se)}
    (HERE / "recent_peak_control.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
