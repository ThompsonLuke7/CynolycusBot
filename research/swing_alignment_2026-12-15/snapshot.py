"""Sensitivity of the already published single-date description to missing classifications."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "swing_capture_2026-12-15"))
from trace import ET, ROOT, MODULES, watch_comparison

s = pd.read_csv("Data/shared/universe/snapshots/shared_universe_20261125T033915Z.csv.gz")
s = s[s.is_eligible & (s.px_as_of == "2026-11-24")]
watch = s[s.asset_type != "etf"].nlargest(250, "avg_dollar_volume_20d")
print(s.asset_type.value_counts(dropna=False), watch.asset_type.isna().sum())
picks = {}
for mod in [MODULES[0], MODULES[2]]:
    for f in (ROOT / "decision_state" / mod / "2026-11-25").glob("*.parquet"):
        d = pd.read_parquet(f, columns=["decision_ts", "ticker", "rank", "selected"])
        if d.decision_ts.iloc[0].tz_convert(ET).hour == 14:
            w = d[d.ticker.isin(watch.ticker)]
            assert len(w) == 250 and mod not in picks
            picks[mod] = d[d.selected]
            picks[mod + "_watch"] = w.nsmallest(10, "rank")
            print(mod, w["rank"].rank()[w.ticker == "AMD"].iloc[0])
assert len(picks) == 4
watch_comparison(watch, picks)
