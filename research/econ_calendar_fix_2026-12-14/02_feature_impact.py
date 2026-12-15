"""How much the corrected NFP/CPI dates move the eight macro-calendar features, per session.

Runs the production feature function (build_meta_ranker_matrix._join_economic_features) on every
NYSE session 2016-01-04 .. 2026-12-11 (SPY SIP daily bars) twice: with the calendar as it was before
the fix (raw/economic_calendar_before_fix_20261214.parquet) and with the rebuilt one. Also counts the
sessions whose next event is a release that a federal shutdown moved (the bounded look-ahead noted in
signals/events/economic_calendar.py).

    PYTHONPATH=. .venv/bin/python research/econ_calendar_fix_2026-12-14/02_feature_impact.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import signals.meta_context.build_meta_ranker_matrix as B

HERE = Path(__file__).resolve().parent
OLD = HERE / "raw" / "economic_calendar_before_fix_20261214.parquet"
NEW = B.ECONOMIC_CALENDAR_CANDIDATES[0]
SESSIONS = Path("Data/research/regime_bars/alpaca_sip_split/SPY.parquet")
FEATURES = ["days_to_macro_event", "days_since_macro_event", "days_to_high_impact_macro",
            "days_since_high_impact_macro", "macro_event_today_count", "macro_high_impact_today_count",
            "macro_event_next_3d_count", "macro_high_impact_next_3d_count"]
# Releases that came out later than their usual slot (2025: the appropriations lapse BLS names; Feb 2026: cause not checked).
MOVED = {"2025-10-24": "CPI Sep-2025", "2025-11-20": "NFP Sep-2025", "2025-12-16": "NFP Nov-2025",
         "2025-12-18": "CPI Nov-2025", "2026-02-11": "NFP Jan-2026", "2026-02-13": "CPI Jan-2026 (not checked whether moved)"}


def features(calendar: Path, spine: pd.DataFrame) -> pd.DataFrame:
    events = B.economic_events_from_calendar(pd.read_parquet(calendar))
    orig = B._load_economic_events
    B._load_economic_events = lambda: (events, str(calendar))
    try:
        out, _ = B._join_economic_features(spine.copy())
    finally:
        B._load_economic_events = orig
    return out.set_index("date")[FEATURES]


def main() -> None:
    ts = pd.to_datetime(pd.read_parquet(SESSIONS, columns=["timestamp"])["timestamp"], utc=True)
    dates = ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    spine = pd.DataFrame({"date": dates.drop_duplicates().sort_values().values})
    old, new = features(OLD, spine), features(NEW, spine)
    diff = ~((old == new) | (old.isna() & new.isna()))
    any_diff = diff.any(axis=1)
    by_year = any_diff.groupby(any_diff.index.year).mean().round(3)
    per_feature = diff.mean().round(3)

    cal = pd.read_parquet(NEW)
    nxt = pd.merge_asof(spine, cal[["date"]].drop_duplicates().rename(columns={"date": "next"}).sort_values("next"),
                        left_on="date", right_on="next", direction="forward")
    moved = nxt[nxt["next"].isin(pd.to_datetime(list(MOVED)))]
    report = {
        "sessions": int(len(spine)), "range": [str(spine["date"].min().date()), str(spine["date"].max().date())],
        "share_sessions_any_feature_changed": round(float(any_diff.mean()), 3),
        "share_changed_by_year": {int(k): float(v) for k, v in by_year.items()},
        "share_changed_by_feature": {k: float(v) for k, v in per_feature.items()},
        "mean_abs_change_days_to_high_impact_where_changed": round(float(
            (old["days_to_high_impact_macro"] - new["days_to_high_impact_macro"]).abs()[diff["days_to_high_impact_macro"]].mean()), 2),
        "sessions_whose_next_event_is_a_moved_release": {
            MOVED[d.strftime("%Y-%m-%d")]: [str(g["date"].min().date()), str(g["date"].max().date()), int(len(g))]
            for d, g in moved.groupby("next")},
    }
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "feature_impact.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
