"""Alignment audit: each drift class fires on the defect it was written for, and not on
features that legitimately sit still (calendar fields, one-value-per-session context)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.alignment_audit import drift_flags, profile_frame

pytestmark = pytest.mark.safe

TICKERS = [f"T{i:02d}" for i in range(30)]


def _training(n_sessions: int = 260, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-02", periods=n_sessions)
    rows = []
    for d in days:
        ts = pd.Timestamp(d.date()).tz_localize("America/New_York") + pd.Timedelta(hours=14)
        vix = rng.normal()
        for i, t in enumerate(TICKERS):
            rows.append({"timestamp": ts.tz_convert("UTC"), "ticker": t,
                         "ret": rng.normal(0, 0.02),             # cross-sectional, daily
                         "cap_bucket": i % 4,                    # static per name, varies across names
                         "days_to_earn": float(rng.integers(0, 60)),
                         "month": float(d.month),               # calendar: unchanged most days
                         "vix_z": vix})                          # one value per session
    return pd.DataFrame(rows)


def _live(day: str, *, seed: int, **overrides) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bar = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=14)
    out = pd.DataFrame({"bar_ts": bar.tz_convert("UTC"), "ticker": TICKERS,
                        "f__ret": rng.normal(0, 0.02, len(TICKERS)),
                        "f__cap_bucket": [i % 4 for i in range(len(TICKERS))],
                        "f__days_to_earn": rng.integers(0, 60, len(TICKERS)).astype(float),
                        "f__month": float(pd.Timestamp(day).month),
                        "f__vix_z": float(rng.normal())})
    for k, v in overrides.items():
        out[f"f__{k}"] = v
    return out


@pytest.fixture(scope="module")
def profile():
    tr = _training()
    feats = ["ret", "cap_bucket", "days_to_earn", "month", "vix_z"]
    return {"features": profile_frame(tr, feats, ts="timestamp", ticker="ticker")}


def _flagged(flags):
    return {k: sorted(x["feature"] for x in v) for k, v in flags.items() if v}


def test_aligned_session_raises_nothing(profile):
    prev, live = _live("2025-09-02", seed=1), _live("2025-09-03", seed=2)
    assert _flagged(drift_flags(live, prev, profile, multi_name=True)) == {}


def test_each_defect_class_fires(profile):
    prev = _live("2025-09-02", seed=1)
    live = _live("2025-09-03", seed=2,
                 cap_bucket=0,                 # 30m/Meta: market_cap_bucket 0 for every name
                 days_to_earn=np.nan)          # earnings loader read snapshots only
    live["f__ret"] = prev["f__ret"].to_numpy()  # daily context frozen at an old session
    live["f__vix_z"] = 33.0                     # macro count 33/day vs training <= 1
    got = _flagged(drift_flags(live, prev, profile, multi_name=True))
    assert got == {"null_jump": ["days_to_earn"], "stuck": ["cap_bucket"],
                   "frozen": ["ret"], "out_of_range": ["vix_z"]}


def test_calendar_and_session_constants_are_not_frozen_or_stuck(profile):
    # month equal to yesterday's, and vix_z one value across all names, are normal.
    prev, live = _live("2025-09-02", seed=1), _live("2025-09-03", seed=2)
    got = _flagged(drift_flags(live, prev, profile, multi_name=True))
    assert "month" not in sum(got.values(), []) and "vix_z" not in sum(got.values(), [])


def test_profile_unchanged_rate_uses_consecutive_sessions_only():
    tr = _training(n_sessions=40)
    # keep every 5th session only: no consecutive pairs remain
    sess = tr["timestamp"].dt.tz_convert("America/New_York").dt.normalize()
    all_sessions = sorted(sess.unique())
    sparse = tr[sess.isin(all_sessions[::5])]
    prof = profile_frame(sparse, ["ret"], ts="timestamp", ticker="ticker", sessions=all_sessions)
    assert prof["ret"]["unchanged"] is None


def test_parity_reads_by_slot_as_written_by_parity_check(tmp_path, monkeypatch):
    """parity_check writes by_slot as a list of {slot, rows, failing}; a FAIL module used to
    crash the audit (AttributeError: 'list' object has no attribute 'items')."""
    import json
    from datetime import datetime, timezone

    import scripts.alignment_audit as aa

    now = datetime(2026, 11, 30, 14, tzinfo=timezone.utc)
    (tmp_path / "parity_2026-11-30.json").write_text(json.dumps({
        "checked_at": "2026-11-30T03:00:00+00:00",
        "modules": {
            "momentum": {"status": "FAIL", "failing_features": ["a", "b"],
                         "by_slot": [{"slot": "2026-11-25 10", "rows": 40, "failing": 0},
                                     {"slot": "2026-11-25 16", "rows": 40, "failing": 2},
                                     {"slot": "2026-11-25 12", "rows": 0, "failing": None}]},
            "meta_ranker": {"status": "PASS", "by_slot": []},
        }}))
    monkeypatch.setattr(aa, "PARITY_DIR", tmp_path)
    check = aa.check_parity(now)
    assert check.status == "FAIL"
    assert "momentum (2 feats; slots 2026-11-25 16)" in check.detail


def test_econ_calendar_fails_when_one_kind_of_event_runs_out(tmp_path, monkeypatch):
    """The FOMC/NFP/CPI dates are hard-coded schedules that run out a kind at a time; the pooled
    "any event in 45 days" test cannot see a missing NFP while CPI and FOMC continue."""
    from datetime import date

    import scripts.alignment_audit as aa
    import signals.meta_context.build_meta_ranker_matrix as B
    from signals.events.economic_calendar import NFP_EVENT, build_economic_calendar

    cal = build_economic_calendar(today=pd.Timestamp("2026-12-14"))
    path = tmp_path / "economic_calendar.parquet"
    monkeypatch.setattr(B, "ECONOMIC_CALENDAR_CANDIDATES", [path])

    cal.to_parquet(path, index=False)
    assert aa.check_econ_calendar(date(2026, 12, 14)).status == "PASS"

    cal[cal["event"] != NFP_EVENT].to_parquet(path, index=False)
    check = aa.check_econ_calendar(date(2026, 12, 14))
    assert check.status == "FAIL" and NFP_EVENT in check.detail


def test_market_wide_value_is_one_observation(profile):
    """The 10y yield printing the same value twice is not a frozen feed; a week of it is."""
    same = lambda day: _live(day, seed=1, vix_z=5.04)  # noqa: E731
    prof = {"features": {"vix_z": {**profile["features"]["vix_z"], "unchanged": 0.09, "q001": 0.0, "q999": 9.0}}}
    live, prev = same("2025-09-10"), same("2025-09-09")
    moved = [_live("2025-09-08", seed=3)]
    stuck = [same(d) for d in ("2025-09-08", "2025-09-05")]
    assert _flagged(drift_flags(live, prev, prof, multi_name=True, earlier=lambda: moved)) == {}
    assert _flagged(drift_flags(live, prev, prof, multi_name=True, earlier=lambda: stuck)) == {"frozen": ["vix_z"]}
