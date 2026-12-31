"""Parity compare: float32 archive vs research file, NaN handled, mismatches counted."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.decision_state import parity_check as pc
from scripts.decision_state.parity_check import compare_vectors

BAR = pd.Timestamp("2026-11-12 19:00", tz="UTC")


def test_compare_vectors_counts_real_disagreements_only():
    archived = pd.DataFrame({
        "bar_ts": [BAR] * 4, "ticker": ["A", "B", "C", "D"],
        "f__x": np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32),
        "f__y": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        "f__only_live": [1.0, 1.0, 1.0, 1.0],
    })
    reference = pd.DataFrame({
        "bar_ts": [BAR] * 3, "ticker": ["A", "B", "C"],
        "x": [1.0, 2.5, np.nan],                    # B disagrees, C NaN on both sides
        "y": [0.1, 0.2, 0.3 + 1e-9],                # float32 rounding is not a mismatch
    })
    table, cov = compare_vectors(archived, reference, keys=["bar_ts", "ticker"])
    t = table.set_index("feature")
    assert cov["matched_rows"] == 3 and cov["features_not_in_reference"] == ["only_live"]
    assert t.loc["x", "mismatch"] == 1 and t.loc["y", "mismatch"] == 0
    assert np.isclose(t.loc["x", "share"], 1 / 3)


def test_spy_day_id_is_an_identifier_not_compared(tmp_path, monkeypatch):
    from scripts.decision_state import parity_check as pc
    rows = pd.DataFrame({"decision_ts": [BAR], "bar_ts": [BAR], "ticker": ["SPY"],
                         "git_commit": [None], "f__day_id": [618.0], "f__ret_1": [0.01]})
    monkeypatch.setattr(pc, "load_decision_state", lambda root, module, start: rows.copy())
    monkeypatch.setattr(pc, "FIXED_IN_COMMIT", {})
    monkeypatch.setattr(pc, "spy_cache_check", lambda sessions: {"sessions": [], "bad_sessions": {}})
    monkeypatch.setattr(pc, "reference_for", lambda module, archived: (
        pd.DataFrame({"bar_ts": [BAR], "ticker": ["SPY"], "day_id": [617.0], "ret_1": [0.01]}),
        ["bar_ts", "ticker"], "stub"))
    (tmp_path / "spy_day_trader").mkdir()
    m = pc.run(days=7, root=tmp_path, max_mismatch=0.01, modules=["spy_day_trader"])["modules"]["spy_day_trader"]
    assert m["status"] == "PASS" and m["ignored_identifiers"] == ["day_id"] and m["features_compared"] == 1


def _swing_rows(stamps, tickers, *, synced, selected=None):
    import json
    return pd.DataFrame({
        "decision_ts": [pd.Timestamp("2026-11-24 15:40", tz="UTC")] * len(tickers),
        "bar_ts": [pd.Timestamp(s, tz="America/New_York").tz_convert("UTC") for s in stamps],
        "ticker": tickers, "selected": selected or [False] * len(tickers),
        "run_meta_json": [json.dumps({"bar_sync": {"lagging": 0}} if synced else {})] * len(tickers),
        "f__ret_1": np.float32(0.01),
    })


def test_swing_30m_keys_map_live_stamps_to_bucket_start():
    from scripts.decision_state.parity_check import normalize_keys
    rows = _swing_rows(["2026-11-24 10:29", "2026-11-24 10:27", "2026-11-24 10:00"], ["A", "B", "C"], synced=True)
    out = normalize_keys("multi_ticker_swing_30m", rows)
    assert set(out["bar_ts"]) == {pd.Timestamp("2026-11-24 10:00", tz="America/New_York").tz_convert("UTC")}
    assert normalize_keys("meta_ranker", rows)["bar_ts"].equals(rows["bar_ts"])


def test_swing_30m_sample_keeps_selected_and_is_reproducible():
    from scripts.decision_state.parity_check import sample_tickers
    tick = [f"T{i:03d}" for i in range(200)]
    rows = _swing_rows(["2026-11-24 10:29"] * 200, tick, synced=True,
                       selected=[t in ("T150", "T199") for t in tick])
    a, b = sample_tickers(rows, 10, seed=1), sample_tickers(rows, 10, seed=1)
    assert a == b and len(a) == 10 and {"T150", "T199"} <= set(a)
    assert sample_tickers(rows, 0) == tick


def test_swing_30m_pre_fix_rows_are_excluded_not_compared(tmp_path, monkeypatch):
    from scripts.decision_state import parity_check as pc
    rows = pd.concat([_swing_rows(["2026-11-24 10:29"], ["OLD"], synced=False),
                      _swing_rows(["2026-11-24 10:29"], ["NEW"], synced=True)], ignore_index=True)
    monkeypatch.setattr(pc, "load_decision_state", lambda root, module, start: rows.copy())
    seen = {}

    def ref_for(module, archived):
        seen["tickers"] = sorted(archived["ticker"])
        r = archived[["bar_ts", "ticker"]].assign(ret_1=0.01)
        return r, ["bar_ts", "ticker"], "stub"

    monkeypatch.setattr(pc, "reference_for", ref_for)
    (tmp_path / "multi_ticker_swing_30m").mkdir()
    report = pc.run(days=7, root=tmp_path, max_mismatch=0.01, modules=["multi_ticker_swing_30m"])
    m = report["modules"]["multi_ticker_swing_30m"]
    assert seen["tickers"] == ["NEW"] and m["excluded_pre_fix_rows"] == 1 and m["status"] == "PASS"


def test_band_passes_noise_and_fails_a_real_shift():
    from scripts.decision_state import parity_check as pc
    n = 200
    ref = pd.DataFrame({"bar_ts": 0, "ticker": [f"T{i}" for i in range(n)], "x": np.linspace(-1, 1, n),
                        "vol": np.r_[np.linspace(1, 2, n - 1), 1e9], "flat": 1.0})
    live = pd.DataFrame({"bar_ts": 0, "ticker": ref["ticker"], "f__x": ref["x"] + 1e-3,
                         "f__vol": ref["vol"] + 0.5, "f__flat": 1.001})
    t, _ = pc.compare_vectors(live, ref, keys=["bar_ts", "ticker"])
    t = t.set_index("feature")
    assert t.loc["x", "share"] > 0.9 and t.loc["x", "material_share"] == 0     # counted, not failed
    assert t.loc["vol", "material_share"] > 0.9        # one huge name does not widen the band
    assert t.loc["flat", "material_share"] == 1.0      # no spread: compared exactly


def test_known_gap_is_labelled_and_does_not_hide_a_regular_slot(tmp_path, monkeypatch):
    from scripts.decision_state import parity_check as pc
    names = [f"T{i}" for i in range(50)]
    vals = np.linspace(-1, 1, 50)

    def rows(decided, bar, off):
        return pd.DataFrame({"decision_ts": pd.Timestamp(decided, tz="America/New_York").tz_convert("UTC"),
                             "bar_ts": pd.Timestamp(bar, tz="America/New_York").tz_convert("UTC"),
                             "ticker": names, "f__x": vals + off, "run_meta_json": "{}"})

    def report(morning_off):
        a = pd.concat([rows("2026-12-28 14:33", "2026-12-28 10:00", morning_off),
                       rows("2026-12-28 16:33", "2026-12-28 14:00", 0.5)], ignore_index=True)
        monkeypatch.setattr(pc, "load_decision_state", lambda root, module, start: a.copy())
        monkeypatch.setattr(pc, "reference_for", lambda m, x: (
            x[["bar_ts", "ticker"]].assign(x=np.tile(vals, 2)), ["bar_ts", "ticker"], "stub"))
        return pc.run(days=7, root=tmp_path, max_mismatch=0.01, modules=["momentum_expansion"])

    (tmp_path / "momentum_expansion").mkdir()
    ok = report(0.0)["modules"]["momentum_expansion"]
    assert ok["status"] == "KNOWN_GAP" and [s["known_gap"] for s in ok["by_slot"]] == [False, True]
    assert report(0.5)["modules"]["momentum_expansion"]["status"] == "FAIL"


def test_matrix_modules_are_compared_with_research_not_only_their_own_matrix(monkeypatch):
    """A defect in the matrix build matches itself; only the research rows can show it."""
    import strategies.momentum_expansion.inference.ranker as ranker
    import strategies.multi_ticker_swing_htf.inference.scorer as scorer

    class Model:
        def score(self, panel):
            return panel["gap"].to_numpy() * 2

    monkeypatch.setattr(ranker, "ExpansionRanker", Model)
    monkeypatch.setattr(scorer, "HTFSwingScorer", Model)
    bars = [pd.Timestamp("2026-12-29 15:00", tz="UTC"),      # before the fix: not judged
            pd.Timestamp("2026-12-30 15:00", tz="UTC"),
            pd.Timestamp("2026-12-30 19:00", tz="UTC")]      # 14:00 ET: known gap, not judged
    research = pd.DataFrame([{"timestamp": b, "bar_ts": b, "ticker": f"T{i}", "gap": float(i),
                              "cap": float(i % 4 + 1)} for b in bars for i in range(40)])
    monkeypatch.setattr(pc, "_reference_4h", lambda path, b, t: research[
        research["bar_ts"].isin(b) & research["ticker"].isin(t)].reset_index(drop=True))
    live = research.assign(mom_score=research["gap"] * 2, htf_score=research["gap"] * 2)
    live = live.drop(columns="timestamp").rename(
        columns={c: f"f__{c}" for c in ("gap", "cap", "mom_score", "htf_score")})

    good = pc.matrix_upstream_check(live, max_mismatch=0.01, band=0.05)
    assert good["matched_rows"] == 40 and good["failing_features"] == []
    bad = pc.matrix_upstream_check(live.assign(f__cap=0.0), max_mismatch=0.01, band=0.05)
    assert bad["failing_features"] == ["cap"]
    assert pc.matrix_upstream_check(live[live["bar_ts"] == bars[0]], max_mismatch=0.01, band=0.05) is None
