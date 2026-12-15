import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategies.model_training.retrain import spy
from strategies.model_training.retrain.common import (FoldStore, config_hash, leak_screen, pack, shuffle_within,
                                                       walk_forward_folds)


def _replay_10min_reference(open_, pct, *, threshold, min_hold, soft_confirm, cost_bp, sign=1):
    """The v2 unit's 10-minute live state machine (fills at the NEXT bar's open), kept as the reference."""
    trades, active, pending_in, pending_out = [], False, False, False
    held = soft = entry_i = 0
    entry_px = np.nan
    n = len(open_)
    for i in range(n):
        if pending_out and active:
            trades.append((entry_px, open_[i]))
            active = pending_out = False
        if pending_in and not active:
            active, held, soft, entry_i, entry_px = True, 0, 0, i, open_[i]
        pending_in = False
        if i == n - 1:
            break
        if not np.isfinite(pct[i]):
            continue
        if active:
            held += 1 if i > entry_i else 0
            soft = soft + 1 if (held >= min_hold and pct[i] < threshold) else 0
            if soft >= soft_confirm:
                pending_out = True
        elif pct[i] >= threshold:
            pending_in = True
    if active:
        trades.append((entry_px, open_[n - 1]))
    return [sign * (b / a - 1) * 1e4 - cost_bp for a, b in trades]


def test_post_entry_label_uses_fill_and_exit_and_blocks_close_bars():
    fill = np.array([100.0, 101.0, 102.0])
    exit_ = np.array([101.0, 100.0, 103.0])
    can = np.array([True, True, False])
    lg = spy.post_entry_net_bp(fill, exit_, can, sign=1, cost_bp=2.0)
    assert lg[0] == pytest.approx(100 - 2) and lg[1] == pytest.approx((100 / 101 - 1) * 1e4 - 2)
    assert np.isnan(lg[2])                                            # bar ends at the close: no entry
    sh = spy.post_entry_net_bp(fill, exit_, can, sign=-1, cost_bp=2.0)
    assert sh[0] == pytest.approx(-100 - 2)


def test_graded_relevance():
    g = spy.graded(np.array([0, 1, 1, 1, 1, 0], bool), np.array([9, 1, 2, 3, 4, 9.0]), 4)
    assert g.tolist() == [0, 1, 2, 3, 4, 0]


def test_grid_replay_with_one_phase_equals_the_10min_live_replay():
    rng = np.random.default_rng(3)
    n = 400
    open_ = 100 * np.exp(np.cumsum(rng.normal(scale=1e-3, size=n)))
    pct = rng.random(n)
    pct[rng.random(n) < 0.05] = np.nan
    ref = _replay_10min_reference(open_, pct, threshold=0.8, min_hold=2, soft_confirm=2, cost_bp=2.0)
    px_fill = np.r_[open_[1:], open_[-1]]           # a decision fills at the next bar's open
    t = spy.replay_side_grid(np.zeros(n, int), px_fill, np.ones(n, bool), pct, np.array(["d"] * n), side="long",
                             threshold=0.8, min_hold=2, soft_confirm=2, cost_bp=2.0)
    assert len(t) == len(ref) > 5
    np.testing.assert_allclose(t["bp"].to_numpy(), np.array(ref))


def test_grid_replay_enters_at_any_minute_and_manages_on_its_own_phase():
    # two phases interleaved: rows alternate phase 0, 1. A signal on a phase-1 row enters there; the
    # exit is decided on phase-1 rows only.
    phase = np.tile([0, 1], 8)
    px = np.arange(16, dtype=float) + 100
    pct = np.full(16, 0.5)
    pct[3] = 0.95                                   # phase 1 row 3 fires
    pct[[4, 6, 8, 10]] = 0.99                       # phase 0 rows high DURING the trade: must not keep it open
    t = spy.replay_side_grid(phase, px, np.ones(16, bool), pct, np.array(["d"] * 16), side="long", threshold=0.9,
                             min_hold=2, soft_confirm=2, cost_bp=0.0)
    first = t.iloc[0]
    assert first["i_in"] == 3 and first["px_in"] == 103
    # phase-1 rows after 3: 5 (entry bar), 7 (held 1), 9 (held 2, soft 1), 11 (held 3, soft 2 -> exit)
    assert first["i_out"] == 11 and first["px_out"] == 111


def test_trailing_percentile_is_causal():
    sess = np.repeat(np.arange(5), 3).astype(str)
    s = np.arange(15, dtype=float)
    p = spy.trailing_percentile(s, sess, window=2)
    assert np.isnan(p[:6]).all()
    s2 = s.copy()
    s2[12:] = -100                                            # change the LAST session's scores
    p2 = spy.trailing_percentile(s2, sess, window=2)
    np.testing.assert_array_equal(p[:12], p2[:12])            # earlier percentiles do not move


def test_walk_forward_folds_embargo():
    ts = pd.Series(pd.date_range("2022-01-03 15:00", periods=40, freq="D", tz="UTC"))
    sess = ts.dt.strftime("%Y-%m-%d").to_numpy()
    folds = walk_forward_folds(ts, sess, ["2022-01-20", "2022-02-01"], "2022-03-01", embargo_sessions=2)
    f0 = folds[0]
    assert sess[f0.train].max() < "2022-01-18" and sess[f0.test].min() == "2022-01-20"
    assert not (f0.train & f0.test).any()


def test_shuffle_within_keeps_each_session_mix():
    v = np.array([1, 0, 0, 2, 3, 0, 0, 0], float)
    g = np.array(list("aaaabbbb"))
    out = shuffle_within(v, g, seed=1)
    for k in "ab":
        assert sorted(out[g == k]) == sorted(v[g == k])


def test_leak_screen_flags_leak_and_counter():
    rng = np.random.default_rng(0)
    target = pd.Series(rng.normal(size=500))
    X = pd.DataFrame({"noise": rng.normal(size=500), "leak": target + rng.normal(scale=0.5, size=500),
                      "counter": np.arange(500.0), "flag": (rng.random(500) > 0.5).astype(float)})
    r = leak_screen(X, target, threshold=0.25)
    assert [x["feature"] for x in r["leaks"]] == ["leak"]
    assert [x["feature"] for x in r["counters"]] == ["counter"]
    assert r["n_checked"] == 4                                 # binary flags are screened too


# ---------------------------------------------------------------------------
# end to end on a synthetic minute-grid bundle (60-minute sessions keep it small)
# ---------------------------------------------------------------------------

SESSION_MIN, BAR, PHASES = 60, 10, 10


H = 10   # test label horizon: short against the 60-minute sessions, so labels vary within a session


def _synthetic_bundle(tmp_path, cfg, leak=False):
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2021-06-01", "2022-12-30")
    parts = {k: [] for k in range(PHASES)}
    minutes = []
    ctx = {c: rng.normal(size=len(days)) for c in sorted({c for v in cfg["arms"].values() for c in v})}
    for di, d in enumerate(days):
        t0 = pd.Timestamp(f"{d.date()} 09:30", tz="America/New_York")
        r = rng.normal(scale=4e-4, size=SESSION_MIN)
        r -= r.mean()      # no day-level drift: the planted edge is pure timing inside the session, which the
        #                    within-session twin cannot learn (it keeps each day's label mix)
        close = 100 * np.exp(np.cumsum(r))
        open_ = np.r_[100, close[:-1]]
        minutes.append(pd.DataFrame({"timestamp": (t0 + pd.to_timedelta(np.arange(SESSION_MIN), "min")).tz_convert("UTC"),
                                     "open": open_, "high": np.maximum(open_, close) * 1.0002,
                                     "low": np.minimum(open_, close) * 0.9998, "close": close}))
        for k in range(PHASES):
            starts = np.arange(k, SESSION_MIN - BAR + 1, BAR)
            dec = starts + BAR
            can = dec < SESSION_MIN
            fill = np.where(can, open_[np.minimum(dec, SESSION_MIN - 1)], close[-1])
            ex = np.where(dec + H < SESSION_MIN, open_[np.minimum(dec + H, SESSION_MIN - 1)], close[-1])
            fwd = np.where(can, ex / fill - 1, 0.0)
            n = len(starts)
            ts = t0 + pd.to_timedelta(starts, "min")
            p = pd.DataFrame({"timestamp": ts.tz_convert("UTC"), "session": str(d.date()),
                              "decision_time": (ts + pd.Timedelta(minutes=BAR)).tz_convert("UTC"),
                              "phase": np.int8(k), "can_enter": can, "px_fill": fill, "px_session_close": close[-1],
                              "raw_open": open_[starts], "raw_high": close[starts] * 1.001,
                              "raw_low": close[starts] * 0.999, "raw_close": close[np.minimum(dec - 1, SESSION_MIN - 1)],
                              f"px_exit_h{H}": ex,
                              "f_rest": (np.where(can, close[-1] / fill - 1, 0.0)
                                         + rng.normal(scale=1e-4, size=len(starts))).astype(np.float32),
                              "f_signal": (fwd + rng.normal(scale=4e-4, size=n)).astype(np.float32),
                              "long_swing_label": (rng.random(n) < 0.08).astype(float),
                              "short_swing_label": (rng.random(n) < 0.08).astype(float),
                              "mfe_up_atr": rng.random(n), "mfe_down_atr": rng.random(n)})
            for j in range(3):
                p[f"f_noise{j}"] = rng.normal(size=n).astype(np.float32)
            for c, v in ctx.items():
                p[c] = np.float32(v[di])                     # one value per session, like the market block
            parts[k].append(p)
    b = tmp_path / "bundle"
    b.mkdir()
    rows = 0
    for k, ps in parts.items():
        df = pd.concat(ps, ignore_index=True)
        df.to_parquet(b / f"spy_grid_phase{k}.parquet", index=False, row_group_size=5000)
        rows += len(df)
    pd.concat(minutes, ignore_index=True).to_parquet(b / cfg["minutes_file"], index=False)
    feats = ["f_signal", "f_noise0", "f_noise1", "f_noise2"] + (["f_rest"] if leak else [])
    (b / "bundle_manifest.json").write_text(json.dumps({"features": feats, "config_hash": config_hash(cfg), "rows": rows,
                                                        "span": ["", ""], "arm_features": cfg["arms"]}))
    return b


def _small_cfg():
    cfg = copy.deepcopy(spy.CONFIG)
    cfg["folds"] = {"starts": ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"], "end": "2023-01-01",
                    "embargo_sessions": 2}
    cfg["data_end"] = "2023-01-01"
    cfg["selection_end"] = "2022-10-01"
    cfg["policy"]["percentile_window_sessions"] = 10
    cfg["early_stopping"] = {"inner_share": 0.2, "rounds": 5, "max_trees": 40}   # the run's path, kept small
    cfg["report"]["n_examples"] = 1
    cfg["report"]["example_bars"] = SESSION_MIN
    for side in ("b_long", "b_short"):
        cfg["labels"][side]["horizon_min"] = H
    # the planted edge IS a look 10 minutes ahead (that is how a synthetic signal is made); in 60-minute
    # sessions that is a large share of the rest-of-session move, so the screen would flag it. The screen
    # itself is tested below on a feature that copies the rest-of-session return.
    cfg["leak_screen"]["threshold"] = 0.9
    return cfg


def test_leak_screen_stops_the_unit_on_the_planted_signal(tmp_path):
    cfg = _small_cfg()
    bundle = _synthetic_bundle(tmp_path, cfg, leak=True)
    with pytest.raises(RuntimeError, match="leak screen stopped"):
        spy.run(bundle, tmp_path / "o", cfg=cfg, log=lambda *_: None)
    screen = json.loads((tmp_path / "o" / "leak_screen.json").read_text())
    assert [x["feature"] for x in screen["leaks"]] == ["f_rest"]


def test_load_bundle_orders_phases_in_time_and_keeps_features_aligned(tmp_path):
    cfg = _small_cfg()
    b = _synthetic_bundle(tmp_path, cfg)
    df, X = spy.load_bundle(b, ["f_signal", "f_noise0"], [], cfg, batch_rows=777)
    assert df["timestamp"].is_monotonic_increasing and not df["timestamp"].duplicated().any()
    raw = pd.concat([pd.read_parquet(f, columns=["timestamp", "f_signal", "f_noise0"])
                     for f in sorted(b.glob("spy_grid_phase*.parquet"))])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw.sort_values("timestamp")
    np.testing.assert_array_equal(X[:, 0], raw["f_signal"].to_numpy(np.float32))
    np.testing.assert_array_equal(X[:, 1], raw["f_noise0"].to_numpy(np.float32))
    assert set(df["phase"].unique()) == set(range(PHASES))


def test_end_to_end_small_run_resumes_and_packs(tmp_path):
    cfg = _small_cfg()
    bundle = _synthetic_bundle(tmp_path, cfg)
    out = tmp_path / "results" / "spy_daytrader"
    res = spy.run(bundle, out, variants=["a_long", "b_long"], log=lambda *_: None, cfg=cfg)
    v = res["variants"]
    assert set(v) == {"a_long", "b_long"}
    assert res["phases"] == list(range(PHASES))
    # label (b) is learnable from the planted forward-return signal (pooled AUC); the twin is not
    assert v["b_long"]["skill"]["model"] > 0.6 and v["b_long"]["skill"]["model"] > v["b_long"]["skill"]["twin"] + 0.05
    assert v["b_long"]["skill"]["top_mean_net_bp"] > v["b_long"]["skill"]["all_mean_net_bp"]
    assert 0.4 < v["a_long"]["skill"]["model"] < 0.6          # pure-noise pivot label stays at chance
    pol = json.loads((out / "b_long" / "policy_replay.json").read_text())
    assert set(pol) == {"every_minute", "every_10_min"}
    chosen = pol["every_minute"]["model"]["chosen_threshold_by_fold"]
    assert list(chosen.values())[:2] == [0.85, 0.85]          # first folds: the live threshold
    minute, ten = pol["every_minute"]["model"]["holdout"]["live"], pol["every_10_min"]["model"]["holdout"]["live"]
    assert minute["trades"] > 0 and ten["trades"] > 0
    assert {r["cadence"] for r in res["headline"]} == {"every_minute", "every_10_min"}
    # early stopping: every fold chose its own tree count (<= max) on its inner split; the final model too
    trees = v["b_long"]["trees_by_fold"]
    assert len(trees) == 4 and all(1 <= t["n_trees"] <= 40 for t in trees.values())
    fin = json.loads((out / "b_long" / "final_model_meta.json").read_text())
    assert fin["early_stopping"]["metric"] == "logloss" and fin["n_trees"] == fin["early_stopping"]["n_trees"]
    assert json.loads((out / "a_long" / "final_model_meta.json").read_text())["early_stopping"]["metric"] == "ndcg"
    for f in ("results.json", "leak_screen.json", "b_long/report/report.md", "b_long/final_model.ubj",
              "b_long/report/plots/metric_by_year.png"):
        assert (out / f).exists(), f
    assert list((out / "b_long" / "report" / "plots").glob("example_random_*.png"))
    # resume: every fold is checkpointed, so a rerun trains nothing new
    store = FoldStore(out / "checkpoints")
    assert len(list(store.root.glob("b_long__fold*.parquet"))) == 4
    logs = []
    spy.run(bundle, out, variants=["b_long"], log=logs.append, cfg=cfg)
    assert sum("checkpoint found" in m for m in logs) == 4
    # pack + import round trip, with the config check
    from strategies.model_training.retrain.import_results import import_tar
    tar = pack(out, tmp_path / "results" / "results_spy_daytrader.tar")
    with pytest.raises(RuntimeError, match="config"):
        import_tar(tar, tmp_path / "imported")               # trained with the small cfg, not the repo's
    dest = import_tar(tar, tmp_path / "imported2", allow_config_mismatch=True)
    assert (dest / "results.json").exists()


def test_bundle_hash_mismatch_refused(tmp_path):
    cfg = _small_cfg()
    bundle = _synthetic_bundle(tmp_path, cfg)
    other = copy.deepcopy(cfg)
    other["cost_bp"] = 5.0
    with pytest.raises(RuntimeError, match="re-export"):
        spy.run(bundle, tmp_path / "o", cfg=other, log=lambda *_: None)


def test_sealed_rows_refused(tmp_path):
    cfg = _small_cfg()
    cfg["data_end"] = "2022-12-01"                            # the bundle still has December rows
    bundle = _synthetic_bundle(tmp_path, cfg)
    with pytest.raises(RuntimeError, match="sealed"):
        spy.run(bundle, tmp_path / "o", cfg=cfg, log=lambda *_: None)


def test_arm_x_variant_and_verdict(tmp_path):
    cfg = _small_cfg()
    bundle = _synthetic_bundle(tmp_path, cfg)
    out = tmp_path / "res"
    res = spy.run(bundle, out, variants=["b_long", "b_long__X"], n_examples=0, log=lambda *_: None, cfg=cfg)
    assert set(res["variants"]) == {"b_long", "b_long__X"}
    meta = json.loads((out / "b_long__X" / "final_model_meta.json").read_text())
    assert meta["features"][-4:] == sorted(cfg["arms"]["X"])
    base_meta = json.loads((out / "b_long" / "final_model_meta.json").read_text())
    assert not set(base_meta["features"]) & set(cfg["arms"]["X"])
    verdict = res["arm_verdicts"]["b_long__X"]
    assert verdict["keep"] is False                          # noise context cannot pass the fixed rule
    assert set(verdict) >= {"diff_ci95", "year_gain", "skill_x_twin", "rule"}


def test_fold_store_refuses_checkpoints_from_another_recipe(tmp_path):
    s = FoldStore(tmp_path / "ck", stamp={"config_hash": "a", "n_trees_override": None})
    s.save("b_long", 0, pd.DataFrame({"x": [1]}))
    FoldStore(tmp_path / "ck", stamp={"config_hash": "a", "n_trees_override": None})       # same recipe: resumes
    with pytest.raises(RuntimeError, match="fresh results folder"):
        FoldStore(tmp_path / "ck", stamp={"config_hash": "a", "n_trees_override": 20})     # a smoke run's folds
    (tmp_path / "old").mkdir()
    pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "old" / "b_long__fold0.parquet")
    with pytest.raises(RuntimeError, match="unstamped"):
        FoldStore(tmp_path / "old", stamp={"config_hash": "a", "n_trees_override": None})


def test_bundle_window_starts_at_the_warm_session_and_stops_before_the_sealed_test():
    cfg = copy.deepcopy(spy.CONFIG)
    ts = pd.Series(pd.to_datetime(["2016-12-30 20:59", "2017-01-03 14:31", "2026-09-30 19:59",
                                   "2026-10-01 13:31"], utc=True))
    assert spy.in_window(ts, cfg).tolist() == [False, True, True, False]
    # The window starts in ET: 2017-01-03 00:30 ET is in, 2017-01-02 23:59 ET is not.
    edge = pd.DatetimeIndex(pd.to_datetime(["2017-01-03 04:59", "2017-01-03 05:30"], utc=True))
    assert spy.in_window(edge, cfg).tolist() == [False, True]
    # Arm X's context block covers every exported session (a blank stretch would mark the era for arm X).
    block_file = Path(spy.__file__).resolve().parents[3] / cfg["context_block"]["file"]
    if block_file.exists():                                    # research data, absent on a fresh checkout
        block = pd.read_parquet(block_file, columns=["session"])
        assert pd.Timestamp(block["session"].min()) <= pd.Timestamp(cfg["data_start"])
    assert cfg["grid"]["version"] == "spy-minute-grid@2" and cfg["grid"]["source"].endswith("minute_grid_sip")
    # Every training row is warm, and the first fold still has a year of rows before it.
    assert pd.Timestamp(cfg["data_start"]) <= pd.Timestamp(cfg["folds"]["starts"][0]) - pd.DateOffset(years=1)
