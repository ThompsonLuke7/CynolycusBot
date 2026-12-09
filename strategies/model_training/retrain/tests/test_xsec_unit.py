import copy
import json

import numpy as np
import pandas as pd
import pytest

from strategies.model_training.retrain import xsec
from strategies.model_training.retrain.common import FoldStore, config_hash

ET = "America/New_York"


def _ts(day, hhmm):
    return pd.Timestamp(f"{day} {hhmm}", tz=ET).tz_convert("UTC")


def test_replay_slots_fills_top_k_no_reentry_and_frees_at_exit():
    d = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = []
    for i, day in enumerate(d):
        for e, sc in (("A", 0.9), ("B", 0.8), ("C", 0.1)):
            rows.append({"timestamp": _ts(day, "11:00"), "entity": e, "session": day, "entry_session": day,
                         "can_enter": True,
                         "score": sc, "ret": 0.01, "entry_px": 100.0,
                         "exit_ts": _ts(d[min(i + 1, 2)], "11:00") if e == "A" else _ts("2024-01-10", "11:00")})
    f = pd.DataFrame(rows)
    t = xsec.replay_slots(f, "score", "ret", k=2, cost_bp=10.0)
    # day 1: A and B. Day 2: A exits (exit at day 2) and is refilled by the top name not held -> A again.
    assert t[["entity", "entry_session"]].values.tolist() == [["A", d[0]], ["B", d[0]], ["A", d[1]], ["A", d[2]]]
    np.testing.assert_allclose(t["net"], 0.01 - 0.001)


def test_mark_daily_compounds_to_the_trade_and_charges_cost_on_exit():
    trades = pd.DataFrame({"entry_ts": [_ts("2024-01-02", "11:00")], "entity": ["A"], "entry_session": ["2024-01-02"],
                           "exit_ts": [_ts("2024-01-05", "11:00")], "exit_session": ["2024-01-05"],
                           "entry_px": [100.0], "gross": [0.10], "net": [0.10 - 0.002]})
    closes = pd.DataFrame({"entity": "A", "session": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                           "close": [95.0, 120.0, 105.0, 999.0]})
    sessions = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    daily = xsec.mark_daily(trades, closes, sessions, k=1, cost_bp=20.0)
    assert daily.attrs["marked"] == 1
    assert daily.iloc[0] == pytest.approx(95 / 100 - 1)            # the drawdown shows on day 1
    assert daily.iloc[1] == pytest.approx(120 / 95 - 1)
    assert daily.iloc[2] == pytest.approx(105 / 120 - 1)
    assert daily.iloc[3] == pytest.approx(110 / 105 - 1 - 0.002)    # exit price (entry x 1.10), cost on exit day
    no_close = xsec.mark_daily(trades, None, sessions, k=1, cost_bp=20.0)
    assert no_close.iloc[3] == pytest.approx(0.098) and no_close.iloc[:3].abs().sum() == 0


# ---------------------------------------------------------------------------
# end to end on a synthetic cross-section
# ---------------------------------------------------------------------------

CLOCKS = ["11:00", "14:00"]
HOLD = 5


def _synthetic(tmp_path, cfg):
    rng = np.random.default_rng(11)
    days = [str(d.date()) for d in pd.bdate_range("2021-01-04", "2022-12-30")]
    n_ent = 30
    ents = [f"T{i:02d}" for i in range(n_ent)]
    vol = rng.uniform(0.01, 0.04, n_ent)
    # one price per (session, clock) slot: 2 slots per session plus the close
    slots = len(days) * 3
    rets = rng.normal(0, 1, (slots, n_ent)) * vol / np.sqrt(3)
    px = 100 * np.exp(np.cumsum(rets, axis=0))
    rows, closes = [], []
    for si, day in enumerate(days):
        for e in range(n_ent):
            closes.append((ents[e], day, px[si * 3 + 2, e]))
        for ci, hhmm in enumerate(CLOCKS):
            row = si * 3 + ci
            exit_si = si + HOLD
            if exit_si >= len(days):
                continue
            p0 = px[row]
            p1 = px[exit_si * 3 + ci]
            fwd = p1 / p0 - 1
            xs = fwd - fwd.mean()
            for e in range(n_ent):
                rows.append({"timestamp": _ts(day, hhmm), "entity": ents[e], "session": day, "entry_session": day,
                             "can_enter": True,
                             "entry_px": p0[e], "exit_ts": _ts(days[exit_si], hhmm), "ret_5": fwd[e], "xs_5": xs[e],
                             "f_signal": np.float32(xs[e] / vol[e] + rng.normal(scale=0.8)),
                             "f_vol": np.float32(vol[e]), "f_noise": np.float32(rng.normal())})
    df = pd.DataFrame(rows)
    df["y_top"] = df.groupby("timestamp")["xs_5"].rank(pct=True).gt(0.8).astype(float)
    for c in sorted({c for v in cfg["arms"].values() for c in v}):
        df[c] = np.float32(rng.normal(size=len(df)))
    b = tmp_path / "bundle"
    b.mkdir()
    half = len(df) // 2
    df.iloc[:half].to_parquet(b / "matrix_part0.parquet", index=False)        # any row order, split files
    df.iloc[half:].sample(frac=1, random_state=1).to_parquet(b / "matrix_part1.parquet", index=False)
    pd.DataFrame(closes, columns=["entity", "session", "close"]).to_parquet(b / cfg["closes_file"], index=False)
    feats = ["f_signal", "f_vol", "f_noise"]
    (b / "bundle_manifest.json").write_text(json.dumps({"features": feats, "config_hash": config_hash(cfg),
                                                        "arm_features": cfg["arms"]}))
    return b


def _cfg():
    return {
        "unit": "xsec_test", "version": "xsec-test@1", "bundle_glob": "matrix_part*.parquet", "closes_file": "closes.parquet",
        "data_end": "2023-01-01",
        "labels": {"top5": {"column": "y_top", "outcome": "ret_5", "report_label": "xs_5", "hold_sessions": HOLD}},
        "model": {"objective": "binary:logistic", "tree_method": "hist", "learning_rate": 0.1, "max_depth": 3,
                  "subsample": 0.9, "colsample_bytree": 1.0},
        "n_trees": {"top5": 40}, "seeds": {"top5": 42},
        "folds": {"starts": ["2021-07-01", "2021-10-01", "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"],
                  "end": "2023-01-01", "embargo_sessions": HOLD + 1},
        "selection_end": "2022-07-01",
        "policy": {"k": 3, "cost_bp": 10.0, "cadences": {"every_decision": None, "daily_14": ["14:00"]}},
        "leak_screen": {"clocks": ["11:00"], "threshold": 0.95},
        "report": {"top_frac": 0.1, "n_examples": 1, "example_bars": 60},
        "arms": {"base": [], "X": ["ctx_a"]},
    }


def test_end_to_end_cross_section(tmp_path):
    cfg = _cfg()
    b = _synthetic(tmp_path, cfg)
    out = tmp_path / "res"
    res = xsec.run(b, out, cfg=cfg, log=lambda *_: None)
    v = res["variants"]["top5"]
    assert v["skill"]["model"] > 0.3 and v["skill"]["model"] > v["skill"]["twin"] + 0.2
    pol = v["policy"]
    assert set(pol) == {"every_decision", "daily_14"}
    sel = pol["every_decision"]["model"]["selection"]
    assert sel["trades"] > 0 and pol["every_decision"]["model"]["marked_share"] > 0.95
    # the planted edge pays in the replay; the twin's picks do not beat it
    assert sel["mean_net_pct"] > pol["every_decision"]["twin"]["selection"]["mean_net_pct"]
    for f in ("results.json", "leak_screen.json", "top5/report/report.md", "top5/final_model.ubj", "top5/oof.parquet"):
        assert (out / f).exists(), f
    assert set(res["variants"]) == {"top5", "top5__X"}
    # resume
    logs = []
    xsec.run(b, out, cfg=cfg, log=logs.append, variants=["top5"])
    assert sum("checkpoint found" in m for m in logs) == len(list(FoldStore(out / "checkpoints").root.glob("top5__fold*")))


def test_sealed_rows_and_hash_refused(tmp_path):
    cfg = _cfg()
    b = _synthetic(tmp_path, cfg)
    other = copy.deepcopy(cfg)
    other["policy"]["k"] = 5
    with pytest.raises(RuntimeError, match="re-export"):
        xsec.run(b, tmp_path / "o", cfg=other, log=lambda *_: None)
    sealed = copy.deepcopy(cfg)
    sealed["data_end"] = "2022-06-01"
    (b / "bundle_manifest.json").write_text(json.dumps({"features": ["f_signal"], "config_hash": config_hash(sealed),
                                                        "arm_features": cfg["arms"]}))
    with pytest.raises(RuntimeError, match="sealed"):
        xsec.run(b, tmp_path / "o2", cfg=sealed, log=lambda *_: None)


def test_mark_daily_short_position_gains_when_price_falls():
    trades = pd.DataFrame({"entry_ts": [_ts("2024-01-02", "11:00")], "entity": ["A"], "entry_session": ["2024-01-02"],
                           "exit_ts": [_ts("2024-01-04", "11:00")], "exit_session": ["2024-01-04"],
                           "entry_px": [100.0], "gross": [0.10], "net": [0.10], "side": [-1]})   # exit at 90
    closes = pd.DataFrame({"entity": "A", "session": ["2024-01-02", "2024-01-03"], "close": [95.0, 92.0]})
    d = xsec.mark_daily(trades, closes, ["2024-01-02", "2024-01-03", "2024-01-04"], k=1, cost_bp=0.0)
    assert d.iloc[0] == pytest.approx(0.05) and d.iloc[1] == pytest.approx(-(92 / 95 - 1))
    assert d.iloc[2] == pytest.approx(-(90 / 92 - 1))
