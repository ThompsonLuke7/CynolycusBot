"""Training report: metric correctness and a full build on synthetic data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from strategies.model_training.training_report import ReportConfig, auc, binary_metrics, build_report, ranking_metrics


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = np.round(y * 0.3 + rng.normal(size=2000), 1)  # rounded -> ties
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_binary_metrics_precision_and_lift():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10)[::-1].astype(float)  # the two positives get the top scores
    m = binary_metrics(y, s, top_frac=0.2)
    assert m["precision_top20pct"] == 1.0 and m["lift_top20pct"] == pytest.approx(5.0)
    assert m["auc"] == 1.0


def test_ranking_metrics_perfect_and_null():
    ts = np.repeat(pd.date_range("2024-01-01", periods=30, tz="UTC"), 20)
    lab = np.tile(np.arange(20, dtype=float), 30)
    perfect = pd.DataFrame({"timestamp": ts, "score": lab, "label": lab})
    assert ranking_metrics(perfect, "timestamp")["ic_mean"] == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    null = perfect.assign(score=rng.normal(size=len(perfect)))
    assert abs(ranking_metrics(null, "timestamp")["ic_mean"]) < 0.1


def test_build_report_writes_outputs(tmp_path):
    rng = np.random.default_rng(2)
    ts = pd.date_range("2023-01-02 14:30", periods=3000, freq="10min", tz="UTC")
    y = (rng.random(3000) < 0.1).astype(float)
    pred = pd.DataFrame({"timestamp": ts, "entity": "X", "score": y + rng.normal(size=3000),
                         "label": y, "split": "fold0", "control": rng.normal(size=3000)})
    close = 100 + np.cumsum(rng.normal(size=3000))
    price = pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5, "close": close}, index=ts)
    res = build_report(pred, tmp_path, ReportConfig(module="toy", boot=50), price=price,
                       windows=[(str(ts[100]), str(ts[300]))])
    assert res["overall"]["auc"] > 0.7 and abs(res["overall"]["control_auc"] - 0.5) < 0.1
    for f in ("metrics.json", "report.md", "plots/metric_by_year.png", "plots/calibration.png",
              "plots/score_distribution.png", "plots/price_window_0.png"):
        assert (tmp_path / f).exists(), f
    assert json.loads((tmp_path / "metrics.json").read_text())["module"] == "toy"


def test_build_report_requires_split(tmp_path):
    with pytest.raises(KeyError):
        build_report(pd.DataFrame({"timestamp": [], "entity": [], "score": [], "label": []}), tmp_path, ReportConfig(module="x"))


def test_auto_examples_binary_include_random_and_failures(tmp_path):
    rng = np.random.default_rng(3)
    ts = pd.date_range("2023-01-02 14:30", periods=3000, freq="10min", tz="UTC")
    y = (rng.random(3000) < 0.1).astype(float)
    pred = pd.DataFrame({"timestamp": ts, "entity": "X", "score": y + rng.normal(size=3000), "label": y,
                         "split": "fold0"})
    close = 100 + np.cumsum(rng.normal(size=3000))
    price = pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5, "close": close}, index=ts)
    res = build_report(pred, tmp_path, ReportConfig(module="toy", boot=20, example_bars=80), price=price, n_examples=2)
    kinds = [e["kind"] for e in res["examples"]]
    assert kinds.count("random") == 2 and "most_false_signals" in kinds and "most_missed_labels" in kinds
    assert len({(e["entity"], e["session"]) for e in res["examples"]}) == len(res["examples"])   # distinct windows
    for e in res["examples"]:
        assert (tmp_path / e["file"]).exists()
    assert "Example windows" in (tmp_path / "report.md").read_text()


def test_auto_examples_ranking_long_price(tmp_path):
    """Many entities per bar: signals and labels are marked within each cross-section."""
    rng = np.random.default_rng(4)
    ts = pd.date_range("2023-01-02 14:30", periods=200, freq="4h", tz="UTC")
    ents = [f"T{i}" for i in range(15)]
    pred = pd.DataFrame([(t, e) for t in ts for e in ents], columns=["timestamp", "entity"])
    pred["label"] = rng.normal(size=len(pred))
    pred["score"] = pred["label"] + rng.normal(size=len(pred))
    pred["split"] = "fold0"
    px = []
    for e in ents:
        c = 50 + np.cumsum(rng.normal(size=len(ts)))
        px.append(pd.DataFrame({"entity": e, "open": c, "high": c + 1, "low": c - 1, "close": c}, index=ts))
    price = pd.concat(px)
    res = build_report(pred, tmp_path, ReportConfig(module="rank", label_kind="ranking", top_frac=0.2, boot=20,
                                                   example_bars=60), price=price, n_examples=1)
    assert {e["kind"] for e in res["examples"]} >= {"random", "most_hits"}
    assert all((tmp_path / e["file"]).exists() for e in res["examples"])


def test_flat_bundle_prices_draw_a_line_not_invisible_candles(tmp_path, monkeypatch):
    """The multi-ticker units pass open = high = low = close (decision price): the chart must still show it."""
    import matplotlib.pyplot as plt

    from core import shared_plotting
    from strategies.model_training import training_report as tr

    ts = pd.date_range("2024-03-04 15:00", periods=40, freq="h", tz="UTC")
    c = 20 + np.cumsum(np.random.default_rng(1).normal(size=len(ts)))
    price = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=ts)
    pred = pd.DataFrame({"timestamp": ts, "score": np.linspace(0, 1, len(ts)), "label": [0, 1] * 20})
    captured = {}
    orig = shared_plotting.save_figure

    def keep(fig, path, close=True):
        captured["fig"] = fig
        return orig(fig, path, close=False)

    monkeypatch.setattr(shared_plotting, "save_figure", keep)
    tr.plot_price_window(price, pred, 0.9, "flat", tmp_path / "flat.png")
    ax_p = captured["fig"].axes[0]
    assert any(len(line.get_xdata()) == len(ts) for line in ax_p.get_lines())
    lo, hi = ax_p.get_ylim()
    assert lo < c.min() and hi > c.max()          # label markers sit below/above the line, not on it
    plt.close(captured["fig"])


def test_window_ticks_spread_across_a_short_intraday_window():
    """A 1-2 session minute window used to put both session-start labels at the left edge."""
    from strategies.model_training.training_report import _window_ticks

    day1 = pd.date_range("2025-07-10 15:59", periods=1, freq="min", tz="America/New_York")
    day2 = pd.date_range("2025-07-11 09:30", "2025-07-11 15:59", freq="min", tz="America/New_York")
    idx = day1.append(day2)
    pos, lab = _window_ticks(idx, np.arange(len(idx)))
    assert len(pos) >= 6 and pos.max() > len(idx) / 2
    assert len(set(lab)) == len(lab)
    many = pd.date_range("2025-01-02 14:30", periods=400, freq="4h", tz="UTC").tz_convert("America/New_York")
    pos2, _ = _window_ticks(many, np.arange(len(many)))
    assert 2 <= len(pos2) <= 13
