"""Standard training report: how a model's out-of-sample predictions line up with the true labels.

WHY. Every module looked good in training and worse live, and every retrain so far reported different
numbers in different formats. One report, the same for every module, makes a retrain readable and
comparable: the same metrics per year, the same charts, the same comparison against a model trained on
shuffled labels. It reads out-of-fold (or test) predictions only; in-sample predictions are not a
result and the report refuses a frame without a split column.

Inputs (one row per prediction):
  timestamp  decision time (tz-aware)       entity   ticker / symbol
  score      model output (any scale)        label    binary 0/1 (classification) or a number (ranking)
  split      out-of-sample split name, e.g. "fold3" or "test"; the report groups by calendar year too
  control    optional score of the shuffled-label twin, same rows
Optional price frame for the charts: OHLC on the same timestamps, one entity, or many in long form
with an `entity` column.

Outputs in out_dir: metrics.json, report.md and plots/*.png:
  price_window_<i>.png   candles with the true labels (triangles) and the model's top-scored bars (dots),
                         probability/score panel underneath with the threshold (explicit `windows`)
  example_<kind>_<i>.png the same chart for automatically chosen windows (`n_examples` per kind):
                         random (an honest sample), most_hits, most_false_signals, most_missed_labels.
                         Ranking modules mark the top `top_frac` of scores and the top decile of labels
                         within each cross-section. The picks are listed in metrics.json["examples"].
  metric_by_year.png     AUC (binary) or mean per-bar rank IC (ranking), per year, with bootstrap CIs
  calibration.png        realised label rate by score decile (binary) / mean label by decile (ranking)
  score_distribution.png score histograms for positives vs negatives (binary)

    from strategies.model_training.training_report import build_report
    build_report(pred, out_dir, module="spy_long", label_kind="binary", top_frac=0.15, price=ohlc)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED = ("timestamp", "entity", "score", "label", "split")
TOP_FRACS = (0.05, 0.10, 0.20)


@dataclass(frozen=True)
class ReportConfig:
    module: str
    label_kind: str = "binary"         # "binary" or "ranking"
    top_frac: float = 0.15            # the live trigger rate: share of rows treated as "signals"
    group_col: str = "timestamp"      # cross-section for ranking metrics
    boot: int = 500
    seed: int = 20261130
    example_bars: int = 120           # bars per automatic example chart


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(y, float)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binary_metrics(y: np.ndarray, s: np.ndarray, top_frac: float) -> dict[str, float]:
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    base = float(y.mean()) if len(y) else float("nan")
    out = {"n": int(len(y)), "base_rate": base, "auc": auc(y, s)}
    order = np.argsort(-s, kind="stable")
    for f in sorted(set(TOP_FRACS) | {top_frac}):
        k = max(1, int(round(len(y) * f)))
        prec = float(y[order[:k]].mean())
        out[f"precision_top{int(round(f * 100))}pct"] = prec
        out[f"lift_top{int(round(f * 100))}pct"] = prec / base if base > 0 else float("nan")
    return out


def ranking_metrics(df: pd.DataFrame, group_col: str) -> dict[str, float]:
    g = df.dropna(subset=["score", "label"]).groupby(group_col)
    ic = g.apply(lambda x: x["score"].rank().corr(x["label"].rank()) if len(x) >= 5 else np.nan, include_groups=False).dropna()
    top = g.apply(lambda x: x.nlargest(max(1, len(x) // 10), "score")["label"].mean() - x["label"].mean() if len(x) >= 10 else np.nan,
                  include_groups=False).dropna()
    return {"groups": int(len(ic)), "ic_mean": float(ic.mean()), "ic_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))) if len(ic) > 1 else float("nan"),
            "share_ic_positive": float((ic > 0).mean()), "top_decile_minus_all": float(top.mean())}


def calibration_table(y: np.ndarray, s: np.ndarray, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "s": s}).dropna()
    df["decile"] = pd.qcut(df["s"].rank(method="first"), bins, labels=False) + 1
    return df.groupby("decile").agg(rows=("y", "size"), mean_score=("s", "mean"), label_mean=("y", "mean")).reset_index()


def _boot_ci(values: pd.Series, groups: pd.Series, fn, boot: int, rng) -> list[float]:
    """Bootstrap over whole groups (sessions), so autocorrelated rows are not counted as independent."""
    keys = groups.unique()
    idx = {k: np.flatnonzero(groups.to_numpy() == k) for k in keys}
    out = []
    for _ in range(boot):
        pick = rng.choice(keys, len(keys))
        rows = np.concatenate([idx[k] for k in pick])
        out.append(fn(rows))
    out = np.array([v for v in out if np.isfinite(v)])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if len(out) else [float("nan")] * 2


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_price_window(price: pd.DataFrame, pred: pd.DataFrame, threshold: float, title: str, path: Path) -> Path:
    """Candles with true labels (triangles) and top-scored bars (dots); score panel with the threshold."""
    from core.shared_plotting import (apply_time_ticks, make_price_probability_figure,
                                      plot_candles_from_frame, save_figure)

    cols = ["score", "label"] + (["signal"] if "signal" in pred.columns else [])
    p = price[["open", "high", "low", "close"]].join(pred.set_index("timestamp")[cols], how="left")
    fig, ax_p, ax_s = make_price_probability_figure(figsize=(15, 7))
    x = np.arange(len(p))
    # A bundle without bar ranges (the multi-ticker units pass open = high = low = close = decision price)
    # gives zero-height candles that draw nothing: plot the prices as a line instead.
    flat = not np.nanmax((p["high"] - p["low"]).to_numpy(float), initial=0.0) > 0
    if flat:
        ax_p.plot(x, p["close"].to_numpy(float), lw=1.1, color="#9AA5B1", label="decision price (no bar range in bundle)")
    else:
        plot_candles_from_frame(ax_p, p, compressed=True)
    lab = p["label"].to_numpy() == 1
    sig = (p["signal"].eq(True).to_numpy() if "signal" in p.columns
           else p["score"].to_numpy() >= threshold)
    rng = (p["high"] - p["low"]).median()
    if not rng > 0:
        rng = 0.004 * float(np.nanmedian(p["close"].to_numpy(float)))
    ax_p.scatter(x[lab], p["low"].to_numpy()[lab] - 0.6 * rng, marker="^", s=60, color="#2E8B57", label="true label", zorder=4)
    ax_p.scatter(x[sig], p["high"].to_numpy()[sig] + 0.6 * rng, marker="o", s=22, color="#E39B2F", label=f"model signal (top {title.split('top ')[-1]})" if "top " in title else "model signal", zorder=4)
    hit = lab & sig
    ax_p.scatter(x[hit], p["high"].to_numpy()[hit] + 0.6 * rng, marker="o", s=60, facecolors="none", edgecolors="#2E8B57", lw=1.6, label="signal on a true label", zorder=5)
    ax_p.legend(loc="upper left", fontsize=8)
    ax_p.set_title(title)
    ax_s.plot(x, p["score"].to_numpy(), lw=1.0, color="#1F5A99", label="score")
    if np.isfinite(threshold):
        ax_s.axhline(threshold, color="grey", ls="--", lw=0.8, label="signal threshold")
    ax_s.legend(loc="upper left", fontsize=8)
    et_index = pd.DatetimeIndex(p.index).tz_convert("America/New_York")
    ticks, labels = _window_ticks(et_index, x)
    apply_time_ticks(ax_s, ticks, labels)
    ax_s.set_xlabel("bar start, US/Eastern (overnight gaps removed)")
    return save_figure(fig, path, close=True)


def _window_ticks(et_index: pd.DatetimeIndex, x: np.ndarray, max_ticks: int = 12) -> tuple[np.ndarray, list[str]]:
    """Session-start ticks; a window of 3 sessions or fewer (SPY's minute windows) gets a tick at each new
    clock hour instead, since session starts alone put every label at the window's left edge."""
    from core.shared_plotting import compute_time_ticks

    if len(et_index) and pd.Index(et_index.date).nunique() <= 3:
        hour = pd.Series(et_index.floor("h"))
        first = hour.ne(hour.shift()).to_numpy()
        pos, lab = x[first], pd.Series(et_index[first]).dt.strftime("%m-%d %H:%M ET").to_list()
        step = max(1, int(np.ceil(len(pos) / max_ticks)))
        return pos[::step], lab[::step]
    return compute_time_ticks(et_index, x.astype(float), max_ticks=max_ticks, fmt="%Y-%m-%d %H:%M ET")


def plot_metric_by_year(table: pd.DataFrame, metric: str, chance: float, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    yrs = table.index.astype(str)
    v = table[metric].to_numpy()
    lo, hi = table[f"{metric}_lo"].to_numpy(), table[f"{metric}_hi"].to_numpy()
    ax.bar(yrs, v, color="#1F5A99", alpha=0.8, label="model")
    ax.errorbar(yrs, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", capsize=4, lw=1)
    if "control" in table:
        ax.plot(yrs, table["control"].to_numpy(), "o--", color="#C8423B", label="shuffled-label twin")
    ax.axhline(chance, color="grey", ls="--", lw=0.8, label=f"chance ({chance})")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_calibration(cal: pd.DataFrame, base: float, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(cal["decile"].astype(str), cal["label_mean"], color="#2E8B57", alpha=0.85)
    ax.axhline(base, color="grey", ls="--", lw=0.8, label=f"base rate {base:.3f}")
    ax.set_xlabel("score decile (10 = highest scores)")
    ax.set_ylabel("realised label rate")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_score_distribution(df: pd.DataFrame, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(df["score"].quantile(0.005), df["score"].quantile(0.995), 60)
    ax.hist(df.loc[df["label"] == 0, "score"], bins=bins, density=True, alpha=0.55, color="#9AA5B1", label="label 0")
    ax.hist(df.loc[df["label"] == 1, "score"], bins=bins, density=True, alpha=0.65, color="#2E8B57", label="label 1")
    ax.set_xlabel("score")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


EXAMPLE_KINDS = ("random", "most_hits", "most_false_signals", "most_missed_labels")


def display_flags(df: pd.DataFrame, cfg: ReportConfig, threshold: float) -> pd.DataFrame:
    """Binary `signal` / `true` columns for charts: global score threshold for binary models; for
    ranking models the top `top_frac` of scores and top decile of labels within each cross-section."""
    d = df[list(dict.fromkeys(["timestamp", "entity", "score", "label", cfg.group_col]))].copy()
    if cfg.label_kind == "binary":
        d["signal"] = d["score"] >= threshold
        d["true"] = d["label"] == 1
    else:
        g = d.groupby(cfg.group_col)
        d["signal"] = g["score"].rank(pct=True) > 1 - cfg.top_frac
        d["true"] = g["label"].rank(pct=True) > 0.9
    d["hit"] = d["signal"] & d["true"]
    d["session"] = d["timestamp"].dt.tz_convert("America/New_York").dt.date
    return d


def pick_examples(flags: pd.DataFrame, n_per_kind: int, seed: int) -> list[dict[str, Any]]:
    """Distinct (entity, session) picks per kind; `random` is a uniform draw, not a selection on outcome."""
    per = flags.groupby(["entity", "session"]).agg(signals=("signal", "sum"), labels=("true", "sum"),
                                                     hits=("hit", "sum"))
    per["false_signals"] = per["signals"] - per["hits"]
    per["missed"] = per["labels"] - per["hits"]
    rng = np.random.default_rng(seed)
    picks, used = [], set()

    def take(kind: str, order: pd.Index) -> None:
        k = 0
        for key in order:
            if k >= n_per_kind:
                break
            if key in used:
                continue
            used.add(key)
            row = per.loc[key]
            picks.append({"kind": kind, "entity": key[0], "session": str(key[1]), "signals": int(row["signals"]),
                          "hits": int(row["hits"]), "labels": int(row["labels"])})
            k += 1

    take("random", per.index[rng.permutation(len(per))])
    for kind, col in (("most_hits", "hits"), ("most_false_signals", "false_signals"), ("most_missed_labels", "missed")):
        ranked = per[per[col] > 0].sort_values(col, ascending=False, kind="stable")
        take(kind, ranked.index)
    return picks


def _example_window(price: pd.DataFrame, entity: str, session: str, bars: int) -> pd.DataFrame:
    p = price[price["entity"] == entity].drop(columns="entity") if "entity" in price.columns else price
    if p.empty:
        return p
    p = p.sort_index()
    local = pd.DatetimeIndex(p.index).tz_convert("America/New_York")
    hits = np.flatnonzero(pd.Index(local.date).astype(str) == session)
    if not len(hits):
        return p.iloc[0:0]
    mid = (hits[0] + hits[-1]) // 2
    lo = max(0, mid - bars // 2)
    return p.iloc[lo:lo + bars]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_report(pred: pd.DataFrame, out_dir: str | Path, cfg: ReportConfig, *, price: pd.DataFrame | None = None,
                 windows: list[tuple[str, str]] | None = None, n_examples: int = 0,
                 extra: dict[str, Any] | None = None) -> dict[str, Any]:
    missing = [c for c in REQUIRED if c not in pred.columns]
    if missing:
        raise KeyError(f"prediction frame lacks {missing}; the report needs out-of-sample rows with a split column")
    out = Path(out_dir)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    df = pred.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["year"] = df["timestamp"].dt.year
    df["session"] = df["timestamp"].dt.tz_convert("America/New_York").dt.normalize()
    rng = np.random.default_rng(cfg.seed)
    has_control = "control" in df.columns and df["control"].notna().any()
    res: dict[str, Any] = {"module": cfg.module, "label_kind": cfg.label_kind, "rows": int(len(df)),
                           "first": str(df["timestamp"].min()), "last": str(df["timestamp"].max()),
                           "splits": sorted(map(str, df["split"].unique())), "top_frac": cfg.top_frac}
    rows = []
    for yr, g in df.groupby("year"):
        if cfg.label_kind == "binary":
            m = binary_metrics(g["label"].to_numpy(), g["score"].to_numpy(), cfg.top_frac)
            y, s = g["label"].to_numpy(float), g["score"].to_numpy(float)
            m["auc_lo"], m["auc_hi"] = _boot_ci(g["score"], g["session"], lambda r: auc(y[r], s[r]), cfg.boot, rng)
            if has_control:
                m["control"] = auc(y, g["control"].to_numpy(float))
        else:
            m = ranking_metrics(g, cfg.group_col)
            ics = g.groupby(cfg.group_col).apply(lambda x: x["score"].rank().corr(x["label"].rank()) if len(x) >= 5 else np.nan,
                                                 include_groups=False).dropna()
            arr = ics.to_numpy()
            boots = [rng.choice(arr, len(arr)).mean() for _ in range(cfg.boot)]
            m["ic_mean_lo"], m["ic_mean_hi"] = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            if has_control:
                m["control"] = ranking_metrics(g.assign(score=g["control"]), cfg.group_col)["ic_mean"]
        m["year"] = int(yr)
        rows.append(m)
    by_year = pd.DataFrame(rows).set_index("year")
    res["by_year"] = by_year.round(5).to_dict("index")
    if cfg.label_kind == "binary":
        res["overall"] = binary_metrics(df["label"].to_numpy(), df["score"].to_numpy(), cfg.top_frac)
        if has_control:
            res["overall"]["control_auc"] = auc(df["label"].to_numpy(float), df["control"].to_numpy(float))
        cal = calibration_table(df["label"].to_numpy(float), df["score"].to_numpy(float))
        plot_metric_by_year(by_year, "auc", 0.5, out / "plots/metric_by_year.png", f"{cfg.module}: AUC by year (out of sample)")
        plot_calibration(cal, res["overall"]["base_rate"], out / "plots/calibration.png", f"{cfg.module}: label rate by score decile")
        plot_score_distribution(df, out / "plots/score_distribution.png", f"{cfg.module}: scores of positives vs negatives")
    else:
        res["overall"] = ranking_metrics(df, cfg.group_col)
        cal = calibration_table(df["label"].to_numpy(float), df["score"].to_numpy(float))
        plot_metric_by_year(by_year.rename(columns={"ic_mean": "ic_mean"}), "ic_mean", 0.0, out / "plots/metric_by_year.png",
                            f"{cfg.module}: mean per-bar rank IC by year (out of sample)")
        plot_calibration(cal, float(df["label"].mean()), out / "plots/calibration.png", f"{cfg.module}: mean label by score decile")
    res["calibration"] = cal.round(5).to_dict("records")
    threshold = float(df["score"].quantile(1 - cfg.top_frac))
    res["signal_threshold_score"] = threshold
    if price is not None and windows:
        for i, (a, b) in enumerate(windows):
            pw = price.loc[a:b]
            if len(pw):
                span = f"{pw.index[0].tz_convert('America/New_York'):%Y-%m-%d} .. {pw.index[-1].tz_convert('America/New_York'):%Y-%m-%d} ET"
                plot_price_window(pw, df[["timestamp", "score", "label"]], threshold,
                                  f"{cfg.module}: {span}, OUT OF SAMPLE, signals = top {int(cfg.top_frac * 100)}% of scores",
                                  out / f"plots/price_window_{i}.png")
    if price is not None and n_examples > 0:
        flags = display_flags(df, cfg, threshold)
        chart_threshold = threshold if cfg.label_kind == "binary" else float("nan")
        res["examples"] = []
        counters: dict[str, int] = {}
        for pk in pick_examples(flags, n_examples, cfg.seed):
            pw = _example_window(price, pk["entity"], pk["session"], cfg.example_bars)
            if pw.empty:
                continue
            i = counters.get(pk["kind"], 0)
            counters[pk["kind"]] = i + 1
            sub = flags[flags["entity"] == pk["entity"]][["timestamp", "score", "true", "signal"]]
            sub = sub.rename(columns={"true": "label"}).assign(label=lambda x: x["label"].astype(int))
            span = f"{pw.index[0].tz_convert('America/New_York'):%Y-%m-%d} .. {pw.index[-1].tz_convert('America/New_York'):%Y-%m-%d} ET"
            name = f"example_{pk['kind']}_{i}.png"
            plot_price_window(pw, sub, chart_threshold,
                              f"{cfg.module} {pk['entity']}: {span}, OUT OF SAMPLE, window chosen as {pk['kind'].replace('_', ' ')}"
                              f" (session {pk['session']}), signals = top {int(cfg.top_frac * 100)}%",
                              out / "plots" / name)
            res["examples"].append({**pk, "file": f"plots/{name}"})
    if extra:
        res["extra"] = extra
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    (out / "report.md").write_text(_markdown(res, by_year, cfg))
    return res


def _markdown(res: dict, by_year: pd.DataFrame, cfg: ReportConfig) -> str:
    lines = [f"# Training report: {cfg.module}", "",
             f"- Rows {res['rows']:,}, {res['first']} .. {res['last']}; out-of-sample splits: {', '.join(res['splits'])}",
             f"- Label kind: {cfg.label_kind}; signal = top {int(cfg.top_frac * 100)}% of scores", "", "## Overall", ""]
    lines += [f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in res["overall"].items()]
    t = by_year.round(4).reset_index()
    table = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    table += ["| " + " | ".join(map(str, row)) + " |" for row in t.itertuples(index=False)]
    lines += ["", "## By year", "", *table, "",
              "Charts: plots/metric_by_year.png, plots/calibration.png, plots/score_distribution.png, plots/price_window_*.png, "
              "plots/example_*.png", ""]
    if res.get("examples"):
        lines += ["## Example windows (out of sample)", "",
                  "Random windows are an unselected sample; the others are chosen on outcome to show failure modes.", "",
                  "| kind | entity | session | signals | hits | true labels | chart |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {e['kind']} | {e['entity']} | {e['session']} | {e['signals']} | {e['hits']} | {e['labels']} | {e['file']} |"
                  for e in res["examples"]]
        lines.append("")
    return "\n".join(lines)


__all__ = ["EXAMPLE_KINDS", "ReportConfig", "auc", "binary_metrics", "build_report", "calibration_table",
           "display_flags", "pick_examples", "ranking_metrics"]
