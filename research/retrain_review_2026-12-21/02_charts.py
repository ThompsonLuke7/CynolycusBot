"""Corrected charts for the 2026-12-21 retrain: real candles, the trades the replay actually took, and one
summary figure per variant. Replaces the Colab example charts, which drew no candles for the multi-ticker
units (xsec.py passed open = high = low = close = decision price) and piled SPY's time labels at the left.

Per multi-ticker base variant (momentum_L2_20, htf_PIV, meta_L2_20, meta_L1_20, 30m long, 30m short):
  summary_<variant>.png   (1) outcome by score decile within each decision time (excess over that time's
                          average, before costs), selection vs holdout, holdout twin as markers;
                          (2) rank IC by year with 95% CIs, the twin, and 2 x the cost hurdle;
                          (3) the top-k replay's equity (marked daily) for model, twin and, where defined,
                          plain 12-1 momentum; holdout shaded.
  example_<variant>_<i>.png  candles (1h session bars; daily for Meta; 30m SIP bars for the 30m unit),
                          the replay's own trades on that name (entry, exit, net after cost), decisions
                          where the name was in the top k, rows whose realized outcome ranked in the top
                          20% of names at that decision; lower panel = the name's score percentile among
                          all names at each decision (model, and the twin faint).
Examples are chosen at random with a fixed seed, never on outcome: 2 holdout trades, 1 selection trade,
1 holdout window chosen without regard to picks.

Replay clocks: 16:00 decisions for momentum/HTF/Meta (the scorecard's clock, where 12-1 is defined) and
the 'hourly' clock (10:00..16:00) for the 30m unit. SPY: 2 random holdout sessions per label on minute
candles; signals = score at or above the live threshold percentile of the previous 60 sessions' scores.

    .venv/bin/python -I research/retrain_review_2026-12-21/02_charts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ET, IC_HURDLE, OUT, REPO, RUNS, et_clock, load_oof, unit_config
from core.shared_plotting import compute_time_ticks, plot_candles_from_frame
from strategies.model_training.retrain import xsec

SEED = 20261221
CHARTS = OUT / "charts"
BARS_1H = REPO / "strategies/momentum_expansion/data/work_1h_clock/bars_1h"
BARS_30M = REPO / "Data/research/bars_30m_sip_split"
KIT = REPO / "Data/retrain_kit/cynolycus_retrain/bundles"
VARIANTS = [("momentum_htf_1h", "momentum_L2_20"), ("momentum_htf_1h", "htf_PIV"),
            ("meta_ranker", "meta_L2_20"), ("meta_ranker", "meta_L1_20"),
            ("swing_30m", "long"), ("swing_30m", "short")]
HOURLY = ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00"]
DARK = {"bg": "#0B1220", "panel": "#111A2B", "grid": "#25324A", "text": "#D7DEE8", "model": "#4C9BE8",
        "twin": "#9AA5B1", "mom": "#E3A23B", "win": "#2FBF71", "loss": "#E5484D", "top": "#E3A23B",
        "label": "#2E8B57"}


def _style(ax):
    ax.set_facecolor(DARK["panel"])
    ax.grid(color=DARK["grid"], lw=0.6)
    ax.tick_params(colors=DARK["text"], labelsize=8)
    for s in ax.spines.values():
        s.set_color(DARK["grid"])
    ax.title.set_color(DARK["text"])
    ax.xaxis.label.set_color(DARK["text"])
    ax.yaxis.label.set_color(DARK["text"])


def _fig(*args, **kw):
    fig, axes = plt.subplots(*args, **kw)
    fig.patch.set_facecolor(DARK["bg"])
    for ax in np.atleast_1d(axes).ravel():
        _style(ax)
    return fig, axes


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def decision_rows(unit: str, variant: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    lab = cfg["labels"][variant]
    clocks = HOURLY if unit == "swing_30m" else ["16:00"]
    cols = list(dict.fromkeys(["timestamp", "entity", "session", "can_enter", "entry_px", "entry_session",
                               lab["exit_col"], lab["outcome"], lab["report_label"], "score", "control"]))
    s = cfg["folds"]["starts"] + [cfg["folds"]["end"]]
    parts = []
    for a, b in zip(s[:-1], s[1:]):
        d = load_oof(unit, variant, cols, start=a, end=b)
        parts.append(d[et_clock(d["timestamp"]).isin(clocks).to_numpy()])
    f = pd.concat(parts, ignore_index=True)
    ok = f["can_enter"].astype(bool)
    g = f[ok].groupby("timestamp")
    f.loc[ok, "pct"] = g["score"].rank(pct=True)
    f.loc[ok, "pct_twin"] = g["control"].rank(pct=True)
    f.loc[ok, "out_pct"] = g[lab["report_label"]].rank(pct=True)
    f.loc[ok, "n_names"] = g["score"].transform("size")
    return f, lab


def closes_for(unit: str, cfg: dict) -> pd.DataFrame:
    p = REPO / cfg["source"] / cfg["closes_file"]
    if not p.exists():
        p = KIT / unit / cfg["closes_file"]
    return pd.read_parquet(p)


def bars_for(unit: str, entity: str) -> pd.DataFrame | None:
    if unit == "swing_30m":
        p = BARS_30M / f"{entity}.parquet"
        if not p.exists():
            return None
        b = pd.read_parquet(p)
        b.index = pd.to_datetime(b.index, utc=True)
        clock = b.index.tz_convert(ET)
        mins = clock.hour * 60 + clock.minute
        return b[(mins >= 570) & (mins < 960)][["open", "high", "low", "close"]]
    p = BARS_1H / f"{entity}.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    b.index = pd.to_datetime(b.index, utc=True)
    if unit == "meta_ranker":   # daily candles from the same session bars
        g = b.groupby("session_date")
        d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                          "close": g["close"].last()})
        d.index = pd.to_datetime(pd.Index(d.index).astype(str) + " 09:30").tz_localize(ET).tz_convert("UTC")
        return d
    return b[["open", "high", "low", "close"]]


# ---------------------------------------------------------------------------
# summary figure
# ---------------------------------------------------------------------------

def decile_excess(f: pd.DataFrame, col: str, outcome: str) -> pd.Series:
    d = f[f["can_enter"].astype(bool)].dropna(subset=[col, outcome])
    dec = np.minimum(np.ceil(d.groupby("timestamp")[col].rank(pct=True) * 10), 10).astype(int)
    ex = d[outcome] - d.groupby("timestamp")[outcome].transform("mean")
    return ex.groupby([d["timestamp"], dec]).mean().groupby(level=1).mean() * 100


def summary_figure(unit: str, variant: str, cfg: dict, f: pd.DataFrame, lab: dict, daily: pd.DataFrame) -> Path:
    sel = pd.Timestamp(cfg["selection_end"], tz="UTC")
    side = -1 if lab.get("side") == "short" else 1
    fig, ax = _fig(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1, 1.1, 1.5]})
    # (1) deciles
    out = lab["outcome"]
    s_sel = decile_excess(f[f.timestamp < sel], "score", out)
    s_ho = decile_excess(f[f.timestamp >= sel], "score", out)
    t_ho = decile_excess(f[f.timestamp >= sel], "control", out)
    x = np.arange(1, 11)
    ax[0].bar(x - 0.2, s_sel.reindex(x).to_numpy(), 0.4, color="#3B6EA8", label="model, selection")
    ax[0].bar(x + 0.2, s_ho.reindex(x).to_numpy(), 0.4, color=DARK["model"], label="model, HOLDOUT")
    ax[0].plot(x + 0.2, t_ho.reindex(x).to_numpy(), "o", color=DARK["twin"], ms=5, label="twin, HOLDOUT")
    ax[0].axhline(0, color=DARK["text"], lw=0.6)
    ax[0].set_xticks(x)
    ax[0].set_xlabel("score decile within each decision time (10 = top)")
    ax[0].set_ylabel(f"{out}: excess over the decision's average, % (gross)")
    ax[0].set_title("Does a higher score mean a better trade?", fontsize=10)
    ax[0].legend(fontsize=7, facecolor=DARK["panel"], labelcolor=DARK["text"])
    # (2) IC by year
    m = json.loads((RUNS[unit] / variant / "report" / "metrics.json").read_text())["by_year"]
    yrs = sorted(m)
    ic = np.array([m[y]["ic_mean"] for y in yrs])
    lo = np.array([m[y]["ic_mean_lo"] for y in yrs])
    hi = np.array([m[y]["ic_mean_hi"] for y in yrs])
    tw = np.array([m[y].get("control", np.nan) for y in yrs])
    xi = np.arange(len(yrs))
    ax[1].bar(xi, ic, color=[DARK["model"] if v >= 0 else DARK["loss"] for v in ic], alpha=0.85, label="model IC")
    ax[1].errorbar(xi, ic, yerr=[ic - lo, hi - ic], fmt="none", ecolor=DARK["text"], lw=1)
    ax[1].plot(xi, tw, "o", color=DARK["twin"], ms=5, label="twin IC")
    hurdle = IC_HURDLE.get(variant, IC_HURDLE.get(unit))
    ax[1].axhline(2 * hurdle, color=DARK["mom"], ls="--", lw=1, label=f"2 x cost hurdle ({2 * hurdle:.3f})")
    ax[1].axhline(0, color=DARK["text"], lw=0.6)
    ax[1].set_xticks(xi)
    ax[1].set_xticklabels(yrs)
    ho_year = sel.year if sel.month == 1 else sel.year + 0.5
    for i, y in enumerate(yrs):
        if int(y) >= int(np.floor(ho_year)) and (int(y) > sel.year or sel.month == 1):
            ax[1].axvspan(i - 0.5, i + 0.5, color="#33415C", alpha=0.45, lw=0)
    ax[1].set_title(f"Rank IC vs {lab['report_label']} by year (shaded = holdout only;"
                    f" {sel.year} mixes both)" if sel.month != 1 else f"Rank IC vs {lab['report_label']} by year"
                    " (shaded = holdout)", fontsize=10)
    ax[1].legend(fontsize=7, facecolor=DARK["panel"], labelcolor=DARK["text"])
    # (3) equity
    for col, color, name in (("model", DARK["model"], "model top-k"), ("twin", DARK["twin"], "shuffled-label twin"),
                             ("mom12_1", DARK["mom"], "plain 12-1 momentum")):
        if col in daily.columns:
            eq = (1 + daily[col]).cumprod()
            ax[2].plot(pd.to_datetime(eq.index), eq.to_numpy(), lw=1.2, color=color, label=name)
    ax[2].axvspan(pd.Timestamp(cfg["selection_end"]), pd.to_datetime(daily.index).max(), color="#33415C", alpha=0.45,
                  lw=0, label="holdout")
    ax[2].set_yscale("log")
    ax[2].set_ylabel("growth of $1 (log), net of costs, marked daily")
    pol = cfg["policy"]
    clock = "hourly decisions" if unit == "swing_30m" else "16:00 decisions"
    ax[2].set_title(f"Top-{pol['k']} replay, {pol['cost_bp']:.0f} bp round trip, {clock}, "
                    f"{'short' if side < 0 else 'long'} only", fontsize=10)
    ax[2].legend(fontsize=7, facecolor=DARK["panel"], labelcolor=DARK["text"], loc="upper left")
    fig.suptitle(f"{unit} / {variant}: out-of-fold scores {f.timestamp.min():%Y-%m-%d} .. {f.timestamp.max():%Y-%m-%d}"
                 f" (selection before {cfg['selection_end']}, holdout after)", color=DARK["text"], fontsize=12)
    fig.tight_layout()
    path = CHARTS / f"summary_{variant}.png"
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# example charts
# ---------------------------------------------------------------------------

def _pos(bar_index: pd.DatetimeIndex, ts) -> int:
    """Bar whose start is the last one at or before ts."""
    i = int(bar_index.searchsorted(pd.Timestamp(ts), side="right")) - 1
    return max(0, min(i, len(bar_index) - 1))


def example_chart(unit: str, variant: str, cfg: dict, f: pd.DataFrame, lab: dict, trades: pd.DataFrame,
                  entity: str, center: pd.Timestamp, how: str, period: str, path: Path,
                  featured: pd.Series | None) -> bool:
    bars = bars_for(unit, entity)
    if bars is None or bars.empty:
        return False
    hold = lab.get("hold_sessions", 2)
    pre, post = (3, 3) if unit == "swing_30m" else (max(8, hold // 2), max(6, hold // 2))
    sess = pd.Index(bars.index.tz_convert(ET).normalize().unique())
    c = int(sess.searchsorted(pd.Timestamp(center).tz_convert(ET).normalize()))
    end_c = c
    if featured is not None:
        end_c = int(sess.searchsorted(pd.Timestamp(featured["exit_ts"]).tz_convert(ET).normalize()))
    a, b = sess[max(0, c - pre)], sess[min(len(sess) - 1, end_c + post)]
    w = bars[(bars.index.tz_convert(ET).normalize() >= a) & (bars.index.tz_convert(ET).normalize() <= b)]
    if len(w) < 10:
        return False
    idx = w.index
    fig, (ax_p, ax_s) = _fig(2, 1, figsize=(15, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    plot_candles_from_frame(ax_p, w, compressed=True)
    rngp = float((w["high"] - w["low"]).median()) or 0.004 * float(w["close"].median())
    side = -1 if lab.get("side") == "short" else 1
    bar_len = {"swing_30m": pd.Timedelta(minutes=30), "meta_ranker": pd.Timedelta(hours=7)}.get(unit, pd.Timedelta(hours=1))
    rows = f[(f["entity"] == entity) & (f["timestamp"] >= idx[0]) & (f["timestamp"] <= idx[-1] + bar_len)]
    # realized outcome in the top 20% of names at that decision
    good = rows[rows["out_pct"] >= 0.8]
    if len(good):
        xs = [_pos(idx, t) for t in good["timestamp"]]
        ax_p.scatter(xs, w["low"].to_numpy()[xs] - 0.9 * rngp, marker="^", s=34, color=DARK["label"], zorder=4,
                     label="realized outcome in top 20% of names (this decision)")
    k = cfg["policy"]["k"]
    topk = rows[rows["pct"] >= 1 - k / rows["n_names"]]
    if len(topk):
        xs = [_pos(idx, t) for t in topk["timestamp"]]
        ax_p.scatter(xs, w["high"].to_numpy()[xs] + 0.9 * rngp, marker="o", s=22, color=DARK["top"], zorder=4,
                     label=f"in the model's top {k} at this decision")
    tr = trades[(trades["entity"] == entity) & (trades["entry_ts"] >= idx[0] - pd.Timedelta(days=1))
                & (trades["entry_ts"] <= idx[-1])]
    for t in tr.itertuples(index=False):
        # a 16:00 decision fills at the next session's open; the 30m unit fills at its decision bar
        x0 = _pos(idx, t.entry_ts if unit == "swing_30m" else pd.Timestamp(f"{t.entry_session} 09:30", tz=ET))
        x1 = _pos(idx, pd.Timestamp(t.exit_ts) - pd.Timedelta(minutes=1))
        p0, p1 = t.entry_px, t.entry_px * (1 + side * t.gross)
        col = DARK["win"] if t.net > 0 else DARK["loss"]
        lw = 2.6 if featured is not None and t.entry_ts == featured["entry_ts"] else 1.4
        ax_p.plot([x0, x1], [p0, p1], color=col, lw=lw, zorder=5)
        ax_p.scatter([x0], [p0], marker="^" if side > 0 else "v", s=90, color=col, edgecolor="white", zorder=6)
        ax_p.scatter([x1], [p1], marker="X", s=70, color=col, edgecolor="white", zorder=6)
        ax_p.annotate(f"{t.net:+.1%}", (x1, p1), textcoords="offset points", xytext=(6, 6), color=col, fontsize=9)
    ax_p.plot([], [], color=DARK["win"], lw=2, label="replay trade (entry marker -> X exit), net after cost: win")
    ax_p.plot([], [], color=DARK["loss"], lw=2, label="replay trade: loss")
    ax_p.legend(loc="upper left", fontsize=7, facecolor=DARK["panel"], labelcolor=DARK["text"])
    ax_p.set_ylabel("price")
    if len(rows):
        xs = np.array([_pos(idx, t) for t in rows["timestamp"]])
        ax_s.plot(xs, rows["pct"].to_numpy() * 100, "-o", ms=3, lw=1, color=DARK["model"], label="model score percentile")
        ax_s.plot(xs, rows["pct_twin"].to_numpy() * 100, "-", lw=0.8, color=DARK["twin"], alpha=0.7,
                  label="twin score percentile")
        cut = float(np.nanmedian(100 * (1 - k / rows["n_names"])))
        ax_s.axhline(cut, color=DARK["top"], ls="--", lw=0.9, label=f"top-{k} cutoff (~{cut:.1f})")
    ax_s.set_ylim(0, 102)
    ax_s.set_ylabel("percentile among all names")
    ax_s.legend(loc="lower left", fontsize=7, facecolor=DARK["panel"], labelcolor=DARK["text"], ncol=3)
    et = idx.tz_convert(ET)
    ticks, labels = compute_time_ticks(et, np.arange(len(idx), dtype=float), max_ticks=14,
                                       fmt="%Y-%m-%d" if unit == "meta_ranker" else "%Y-%m-%d %H:%M")
    ax_s.set_xticks(ticks)
    ax_s.set_xticklabels(labels, rotation=35, ha="right", fontsize=8, color=DARK["text"])
    bar = {"swing_30m": "30-minute SIP bars", "meta_ranker": "daily bars"}.get(unit, "1-hour session bars")
    ax_s.set_xlabel(f"{bar}, US/Eastern (overnight gaps removed)")
    fold = rows["timestamp"].min() if len(rows) else center
    head = f" | featured trade net {featured['net']:+.2%}" if featured is not None else ""
    ax_p.set_title(f"{unit} / {variant}  {entity}: {et[0]:%Y-%m-%d} .. {et[-1]:%Y-%m-%d} ET | OUT OF FOLD, "
                   f"{period.upper()} | chosen: {how}{head}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=105, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def examples(unit: str, variant: str, cfg: dict, f: pd.DataFrame, lab: dict, trades: pd.DataFrame) -> list[dict]:
    rng = np.random.default_rng(SEED)
    sel = cfg["selection_end"]
    plan = [("holdout", "random replay trade")] * 2 + [("selection", "random replay trade"),
                                                        ("holdout", "random window (any name)")]
    made, out = 0, []
    for period, how in plan:
        for _ in range(25):
            if "trade" in how:
                pool = trades[(trades["entry_session"] >= sel) == (period == "holdout")]
                t = pool.iloc[int(rng.integers(len(pool)))]
                ok = example_chart(unit, variant, cfg, f, lab, trades, t["entity"], t["entry_ts"], how, period,
                                   CHARTS / f"example_{variant}_{made}.png", t)
                rec = {"entity": t["entity"], "entry": str(t["entry_ts"]), "net": float(t["net"])}
            else:
                pool = f[(f["timestamp"] >= pd.Timestamp(sel, tz="UTC")) & f["can_enter"].astype(bool)]
                r = pool.iloc[int(rng.integers(len(pool)))]
                ok = example_chart(unit, variant, cfg, f, lab, trades, r["entity"], r["timestamp"], how, period,
                                   CHARTS / f"example_{variant}_{made}.png", None)
                rec = {"entity": r["entity"], "center": str(r["timestamp"])}
            if ok:
                out.append({"file": f"charts/example_{variant}_{made}.png", "period": period, "how": how, **rec})
                made += 1
                break
    return out


# ---------------------------------------------------------------------------
# SPY
# ---------------------------------------------------------------------------

def spy_examples() -> list[dict]:
    from strategies.model_training import training_report as trp

    cfg = unit_config("spy_daytrader")
    px = pd.read_parquet(KIT / "spy_daytrader" / cfg["minutes_file"]).set_index("timestamp")
    px.index = pd.to_datetime(px.index, utc=True)
    rng = np.random.default_rng(SEED)
    out = []
    for variant, side in (("b_long", "long"), ("a_long", "long"), ("b_short", "short")):
        o = pd.read_parquet(RUNS["spy_daytrader"] / variant / "oof.parquet",
                            columns=["timestamp", "session", "score", "label"])
        o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True) + pd.Timedelta(minutes=cfg["grid"]["bar_minutes"])
        q = cfg["policy"]["live_threshold"][side]
        sessions = sorted(o["session"].unique())
        win = cfg["policy"]["percentile_window_sessions"]
        hold = [s for i, s in enumerate(sessions) if s >= cfg["selection_end"] and i >= win]
        for j in range(2):
            s = hold[int(rng.integers(len(hold)))]
            i = sessions.index(s)
            thr = {s: float(o[o["session"].isin(sessions[i - win:i])]["score"].quantile(q))}
            day = o[o["session"] == s].copy()
            day["signal"] = day["score"] >= thr[s]
            pw = px[px.index.tz_convert(ET).strftime("%Y-%m-%d") == s]
            name = f"spy_{variant}_{j}.png"
            trp.plot_price_window(pw, day[["timestamp", "score", "label", "signal"]], thr[s],
                                  f"spy_daytrader / {variant} SPY {s}: HOLDOUT, OUT OF FOLD, random session; signal = score >= "
                                  f"{q:.3g} percentile of the previous 60 sessions (live rule), top {100 * (1 - q):.0f}%",
                                  CHARTS / name)
            out.append({"file": f"charts/{name}", "session": s, "signals": int(day["signal"].sum()),
                        "label_rate": float(day["label"].mean())})
    return out


def main(only: list[str] | None = None) -> None:
    """Render every chart, or only the variants named in `only` ("spy" = the SPY examples), merging into the index."""
    CHARTS.mkdir(parents=True, exist_ok=True)
    index_path = OUT / "charts_index.json"
    index = json.loads(index_path.read_text()) if only and index_path.exists() else {}
    for unit, variant in VARIANTS:
        if only and variant not in only:
            continue
        cfg = unit_config(unit)
        f, lab = decision_rows(unit, variant, cfg)
        closes = closes_for(unit, cfg)
        side = -1 if lab.get("side") == "short" else 1
        tr = xsec.replay_slots(f, "score", lab["outcome"], k=cfg["policy"]["k"], cost_bp=cfg["policy"]["cost_bp"],
                               exit_col=lab["exit_col"], side=side)
        daily_path = OUT / f"daily_{unit}_{variant}.parquet"
        if daily_path.exists():
            daily = pd.read_parquet(daily_path)
        else:   # 30m: model and twin at the hourly clock
            first = f["session"].min()
            ses = [d for d in sorted(closes["session"].unique()) if first <= d]
            cols = {}
            for name, col in (("model", "score"), ("twin", "control")):
                t = tr if col == "score" else xsec.replay_slots(f, col, lab["outcome"], k=cfg["policy"]["k"],
                                                               cost_bp=cfg["policy"]["cost_bp"], exit_col=lab["exit_col"], side=side)
                last = max(f["session"].max(), t["exit_session"].max())
                cols[name] = xsec.mark_daily(t, closes, [d for d in ses if d <= last], cfg["policy"]["k"], cfg["policy"]["cost_bp"])
            daily = pd.DataFrame(cols)
            daily.to_parquet(daily_path)
        s = summary_figure(unit, variant, cfg, f, lab, daily)
        ex = examples(unit, variant, cfg, f, lab, tr)
        index[variant] = {"summary": str(s.relative_to(OUT)), "examples": ex}
        print(variant, "->", s.name, [e["file"] for e in ex], flush=True)
        del f
    if not only or "spy" in only:
        index["spy"] = spy_examples()
    index_path.write_text(json.dumps(index, indent=2, default=str))
    print("wrote", index_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="variants to (re)render, e.g. short spy; default all")
    main(ap.parse_args().only)
