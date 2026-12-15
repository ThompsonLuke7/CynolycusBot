"""Why the levels test is null, in numbers and on named dates (exploratory, after the frozen run).

1. Random-walk check: each event starts inside the band on the approach side, so the hold barrier is closer than the
   break barrier. A driftless walk reaches the nearer barrier first with probability (H + x) / 2H (x = entry offset
   toward the approach side). Compare that with the actual hold rate, real and fake.
2. Day type: correlation of each session's real-level hold rate with its fake-line hold rate.
3. Fade every event (enter at the event close, exit at the barrier close): P&L per share, real vs fake.
4. Example dates, chosen by a fixed rule (not by eye): the session where the real levels held best, the worst, and the
   median (each with >= 15 resolved real events), plus 2026-12-08 (the user's annotated chart, live levels).
   Each chart draws the real levels (solid) and fake copy 1 (dashed), with every event marked held / broke.

    .venv/bin/python research/level_scope_2026-12-09/06_explain.py
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "core"))
from shared_plotting import apply_mpl_defaults, plot_candles, save_figure, style_figure  # noqa: E402

_s = importlib.util.spec_from_file_location("t4", HERE / "04_tests.py")
t4 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(t4)
nf = t4.nf
TABLE = REPO / "Data" / "research" / "level_scope" / "event_table.parquet"
PLOTS = HERE / "outputs" / "plots"
COST_PER_SHARE = 0.02          # SPY round trip: one cent spread plus a cent of slippage
USER_DAY = date(2026, 12, 8)


def boot_mean(x: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = 3) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    s = pd.Series(x).groupby(groups).agg(["sum", "size"])
    idx = rng.integers(0, len(s), (B, len(s)))
    bs = s["sum"].to_numpy()[idx].sum(1) / s["size"].to_numpy()[idx].sum(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def numbers(ev: pd.DataFrame) -> pd.DataFrame:
    r = ev[ev.held >= 0].copy()
    print("1. Hold rate vs a driftless random walk from the same entry (resolved events)")
    for real, g in r.groupby("real"):
        print(f"   {'real' if real else 'fake'}: actual {g.held.mean():.1%}, random walk {g.rw_hold.mean():.1%}, "
              f"n {len(g)}")
    for layer, g in r[r.real].groupby("layer"):
        print(f"   real {layer:9s}: actual {g.held.mean():.1%}, random walk {g.rw_hold.mean():.1%}, n {len(g)}")
    day = r.groupby(["day", "real"])["held"].agg(["mean", "size"]).unstack("real")
    day.columns = [f"{a}_{'real' if b else 'fake'}" for a, b in day.columns]
    ok = (day["size_real"] >= 15) & (day["size_fake"] >= 15)
    rho = np.corrcoef(day.loc[ok, "mean_real"], day.loc[ok, "mean_fake"])[0, 1]
    print(f"\n2. Per-session hold rate, real vs fake (sessions with >= 15 of each: {ok.sum()}): corr {rho:+.2f}")
    q = pd.qcut(day.loc[ok, "mean_fake"], 4, labels=["fake lines held least", "2", "3", "fake lines held most"])
    print(day.loc[ok].groupby(q, observed=True)[["mean_real", "mean_fake"]].mean().round(3).to_string())

    print("\n3. Fade every event, exit at the barrier close (per share; cost $0.02 round trip)")
    r["usd"] = r.pnl_atr * r.atr - COST_PER_SHARE
    r["usd_gross"] = r.pnl_atr * r.atr
    for real, g in r.groupby("real"):
        m, lo, hi = boot_mean(g.usd.to_numpy(), g.day.to_numpy())
        print(f"   {'real' if real else 'fake'}: gross ${g.usd_gross.mean():+.4f}, net ${m:+.4f} [{lo:+.4f}, {hi:+.4f}], "
              f"win {np.mean(g.usd > 0):.1%}, n {len(g)}")
    return day.loc[ok]


def chart(day: date, bars: pd.DataFrame, real_tracks: list[dict], fake_tracks: list[dict], ev: pd.DataFrame,
          title: str, path: Path) -> None:
    theme = apply_mpl_defaults()
    fig, ax = plt.subplots(figsize=(15, 7.5))
    x = np.arange(len(bars))
    plot_candles(ax, x, bars["open"], bars["high"], bars["low"], bars["close"], width=0.7)
    for tr, style in ((real_tracks, dict(ls="-", lw=1.3, alpha=0.85)), (fake_tracks, dict(ls="--", lw=1.0, alpha=0.7))):
        for t in tr:
            a = t["active"].astype(float)
            if not a.any():
                continue
            y = np.where(t["active"], t["price"], np.nan)
            col = "#8a63d2" if t["layer"].startswith("OPT") else "#3b82c4"
            if tr is fake_tracks:
                col = "#e08a2c"
            ax.plot(x, y, color=col, **style)
    for real, mk in ((True, "o"), (False, "s")):
        g = ev[ev.real == real]
        for held, col in ((1, "#1a9e50"), (0, "#d43d3d"), (-1, "#888888")):
            h = g[g.held == held]
            ax.scatter(h["e"], bars["close"].to_numpy()[h["e"].to_numpy()], s=46 if real else 30, marker=mk,
                       facecolors=col if real else "none", edgecolors=col, linewidths=1.4, zorder=5)
    ticks = list(range(0, len(bars), 30))
    ax.set_xticks(ticks, [f"{9 + (30 + i) // 60}:{(30 + i) % 60:02d}" for i in ticks])
    ax.set_xlim(-2, len(bars) + 1)
    lo, hi = bars["low"].min(), bars["high"].max()
    pad = 0.15 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("ET (1-minute candles)")
    ax.set_ylabel("SPY")
    ax.set_title(title, fontsize=11)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#3b82c4", lw=1.3, label="real TA level"),
               Line2D([], [], color="#8a63d2", lw=1.3, label="real options level"),
               Line2D([], [], color="#e08a2c", lw=1.0, ls="--", label="fake line (whole set shifted, copy 1 of 3)"),
               Line2D([], [], color="#1a9e50", marker="o", ls="", label="held (filled = real, hollow square = fake)"),
               Line2D([], [], color="#d43d3d", marker="o", ls="", label="broke"),
               Line2D([], [], color="#888888", marker="o", ls="", label="still open at the close")]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.85, labelcolor=theme.text,
              facecolor=theme.axes_bg, edgecolor=theme.muted_text)
    style_figure(fig, ax)
    save_figure(fig, path, close=True)


def history_day(day: date, ev: pd.DataFrame, label: str) -> None:
    daily = nf.daily_table()
    row = daily.loc[day]
    bars, _ = t4.bars_for(day)
    lv = pd.read_parquet(t4.LEVELS / f"{day}.parquet")
    ta = t4.ta_tracks(day, bars, row)
    opt, _ = t4.opt_tracks(lv, len(bars))
    base = ta + opt
    fakes = nf.fake_tracks(base, float(row["ATR14"]), np.random.default_rng([nf.SEED, day.toordinal()]))
    per = len(base)
    keep = ("TA", "OPT_D0", "OPT_D012")
    real_t = [t for t in base if t["layer"] in keep]
    fake_t = [t for t in fakes[:per] if t["layer"] in keep]
    g = ev[(ev.day == day) & ev["copy"].isin([0, 1])]
    r, f = ev[(ev.day == day) & ev.real & (ev.held >= 0)], ev[(ev.day == day) & ~ev.real & (ev.held >= 0)]
    title = (f"SPY {day} ({label}): real levels held {r.held.sum()}/{len(r)} = {r.held.mean():.0%}; "
             f"fake lines held {f.held.sum()}/{len(f)} = {f.held.mean():.0%} (all 3 copies)")
    chart(day, bars, real_t, fake_t, g, title, PLOTS / f"explain_{day}.png")
    print(f"   chart: outputs/plots/explain_{day}.png  ({title})")


def user_day() -> None:
    """2026-12-08 with the live 0-2 DTE ladder (the user's chart), TA levels and 3 fake copies."""
    day = USER_DAY
    daily = nf.daily_table()
    bars = nf.regular_bars(day)
    atr = float(daily.loc[day, "ATR14"])
    tracks = [t for t in nf.level_tracks(day, bars, daily) if t["layer"] in ("TA", "OPT")]
    fakes = nf.fake_tracks(tracks, atr, np.random.default_rng([nf.SEED, day.toordinal()]))
    H, band = nf.K_H * atr, np.full(len(bars), nf.K_BAND * atr)
    ends, hi, lo, cl = nf.coarse(bars, 1, 0)
    close = bars["close"].to_numpy()
    rows = []
    for k, tr in enumerate([tracks] + [fakes[i * len(tracks):(i + 1) * len(tracks)] for i in range(nf.N_FAKE)]):
        for t in tr:
            for e, side in nf.events(t["price"], t["active"], ends, hi, lo, cl, band, H, "visit"):
                rows.append({"real": k == 0, "copy": k, "e": e, "held": nf.outcome(close, e, t["price"], side, H),
                             "layer": t["layer"]})
    ev = pd.DataFrame(rows)
    r, f = ev[ev.real & (ev.held >= 0)], ev[~ev.real & (ev.held >= 0)]
    title = (f"SPY {day} (your annotated chart; live 0-2 DTE levels): real levels held {r.held.sum()}/{len(r)} = "
             f"{r.held.mean():.0%}; fake lines held {f.held.sum()}/{len(f)} = {f.held.mean():.0%} (all 3 copies)")
    chart(day, bars, tracks, fakes[:len(tracks)], ev[ev["copy"].isin([0, 1])], title, PLOTS / f"explain_{day}.png")
    print(f"   chart: outputs/plots/explain_{day}.png  ({title})")


def main() -> None:
    ev = pd.read_parquet(TABLE)
    day = numbers(ev)
    print("\n4. Example sessions (rule: best / median / worst real-level hold rate, >= 15 real events each)")
    s = day.sort_values("mean_real")
    show = pd.concat([s.tail(5), s.head(5)])
    print((show[["mean_real", "size_real", "mean_fake", "size_fake"]].round(3)).to_string())
    picks = {s.index[-1]: "real levels' best session", s.index[len(s) // 2]: "median session",
             s.index[0]: "real levels' worst session"}
    for d, label in picks.items():
        history_day(d, ev, label)
    user_day()


if __name__ == "__main__":
    main()
