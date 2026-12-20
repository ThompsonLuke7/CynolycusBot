"""Figures for the P/E study, from the CSVs written by 02_pe_tests.py and 03_pe_correlations.py.

    .venv/bin/python research/pe_study_2026-12-17/04_figures.py

Writes research/pe_study_2026-12-17/figures/*.png (static, light theme from core.shared_plotting).
Series colours are the first three slots of the validated categorical palette (dataviz reference palette:
blue, orange, aqua), which pass the all-pairs colour-blind checks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from core.shared_plotting.figures import save_figure  # noqa: E402
from core.shared_plotting.theme import LIGHT_THEME, apply_mpl_defaults, style_figure  # noqa: E402

OUT, FIG = HERE / "outputs", HERE / "figures"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
T = LIGHT_THEME
H = (1, 5, 21, 63)
HLAB = {1: "next day (1 session)", 5: "next week (5)", 21: "next month (21)", 63: "next quarter (63)"}


def ref_ic(h: int) -> float:
    return 0.03 * np.sqrt(h / 21)


def dot_rows(ax, rows: pd.DataFrame, late: pd.DataFrame | None, h: int, labels: list[str]) -> None:
    y = np.arange(len(labels))[::-1]
    ref = ref_ic(h)
    ax.axvspan(-ref, ref, color=T.grid, alpha=0.5, lw=0, label="smaller than a useful edge")
    ax.axvline(0, color=T.spine, lw=1)
    for yi, lab in zip(y, labels):
        r = rows[rows["test"] == lab]
        if len(r):
            r = r.iloc[0]
            ax.plot([r["lo"], r["hi"]], [yi + 0.12, yi + 0.12], color=C1, lw=2, solid_capstyle="round")
            ax.plot(r["mean"], yi + 0.12, "o", color=C1, ms=7, mec=T.axes_bg, mew=1.5,
                    label="2017-2024 (discovery)" if yi == y[0] else None)
        if late is not None:
            q = late[late["test"] == lab]
            if len(q):
                q = q.iloc[0]
                ax.plot([q["lo"], q["hi"]], [yi - 0.12, yi - 0.12], color=C2, lw=2, solid_capstyle="round")
                ax.plot(q["mean"], yi - 0.12, "o", color=C2, ms=7, mfc=T.axes_bg, mew=2,
                        label="2025-Apr 2026 (late, partly seen)" if yi == y[0] else None)
    ax.set_title(HLAB[h], fontsize=10)


def fig_overview(S: pd.DataFrame) -> None:
    tests = [
        ("H1 E/P, all names (losses = most expensive)", "Low P/E, whole market"),
        ("H1p E/P minus the recent-price channel [PRIMARY]", "Low P/E, price-bounce removed"),
        ("H1+ E/P > 0 only (P/E defined)", "Low P/E, profitable only"),
        ("H2 within identity sector (11): cheap vs peers, return vs peers", "Cheap vs sector peers"),
        ("H2 within SIC 2-digit industry: cheap vs peers, return vs peers", "Cheap vs industry peers"),
        ("H2 within SIC 3-digit peers: cheap vs peers, return vs peers", "Cheap vs closest peers"),
        ("H3 across sectors: cheap sector vs dear sector", "Cheap sector vs dear sector"),
        ("H4 cheap vs its own 5-year history", "Cheap vs its own history"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), sharey=True)
    for ax, h in zip(axes, H):
        d = S[(S["h"] == h) & (S["window"] == "disc")]
        l = S[(S["h"] == h) & (S["window"] == "late")]
        dot_rows(ax, d, l, h, [t for t, _ in tests])
        ax.set_xlabel("rank IC (positive = cheap stocks did better)")
    axes[0].set_yticks(np.arange(len(tests))[::-1])
    axes[0].set_yticklabels([lab for _, lab in tests])
    style_figure(fig, axes, T)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0, -0.42))
    fig.suptitle("Does a low P/E predict beating the market? Mean rank IC with 95% block-bootstrap CI\n"
                 "Top-1,000 liquid US stocks, daily decisions; grey band = smaller than a useful edge "
                 "(IC 0.03 at a month, scaled by horizon)", fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig1_pe_ic_by_horizon.png", close=True)


def fig_buckets(B: pd.DataFrame, G: pd.DataFrame) -> None:
    order = ["loss", "0-10", "10-15", "15-20", "20-30", "30-50", "50-100", ">=100"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    b = B[B["h"] == 63].set_index("bucket").reindex(order)
    x = np.arange(len(order))
    axes[0].bar(x, 100 * b["mean"], color=C1, width=0.65)
    axes[0].errorbar(x, 100 * b["mean"], yerr=[100 * (b["mean"] - b["lo"]), 100 * (b["hi"] - b["mean"])],
                     fmt="none", ecolor=T.text, lw=1, capsize=3)
    axes[0].axhline(0, color=T.spine, lw=1)
    axes[0].set_xticks(x, ["loss-\nmaking", *order[1:]])
    axes[0].set_xlabel("trailing P/E at the decision")
    axes[0].set_ylabel("next-quarter return vs the average stock, %")
    axes[0].set_title("What happened to the STOCK (next 63 sessions, 2017-2024)", fontsize=10)
    g = G.set_index("bucket").reindex(order[1:])
    x2 = np.arange(len(order) - 1)
    axes[1].bar(x2, 100 * g["share_earnings_fell"], color=C2, width=0.65)
    for xi, v, gr in zip(x2, g["share_earnings_fell"], g["median_next_ni_growth"]):
        axes[1].text(xi, 100 * v + 1.5, f"{100 * v:.0f}%", ha="center", fontsize=9, color=T.text)
        axes[1].text(xi, 100 * v - 3, f"median\n{100 * gr:+.0f}%", ha="center", va="top", fontsize=7.5, color="white")
    axes[1].set_xticks(x2, order[1:])
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("trailing P/E at the decision (profitable names)")
    axes[1].set_ylabel("share whose earnings FELL over the next year, %")
    axes[1].set_title("What happened to the EARNINGS next year (look-ahead, descriptive;\nlabel inside = median earnings growth)", fontsize=10)
    style_figure(fig, axes, T)
    fig.suptitle("A P/E is a forecast of earnings: low-P/E names' earnings usually fell, high-P/E names' grew; "
                 "the stocks ended up with similar returns", fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig2_pe_buckets.png", close=True)


def fig_sectors(G: pd.DataFrame) -> None:
    s = G[(G["family"] == "sector_name")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    order = s[s["h"] == 63].sort_values("mean")["group"].tolist()
    y = np.arange(len(order))
    for ax, h in zip(axes, (21, 63)):
        d = s[s["h"] == h].set_index("group").reindex(order)
        ax.axvspan(-ref_ic(h), ref_ic(h), color=T.grid, alpha=0.5, lw=0)
        ax.axvline(0, color=T.spine, lw=1)
        sig = d["t"].abs() >= 3
        for yi, (_, r), sg in zip(y, d.iterrows(), sig):
            col = C1 if sg else T.neutral
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=col, lw=2, solid_capstyle="round")
            ax.plot(r["mean"], yi, "o", color=col, ms=7, mec=T.axes_bg, mew=1.5)
        ax.set_title(HLAB[h], fontsize=10)
        ax.set_xlabel("rank IC inside the sector (positive = cheap beat dear)")
    axes[0].set_yticks(y, order)
    style_figure(fig, axes, T)
    fig.suptitle("Low P/E inside each sector, 2017-2024 (blue = |t| >= 3, none reached it; grey = not significant;\n"
                 "grey band = smaller than a useful edge)", fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig3_pe_ic_by_sector.png", close=True)


def fig_years(G: pd.DataFrame) -> None:
    y = G[G["family"] == "year"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    years = sorted(y["group"].unique())
    x = np.arange(len(years))
    for off, h, col in ((-0.2, 21, C1), (0.2, 63, C2)):
        d = y[y["h"] == h].set_index("group").reindex(years)
        ax.bar(x + off, d["mean"], width=0.38, color=col, label=f"{HLAB[h]}")
    ax.axhline(0, color=T.spine, lw=1)
    ax.set_xticks(x, years)
    ax.set_ylabel("mean rank IC of E/P in the year")
    ax.legend(frameon=False, fontsize=9)
    style_figure(fig, ax, T)
    ax.set_title("Year by year, all names (2017-2024 discovery; years with a forward window ending by 2024-12-31)",
                 fontsize=10)
    save_figure(fig, FIG / "fig4_pe_ic_by_year.png", close=True)


def fig_spread() -> None:
    d = pd.read_csv(OUT / "spread_ep_h21_disc.csv", parse_dates=["date"])
    l = pd.read_csv(OUT / "spread_ep_h21_late.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for df, col, lab in ((d, C1, "2017-2024 discovery"), (l, C2, "2025-Apr 2026 late (partly seen)")):
        s = df.set_index("date")["spread"].iloc[::21]        # non-overlapping 21-session periods
        cum = (1 + s).cumprod() - 1
        ax.plot(cum.index, 100 * cum.values, color=col, lw=2, label=lab)
    ax.axhline(0, color=T.spine, lw=1)
    ax.set_ylabel("cumulative return, %")
    ax.legend(frameon=False, fontsize=9)
    style_figure(fig, ax, T)
    ax.set_title("Cheapest fifth minus dearest fifth by E/P (all names, equal weight, monthly rebalance, before costs);"
                 " each window starts at 0", fontsize=10)
    save_figure(fig, FIG / "fig5_cheap_minus_dear_cumulative.png", close=True)


def fig_correlations(C: pd.DataFrame) -> None:
    c = C[C["family"] != "look-ahead"].sort_values("corr_all")
    fig, ax = plt.subplots(figsize=(9, 8.5))
    y = np.arange(len(c))
    ax.barh(y, c["corr_all"], color=C1, height=0.62)
    ax.errorbar(c["corr_all"], y, xerr=[c["corr_all"] - c["lo"], c["hi"] - c["corr_all"]], fmt="none",
                ecolor=T.text, lw=1, capsize=2)
    ax.axvline(0, color=T.spine, lw=1)
    ax.set_yticks(y, [f"{r.label}  [{r.family}]" for r in c.itertuples()], fontsize=8)
    ax.set_xlabel("mean monthly rank correlation with E/P\n(positive = low-P/E stocks have more of it)")
    style_figure(fig, ax, T)
    ax.set_title("What a low P/E comes with, 2017-2024 (top-1,000, month-ends)", fontsize=10)
    save_figure(fig, FIG / "fig6_pe_correlations.png", close=True)


def fig_change(S: pd.DataFrame) -> None:
    labs = [("H5a P/E fell over the last {h} sessions", "P/E fell (total)"),
            ("H5b ...its price part (price fell)", "...because the price fell"),
            ("H5c ...its earnings part (earnings rose)", "...because earnings rose"),
            ("H5x earnings part net of the window's return, rows with a new quarter ({h}d)",
             "...earnings change net of price, new-quarter days")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for ax, h in zip(axes, H):
        tl = [a.format(h=h) for a, _ in labs]
        d = S[(S["h"] == h) & (S["window"] == "disc") & S["test"].isin(tl)]
        l = S[(S["h"] == h) & (S["window"] == "late") & S["test"].isin(tl)]
        dot_rows(ax, d, l, h, tl)
        ax.set_xlabel("rank IC")
    axes[0].set_yticks(np.arange(len(labs))[::-1], [b for _, b in labs])
    style_figure(fig, axes, T)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Does a CHANGE in P/E predict the next move? Change window = horizon (panel titles); profitable names;\n"
                 "positive = P/E falling was followed by beating the market", fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig7_pe_change.png", close=True)


def main() -> None:
    apply_mpl_defaults(T)
    FIG.mkdir(exist_ok=True)
    S = pd.read_csv(OUT / "ic_summary.csv")
    G = pd.read_csv(OUT / "subgroups.csv")
    fig_overview(S)
    fig_buckets(pd.read_csv(OUT / "pe_buckets.csv"), pd.read_csv(OUT / "pe_forecasts_growth.csv"))
    fig_sectors(G)
    fig_years(G)
    fig_spread()
    fig_correlations(pd.read_csv(OUT / "correlations.csv"))
    fig_change(S)
    print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
