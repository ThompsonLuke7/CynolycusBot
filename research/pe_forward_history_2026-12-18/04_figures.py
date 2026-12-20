"""Figures for the forward-P/E / PEG / long-history study, from the CSVs written by 01 and 03.

    .venv/bin/python research/pe_forward_history_2026-12-18/04_figures.py

Writes research/pe_forward_history_2026-12-18/figures/*.png (static, light theme from core.shared_plotting).
Series colors are the first three slots of the validated categorical palette (blue, orange, aqua), as in the
2026-12-17 P/E study.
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


def fig_long_history() -> None:
    cum = pd.read_csv(OUT / "long_history_cumulative.csv", index_col=0, parse_dates=True)
    r10 = pd.read_csv(OUT / "long_history_rolling10y.csv", index_col=0, parse_dates=True)
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for ax in (a, b):
        ax.axvspan(pd.Timestamp("1951-07-01"), pd.Timestamp("1963-06-30"), color=T.grid, alpha=0.6, lw=0)
        ax.axvline(pd.Timestamp("2007-01-01"), color=T.spine, lw=1, ls="--")
    for col, c, lab in (("VW decile (Hi10-Lo10)", C1, "Big companies (value-weighted)"),
                        ("EW decile (Hi10-Lo10)", C2, "All companies equally (small ones dominate)")):
        a.plot(cum.index, cum[col], color=c, lw=2, label=lab)
        a.annotate(f"{cum[col].iloc[-1]:.1f}x", (cum.index[-1], cum[col].iloc[-1]), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=9, color=T.text)
        b.plot(r10.index, r10[col] * 100, color=c, lw=2, label=lab)
    a.set_yscale("log")
    a.set_ylabel("growth of $1, cheapest minus most expensive\n(log scale, no costs)")
    a.text(pd.Timestamp("1952-01-01"), a.get_ylim()[1] * 0.6, "1951-63: early data,\nmay overstate value",
           fontsize=8, color=T.muted_text, va="top")
    a.text(pd.Timestamp("2007-09-01"), a.get_ylim()[0] * 1.5, "2007 →", fontsize=9, color=T.muted_text)
    b.axhline(0, color=T.spine, lw=1)
    b.set_ylabel("trailing 10-year average\n(% per year)")
    a.legend(loc="upper left", bbox_to_anchor=(0.18, 1.0), frameon=False, fontsize=9)
    style_figure(fig, [a, b], T)
    fig.suptitle("Cheapest-P/E tenth minus most-expensive tenth of US stocks, July 1951 - April 2026\n"
                 "Source: Kenneth R. French Data Library (CRSP/Compustat), portfolios re-sorted every June on trailing E/P",
                 fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig1_long_history.png", close=True)


def fig_periods() -> None:
    d = pd.read_csv(OUT / "long_history_periods.csv")
    per = [("P1 1963-07..1976-12 (pre-Basu)", "1963-1976"), ("P2 1977-01..2006-12", "1977-2006"),
           ("P3 2007-01..2026-04 (recent)", "2007-Apr 2026"), ("CLASSIC 1963-07..2006-12", "1963-2006 combined")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(per))[::-1]
    for off, (sp, c, lab) in zip((0.14, -0.14), (("VW decile (Hi10-Lo10)", C1, "Big companies (value-weighted)"),
                                                 ("EW decile (Hi10-Lo10)", C2, "All companies equally"))):
        for yi, (p, _) in zip(y, per):
            r = d[(d["spread"] == sp) & (d["period"] == p)].iloc[0]
            ax.plot([r["lo"] * 100, r["hi"] * 100], [yi + off] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(r["ann"] * 100, yi + off, "o", color=c, ms=8, mec=T.axes_bg, mew=1.5, label=lab if yi == y[0] else None)
            ax.annotate(f"{r['ann']:+.1%}", (r["hi"] * 100, yi + off), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=T.text)
    ax.axvline(0, color=T.spine, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in per])
    ax.set_xlabel("cheapest minus most expensive tenth, % per year (dot = average, line = 95% interval)")
    style_figure(fig, [ax], T)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Low P/E beat high P/E before 2007, not since. Was that bad luck or the end of it?", fontsize=11,
                 color=T.text)
    save_figure(fig, FIG / "fig2_long_history_periods.png", close=True)


def fig_forward() -> None:
    d = pd.read_csv(OUT / "forward_tests.csv")
    rows = [("F2 trailing GAAP E/P (P/E-defined)", "Trailing P/E (company filings)"),
            ("F2 trailing street E/P (P/E-defined)", "Trailing P/E (analyst-basis EPS)"),
            ("F1 forward E/P (P/E-defined) [PRIMARY]", "Forward P/E (analyst consensus)"),
            ("F3 1/forward PEG (growth>0, fwd E>0)", "Forward PEG"),
            ("F3 1/trailing GAAP PEG (growth>0, E>0)", "Trailing PEG"),
            ("F6 oracle E/P (realised next 4 quarters)", "P/E on next year's ACTUAL earnings\n(impossible: knows the future)")]
    panels = [("x_ann", "Around the earnings report\n(close before -> 1 session after the reaction)", 0.03),
              ("x_q", "The whole next quarter\n(close before the report -> 63 sessions later)", 0.052)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (out, title, ref) in zip(axes, panels):
        ax.axvspan(-ref, ref, color=T.grid, alpha=0.5, lw=0, label="smaller than a useful edge")
        ax.axvline(0, color=T.spine, lw=1)
        for yi, (sig, _) in zip(y, rows):
            r = d[(d["signal"] == sig) & (d["outcome"] == out)].iloc[0]
            ax.plot([r["disc_lo"], r["disc_hi"]], [yi + 0.12] * 2, color=C1, lw=2, solid_capstyle="round")
            ax.plot(r["disc_mean"], yi + 0.12, "o", color=C1, ms=7, mec=T.axes_bg, mew=1.5,
                    label="2017-2024" if yi == y[0] else None)
            if np.isfinite(r["late_mean"]):
                ax.plot([r["late_lo"], r["late_hi"]], [yi - 0.12] * 2, color=C2, lw=2, solid_capstyle="round")
                ax.plot(r["late_mean"], yi - 0.12, "o", color=C2, ms=7, mfc=T.axes_bg, mew=2,
                        label="2025-Apr 2026 (partly seen)" if yi == y[0] else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("rank IC within the week's reporters (positive = cheap did better)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in rows])
    style_figure(fig, axes, T)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0, -0.36))
    fig.suptitle("2017-2024: trailing P/E, forward P/E and PEG had no edge; only knowing next year's earnings would have.\n"
                 "Cheap stocks did better in 2025-Apr 2026 (orange), as the earlier study also found. "
                 "37,398 releases of top-1,000 US stocks; mean rank IC, 95% interval",
                 fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig3_forward_vs_trailing.png", close=True)


def fig_priced() -> None:
    d = pd.read_csv(OUT / "priced_accordingly.csv")
    terc = ["cheap (low P/E)", "middle", "expensive (high P/E)"]
    res = [("beat", C1), ("meet", C2), ("miss", C3)]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(terc))
    w = 0.26
    for k, (r, c) in enumerate(res):
        g = d[d["result"] == r].set_index("tercile").reindex(terc)
        xs = x + (k - 1) * w
        ax.bar(xs, g["mean_x_ann"] * 100, width=w, color=c, edgecolor=T.axes_bg, linewidth=2,
               label=f"{r} consensus")
        ax.errorbar(xs, g["mean_x_ann"] * 100, yerr=[(g["mean_x_ann"] - g["lo"]) * 100, (g["hi"] - g["mean_x_ann"]) * 100],
                    fmt="none", ecolor=T.text, elinewidth=1, capsize=0)
        for xi, (_, row) in zip(xs, g.iterrows()):
            up = row["mean_x_ann"] > 0
            ax.annotate(f"{row['mean_x_ann']:+.1%}\n({row['share']:.0%} of reports)",
                        (xi, (row["hi"] if up else row["lo"]) * 100), xytext=(0, 4 if up else -4),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=7.5,
                        color=T.text)
    ax.axhline(0, color=T.spine, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\nforward P/E third" for t in terc])
    ax.set_ylabel("market-relative move around the report (%)")
    ax.set_ylim(-5.4, 2.8)
    style_figure(fig, [ax], T)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=9, ncol=3)
    fig.suptitle("The market prices the beat or miss, whatever the P/E (2017-2024, 31,000 reports)\n"
                 "Expensive stocks were not punished more for misses; the surprise is only known after the report",
                 fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig4_priced_accordingly.png", close=True)


def fig_report_days() -> None:
    d = pd.read_csv(OUT / "forward_tests.csv")
    d = d[d["family"] == "T1"]
    rows = [("all names report days", "Report days, all stocks"), ("all names other days", "Other days, all stocks"),
            ("P/E-defined report days", "Report days, profitable only"),
            ("P/E-defined other days", "Other days, profitable only")]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-1.5, 1.5, color=T.grid, alpha=0.5, lw=0,
               label="the 1963-2006 premium if it were all earned on 4 report days a year (about 1.5% each)")
    ax.axvline(0, color=T.spine, lw=1)
    for yi, (sig, _) in zip(y, rows):
        r = d[d["signal"] == sig].iloc[0]
        c = C1 if "report" in sig else C2
        ax.plot([r["disc_lo"] * 100, r["disc_hi"] * 100], [yi] * 2, color=c, lw=2, solid_capstyle="round")
        ax.plot(r["disc_mean"] * 100, yi, "o", color=c, ms=8, mec=T.axes_bg, mew=1.5)
        v = 0.0 if abs(r["disc_mean"]) < 5e-5 else r["disc_mean"]
        ax.annotate(f"{v:+.2%}", (r["disc_hi"] * 100, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=T.text)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in rows])
    ax.set_xlabel("cheapest minus most expensive fifth, next-day market-relative return (%), 2017-2024")
    style_figure(fig, [ax], T)
    ax.legend(loc="lower left", frameon=False, fontsize=8, bbox_to_anchor=(0, -0.55))
    fig.suptitle("Low P/E did not pay on earnings days either", fontsize=11, color=T.text)
    save_figure(fig, FIG / "fig5_report_days.png", close=True)


def main() -> None:
    apply_mpl_defaults(T)
    FIG.mkdir(exist_ok=True)
    fig_long_history()
    fig_periods()
    fig_forward()
    fig_priced()
    fig_report_days()
    print("figures:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))


if __name__ == "__main__":
    main()
