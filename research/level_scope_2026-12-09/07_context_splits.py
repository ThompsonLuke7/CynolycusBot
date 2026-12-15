"""Do levels work in some contexts? Real minus fake hold rate by context, found on 2023-24, confirmed on 2025-26.

Exploratory (after the frozen run), but with a fixed rule set down here before reading any split:
  * the contexts and their cut points below are the usual level-trading claims, cut at fixed values or at terciles of
    the 2023-24 events (cut points never use 2025-26 data);
  * a context "survives" only if real - fake is above 0 in BOTH periods and the 2025-26 interval excludes 0
    (session bootstrap, 2,000 resamples). With ~40 contexts, about 2 would pass the 2023-24 half by luck alone; the
    confirmation half is the guard.
Fake rows carry the original level's type, options role and strike open interest, so every split compares like with
like. Also reported: the fade's net P&L per share (cost $0.02) for real events in each context, both periods.

    .venv/bin/python research/level_scope_2026-12-09/07_context_splits.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TABLE = REPO / "Data" / "research" / "level_scope" / "event_table.parquet"
SPLIT = pd.Timestamp("2025-01-01").date()
COST = 0.02
B = 2000


def excess(g: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float, int]:
    by = g.groupby(["day", "real"])["held"].agg(["sum", "size"]).unstack("real").fillna(0)
    if ("size", True) not in by or ("size", False) not in by or by[("size", True)].sum() < 30:
        return np.nan, np.nan, np.nan, int(g.real.sum())
    hr, nr, hf, nf = (by[(a, b)].to_numpy() for a, b in (("sum", True), ("size", True), ("sum", False), ("size", False)))
    idx = rng.integers(0, len(by), (B, len(by)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = hr[idx].sum(1) / nr[idx].sum(1) - hf[idx].sum(1) / nf[idx].sum(1)
    pt = hr.sum() / nr.sum() - hf.sum() / nf.sum()
    return 100 * pt, 100 * np.nanpercentile(bs, 2.5), 100 * np.nanpercentile(bs, 97.5), int(nr.sum())


def contexts(ev: pd.DataFrame, disc: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks over ev, keyed 'family: bucket'. Tercile cuts come from the 2023-24 events only."""
    def terc(col: str, names=("low", "mid", "high")) -> dict[str, pd.Series]:
        q1, q2 = disc[col].quantile([1 / 3, 2 / 3])
        return {f"{col}: {names[0]} (<{q1:.2f})": ev[col] < q1, f"{col}: {names[1]}": (ev[col] >= q1) & (ev[col] < q2),
                f"{col}: {names[2]} (>={q2:.2f})": ev[col] >= q2}
    m: dict[str, pd.Series] = {}
    m["visit: first touch today"] = ev.visit_no == 1
    m["visit: retest (2nd+)"] = ev.visit_no >= 2
    m |= terc("mv15", ("slow approach", "medium approach", "fast approach"))
    m["time: 10:00-11:00"] = ev.minute <= 90
    m["time: 11:00-14:00"] = (ev.minute > 90) & (ev.minute <= 270)
    m["time: 14:00-15:30"] = ev.minute > 270
    m |= terc("range_so_far", ("quiet day so far", "normal day so far", "wide day so far"))
    m |= terc("trend_into", ("moved away from level since open", "flat since open", "trended into level since open"))
    m["confluence: no other line within 0.25 ATR"] = (ev.n_near_ta + ev.n_near_opt) == 0
    m["confluence: 1 other line"] = (ev.n_near_ta + ev.n_near_opt) == 1
    m["confluence: 2+ other lines"] = (ev.n_near_ta + ev.n_near_opt) >= 2
    m["confluence: TA and options both near"] = (ev.n_near_ta >= 1) & (ev.n_near_opt >= 1)
    for k in ("PDH", "PDL", "PDC", "PMH", "PML", "ORH", "ORL"):
        m[f"type: {k}"] = ev.kind == k
    m["type: options level"] = ev.kind == "OPT"
    m["role: call wall (D012)"] = ev.d012_cw == 1
    m["role: put wall (D012)"] = ev.d012_pw == 1
    m["role: magnet (D012)"] = ev.d012_mag == 1
    m["role: same-day call wall"] = ev.d0_cw == 1
    m["role: same-day put wall"] = ev.d0_pw == 1
    m["role: same-day magnet"] = ev.d0_mag == 1
    q = disc.loc[disc.kind == "OPT", "oi_rank"].quantile(0.5)
    m[f"strike OI: top half (rank>={q:.2f})"] = (ev.kind == "OPT") & (ev.oi_rank >= q)
    m["strike OI: bottom half"] = (ev.kind == "OPT") & (ev.oi_rank < q)
    m["gamma: positive total GEX"] = ev.gex_sign > 0
    m["gamma: negative total GEX"] = ev.gex_sign < 0
    m |= terc("vol5_rel", ("light approach volume", "normal approach volume", "heavy approach volume"))
    m["range: approaching at the day's extreme"] = np.where(ev.side > 0, ev.pos_in_range < 0.1, ev.pos_in_range > 0.9)
    m["range: approaching mid-range"] = ev.pos_in_range.between(0.3, 0.7)
    m["vwap: level on the far side of VWAP"] = ev.vwap_side < 0
    m["vwap: level on the near side of VWAP"] = ev.vwap_side >= 0
    for d, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri")):
        m[f"weekday: {name}"] = ev.dow == d
    return {k: pd.Series(np.asarray(v), index=ev.index) for k, v in m.items()}


def main() -> None:
    ev = pd.read_parquet(TABLE)
    ev = ev[ev.held >= 0].copy()
    ev["usd"] = ev.pnl_atr * ev.atr - COST
    ev["period"] = np.where(ev.day < SPLIT, "2023-24", "2025-26")
    disc = ev[ev.period == "2023-24"]
    rng = np.random.default_rng(20261214)
    rows = []
    for name, mask in contexts(ev, disc).items():
        r = {"context": name}
        for per in ("2023-24", "2025-26"):
            g = ev[mask & (ev.period == per)]
            pt, lo, hi, n = excess(g, rng)
            real = g[g.real]
            r |= {f"{per} excess": pt, f"{per} lo": lo, f"{per} hi": hi, f"{per} n real": n,
                  f"{per} real hold": 100 * real.held.mean() if len(real) else np.nan,
                  f"{per} real $/sh": real.usd.mean() if len(real) else np.nan}
        r["survives"] = bool(r["2023-24 excess"] > 0 and r["2025-26 excess"] > 0 and r["2025-26 lo"] > 0)
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / "outputs" / "context_splits.csv", index=False)
    pd.set_option("display.width", 250)
    show = tab.assign(**{
        "2023-24": tab.apply(lambda r: f"{r['2023-24 excess']:+.1f} [{r['2023-24 lo']:+.1f}, {r['2023-24 hi']:+.1f}] n {r['2023-24 n real']}", axis=1),
        "2025-26": tab.apply(lambda r: f"{r['2025-26 excess']:+.1f} [{r['2025-26 lo']:+.1f}, {r['2025-26 hi']:+.1f}] n {r['2025-26 n real']}", axis=1),
        "real hold 23-24 / 25-26": tab.apply(lambda r: f"{r['2023-24 real hold']:.0f}% / {r['2025-26 real hold']:.0f}%", axis=1),
        "real fade $/sh net 23-24 / 25-26": tab.apply(lambda r: f"{r['2023-24 real $/sh']:+.3f} / {r['2025-26 real $/sh']:+.3f}", axis=1)})
    print(show[["context", "2023-24", "2025-26", "real hold 23-24 / 25-26", "real fade $/sh net 23-24 / 25-26",
                "survives"]].to_string(index=False))
    print(f"\npassed 2023-24 (lo > 0): {int((tab['2023-24 lo'] > 0).sum())} of {len(tab)}; "
          f"survived confirmation: {int(tab.survives.sum())}")


if __name__ == "__main__":
    main()
