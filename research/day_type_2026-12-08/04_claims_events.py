"""X6 (published/practitioner day-type claims) and X7 (scheduled releases). Plan in README.md, round 2.

    PYTHONPATH=. .venv/bin/python -W ignore research/day_type_2026-12-08/04_claims_events.py
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTD = HERE / "outputs"
RAW = REPO / "Data" / "research" / "day_type" / "raw"
_spec = importlib.util.spec_from_file_location("panel01", HERE / "01_panel.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
SEALED = P.SEALED


def session_facts() -> pd.DataFrame:
    """Per-session facts from 5-minute RTH bars (every value is stamped with the clock it is known at)."""
    b = P.I.normalize_bars(P.bars_5m("SPY"))
    rows = []
    for sess, g in b.groupby("session"):
        g = g.sort_values("bar_min")
        if g["bar_min"].iloc[0] != 570 or len(g) < 70:
            continue
        end = g["end_min"].to_numpy()
        o, h, lo, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v = g["volume"].to_numpy(float)
        vwap = np.cumsum(g["vwap"].to_numpy(float) * v) / np.cumsum(v)

        def at(m):  # index of the bar closing at minute m
            k = np.where(end == m)[0]
            return int(k[0]) if len(k) else None

        k10, k1030, k11, k1530 = at(600), at(630), at(660), at(930)
        if None in (k10, k1030, k11, k1530):
            continue
        or_hi, or_lo = h[: k10 + 1].max(), lo[: k10 + 1].min()
        side = np.sign(c[: k11 + 1] - vwap[: k11 + 1])
        rows.append({
            "session": sess, "open": o[0], "high": h.max(), "low": lo.min(), "close": c[-1],
            "c10": c[k10], "c1530": c[k1530],
            "ib60": h[: k1030 + 1].max() - lo[: k1030 + 1].min(),
            "inside_or_11": float(h[k10 + 1: k11 + 1].max() <= or_hi and lo[k10 + 1: k11 + 1].min() >= or_lo),
            "vwap_one_sided_11": float(max((side > 0).mean(), (side < 0).mean()) >= 0.9),
            "early_tr_10": abs(c[k10] - o[0]) / (or_hi - or_lo) if or_hi > or_lo else np.nan,
        })
    f = pd.DataFrame(rows).set_index("session").sort_index()
    rng = f["high"] - f["low"]
    f["prev_close"] = f["close"].shift(1)
    f["nr7_prev"] = (rng.shift(1) <= rng.shift(1).rolling(7).min()).astype(float)
    f["nr4_prev"] = (rng.shift(1) <= rng.shift(1).rolling(4).min()).astype(float)
    f["inside_prev"] = ((f["high"].shift(1) <= f["high"].shift(2)) & (f["low"].shift(1) >= f["low"].shift(2))).astype(float)
    f["ib_rel"] = f["ib60"] / f["ib60"].shift(1).rolling(20).mean()
    f["open_drive"] = (f["early_tr_10"] >= 0.8).astype(float)
    f["r_first"] = np.log(f["c10"] / f["prev_close"])
    f["r_to_1530"] = np.log(f["c1530"] / f["prev_close"])
    f["r_last"] = np.log(f["close"] / f["c1530"])
    return f


def ci_rho(x, y):
    r = spearmanr(x, y).statistic
    n = len(x)
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return r, math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se), n


def ci_diff(y, d):
    a, b = y[d], y[~d]
    diff = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return diff, diff - 1.96 * se, diff + 1.96 * se, int(d.sum()), int((~d).sum())


def claims(panel: pd.DataFrame, f: pd.DataFrame) -> list[dict]:
    out = []
    tests = [  # (name, feature, clock, kind, predicted sign on rest_tr)
        ("Narrow initial balance -> trend (IB / 20-day avg)", "ib_rel", 630, "rho", -1),
        ("Open drive -> trend (first 30 min trend ratio >= 0.8)", "open_drive", 600, "bin", +1),
        ("Inside opening range until 11:00 -> range day", "inside_or_11", 660, "bin", -1),
        ("One side of VWAP 09:30-11:00 -> trend", "vwap_one_sided_11", 660, "bin", +1),
        ("Prior day NR7 -> trend", "nr7_prev", 600, "bin", +1),
        ("Prior day NR4 -> trend", "nr4_prev", 600, "bin", +1),
        ("Prior day inside day -> trend", "inside_prev", 600, "bin", +1),
    ]
    for name, feat, clock, kind, sign in tests:
        rows = panel[panel.clock_min == clock].merge(f[[feat]], left_on="session", right_index=True)
        rec = {"claim": name, "feature": feat, "clock": clock, "predicted_sign": sign}
        for per, mask in (("2016-2025", rows.session < "2026-01-01"), ("2026", rows.session >= "2026-01-01")):
            g = rows[mask].dropna(subset=[feat, "rest_tr", "rest_move_atr"])
            for tgt in ("rest_tr", "rest_move_atr", "day_tr"):
                if kind == "rho":
                    r = ci_rho(g[feat], g[tgt])
                else:
                    r = ci_diff(g[tgt].to_numpy(float), g[feat].astype(bool).to_numpy())
                rec[f"{per}|{tgt}"] = r
            if kind == "bin":
                d = g[feat].astype(bool)
                rec[f"{per}|trend_share"] = (float((g.day_type[d] == "trend").mean()), float((g.day_type[~d] == "trend").mean()))
                rec[f"{per}|chop_share"] = (float((g.day_type[d] == "chop").mean()), float((g.day_type[~d] == "chop").mean()))
        a, b = rec["2016-2025|rest_tr"], rec["2026|rest_tr"]
        rec["holds"] = bool(np.sign(a[0]) == sign and (a[1] > 0 if sign > 0 else a[2] < 0) and np.sign(b[0]) == sign)
        out.append(rec)
        unit = "rho" if kind == "rho" else "diff"
        print(f"\n{name}  [{feat} at {clock // 60}:{clock % 60:02d}]  predicted {'+' if sign > 0 else '-'}  -> {'HOLDS' if rec['holds'] else 'does not hold'}")
        for per in ("2016-2025", "2026"):
            r1, r2, r3 = rec[f"{per}|rest_tr"], rec[f"{per}|rest_move_atr"], rec[f"{per}|day_tr"]
            extra = ""
            if kind == "bin":
                ts, cs = rec[f"{per}|trend_share"], rec[f"{per}|chop_share"]
                extra = f"  trend days {ts[0]:.0%} vs {ts[1]:.0%}, chop {cs[0]:.0%} vs {cs[1]:.0%} (n {r1[3]} vs {r1[4]})"
            print(f"  {per:9s} rest trend ratio {unit} {r1[0]:+.3f} [{r1[1]:+.3f},{r1[2]:+.3f}] | rest move {r2[0]:+.3f} "
                  f"[{r2[1]:+.3f},{r2[2]:+.3f}] | day trend ratio {r3[0]:+.3f}{extra}")
    return out


def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - 2)
    se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b[1], se, r2, len(y)


def momentum(f: pd.DataFrame, panel_sessions: set) -> dict:
    out = {}
    g0 = f[f.index.isin(panel_sessions)].dropna(subset=["r_first", "r_last", "r_to_1530"])
    vol = g0["r_first"].abs().rolling(250, min_periods=60).quantile(2 / 3).shift(1)
    print("\nIntraday momentum (last 30 minutes, 15:30-16:00)")
    for label, mask in (("2016-2020", g0.index < "2021-01-01"), ("2021-2025", (g0.index >= "2021-01-01") & (g0.index < "2026-01-01")),
                        ("2026", g0.index >= "2026-01-01")):
        g = g0[mask]
        for pred in ("r_first", "r_to_1530"):
            b, se, r2, n = ols(g["r_last"].to_numpy(), g[pred].to_numpy())
            hit = float((np.sign(g[pred]) == np.sign(g["r_last"])).mean())
            hv = g[g[pred].abs() > vol[mask]] if pred == "r_first" else g
            b2, se2, _, n2 = ols(hv["r_last"].to_numpy(), hv[pred].to_numpy()) if pred == "r_first" else (np.nan, np.nan, 0, 0)
            out[f"{label}|{pred}"] = {"slope": b, "t": b / se, "r2": r2, "n": n, "sign_hit": hit,
                                      "big_first_move_slope": b2, "big_t": b2 / se2 if se2 == se2 and se2 else np.nan, "big_n": n2}
            line = f"  {label:9s} {pred:9s} slope {b:+.3f} (t {b / se:+.2f}) R2 {r2 * 100:.2f}% same-sign {hit:.1%} n={n}"
            if pred == "r_first":
                line += f" | big first moves: slope {b2:+.3f} (t {b2 / se2:+.2f}) n={n2}"
            print(line)
    return out


def events(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel[panel.clock_min == 600].copy()
    rel = pd.read_parquet(RAW / "fred_release_dates_20261208.parquet")
    by = {e: set(g["date"].dt.normalize()) for e, g in rel.groupby("event")}
    by["FOMC"] = set(d.loc[d.fomc == 1, "session"])
    sess = d.set_index("session")
    any_event = set().union(*by.values())
    rows = []
    for e, days in sorted(by.items(), key=lambda kv: kv[0]):
        g = sess[sess.index.isin(days)]
        rows.append({"event": e, "days": len(g), "day_range_atr": g.day_range_atr.mean(),
                     "rest_move_atr_from_10": g.rest_move_atr.mean(), "gap_atr": (g.s_gap.abs() * g.close / g.atr20).mean(),
                     "trend_share": (g.day_type == "trend").mean(), "chop_share": (g.day_type == "chop").mean()})
    g = sess[~sess.index.isin(any_event)]
    rows.append({"event": "no listed event", "days": len(g), "day_range_atr": g.day_range_atr.mean(),
                 "rest_move_atr_from_10": g.rest_move_atr.mean(), "gap_atr": (g.s_gap.abs() * g.close / g.atr20).mean(),
                 "trend_share": (g.day_type == "trend").mean(), "chop_share": (g.day_type == "chop").mean()})
    t = pd.DataFrame(rows).sort_values("rest_move_atr_from_10", ascending=False)
    print("\nScheduled releases 2016-2026 (excl. Oct-Nov 2026): averages per day type")
    print(t.round(3).to_string(index=False))
    return t


def main() -> None:
    OUTD.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(P.OUT / "panel_clock.parquet")
    f = session_facts()
    sealed = (f.index >= SEALED[0]) & (f.index <= SEALED[1])
    f_out = f[~sealed]
    res = {"claims": claims(panel, f_out)}
    res["momentum"] = momentum(f_out, set(panel.session))
    res["events"] = events(panel).to_dict("records")
    f_out.to_parquet(OUTD / "session_facts.parquet")
    (OUTD / "claims_events_summary.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
