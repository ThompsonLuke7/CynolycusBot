"""Primary tests, verdicts and descriptive tables, exactly as PREREGISTRATION.md fixes them.

  .venv/bin/python research/in_play_prereg_2026-12-10/03_analyze.py  -> outputs/results.txt
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
COST = 0.0010           # 10 bp round trip
FLOOR = 0.0010          # "doesn't work" when the one-sided 95% upper bound is below +0.10%
MIN_TRADES = 100
Z80, Z95 = 0.8416, 1.6449


def session_test(df: pd.DataFrame) -> dict:
    """Per-session mean net excess, one-sided t-test across sessions."""
    per = df.groupby("day")["net"].mean()
    n = len(per)
    mean = float(per.mean()) if n else float("nan")
    se = float(per.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t = mean / se if se and se > 0 else float("nan")
    p = float(stats.t.sf(t, n - 1)) if n > 1 and not math.isnan(t) else float("nan")
    return dict(trades=len(df), sessions=n, mean=mean, se=se, t=t, p=p, upper95=mean + Z95 * se,
                trade_mean=float(df["net"].mean()) if len(df) else float("nan"),
                win=float((df["net"] > 0).mean()) if len(df) else float("nan"))


def clustered_diff(df: pd.DataFrame, flag: str) -> dict:
    """OLS net ~ 1 + flag with session-clustered (CR1) standard errors."""
    y = df["net"].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df[flag].astype(float).to_numpy()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    groups = df["day"].to_numpy()
    meat = np.zeros((2, 2))
    for g in np.unique(groups):
        idx = groups == g
        s = X[idx].T @ resid[idx]
        meat += np.outer(s, s)
    g_n, n, k = len(np.unique(groups)), len(y), 2
    corr = (g_n / (g_n - 1)) * ((n - 1) / (n - k)) if g_n > 1 else float("nan")
    cov = corr * xtx_inv @ meat @ xtx_inv
    se = float(math.sqrt(cov[1, 1]))
    t = float(beta[1] / se) if se > 0 else float("nan")
    p = float(stats.t.sf(t, g_n - 1)) if g_n > 1 else float("nan")
    return dict(trades=n, sessions=g_n, with_flag=int(df[flag].sum()), mean=float(beta[1]), se=se, t=t, p=p,
                upper95=float(beta[1] + Z95 * se))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=lambda k: pvals[k])
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        adj[k] = running
    return adj


def quarters_positive(df: pd.DataFrame, flag: str | None = None) -> tuple[int, dict]:
    q = pd.to_datetime(df["day"]).dt.quarter
    out = {}
    for quarter, g in df.groupby(q):
        if flag is None:
            out[int(quarter)] = float(g.groupby("day")["net"].mean().mean())
        else:
            out[int(quarter)] = float(g.loc[g[flag], "net"].mean() - g.loc[~g[flag], "net"].mean())
    return sum(1 for v in out.values() if v > 0), out


def sessions_needed(res: dict) -> float:
    if not res["mean"] or res["mean"] <= 0 or math.isnan(res["se"]):
        return float("inf")
    return res["sessions"] * ((Z95 + Z80) * res["se"] / res["mean"]) ** 2


def verdict(res: dict, adj_p: float, q_pos: int) -> str:
    if res["trades"] < MIN_TRADES:
        return f"CAN'T TELL YET (too few trades: {res['trades']} < {MIN_TRADES})"
    if adj_p < 0.05 and q_pos >= 3:
        return "WORKS"
    if res["upper95"] < FLOOR:
        return "DOESN'T WORK"
    need = sessions_needed(res)
    more = "never at this effect" if math.isinf(need) else f"about {max(0, int(need - res['sessions']))} more sessions"
    return f"CAN'T TELL YET (80% power at the observed effect needs {more})"


def fmt(res: dict) -> str:
    return (f"trades {res['trades']}, sessions {res['sessions']}, mean net excess {res['mean']:+.3%} "
            f"(se {res['se']:.3%}, t {res['t']:.2f}, one-sided p {res['p']:.4f}, upper95 {res['upper95']:+.3%})")


def main() -> None:
    path = OUT / (sys.argv[1] if len(sys.argv) > 1 else "emissions_2025.csv")
    e = pd.read_csv(path)
    e = e[e["ctrl"].notna()].copy()
    e["net"] = e["excess"] - COST
    e["news60"] = e["news60"].astype(bool)
    in_window = (e["t"] >= "09:45") & (e["t"] < "15:00")
    longs = e[(e["side"] == "LONG") & in_window]
    p1 = longs[longs["trigger"] == "rth_acceleration_leader"]
    p2 = longs[longs["trigger"] == "flush_reclaim"]
    p3 = pd.concat([p1, p2])

    r1, r2 = session_test(p1), session_test(p2)
    # Deviation D1: no 2025 source has intraday news timestamps, so P3 runs forward only and
    # Holm covers P1 and P2. P3 is computed here only when news flags exist (the forward data).
    run_p3 = bool(p3["news60"].any()) and bool((~p3["news60"]).any())
    pvals = {"P1": r1["p"], "P2": r2["p"]}
    if run_p3:
        r3 = clustered_diff(p3, "news60")
        q3, qd3 = quarters_positive(p3, "news60")
    adj = holm(pvals)
    if run_p3:
        adj["P3"] = r3["p"]  # its own alpha (D1)
    q1, qd1 = quarters_positive(p1)
    q2, qd2 = quarters_positive(p2)

    lines = [f"Pre-registered trigger test, 2025 ({path.name}); net of {COST:.2%} round trip", ""]
    for name, res, q, qd, label in (
        ("P1 acceleration longs 09:45-15:00", r1, q1, qd1, "P1"),
        ("P2 flush-reclaim longs 09:45-15:00", r2, q2, qd2, "P2"),
    ):
        lines += [f"{name}: {verdict(res, adj[label], q)}",
                  f"  {fmt(res)}; Holm p {adj[label]:.4f}",
                  f"  trade-level mean {res['trade_mean']:+.3%}, win rate {res['win']:.1%}; "
                  f"quarters positive {q}/4 {({k: f'{v:+.2%}' for k, v in qd.items()})}", ""]
    if run_p3:
        lines += [f"P3 news in prior 60 min (P1+P2 trades, forward test per D1): {r3['with_flag']} of {r3['trades']} "
                  f"trades had news; difference {r3['mean']:+.3%} (clustered se {r3['se']:.3%}, t {r3['t']:.2f}, "
                  f"one-sided p {r3['p']:.4f}, upper95 {r3['upper95']:+.3%}); quarters {qd3}", ""]
    else:
        lines += ["P3 news interaction: NOT RUN on this data (deviation D1: no intraday news timestamps exist "
                  "for 2025; P3 is a forward test from 2026-12-10)", ""]
    lines += ["Secondary (descriptive only, no verdicts)"]

    for (trig, side), g in e[in_window | (e["trigger"] == "gap_volume_leader")].groupby(["trigger", "side"]):
        r = session_test(g)
        lines.append(f"  {trig:<24} {side:<5} {fmt(r)}")
    lines.append("")
    bucket = pd.cut(pd.to_datetime(longs["t"], format="%H:%M").dt.hour * 60 + pd.to_datetime(longs["t"], format="%H:%M").dt.minute,
                    [585, 660, 780, 900], right=False, labels=["09:45-11:00", "11:00-13:00", "13:00-15:00"])
    for (trig, b), g in p3.assign(bucket=bucket.loc[p3.index]).groupby(["trigger", "bucket"], observed=True):
        lines.append(f"  {trig:<24} {b} trades {len(g):>4}, mean net excess {g['net'].mean():+.3%}")
    crash = p3[(p3["day"] >= "2025-04-02") & (p3["day"] <= "2025-04-30")]
    lines.append(f"  2025-04-02..04-30 (tariff crash/rebound): trades {len(crash)}, mean net excess "
                 f"{crash['net'].mean():+.3%}" if len(crash) else "  2025-04: no trades")
    lines.append(f"  MFE/MAE medians (P1+P2): {p3['mfe'].median():+.2%} / {p3['mae'].median():+.2%}")
    lines.append(f"  emissions per session (all triggers): median {e.groupby('day').size().median():.0f}; "
                 f"budget windows filled: {e.groupby(['day', 'window']).size().groupby('window').mean().round(1).to_dict()}")
    text = "\n".join(lines)
    (OUT / "results.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
