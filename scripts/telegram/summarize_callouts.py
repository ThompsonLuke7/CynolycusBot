"""Summary tables for scored Telegram callout ideas (see score_callouts.py for the rules)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.telegram.score_callouts import day_clustered

INDEXY = {"SPX", "SPXW", "NDX", "NDXP", "XSP", "SPY", "QQQ", "IWM"}


def segments(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dte = pd.cut(s.dte, [-1, 0, 5, 1000], labels=["0DTE", "1-5d", ">5d"])
    seg = {"all": s, "bot format (copy-trading ledger)": s[s.fmt == "bot"],
           "hand-typed alerts": s[s.fmt != "bot"], "index/ETF": s[s.root.isin(INDEXY)],
           "single stocks": s[~s.root.isin(INDEXY)]}
    for k in ["0DTE", "1-5d", ">5d"]:
        seg[f"expiry {k}"] = s[dte == k]
    for m, g in s.groupby(pd.to_datetime(s.day).dt.strftime("%Y-%m")):
        seg[f"month {m}"] = g
    return seg


def rule_row(g: pd.DataFrame, col: str) -> dict:
    st = day_clustered(g, col)
    if st.get("n", 0) < 5:
        return {"n": st.get("n", 0)}
    exc = day_clustered(g, col.replace("_mid", "_excess")) if col.endswith("_mid") else {}
    cons = day_clustered(g, col.replace("_mid", "_cons")) if col.endswith("_mid") else {}
    return {"n": st["n"], "days": st["days"], "mean": st["mean"], "median": st["median"], "win": st["win_rate"],
            "t": st["t"], "mean_cons": cons.get("mean"), "excess_mean": exc.get("mean"), "excess_t": exc.get("t"),
            "excess_mde": exc.get("mde"), "excess_n": exc.get("n")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--since", help="only ideas whose alert day (ET) is on/after this date (forward test)")
    a = ap.parse_args()
    s = pd.read_json(a.run / "ideas_scored.jsonl", lines=True, convert_dates=False)
    suffix = ""
    if a.since:
        s = s[pd.to_datetime(s.day) >= pd.Timestamp(a.since)].reset_index(drop=True)
        suffix = f"_since_{a.since}"
    out: dict = {"ideas": len(s), "since": a.since}
    out["entry_check"] = s.entry_check.value_counts().to_dict()
    out["entry_actionable"] = s.entry_actionable.value_counts().to_dict()
    out["fill_status"] = s.fill_status.value_counts().to_dict()
    out["fill_vs_stated_median"] = float(s.fill_vs_stated.median())
    s["has_close"] = s.n_closes > 0
    s["has_result"] = (s.n_closes > 0) | (s.n_claims > 0)
    out["has_close_share"] = float(s.has_close.mean())
    out["has_result_share"] = float(s.has_result.mean())
    out["claims"] = {"checked": int(s.claims_checked.fillna(0).sum()), "achieved": int(s.claims_achieved.fillna(0).sum())}
    ex = s.exit_checks.dropna().str.split(",").explode()
    out["exit_checks"] = ex.value_counts().to_dict()
    tables = {}
    for name, g in segments(s).items():
        tables[name] = {
            "ideas": len(g),
            "entry_verified": float((g.entry_check == "verified").mean()) if len(g) else None,
            "entry_actionable": float((g.entry_actionable == "actionable").mean()) if len(g) else None,
            "claimed_gain_mean_pct": float(g.claimed_gain_mean.mean()) if g.claimed_gain_mean.notna().any() else None,
            "R1 mirror their closes": rule_row(g, "r1_mid"),
            "R3 first close/claim": rule_row(g, "r3_mid"),
            "R2 hold to expiry/15d": rule_row(g, "r2_mid"),
            "R4 follow-all": rule_row(g, "r4_mid"),
        }
    out["segments"] = tables
    # follow-all robustness: concentration, winsorised mean, day-bootstrap CI
    r4 = s[["r4_mid", "r4_cons", "day"]].dropna()
    srt = r4.r4_mid.sort_values(ascending=False)
    rng = np.random.default_rng(20261202)
    days = r4.day.unique()
    by_day = {d: g.r4_mid.values for d, g in r4.groupby("day")}
    boots = [np.mean(np.concatenate([by_day[d] for d in rng.choice(days, len(days))])) for _ in range(2000)]
    lo, hi = r4.r4_mid.quantile([0.01, 0.99])
    out["R4 robustness"] = {
        "n": len(r4), "mean": float(r4.r4_mid.mean()), "median": float(r4.r4_mid.median()),
        "mean_cons": float(r4.r4_cons.mean()), "win": float((r4.r4_mid > 0).mean()),
        "winsor_1_99_mean": float(r4.r4_mid.clip(lo, hi).mean()),
        "mean_ex_top5": float(srt.iloc[5:].mean()), "top5_share_of_sum": float(srt.iloc[:5].sum() / srt.sum()) if srt.sum() else None,
        "top5": [float(x) for x in srt.iloc[:5]], "boot95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]}
    # paired: their claimed gain vs a follower mirroring the same closes
    pr = s[s.claimed_gain_mean.notna() & s.r1_mid.notna()]
    out["paired claimed vs R1"] = {"n": len(pr), "claimed_mean": float(pr.claimed_gain_mean.mean() / 100),
                                   "claimed_win": float((pr.claimed_gain_mean > 0).mean()),
                                   "follower_mid_mean": float(pr.r1_mid.mean()), "follower_cons_mean": float(pr.r1_cons.mean()),
                                   "follower_win": float((pr.r1_mid > 0).mean())}
    out["entry_actionable_by_fmt"] = s.groupby(s.fmt == "bot").entry_actionable.apply(
        lambda x: float((x == "actionable").mean())).rename({True: "bot", False: "alert"}).to_dict()
    # silent ideas: no close and no claim
    out["R2 by has_result"] = {str(k): rule_row(g, "r2_mid") for k, g in s.groupby("has_result")}
    (a.run / f"summary{suffix}.json").write_text(json.dumps(out, indent=2, default=float))

    def fmt(x, pct=True):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:+.1%}" if pct else f"{x:.2f}")

    lines = ["| segment | ideas | entry actionable | R1 n | R1 mean (mid / cons) | R1 win | R3 n | R3 mean | "
             "R2 n | R2 mean | R4 follow-all n | R4 mean (mid / cons) | R4 median | R4 win | R4 excess (t) |",
             "|" + "---|" * 15]
    for name, t in tables.items():
        r1, r3, r2 = t["R1 mirror their closes"], t["R3 first close/claim"], t["R2 hold to expiry/15d"]
        cell = lambda r, k: fmt(r.get(k)) if r.get("n", 0) >= 5 else ""
        tt = lambda r: f"{fmt(r.get('excess_mean'))} ({r['excess_t']:.1f})" if r.get("excess_t") is not None else ""
        r4 = t["R4 follow-all"]
        lines.append(f"| {name} | {t['ideas']} | {fmt(t['entry_actionable'])} | {r1.get('n', 0)} | "
                     f"{cell(r1, 'mean')} / {cell(r1, 'mean_cons')} | {cell(r1, 'win')} | {r3.get('n', 0)} | "
                     f"{cell(r3, 'mean')} | {r2.get('n', 0)} | {cell(r2, 'mean')} | {r4.get('n', 0)} | "
                     f"{cell(r4, 'mean')} / {cell(r4, 'mean_cons')} | {cell(r4, 'median')} | {cell(r4, 'win')} | {tt(r4)} |")
    (a.run / f"summary_table{suffix}.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "segments"}, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
