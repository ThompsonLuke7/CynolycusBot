"""Recent-window cut of the PrimeOption update (last ~1 and ~2 months) + winner/loser examples.

Reads the settled ideas from run_03 (VIP clock) and run_04_seen (free-channel clock); no new rules.
Return columns use the settlement-valued follow-all exit (r4s_*). "Peak" = best trade-print high
after the follower's fill through the hold-to-expiry exit (what a chart shows; nobody can bank it).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.telegram.score_callouts import day_clustered  # noqa: E402

HERE = Path(__file__).resolve().parent
ET = "America/New_York"
WINDOWS = {"last 2 months (Oct 19 - Dec 18)": "2026-10-19", "last month (Nov 18 - Dec 18)": "2026-11-18"}


def load(run: str) -> pd.DataFrame:
    s = pd.read_json(HERE / run / "ideas_settled.jsonl", lines=True, convert_dates=False)
    s["day"] = pd.to_datetime(s.day).dt.date.astype(str)
    return s[s.r4s_mid.notna()].copy()


def window_stats(g: pd.DataFrame) -> dict:
    d = day_clustered(g, "r4s_mid")
    v = g.r4s_mid.sort_values(ascending=False)
    has_result = (g.n_closes > 0) | (g.n_claims > 0)
    r1 = g[g.r1_mid.notna()]
    return {
        "alerts": len(g), "days": d["days"], "mean": d["mean"], "mean_cons": float(g.r4s_cons.mean()),
        "median": d["median"], "win": d["win_rate"], "t": d["t"],
        "usd_per_100": float(100 * g.r4s_mid.sum()), "usd_per_100_cons": float(100 * g.r4s_cons.sum()),
        "mean_ex_top5": float(v.iloc[5:].mean()),
        "peak_ge_50pct": float((g.mfe >= 0.5).mean()), "peak_ge_100pct": float((g.mfe >= 1.0).mean()),
        "result_posted": float(has_result.mean()),
        "silent_mean": float(g.loc[~has_result, "r4s_mid"].mean()), "silent_win": float((g.loc[~has_result, "r4s_mid"] > 0).mean()),
        "mirror_n": len(r1), "mirror_mean": float(r1.r1_mid.mean()), "mirror_cons": float(r1.r1_cons.mean()),
        "mirror_win": float((r1.r1_mid > 0).mean()),
        "claimed_mean_pct": float(g.claimed_gain_mean.mean()) if g.claimed_gain_mean.notna().any() else None,
        "lost_100pct": float((g.r4s_mid <= -0.95).mean()),
    }


def result_post(callouts: pd.DataFrame, idea: pd.Series, clock_col: str) -> str | None:
    """Text of the channel's first close/claim post that triggered the follower's R3 exit."""
    if not isinstance(idea.r3_exit_t, str):
        return None
    ex = pd.Timestamp(idea.r3_exit_t)
    c = callouts[(callouts.root == idea.root) & callouts.kind.isin(["close", "claim"])]
    t = pd.to_datetime(c[clock_col], utc=True)
    c = c[(t <= ex) & (t >= ex - pd.Timedelta(minutes=20))]
    return None if c.empty else c.iloc[-1].text


def main() -> None:
    vip, free = load("run_03"), load("run_04_seen")
    callouts = pd.read_json(HERE / "run_03" / "callouts.jsonl", lines=True, convert_dates=False, dtype=False)
    out = {}
    for wname, start in WINDOWS.items():
        for clock, s in [("free channel", free), ("VIP", vip)]:
            g = s[s.day >= start]
            out[f"{wname} | {clock}"] = window_stats(g)
            for seg, m in [("index/ETF 0DTE", g.root.isin(["SPXW", "SPX", "NDXP", "NDX", "XSP", "SPY", "QQQ", "IWM"]) & (g.dte == 0)),
                           ("single-stock", ~g.root.isin(["SPXW", "SPX", "NDXP", "NDX", "XSP", "SPY", "QQQ", "IWM"])),
                           ("bot ledger", g.fmt == "bot"), ("hand-typed", g.fmt != "bot")]:
                out[f"{wname} | {clock} | {seg}"] = window_stats(g[m])
    # weekly, free channel, last 2 months
    g = free[free.day >= "2026-10-19"].copy()
    g["week"] = (pd.to_datetime(g.day).dt.to_period("W-FRI").dt.start_time + pd.Timedelta(days=2)).dt.strftime("%m-%d")  # Monday
    weekly = g.groupby("week").agg(alerts=("r4s_mid", "size"), win=("r4s_mid", lambda x: (x > 0).mean()),
                                   mean=("r4s_mid", "mean"), median=("r4s_mid", "median"),
                                   usd=("r4s_mid", lambda x: 100 * x.sum()), usd_cons=("r4s_cons", lambda x: 100 * x.sum()),
                                   best=("r4s_mid", "max"))
    out["weekly free channel"] = weekly.reset_index().to_dict(orient="records")
    # examples, free-channel clock, last 2 months; VIP-time result joined on the same alert message
    g = free[free.day >= "2026-10-19"].copy()
    g = g.merge(vip[["msg_id", "symbol", "r4s_mid"]].rename(columns={"r4s_mid": "vip_r4s"}), on=["msg_id", "symbol"], how="left")
    seen_et = pd.to_datetime(g.seen, utc=True).dt.tz_convert(ET)
    vip_et = pd.to_datetime(g.t0, utc=True).dt.tz_convert(ET)
    g["posted_free_et"] = seen_et.dt.strftime("%m-%d %H:%M")
    g["exit_value"] = np.where(g.settled, g.settle_value, g.fill_mid * (1 + g.r4s_mid))
    g["exit_t_et"] = pd.to_datetime(np.where(g.r4_rule == "R3", g.r3_exit_t, g.r2_exit_t), utc=True).tz_convert(ET).strftime("%m-%d %H:%M")
    g["their_post"] = [result_post(callouts, r, "seen_utc") for _, r in g.iterrows()]
    g["has_claim_win"] = g.claimed_gain_mean.fillna(-1) > 0
    cols = ["posted_free_et", "symbol", "fmt", "text", "price", "fill_mid", "mfe", "r4_rule", "their_post",
            "exit_t_et", "exit_value", "r4s_mid", "vip_r4s", "claimed_gain_mean", "fill_lag_min"]
    g[cols].to_csv(HERE / "recent_ideas_free_clock.csv", index=False)
    (HERE / "recent.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if k == "weekly free channel":
            continue
        print(f"{k:62s} n={v['alerts']:4d} mean={v['mean']:+.1%} cons={v['mean_cons']:+.1%} med={v['median']:+.1%} "
              f"win={v['win']:.0%} t={v['t'] if v['t'] is None else round(v['t'],1)} $={v['usd_per_100']:+,.0f}/{v['usd_per_100_cons']:+,.0f} "
              f"exTop5={v['mean_ex_top5']:+.1%} peak50={v['peak_ge_50pct']:.0%} peak100={v['peak_ge_100pct']:.0%} "
              f"posted={v['result_posted']:.0%} mirror={v['mirror_mean']:+.1%}/{v['mirror_cons']:+.1%} w{v['mirror_win']:.0%} "
              f"claimed={v['claimed_mean_pct']} zero={v['lost_100pct']:.0%}")
    print(weekly.round(3).to_string())


if __name__ == "__main__":
    main()
