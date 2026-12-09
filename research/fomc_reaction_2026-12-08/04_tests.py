"""Pre-registered FOMC tests P1-P4, checks, and exploratory descriptives (see README plan, fixed 12:28 ET).

Returns are SPY simple returns in basis points (bp). Rule returns are per meeting; a zero signal means no position
(0 return, still counted). The bootstrap resamples meetings (10,000, seed 7). The p-value is two-sided from the
bootstrap distribution. Holm is applied over P1-P4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
M = REPO / "Data" / "research" / "fomc" / "meetings.parquet"
RNG_SEED, B = 7, 10_000


def boot(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(RNG_SEED)
    means = rng.choice(x, (B, len(x)), replace=True).mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    se = x.std(ddof=1) / np.sqrt(len(x))
    return {"n": int(len(x)), "mean_bp": round(float(x.mean()), 1), "lo": round(float(np.percentile(means, 2.5)), 1),
            "hi": round(float(np.percentile(means, 97.5)), 1), "p": round(float(min(1.0, p)), 4),
            "mde80_bp": round(float(2.8 * se), 1), "hit": round(float((x > 0).mean()), 3),
            "active": int((x != 0).sum())}


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, ps[k] * (len(order) - i)))
        out[k] = round(running, 4)
    return out


def main() -> None:
    m = pd.read_parquet(M)
    bp = 1e4
    m["r_react"] = (m.p5 / m.p0 - 1) * bp
    m["r_rest"] = (m.pc / m.p5 - 1) * bp
    m["r_to_pc"] = (m.p30 / m.p0 - 1) * bp
    m["r_after_pc"] = (m.pc / m.p30 - 1) * bp
    m["r_next"] = (m.next_close / m.pc - 1) * bp
    m["r_pre"] = (m.p0 / m.prev_close - 1) * bp
    # Amendment (12:42 ET, after the first run): the plan wrote "-(SHY P5/P0 - 1); positive = yields down =
    # dovish", but SHY's price RISES when yields fall, so the minus sign contradicted the stated meaning. The
    # check (rates vs SPY first move, expected positive) came out -0.65 and exposed it. Fixed to the stated
    # meaning: positive = bond rally = dovish. P3 is the stated rule "go long when bonds rally".
    m["rates_react"] = (m.shy_p5 / m.shy_p0 - 1) * bp
    m["rates_react_ief"] = (m.ief_p5 / m.ief_p0 - 1) * bp
    m["range_14_16_atr"] = (m.hi_14_16 - m.lo_14_16) / m.p0 * 100 / m.atr20_pct_prev
    m["period"] = np.where(m.date.dt.year <= 2020, "2016-2020", "2021-2026")

    rules = {
        "P1_follow_first_move": np.sign(m.r_react) * m.r_rest,
        "P2_fade_into_presser": np.where(m.has_presser, -np.sign(m.r_to_pc) * m.r_after_pc, np.nan),
        "P3_follow_bonds": np.sign(m.rates_react) * m.r_rest,
        "P4_trade_tone": -np.sign(m.tone_change) * m.r_rest,
    }
    res = {}
    lines = []
    for k, v in rules.items():
        v = pd.Series(v, index=m.index)
        res[k] = {"all": boot(v), **{p: boot(v[m.period == p]) for p in ("2016-2020", "2021-2026")}}
    adj = holm({k: res[k]["all"]["p"] for k in res})
    for k in res:
        a = res[k]["all"]
        same = np.sign(res[k]["2016-2020"]["mean_bp"]) == np.sign(res[k]["2021-2026"]["mean_bp"])
        if adj[k] < 0.05 and same:
            verdict = "Works"
        elif a["lo"] > -10 and a["hi"] < 10:
            verdict = "Doesn't work"
        else:
            verdict = "Can't tell yet"
        res[k]["holm_p"] = adj[k]
        res[k]["verdict"] = verdict
        lines.append(f"{k:24s} all {a['mean_bp']:+6.1f} bp [{a['lo']:+6.1f},{a['hi']:+6.1f}] hit {a['hit']:.0%} "
                     f"n {a['n']} active {a['active']} p {a['p']:.3f} holm {adj[k]:.3f} MDE80 {a['mde80_bp']:.0f} | "
                     f"16-20 {res[k]['2016-2020']['mean_bp']:+.1f} (n {res[k]['2016-2020']['n']}) | "
                     f"21-26 {res[k]['2021-2026']['mean_bp']:+.1f} (n {res[k]['2021-2026']['n']}) -> {verdict}")
    print("PRIMARY (SPY bp per meeting, before ~1 bp cost)")
    print("\n".join(lines))

    print("\nCHECKS")
    chk = {}
    for a, b, want in (("tone_change", "r_react", "negative"), ("tone_soft_change", "r_react", "negative"),
                       ("dots_change_bp", "r_react", "negative"), ("rates_react", "r_react", "positive"),
                       ("rates_react_ief", "r_react", "positive")):
        x = m[[a, b]].dropna()
        rho, p = stats.spearmanr(x[a], x[b])
        chk[f"{a}~{b}"] = {"rho": round(float(rho), 3), "p": round(float(p), 4), "n": len(x), "expected": want}
        print(f"  spearman({a}, {b}) = {rho:+.3f} (p {p:.3f}, n {len(x)}; expected {want})")
    z = (m.shy_p5 == m.shy_p0).sum()
    print(f"  SHY unchanged 13:59->14:04 at {z} of {len(m)} meetings (no P3 position)")
    tm = m.max_move_minute.isin(["14:00", "14:01", "14:02"]).mean()
    print(f"  largest 1-min move of 13:30-16:00 falls in 14:00-14:02 at {tm:.0%} of meetings")

    print("\nEXPLORATORY: rule means by regime (bp, n)")
    m["vix_hi"] = np.where(m.vix_prev > m.vix_prev.median(), "VIX high", "VIX low")
    m["trend"] = np.where(m.spx_above_200, "SPX>200d", "SPX<200d")
    m["infl"] = np.where(m.cpi_yoy_lag2 > 3, "CPI>3%", "CPI<=3%")
    expl = {}
    for split in ("vix_hi", "trend", "cycle", "infl", "decision"):
        for lvl, g in m.groupby(split):
            row = {k: boot(pd.Series(v, index=m.index)[g.index]) for k, v in rules.items()}
            expl[f"{split}={lvl}"] = row
            print(f"  {split}={lvl:9s} " + " | ".join(f"{k[:2]} {r['mean_bp']:+5.1f} [{r['lo']:+5.1f},{r['hi']:+5.1f}] n{r['n']}"
                                                   for k, r in row.items()))

    print("\nEXPLORATORY: decision type (mean bp; 95% range)")
    dec = {}
    for lvl, g in m.groupby("decision"):
        dec[lvl] = {c: boot(g[c]) for c in ("r_pre", "r_react", "r_rest", "r_next")}
        print(f"  {lvl:5s} n{len(g):3d} " + " | ".join(f"{c} {dec[lvl][c]['mean_bp']:+5.1f} [{dec[lvl][c]['lo']:+5.1f},{dec[lvl][c]['hi']:+5.1f}]"
                                                for c in dec[lvl]))
    print("\nEXPLORATORY: pre-FOMC drift (prior close -> 13:59) all:", boot(m.r_pre))
    for p, g in m.groupby("period"):
        print(f"   {p}:", boot(g.r_pre))
    print("\nEXPLORATORY: |move| and range 14:00-16:00")
    m["abs_14_16"] = ((m.pc / m.p0 - 1).abs() * bp)
    size = m.groupby(["vix_hi"])[["abs_14_16", "range_14_16_atr"]].mean().round(2)
    print(size.to_string())
    print(m.groupby("cycle")[["abs_14_16", "range_14_16_atr"]].mean().round(2).to_string())
    print("  continuation share sign(r_react)==sign(r_rest):", round(float((np.sign(m.r_react) == np.sign(m.r_rest)).mean()), 3))
    print("  first move 14:00-14:05 |bp| median:", round(float(m.r_react.abs().median()), 1),
          "| 14:05-16:00 |bp| median:", round(float(m.r_rest.abs().median()), 1))
    print("  next-day follow of the full FOMC-day afternoon: sign(pc/p0) x r_next:",
          boot(np.sign(m.pc / m.p0 - 1) * m.r_next))

    m.drop(columns=["max_move_minute"]).to_parquet(HERE / "outputs" / "meetings_scored.parquet", index=False)
    json.dump({"primary": res, "checks": chk, "regime": expl, "decision": dec},
              open(HERE / "outputs" / "tests.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    (HERE / "outputs").mkdir(exist_ok=True)
    main()
