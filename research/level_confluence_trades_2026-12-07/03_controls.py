"""X3 controls: is it the level, or did selling 0DTE SPY premium simply pay in this period?

For every REAL touch event, 3 control trades on the same session at random minutes (seed 20261207) between 10:01
and 15:30, at least 15 minutes from the event and more than 0.10 ATR from every real event level of that session,
selling the SAME spread shape: same side (call/put), same short-strike distance from the current SPY price as the
event's short strike had from its entry price, same width, 0DTE, held to expiry (the X3 rule that paid).
Also: splits of the real events by side, month and entry time, and a cost sensitivity (2 cents per leg).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("x1", HERE / "01_spy_trades.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)
ET = x1.ET
W, HS, FEE = 2.0, 0.005, 0.65
RNG = np.random.default_rng(20261207)


def spread_to_expiry(obs: dict, t: pd.Timestamp, k_short: float, sgn: int, last_close: float, hs: float) -> dict | None:
    p_s, p_l = x1.fill(obs["short"], t), x1.fill(obs["long"], t)
    if p_s is None or p_l is None:
        return None
    credit = (p_s - hs) - (p_l + hs)
    if credit <= 0:
        return None
    intrinsic = max(0.0, min(W, (last_close - k_short) if sgn > 0 else (k_short - last_close)))
    pnl = credit * 100 - 2 * FEE - intrinsic * 100
    return {"credit": credit, "pnl": pnl, "ror": pnl / (W * 100 - credit * 100 + 2 * FEE)}


def main() -> None:
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
    from strategies.level_fade_shadow.pricing import occ
    client = AlpacaOptionsClient()
    ev = pd.read_parquet(x1.DATA / "events_outcomes_k010.parquet")
    real = ev[ev.set == "REAL"]
    rows, bars_cache = [], {}
    for r in ev.to_dict("records"):
        s = r["session"]
        bars = bars_cache.setdefault(s, x1.spy_bars(s))
        t = pd.Timestamp(r["bar_end"], tz="UTC").tz_convert(ET)
        if t.strftime("%H:%M") > "15:30":
            continue
        ratio, atr = float(r["ratio"]), float(r["atr_es"]) / float(r["ratio"])
        L, sgn = float(r["L"]) / ratio, int(r["s"])
        D = 0.15 * atr
        entry = float(bars[bars.index == t - pd.Timedelta(minutes=1)]["close"].iloc[0])
        k_short = math.ceil(L + D - 1e-9) if sgn > 0 else math.floor(L - D + 1e-9)
        offset = k_short - entry
        last_close = float(bars["close"].iloc[-1])
        cp = "C" if sgn > 0 else "P"
        sd = pd.Timestamp(s).date()

        def trade(at: pd.Timestamp, k: float, kind: str, hs: float = HS) -> None:
            k_long = k + W if sgn > 0 else k - W
            obs = {"short": x1.option_bars(occ("SPY", sd, cp, k), s, client),
                   "long": x1.option_bars(occ("SPY", sd, cp, k_long), s, client)}
            res = spread_to_expiry(obs, at, k, sgn, last_close, hs)
            if res:
                rows.append({"session": s, "kind": kind, "set": r["set"], "combo": x1.combo(pd.Series(r)),
                             "side": "call" if sgn > 0 else "put", "month": s[:7], "t": at.strftime("%H:%M"),
                             "hs": hs, "event_t": t.strftime("%H:%M"), **res})

        trade(t, k_short, "event")
        trade(t, k_short, "event", hs=0.02)                         # cost sensitivity
        if r["set"] != "REAL":
            continue
        session_levels = (real[real.session == s]["L"] / real[real.session == s]["ratio"]).to_numpy()
        cand = bars[(bars.index.strftime("%H:%M") >= "10:01") & (bars.index.strftime("%H:%M") <= "15:30")]
        cand = cand[(abs(cand.index - (t - pd.Timedelta(minutes=1))) >= pd.Timedelta(minutes=15))]
        far = np.array([np.min(np.abs(session_levels - c)) > 0.10 * atr for c in cand["close"]])
        cand = cand[far]
        if cand.empty:
            continue
        for i in RNG.choice(len(cand), size=min(3, len(cand)), replace=False):
            ct = cand.index[i] + pd.Timedelta(minutes=1)          # decision at that bar's close
            c_px = float(cand["close"].iloc[i])
            k_c = math.ceil(c_px + offset - 1e-9) if sgn > 0 else math.floor(c_px + offset + 1e-9)
            trade(ct, k_c, "matched control")
    df = pd.DataFrame(rows)
    df.to_parquet(x1.OUT / "spy_credit_spread_controls.parquet")
    base = df[df.hs == HS]

    def line(label: str, g: pd.DataFrame) -> None:
        m, rr = x1.clustered(g.pnl, g.session), x1.clustered(g.ror, g.session)
        print(f"{label:34s} n={len(g):4d} days={g.session.nunique():2d} win {(g.pnl > 0).mean() * 100:3.0f}% "
              f"credit {g.credit.mean():.2f}  ${m[0]:+6.1f} [{m[1]:+6.1f},{m[2]:+6.1f}]  RoR {rr[0] * 100:+5.1f}% "
              f"[{rr[1] * 100:+5.1f},{rr[2] * 100:+5.1f}]  worst {g.pnl.min():.0f}")

    print("0DTE $2-wide credit spread beyond the level, held to expiry")
    line("REAL touches (all)", base[(base.kind == "event") & (base.set == "REAL")])
    line("matched control (same shape, random minute)", base[base.kind == "matched control"])
    line("placebo-price touches", base[(base.kind == "event") & (base.set == "PLACEBO")])
    ev_r = base[(base.kind == "event") & (base.set == "REAL")]
    for c in ["TA", "OPT", "TA + OPT", "TA + OPT + wall"]:
        line(f"  REAL {c}", ev_r[ev_r.combo == c])
    print("\nsplits of REAL touches:")
    for col in ("side", "month"):
        for v, g in ev_r.groupby(col):
            line(f"  {col} {v}", g)
    ev_r = ev_r.assign(when=np.where(ev_r.t < "11:00", "before 11:00", np.where(ev_r.t < "13:00", "11:00-13:00", "13:00-15:30")))
    for v, g in ev_r.groupby("when"):
        line(f"  entry {v}", g)
    ctl = base[base.kind == "matched control"]
    for v, g in ctl.groupby("side"):
        line(f"  control side {v}", g)
    hi = df[(df.hs == 0.02) & (df.kind == "event") & (df.set == "REAL")]
    line("REAL, 2 cents per leg each way", hi)
    # paired: each event minus the mean of its own controls (same session, same side and offset)
    print("\npaired real-minus-control by session (mean $ per spread):")
    per = base[base.set == "REAL"].groupby(["session", "kind"])["pnl"].mean().unstack()
    if {"event", "matched control"} <= set(per.columns):
        diff = (per["event"] - per["matched control"]).dropna()
        se = diff.std(ddof=1) / math.sqrt(len(diff))
        print(f"  sessions {len(diff)}  mean diff ${diff.mean():+.1f}  95% [{diff.mean() - 1.96 * se:+.1f}, {diff.mean() + 1.96 * se:+.1f}]")


if __name__ == "__main__":
    main()
