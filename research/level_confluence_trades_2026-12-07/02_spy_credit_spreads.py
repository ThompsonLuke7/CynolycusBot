"""X3: sell premium beyond the level instead of buying direction (exploratory, in-sample, same 62 SPY days).

Why: at stacked levels price holds more often than chance, but bought 0DTE options lose to decay (X1). A credit
spread on the far side of the level is paid by that decay and wins whenever the level holds.

Per touch event (ES study, k = 0.10, REAL and PLACEBO), decision at the touch bar's close:
  level above (approach from below, s=+1): sell a CALL vertical; short strike = first $1 strike at or beyond
      L + D, long strike = short + W.  Level below: the mirrored PUT vertical.  D = 0.15 ATR (the study's
      break line), W = $2.
  expiries: 0DTE and next-session (1DTE).
  exits:
    expiry   0DTE held to the close: value = intrinsic at the last regular-session 1-minute close (the official
             close can differ by cents). 1DTE variant closes at 15:45 instead (no overnight hold).
    break    bought back when SPY closes D through the level (the study's BREAK), else as "expiry".
    30min    bought back 30 minutes after entry (the study's race horizon), or at the break if sooner.
  fills: open of the first 1-minute option bar at/after the decision for each leg (within 3 minutes), half a cent
  of spread per leg each way, $0.65 per contract per leg each way (no fee when a spread expires worthless).
Outputs: P&L in dollars per spread, and return on the capital at risk (W*100 - credit*100).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("x1", HERE / "01_spy_trades.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

W, HS, FEE, D_K = 2.0, 0.005, 0.65, 0.15
ET = x1.ET


def leg_price(ob: pd.DataFrame, at: pd.Timestamp) -> float | None:
    return x1.fill(ob, at)


def run() -> pd.DataFrame:
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
    from core.calendar.us_market_calendar import next_trading_day
    from strategies.level_fade_shadow.pricing import occ
    client = AlpacaOptionsClient()
    ev = pd.read_parquet(x1.DATA / "events_outcomes_k010.parquet")
    rows, bars_cache = [], {}
    for r in ev.to_dict("records"):
        s = r["session"]
        bars = bars_cache.setdefault(s, x1.spy_bars(s))
        t = pd.Timestamp(r["bar_end"], tz="UTC").tz_convert(ET)
        if t.strftime("%H:%M") > "15:30":
            continue
        ratio, atr = float(r["ratio"]), float(r["atr_es"]) / float(r["ratio"])
        L, sgn = float(r["L"]) / ratio, int(r["s"])          # sgn +1: level above price
        D = D_K * atr
        cp = "C" if sgn > 0 else "P"
        k_short = math.ceil(L + D - 1e-9) if sgn > 0 else math.floor(L - D + 1e-9)
        k_long = k_short + W if sgn > 0 else k_short - W
        after = bars[bars.index >= t]
        brk = after[(after["close"] >= L + D) if sgn > 0 else (after["close"] <= L - D)]
        brk_t = brk.index[0] + pd.Timedelta(minutes=1) if len(brk) else None
        last_close = float(bars["close"].iloc[-1])
        sd = pd.Timestamp(s).date()
        for dte, expiry in (("0DTE", sd), ("1DTE", next_trading_day(sd))):
            legs = {"short": occ("SPY", expiry, cp, k_short), "long": occ("SPY", expiry, cp, k_long)}
            obs = {k: x1.option_bars(v, s, client) for k, v in legs.items()}
            p_s, p_l = leg_price(obs["short"], t), leg_price(obs["long"], t)
            base = {"session": s, "t": t.strftime("%H:%M"), "set": r["set"], "combo": x1.combo(pd.Series(r)),
                    "dte": dte, "side": "call spread" if sgn > 0 else "put spread", "L": L, "atr": atr,
                    "k_short": k_short, "dist_short_atr": abs(k_short - L) / atr, "study_outcome": r["outcome"]}
            if p_s is None or p_l is None:
                rows.append({**base, "status": "no_fill"})
                continue
            credit = (p_s - HS) - (p_l + HS)
            if credit <= 0.0:
                rows.append({**base, "status": "no_credit", "credit": credit})
                continue
            risk = W * 100 - credit * 100 + 2 * FEE
            end_t = pd.Timestamp(f"{s} 15:45", tz=ET)

            def close_out(at: pd.Timestamp) -> float | None:
                a, b = leg_price(obs["short"], at), leg_price(obs["long"], at)
                if a is None or b is None:
                    return None
                return max((a + HS) - (b - HS), 0.0) * 100 + 2 * FEE      # cost to buy the spread back

            def at_expiry() -> float:
                intrinsic = max(0.0, min(W, (last_close - k_short) if sgn > 0 else (k_short - last_close)))
                return intrinsic * 100

            outcomes = {}
            for exit_rule in ("expiry", "break", "30min"):
                if exit_rule == "30min":
                    at = min(t + pd.Timedelta(minutes=30), brk_t) if brk_t else t + pd.Timedelta(minutes=30)
                    cost, how = close_out(at), "bought back"
                elif exit_rule == "break" and brk_t is not None and brk_t <= end_t:
                    cost, how = close_out(brk_t), "break"
                elif dte == "0DTE":
                    cost, how = at_expiry(), "expiry"
                else:
                    cost, how = close_out(end_t), "15:45"
                if cost is None:
                    outcomes[exit_rule] = {"status": "no_fill_exit"}
                    continue
                pnl = credit * 100 - 2 * FEE - cost
                outcomes[exit_rule] = {"status": "ok", "pnl": pnl, "ror": pnl / risk, "how": how}
            for exit_rule, o in outcomes.items():
                rows.append({**base, "status": o["status"], "credit": credit, "risk": risk, "exit": exit_rule,
                             "pnl": o.get("pnl"), "ror": o.get("ror"), "how": o.get("how")})
    return pd.DataFrame(rows)


def main() -> None:
    df = run()
    x1.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(x1.OUT / "spy_credit_spreads.parquet")
    ok = df[df.status == "ok"]
    order = ["TA", "OPT", "TA + OPT", "TA + wall", "OPT + wall", "TA + OPT + wall", "placebo price"]
    print(f"fills: {df.status.value_counts().to_dict()}")
    for dte in ("0DTE", "1DTE"):
        for exit_rule in ("expiry", "break", "30min"):
            d = ok[(ok.dte == dte) & (ok.exit == exit_rule)]
            print(f"\n=== {dte}, exit {exit_rule}: ${W:.0f}-wide credit spread beyond the level ===")
            print(f"{'layers':18s} {'n':>4s} {'days':>4s} {'win%':>5s} {'credit':>7s} {'$/spread [95%]':>24s} "
                  f"{'return on risk [95%]':>26s} {'worst $':>8s}")
            for c in order:
                g = d[d.combo == c]
                if g.empty:
                    continue
                m = x1.clustered(g.pnl, g.session)
                rr = x1.clustered(g.ror, g.session)
                print(f"{c:18s} {len(g):4d} {g.session.nunique():4d} {(g.pnl > 0).mean() * 100:4.0f}% "
                      f"{g.credit.mean():7.2f} {m[0]:+7.1f} [{m[1]:+7.1f},{m[2]:+7.1f}] "
                      f"{rr[0] * 100:+6.1f}% [{rr[1] * 100:+6.1f},{rr[2] * 100:+6.1f}] {g.pnl.min():8.0f}")
    summary = {f"{dte}|{e}|{c}": {"n": int(len(g)), "pnl": x1.clustered(g.pnl, g.session),
                                  "ror": x1.clustered(g.ror, g.session)}
               for (dte, e, c), g in ok.groupby(["dte", "exit", "combo"])}
    (x1.OUT / "spy_credit_spreads_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
