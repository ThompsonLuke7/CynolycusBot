"""How many expiries do SPY options levels need? Structure check from full Schwab chains (2026-12-09, descriptive).

User question: the live ladder uses the next 3 weekdays of expiries (0-2 DTE); the Amethyst page defaults to
"Through Week" (every expiry through that week's Friday). Would the next 5 trading days, or fewer, give different
levels?

Source: the nightly IV-surface capture (Data/dealer_positioning/iv_surface/{night}/iv_contracts.parquet), the full
SPY chain after the close: every expiry, 80 strikes, Schwab open interest and per-strike volatility. Sealed Oct-Nov
2026 nights are skipped. Each night describes the NEXT session: gamma is Black-Scholes at the closing spot, with time
left from 09:45 ET of the next session to each expiry's 16:00 close (r 4%, q 1.2%).

Scopes (by trading-day offset from the next session; 0 = that session's own expiry):
    D0 {0}   D01 {0,1}   D012 {0,1,2} (live)   D5 {0..4} (next 5 trading days)   WEEK (through the Friday of the
    week of the first expiry; the page view)   ALL30 (every expiry within 30 calendar days)
For each: levels from the live code (build_gamma_ladder + _core_levels_from_ladder, +-4% window, magnet quantile
0.90), and each expiry's share of near-spot gamma.

    .venv/bin/python research/level_scope_2026-12-09/01_scope_structure.py
"""
from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from core.calendar import is_trading_day  # noqa: E402
from research.options_lab.pricing import bsm_greeks  # noqa: E402
from strategies.dealer_positioning.levels import _core_levels_from_ladder, build_gamma_ladder  # noqa: E402

ET = ZoneInfo("America/New_York")
SURF = REPO / "Data" / "dealer_positioning" / "iv_surface"
OUT = HERE / "outputs"
R, Q, WINDOW, MAG_Q = 0.04, 0.012, 0.04, 0.90


def next_session(d: date) -> date:
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def trading_offset(session: date, expiry: date) -> int:
    n, d = 0, session
    while d < expiry:
        d += timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n


def night_rows(path: Path) -> tuple[date, float, pd.DataFrame] | None:
    c = pd.read_parquet(path)
    c = c[(c["symbol"] == "SPY") & (~c["non_standard"].astype(bool))]
    if c.empty:
        return None
    snap = date.fromisoformat(str(c["snapshot_date"].iloc[0])[:10])
    sess = next_session(snap)
    spot = float(c["spot"].iloc[0])
    c = c.assign(expiration=pd.to_datetime(c["expiration"]).dt.date)
    c = c[(c["expiration"] >= sess) & (c["volatility_pct"] > 1) & (c["volatility_pct"] <= 500)]
    c = c[(c["strike"] - spot).abs() <= spot * WINDOW]
    t0 = datetime.combine(sess, time(9, 45), ET).timestamp()
    T = np.array([max(datetime.combine(e, time(16, 0), ET).timestamp() - t0, 600.0) for e in c["expiration"]]) / (365 * 86400)
    g = bsm_greeks(spot, c["strike"].to_numpy(float), T, R, Q, c["volatility_pct"].to_numpy(float) / 100,
                   c["option_type"].to_numpy())
    offs = {e: trading_offset(sess, e) for e in c["expiration"].unique()}
    rows = c.assign(gamma=g.gamma, vega=g.vega / 100, delta=g.delta, iv=c["volatility_pct"], volume=0.0,
                    symbol="SPY", timestamp=str(sess), dte=0, expiry_bucket="",
                    offset=c["expiration"].map(offs), cal_days=[(e - sess).days for e in c["expiration"]])
    rows["expiration"] = rows["expiration"].astype(str)
    return sess, spot, rows


def scopes(rows: pd.DataFrame, sess: date) -> dict[str, pd.DataFrame]:
    first = date.fromisoformat(min(rows["expiration"]))
    week_end = first + timedelta(days=4 - first.weekday())
    return {"D0": rows[rows.offset == 0], "D01": rows[rows.offset <= 1], "D012": rows[rows.offset <= 2],
            "D5": rows[rows.offset <= 4], "WEEK": rows[pd.to_datetime(rows["expiration"]).dt.date <= week_end],
            "ALL30": rows[rows.cal_days <= 30]}


def magnet_set(lad: pd.DataFrame) -> set[float]:
    thr = float(lad["abs_net_gex"].quantile(MAG_Q))
    return set(lad.loc[lad["abs_net_gex"] >= thr, "strike"].astype(float))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    nights = sorted(p for p in SURF.glob("2*/iv_contracts.parquet") if not ("20261001" <= p.parent.name <= "20261130"))
    share_rows, lvl_rows = [], []
    for p in nights:
        got = night_rows(p)
        if got is None:
            continue
        sess, spot, rows = got
        expo = (rows["open_interest"] * rows["gamma"] * 100 * spot).groupby(rows["offset"]).sum()
        tot = expo.sum()
        for off, v in expo.items():
            share_rows.append({"session": sess, "weekday": sess.strftime("%a"), "offset": min(int(off), 10), "share": v / tot})
        rec = {"session": sess, "weekday": sess.strftime("%a"), "spot": spot}
        lads = {}
        for name, sub in scopes(rows, sess).items():
            if sub.empty:
                continue
            lad = build_gamma_ladder(sub, spot=spot)
            lads[name] = lad
            lv = _core_levels_from_ladder(lad, spot, MAG_Q)
            for k in ("call_wall", "put_wall", "nearest_magnet", "gamma_flip"):
                rec[f"{name}_{k}"] = lv[k]
            rec[f"{name}_n_exp"] = sub["expiration"].nunique()
        for a in lads:
            rec[f"jac_{a}"] = len(magnet_set(lads[a]) & magnet_set(lads["D012"])) / max(1, len(magnet_set(lads[a]) | magnet_set(lads["D012"])))
        lvl_rows.append(rec)
    sh = pd.DataFrame(share_rows)
    lv = pd.DataFrame(lvl_rows)
    sh.to_csv(OUT / "gamma_share_by_offset.csv", index=False)
    lv.to_csv(OUT / "levels_by_scope.csv", index=False)
    print(f"{lv['session'].nunique()} sessions ({lv['session'].min()}..{lv['session'].max()}; Oct-Nov skipped)")

    print("\nShare of near-spot gamma (+-4%, OI x gamma) by expiry, trading days out (mean over sessions):")
    piv = sh.pivot_table(index="session", columns="offset", values="share", aggfunc="sum").fillna(0)
    print((100 * piv.mean()).round(1).to_string())
    cum = piv.cumsum(axis=1)
    print("cumulative: 0 day %.0f%%, 0-1 %.0f%%, 0-2 %.0f%%, 0-4 %.0f%%" % tuple(100 * cum[c].mean() for c in (0, 1, 2, 4)))
    print("\nby weekday of the session (share in days 0-2 / days 3-4):")
    wk = sh.assign(b=np.where(sh.offset <= 2, "0-2", np.where(sh.offset <= 4, "3-4", "5+"))).pivot_table(
        index=["session", "weekday"], columns="b", values="share", aggfunc="sum").fillna(0).groupby("weekday").mean()
    print((100 * wk).round(1).reindex(["Mon", "Tue", "Wed", "Thu", "Fri"]).to_string())

    print("\nSame level as the live view (D012), share of sessions:")
    out = []
    for s in ("D0", "D01", "D5", "WEEK", "ALL30"):
        row = {"scope": s, "expiries (median)": lv[f"{s}_n_exp"].median()}
        for k, lab in (("call_wall", "call wall"), ("put_wall", "put wall"), ("nearest_magnet", "nearest magnet")):
            row[lab] = f"{(lv[f'{s}_{k}'] == lv[f'D012_{k}']).mean():.0%}"
        row["flip within $1"] = f"{((lv[f'{s}_gamma_flip'] - lv['D012_gamma_flip']).abs() <= 1).mean():.0%}"
        row["magnet-set overlap"] = round(lv[f"jac_{s}"].mean(), 2)
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    print("\nD5 vs WEEK (the user's proposal vs the page view):")
    for k in ("call_wall", "put_wall", "nearest_magnet"):
        print(f"  {k}: same {(lv[f'D5_{k}'] == lv[f'WEEK_{k}']).mean():.0%}")
    by_wd = lv.groupby("weekday").apply(lambda g: pd.Series({
        "n": len(g), "D5=D012 call wall": (g["D5_call_wall"] == g["D012_call_wall"]).mean(),
        "D5=D012 put wall": (g["D5_put_wall"] == g["D012_put_wall"]).mean(),
        "WEEK expiries": g["WEEK_n_exp"].median()}), include_groups=False)
    print("\nby weekday:\n" + by_wd.reindex(["Mon", "Tue", "Wed", "Thu", "Fri"]).round(2).to_string())


if __name__ == "__main__":
    main()
