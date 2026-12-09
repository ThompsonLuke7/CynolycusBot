"""Round 2 (PLAN_round2.md, written before this ran): V1 flip attraction when net GEX > 0 (fresh symbols),
V2 expiration-day pin to the largest-OI strike, V3 strong walls hold. Oct-Nov 2026 excluded.

    PYTHONPATH=. .venv/bin/python research/dealer_pin_2026-12-04/round2.py
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import is_early_close, is_trading_day, next_trading_day
from strategies.dealer_positioning.levels import _core_levels_from_ladder

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pin_test", HERE / "pin_test.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

DISCOVERY = ["SPY", "QQQ", "IWM"]
FRESH_BARS = ["GLD", "SLV"]
SPOT_ONLY = ["SPX"]                      # no bars: price from the ladder's own spot field
CI = (0.85, 99.15)                       # 98.3% two-sided (Bonferroni 0.05 / 3)
RNG = np.random.default_rng(20261204 + 2)
NY = P.NY


def expiration_day(d) -> bool:
    """Last trading day of its calendar week (weekly expiry; Thursday when Friday is a holiday)."""
    return next_trading_day(d).isocalendar()[1] != d.isocalendar()[1]


def ladder_rows(sym: str, spot_only: bool) -> list[dict]:
    idx = P.ladder_index(sym)
    if spot_only:
        days = sorted({ts.tz_convert(NY).date() for ts in idx.index})
        bars = None
    else:
        bars = P.load_bars(sym)
        et = bars.index.tz_convert(NY)
        groups = dict(list(bars.groupby(et.date)))
        days = sorted(groups)
    rows = []
    for day in days:
        if not is_trading_day(day) or is_early_close(day) or P.SEALED[0] <= day <= P.SEALED[1]:
            continue
        if spot_only:
            day_idx = idx[(idx.index.tz_convert(NY).date == day)]
            close_utc = pd.Timestamp(datetime.combine(day, time(16)), tz=NY).tz_convert("UTC")
            last = day_idx[(day_idx.index <= close_utc) & (day_idx.index >= close_utc - pd.Timedelta(minutes=5))]
            if last.empty:
                continue
            close = float(pd.read_csv(last.iloc[-1], nrows=1)["spot"].iloc[0])
        else:
            day_bars = groups[day]
            if pd.Timestamp(day_bars.index[-1]).tz_convert(NY).time() < time(15, 59):
                continue
            close = float(day_bars["close"].iloc[-1])
        for t in P.TIMES:
            t_utc = pd.Timestamp(datetime.combine(day, t), tz=NY).tz_convert("UTC")
            cand = idx[(idx.index <= t_utc) & (idx.index >= t_utc - P.MAX_AGE)]
            if cand.empty:
                continue
            lad = pd.read_csv(cand.iloc[-1])
            for col in ("total_vex", "call_vex", "put_vex"):
                if col not in lad:
                    lad[col] = 0.0
            spot = float(lad["spot"].iloc[0])
            if spot_only:
                p, hi, lo = spot, np.nan, np.nan
            else:
                at = day_bars[day_bars.index == t_utc - pd.Timedelta(minutes=1)]
                rest = day_bars[day_bars.index >= t_utc]
                if at.empty or rest.empty:
                    continue
                p, hi, lo = float(at["close"].iloc[0]), float(rest["high"].max()), float(rest["low"].min())
            lv = _core_levels_from_ladder(lad, spot, 0.90)
            above, below = lad[lad["strike"] > spot], lad[lad["strike"] < spot]
            cw, pw = lv["call_wall"], lv["put_wall"]
            cw_share = (float(above.loc[above["strike"] == cw, "call_gex"].sum()) / float(above["call_gex"].clip(lower=0).sum())
                        if cw is not None and above["call_gex"].clip(lower=0).sum() > 0 else np.nan)
            pw_share = (float(-below.loc[below["strike"] == pw, "put_gex"].sum()) / float((-below["put_gex"]).clip(lower=0).sum())
                        if pw is not None and (-below["put_gex"]).clip(lower=0).sum() > 0 else np.nan)
            near = lad[(lad["strike"] - p).abs() <= 0.01 * p]
            maxoi = float(near.loc[(near["call_oi"] + near["put_oi"]).idxmax(), "strike"]) if not near.empty else np.nan
            rows.append({"symbol": sym, "session": pd.Timestamp(day), "t": t.strftime("%H:%M"), "p": p, "close": close,
                         "hi": hi, "lo": lo, "snap_spot": spot, "pw": pw, "cw": cw, "flip": lv["gamma_flip"],
                         "net_gex": lv["total_gex"], "maxoi": maxoi, "cw_share": cw_share, "pw_share": pw_share,
                         "exp_day": expiration_day(day)})
    return rows


def transplant(df: pd.DataFrame, level_cols: list[str], score) -> pd.Series:
    """Mean of score(row, re-anchored donor levels) over OTHER sessions in the same (symbol, t) group."""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(["symbol", "t"]):
        if len(g) < 3:
            continue
        p = g["p"].to_numpy()[:, None]
        lev = {c: p * (1 + ((g[c] - g["p"]) / g["p"]).to_numpy()[None, :]) for c in level_cols}
        m = np.asarray(score(g, lev), dtype=float)
        m[np.eye(len(g), dtype=bool)] = np.nan
        out.loc[g.index] = np.nanmean(m, axis=1)
    return out


def boot(per_session: pd.Series, n: int = 10_000) -> dict:
    x = per_session.dropna().to_numpy()
    if len(x) < 5:
        return {"n_sessions": int(len(x))}
    d = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    se = float(d.std(ddof=1))
    return {"n_sessions": int(len(x)), "mean": float(x.mean()), "ci98_3": [float(np.percentile(d, CI[0])), float(np.percentile(d, CI[1]))],
            "se": se, "mde80": 2.8 * se}


def boot_diff(a: pd.Series, b: pd.Series, n: int = 10_000) -> dict:
    a, b = a.dropna().to_numpy(), b.dropna().to_numpy()
    if len(a) < 5 or len(b) < 5:
        return {"n": [int(len(a)), int(len(b))]}
    d = RNG.choice(a, (n, len(a))).mean(1) - RNG.choice(b, (n, len(b))).mean(1)
    return {"n": [int(len(a)), int(len(b))], "mean": float(a.mean() - b.mean()),
            "ci98_3": [float(np.percentile(d, CI[0])), float(np.percentile(d, CI[1]))], "mde80": 2.8 * float(d.std(ddof=1))}


def verdict(effect: pd.Series, sessions: pd.Series, sign: int) -> dict:
    per = effect.groupby(sessions).mean()
    allb = boot(per)
    med = per.index.to_series().median()
    h1, h2 = boot(per[per.index <= med]), boot(per[per.index > med])
    ok = ("mean" in allb and np.sign(allb["mean"]) == sign and (allb["ci98_3"][0] > 0 if sign > 0 else allb["ci98_3"][1] < 0)
          and h1.get("mean", 0) * sign > 0 and h2.get("mean", 0) * sign > 0)
    return {"all": allb, "first_half": h1, "second_half": h2, "passes": bool(ok)}


def v1(df: pd.DataFrame) -> dict:
    g = df[(df["net_gex"] > 0) & df["flip"].notna()].reset_index(drop=True)
    act_d = (g["close"] - g["flip"]).abs() / g["p"]
    act_m = np.sign(g["flip"] - g["p"]) * (g["close"] - g["p"]) / g["p"]
    ctl_d = transplant(g, ["flip"], lambda x, lev: np.abs(x["close"].to_numpy()[:, None] - lev["flip"]) / x["p"].to_numpy()[:, None])
    ctl_m = transplant(g, ["flip"], lambda x, lev: np.sign(lev["flip"] - x["p"].to_numpy()[:, None])
                       * ((x["close"] - x["p"]) / x["p"]).to_numpy()[:, None])
    return {"rows": int(len(g)), "dist_actual": float(act_d.mean()), "dist_control": float(ctl_d.mean()),
            "primary_distance": verdict(act_d - ctl_d, g["session"], -1),
            "secondary_move_toward": verdict(act_m - ctl_m, g["session"], +1)}


def v2(df: pd.DataFrame) -> dict:
    def eff(sub):
        sub = sub[sub["maxoi"].notna()].reset_index(drop=True)
        act = (sub["close"] - sub["maxoi"]).abs() / sub["p"]
        ctl = transplant(sub, ["maxoi"], lambda x, lev: np.abs(x["close"].to_numpy()[:, None] - lev["maxoi"]) / x["p"].to_numpy()[:, None])
        return sub, act, ctl
    e, ea, ec = eff(df[df["exp_day"]])
    o, oa, oc = eff(df[~df["exp_day"]])
    contain_act = ((e["close"] >= e["pw"]) & (e["close"] <= e["cw"])).astype(float)
    contain_ctl = transplant(e, ["pw", "cw"], lambda x, lev: (x["close"].to_numpy()[:, None] >= lev["pw"]) & (x["close"].to_numpy()[:, None] <= lev["cw"]))
    return {"rows_exp": int(len(e)), "rows_other": int(len(o)), "exp_sessions": int(e["session"].nunique()),
            "dist_actual": float(ea.mean()), "dist_control": float(ec.mean()),
            "primary_exp_day_distance": verdict(ea - ec, e["session"], -1),
            "other_days_distance": boot((oa - oc).groupby(o["session"]).mean()),
            "exp_minus_other": boot_diff((ea - ec).groupby(e["session"]).mean(), (oa - oc).groupby(o["session"]).mean()),
            "exp_day_containment": boot((contain_act - contain_ctl).groupby(e["session"]).mean())}


def v3(df: pd.DataFrame) -> dict:
    parts = []
    for side, wall, share, ext, holds in (("call", "cw", "cw_share", "hi", lambda x, w: x <= w), ("put", "pw", "pw_share", "lo", lambda x, w: x >= w)):
        s = df[df[wall].notna() & df[share].notna() & df[ext].notna()].copy()
        cut = s.groupby("symbol")[share].transform(lambda v: v.quantile(0.8))
        s["strong"] = s[share] >= cut
        for strong in (True, False):
            g = s[s["strong"] == strong].reset_index(drop=True)
            act = holds(g[ext], g[wall]).astype(float)
            ctl = transplant(g, [wall], lambda x, lev, e=ext, h=holds: h(x[e].to_numpy()[:, None], lev[wall]))
            parts.append(pd.DataFrame({"session": g["session"], "strong": strong, "side": side, "act": act, "eff": act - ctl}))
    allp = pd.concat(parts, ignore_index=True)
    st, wk = allp[allp["strong"]], allp[~allp["strong"]]
    return {"rows_strong": int(len(st)), "hold_strong": float(st["act"].mean()), "hold_other": float(wk["act"].mean()),
            "primary_strong": verdict(st["eff"], st["session"], +1),
            "other_walls": boot(wk["eff"].groupby(wk["session"]).mean()),
            "strong_minus_other": boot_diff(st["eff"].groupby(st["session"]).mean(), wk["eff"].groupby(wk["session"]).mean())}


def main() -> None:
    rows = []
    for sym in DISCOVERY + FRESH_BARS:
        rows += ladder_rows(sym, spot_only=False)
    for sym in SPOT_ONLY:
        rows += ladder_rows(sym, spot_only=True)
    df = pd.DataFrame(rows)
    gap = (df["snap_spot"] / df["p"] - 1).abs()
    checks = {"rows_by_symbol": df["symbol"].value_counts().to_dict(),
              "sessions_by_symbol": df.groupby("symbol")["session"].nunique().to_dict(),
              "sealed_rows": int(((df["session"] >= "2026-10-01") & (df["session"] <= "2026-11-30")).sum()),
              "spot_vs_bar_p99_pct_by_symbol": (gap.groupby(df["symbol"]).quantile(0.99) * 100).round(4).to_dict(),
              "exp_day_sessions_by_symbol": df[df.exp_day].groupby("symbol")["session"].nunique().to_dict(),
              "net_gex_pos_share_by_symbol": (df["net_gex"] > 0).groupby(df["symbol"]).mean().round(3).to_dict()}
    print(json.dumps(checks, indent=1, default=str))
    assert checks["sealed_rows"] == 0
    disc, fresh, fresh_bars = df[df.symbol.isin(DISCOVERY)], df[df.symbol.isin(FRESH_BARS + SPOT_ONLY)], df[df.symbol.isin(FRESH_BARS)]
    res = {"checks": checks,
           "V1_fresh_PRIMARY": v1(fresh), "V1_discovery_not_counted": v1(disc),
           "V1_by_fresh_symbol": {s: v1(df[df.symbol == s]) for s in FRESH_BARS + SPOT_ONLY},
           "V2_discovery_PRIMARY": v2(disc), "V2_replication_gld_slv": v2(fresh_bars),
           "V3_discovery_PRIMARY": v3(disc), "V3_replication_gld_slv": v3(fresh_bars)}
    P.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(P.OUT / "round2_rows.parquet", index=False)
    (P.OUT / "round2_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "checks"}, indent=1, default=str))


if __name__ == "__main__":
    main()
