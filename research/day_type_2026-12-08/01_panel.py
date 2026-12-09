"""Build the chop-vs-trend panel: SPY 2016-01..2026-12-07, one row per (session, 30-minute clock 10:00..15:30).

Every feature is known at the clock (bars that closed by then, or daily values published before the open);
targets read the rest of the session. Oct-Nov 2026 (sealed test window) rows are dropped from the output;
their bars only feed later rolling windows as inputs.

Targets (from the clock's bar close to the session's last 5-minute close):
  rest_move_atr  |close - price at clock| / ATR20: what decides a 0DTE spread held to expiry.
  rest_tr        |close - price at clock| / (rest-of-day high - low, including the clock price):
                 1 = went one way (trend), near 0 = came back (chop).
  day_tr         |close - open| / (high - low) of the whole session; day_type chop < 0.30 <= middle <= 0.57 < trend
                 (the X4 tercile edges, research/level_confluence_trades_2026-12-07, fixed before this panel).

Features: the intraday-market-state@1 clock features (gap, return since open, VWAP, opening-range break, range so
far, realised-vol ratio, VIXY change, daily vol, minutes left, FOMC flags) and its frozen rest-of-day range
forecast; daily vol (VIX, VIX9D/VIX, VIX/VIX3M, VVIX, implied/realised); NYSE breadth ($ADD z, $TRIN); cross-asset
prior-day moves (dollar, oil, 10y, HYG-IEF, RSP-SPX, sector dispersion); the nervous-system daily regime z-scores
(2020-07+); premarket range (to 2026-11-26); calendar (NFP first-Friday rule, monthly opex, Monday/Friday,
month-end, megacap earnings reported since the last session); the prior session's trend ratio and range.

    PYTHONPATH=. .venv/bin/python -W ignore research/day_type_2026-12-08/01_panel.py
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.market_regime import intraday_state as I  # noqa: E402

ET = "America/New_York"
OUT = REPO / "Data" / "research" / "day_type"
SEALED = (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-30"))
CHOP_EDGE, TREND_EDGE = 0.30, 0.57
MEGACAPS = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO")
SECTORS = ("xlk", "xlf", "xle", "xlv", "xly", "xlp", "xli", "xlb", "xlu")


def bars_5m(symbol: str) -> pd.DataFrame:
    """Research cache, then E13's fresh fetch, then the X4 fetch, then a one-time 2026-12-07 fetch (first wins)."""
    srcs = [REPO / f"Data/research/regime_switch_2026-11-20/bars_5m/{symbol}.parquet" if symbol == "SPY"
            else REPO / f"Data/research/regime_40y/bars_5m/{symbol}.parquet",
            REPO / f"Data/research/regime_40y/bars_5m_e13/{symbol}.parquet",
            REPO / f"Data/research/level_confluence_trades/bars_5m/{symbol}_20261120_20261205.parquet"]
    extra = OUT / "bars_5m" / f"{symbol}_20261207.parquet"
    if not extra.exists():
        extra.parent.mkdir(parents=True, exist_ok=True)
        b = I._fetch_5m(symbol, datetime(2026, 12, 7, 14, tzinfo=timezone.utc), datetime(2026, 12, 7, 21, 5, tzinfo=timezone.utc), feed="sip")
        (b.reset_index() if "timestamp" not in b.columns else b).to_parquet(extra)
    parts = [pd.read_parquet(p) for p in srcs + [extra]]
    cols = ["timestamp", "open", "high", "low", "close", "volume", "vwap"]
    d = pd.concat([p.reset_index() if "timestamp" not in p.columns else p for p in parts], ignore_index=True)[cols]
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d.drop_duplicates("timestamp", keep="first").sort_values("timestamp")


def targets(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, days = [], []
    for sess, g in bars.groupby("session"):
        g = g.sort_values("bar_min")
        c, h, lo, end = (g[k].to_numpy(float) for k in ("close", "high", "low")), None, None, g["end_min"].to_numpy(int)
        c, h, lo = c
        final, o = c[-1], float(g["open"].iloc[0])
        rng = h.max() - lo.min()
        days.append({"session": sess, "day_open": o, "day_close": final, "day_range": rng,
                     "day_tr": abs(final - o) / rng if rng > 0 else np.nan, "last_end_min": int(end[-1])})
        rev_hi = np.maximum.accumulate(h[::-1])[::-1]
        rev_lo = np.minimum.accumulate(lo[::-1])[::-1]
        for k, t in enumerate(end):
            if t not in I.CLOCKS or k + 1 >= len(g):
                continue
            hi_r, lo_r = max(rev_hi[k + 1], c[k]), min(rev_lo[k + 1], c[k])
            rows.append({"session": sess, "clock_min": int(t), "rest_signed": final - c[k],
                         "rest_tr": abs(final - c[k]) / (hi_r - lo_r) if hi_r > lo_r else np.nan,
                         "rest_range": hi_r - lo_r})
    return pd.DataFrame(rows), pd.DataFrame(days)


def prior_value(daily: pd.DataFrame, sessions: pd.Index) -> pd.DataFrame:
    """For each session, the last daily row dated strictly before it (a prior close)."""
    daily = daily.sort_index()
    pos = daily.index.searchsorted(sessions, side="left") - 1
    out = daily.iloc[np.clip(pos, 0, None)].copy()
    out.index = sessions
    out[pos < 0] = np.nan
    return out


def daily_features(sessions: pd.Index) -> pd.DataFrame:
    sch = pd.read_parquet(OUT / "raw" / "schwab_daily_indices_20261208.parquet")
    sch["date"] = pd.to_datetime(sch["date"])
    px = sch.pivot_table(index="date", columns="symbol", values="close")
    f = pd.DataFrame(index=px.index)
    f["vix"] = px["$VIX"]
    f["vix_chg1"] = np.log(px["$VIX"]).diff()
    f["vix9d_vix"] = px["$VIX9D"] / px["$VIX"]
    f["vix_vix3m"] = px["$VIX"] / px["$VIX3M"]
    f["vvix"] = px["$VVIX"]
    f["add_z"] = (px["$ADD"] - px["$ADD"].rolling(60).mean()) / px["$ADD"].rolling(60).std()
    f["trin"] = px["$TRIN"]
    f["spx_ret1"] = np.log(px["$SPX"]).diff()
    hi = sch.pivot_table(index="date", columns="symbol", values="high")["$SPX"]
    low = sch.pivot_table(index="date", columns="symbol", values="low")["$SPX"]
    f["spx_range1"] = (hi - low) / px["$SPX"]
    out = prior_value(f, sessions)

    panel = pd.read_parquet(REPO / "Data/research/regime_40y/panel_20261207T2252.parquet")
    lr = np.log(panel[["dxy", "wti", "hyg", "ief", "rsp", "spx", *SECTORS]].where(lambda x: x > 0)).diff()
    g = pd.DataFrame(index=panel.index)
    g["dxy_ret1"], g["wti_ret1"] = lr["dxy"], lr["wti"]
    g["ust10y_chg1"] = panel["ust10y"].diff()
    g["hyg_ief_ret1"] = lr["hyg"] - lr["ief"]
    g["rsp_spx_ret1"] = lr["rsp"] - lr["spx"]
    g["rsp_spx_ret5"] = (lr["rsp"] - lr["spx"]).rolling(5).sum()
    g["sector_disp1"] = lr[list(SECTORS)].std(axis=1)
    out = out.join(prior_value(g, sessions))

    reg = pd.read_parquet(REPO / "Data/shared/market_regime/daily_regime.parquet")
    reg["avail"] = pd.to_datetime(reg["available_at"], utc=True)
    keep = ["breadth_z", "sector_dispersion_z", "risk_appetite_z", "liquidity_stress_z", "credit_risk_z", "spy_trend_state"]
    open_utc = pd.DatetimeIndex([pd.Timestamp(s).tz_localize(ET) + pd.Timedelta(hours=9, minutes=30) for s in sessions]).tz_convert("UTC")
    reg = reg.sort_values("avail")
    pos = reg["avail"].searchsorted(open_utc, side="right") - 1
    r = reg.iloc[np.clip(pos, 0, None)][keep].reset_index(drop=True)
    r[pos < 0] = np.nan
    r.index = sessions
    return out.join(r.add_prefix("reg_"))


def premarket(sessions: pd.Index, atr: pd.Series) -> pd.DataFrame:
    e = pd.read_parquet(REPO / "Data/research/extended_hours/bars_5m_ext/SPY.parquet")
    et = pd.to_datetime(e["timestamp"], utc=True).dt.tz_convert(ET)
    e = e.assign(session=et.dt.normalize().dt.tz_localize(None), mins=et.dt.hour * 60 + et.dt.minute)
    pm = e[(e.mins >= 240) & (e.mins < 570)]
    agg = pm.groupby("session").agg(pm_hi=("high", "max"), pm_lo=("low", "min"), pm_n=("close", "count"))
    agg = agg.reindex(sessions)
    return pd.DataFrame({"pm_range_atr": (agg["pm_hi"] - agg["pm_lo"]) / atr.reindex(sessions).to_numpy(),
                         "pm_bars": agg["pm_n"]}, index=sessions)


def calendar(sessions: pd.Index) -> pd.DataFrame:
    s = pd.Series(sessions, index=sessions)
    first_fri = s.apply(lambda d: d.replace(day=1) + pd.Timedelta(days=(4 - d.replace(day=1).weekday()) % 7))
    third_fri = first_fri + pd.Timedelta(days=14)
    month = s.dt.to_period("M")
    last_of_month = s.groupby(month).transform("max")
    y = pd.read_parquet(REPO / "signals/news/data/processed/yahoo_earnings_events.parquet", columns=["ticker", "available_date"])
    mega = set(pd.to_datetime(y[y.ticker.isin(MEGACAPS)]["available_date"]).dt.normalize())
    return pd.DataFrame({
        "nfp": (s == first_fri).astype(float),
        "opex": (s == third_fri).astype(float),
        "monday": (s.dt.weekday == 0).astype(float),
        "friday": (s.dt.weekday == 4).astype(float),
        "month_end": (s == last_of_month).astype(float),
        "megacap_earnings": s.isin(mega).astype(float),
    }, index=sessions)


def main() -> None:
    spy, vixy = I.normalize_bars(bars_5m("SPY")), I.normalize_bars(bars_5m("VIXY"))
    states = I.session_states("SPY", spy, vixy, fomc_days=I.fomc_statement_days(), require_full_session=True)
    states = I.apply_model(states, I.load_model())
    tg, days = targets(spy)
    days = days.set_index("session")
    days["day_type"] = np.where(days.day_tr < CHOP_EDGE, "chop", np.where(days.day_tr > TREND_EDGE, "trend", "middle"))
    days["prev_day_tr"] = days["day_tr"].shift(1)
    days["prev_chop"] = (days["day_type"].shift(1) == "chop").astype(float)
    p = states.merge(tg, on=["session", "clock_min"], how="inner")
    sessions = pd.Index(sorted(p.session.unique()))
    atr = p.groupby("session")["atr20"].first()
    feats = daily_features(sessions).join(premarket(sessions, atr)).join(calendar(sessions)).join(
        days[["day_open", "day_close", "day_range", "day_tr", "day_type", "prev_day_tr", "prev_chop"]])
    p = p.merge(feats, left_on="session", right_index=True, how="left")
    p["rest_move_atr"] = p["rest_signed"].abs() / p["atr20"]
    p["rest_range_atr"] = p["rest_range"] / p["atr20"]
    p["iv_rv"] = p["vix"] / (100 * np.exp(p["d_log_rv20"]) * math.sqrt(252))
    p["day_range_atr"] = p["day_range"] / p["atr20"]
    sealed = (p.session >= SEALED[0]) & (p.session <= SEALED[1])
    p = p[~sealed].reset_index(drop=True)
    p["period"] = np.where(p.session < "2024-01-01", "train", np.where(p.session < "2026-01-01", "val", "test"))
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "panel_clock.parquet")
    d10 = p[p.clock_min == 600]
    print(f"rows {len(p)}, sessions {p.session.nunique()} ({p.session.min():%Y-%m-%d}..{p.session.max():%Y-%m-%d}); sealed rows dropped {int(sealed.sum())}")
    print("sessions by period:", d10.groupby("period").size().to_dict())
    print("day types by period:\n", d10.groupby(["period", "day_type"]).size().unstack().to_string())
    print("null rate of features at 10:00:")
    print(d10.isna().mean().round(3).loc[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
