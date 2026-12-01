"""Does pre-market / after-hours data add information for SPY and QQQ?

Pre-registered 2026-11-30, before any result was computed. User hypothesis: adding pre-market and
after-close data will help performance. Every feature cache in the repo is regular-hours only
(fetch_intraday.keep_regular_hours drops 04:00-09:30 and 16:00-20:00, and the 09:00 hourly bucket),
although Alpaca SIP serves full extended-hours bars back to 2016 (verified 2026-11-30). Overnight
(BOATS, 20:00-04:00) history starts only in 2025, too short to test here.

Data: SPY and QQQ 5-minute SIP bars 04:00-20:00 ET, 2016-01..2026-11-25, dividend-adjusted (as the
regime caches). Fetched once into Data/research/extended_hours/bars_5m_ext/ (immutable). Full regular
sessions only (half days excluded). Bars are stamped at their start; a bar is usable at its close.

Extended-hours features, all known by 09:30 (pre-market bars that close by 09:30; the previous
evening's after-hours bars):
  pm_gap        log(last pre-market close / previous regular close)
  pm_range_atr  pre-market high-low / daily ATR20
  pm_vol_ratio  log(pre-market volume / its trailing 20-session mean)
  pm_drift      log(last pre-market close / pre-market price at 08:00)
  ah_ret        log(previous after-hours last close / previous regular close)
  ah_vol_ratio  log(previous after-hours volume / its trailing 20-session mean)
Questions and baselines (each a walk-forward fit: train on all years before Y, test Y, for Y = 2018..2025,
pooled = PRIMARY; 2026 reported as a holdout, nothing selected on it):
  Q1 range   target: the rest-of-day range at 10:00 (E13's y_range). Base: the production intraday-state
             features at 10:00 (signals.market_regime.intraday_state, which already include the open gap).
             Augmented: base + the six extended-hours features. OLS. Gain = MSE reduction.
  Q2 direction, decision at 09:30: target = regular session up (close > open) and, separately, the first
             hour up (10:30 > open). Base: logistic on pm_gap (the gap is the obvious extended-hours fact).
             Augmented: + the other five + log RV20. Gain = log-loss reduction (millinats).
Decision (fixed now): extended-hours data "helps" for a target only if the pooled walk-forward gain is
  > 0 with a 95% session-bootstrap CI above 0 for BOTH SPY and QQQ. Otherwise "not supported", with the
  CI width as the minimum detectable effect.

    PYTHONPATH=. .venv/bin/python -W ignore research/extended_hours_2026-11-30/01_index_extended_hours_info.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from core.calendar import is_early_close  # noqa: E402
from signals.market_regime import intraday_state as I  # noqa: E402

CACHE = REPO / "Data/research/extended_hours/bars_5m_ext"
OUT = Path(__file__).resolve().parent / "out"
SEED = 20261130
BOOT = 1000
EXT = ["pm_gap", "pm_range_atr", "pm_vol_ratio", "pm_drift", "ah_ret", "ah_vol_ratio"]


def fetch(sym: str) -> pd.DataFrame:
    path = CACHE / f"{sym}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from dotenv import load_dotenv
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import Adjustment, DataFeed

    load_dotenv(REPO / ".env")
    key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_KEY")
    sec = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET")
    client = StockHistoricalDataClient(key, sec)
    parts = []
    for year in range(2016, 2027):
        s, e = pd.Timestamp(f"{year}-01-01", tz="UTC"), min(pd.Timestamp(f"{year + 1}-01-01", tz="UTC"), pd.Timestamp("2026-11-26", tz="UTC"))
        r = client.get_stock_bars(StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                                                   start=s, end=e, feed=DataFeed.SIP, adjustment=Adjustment.ALL)).df
        parts.append(r.reset_index())
        print(sym, year, len(r), flush=True)
    d = pd.concat(parts, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path)
    (CACHE / f"{sym}_manifest.json").write_text(json.dumps({"fetched_at_utc": pd.Timestamp.now("UTC").isoformat(),
                                                             "source": "alpaca SIP 5Min adjustment=all, 04:00-20:00 ET", "rows": len(d)}))
    return d


def extended_features(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    et = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York")
    d["session"] = et.dt.normalize().dt.tz_localize(None)
    d["m"] = et.dt.hour * 60 + et.dt.minute
    rth = d[(d["m"] >= 570) & (d["m"] < 960)]
    pre = d[(d["m"] >= 240) & (d["m"] + 5 <= 570)]
    post = d[(d["m"] >= 960) & (d["m"] < 1200)]
    day = rth.groupby("session").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"))
    prev_c = day["c"].shift(1)
    tr = pd.concat([day["h"] - day["l"], (day["h"] - prev_c).abs(), (day["l"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean().shift(1)
    pm = pre.groupby("session").agg(pm_last=("close", "last"), pm_h=("high", "max"), pm_l=("low", "min"), pm_v=("volume", "sum"))
    pm_8 = pre[pre["m"] >= 480].groupby("session")["open"].first().rename("pm_8")
    ah = post.groupby("session").agg(ah_last=("close", "last"), ah_v=("volume", "sum"))
    f = day.join(pm).join(pm_8).join(ah)
    f["prev_c"] = prev_c
    f["atr20"] = atr
    f["pm_gap"] = np.log(f["pm_last"] / f["prev_c"])
    f["pm_range_atr"] = (f["pm_h"] - f["pm_l"]) / f["atr20"]
    f["pm_vol_ratio"] = np.log(f["pm_v"] / f["pm_v"].rolling(20, min_periods=20).mean().shift(1))
    f["pm_drift"] = np.log(f["pm_last"] / f["pm_8"])
    f["ah_ret"] = np.log(f["ah_last"] / f["c"]).shift(1)          # previous evening
    ahv = np.log(f["ah_v"] / f["ah_v"].rolling(20, min_periods=20).mean().shift(1))
    f["ah_vol_ratio"] = ahv.shift(1)
    f["d_log_rv20"] = np.log(np.log(f["c"]).diff().rolling(20, min_periods=20).std().shift(1))
    first_hour = rth[rth["m"] == 625].groupby("session")["close"].last()   # 10:25 bar closes 10:30
    f["y_up"] = (f["c"] > f["o"]).astype(float)
    f["y_up_1h"] = (first_hour.reindex(f.index) > f["o"]).astype(float).where(first_hour.reindex(f.index).notna())
    f["half_day"] = [is_early_close(s.date()) for s in f.index]
    return f


def walk_forward(df: pd.DataFrame, cols: list[str], target: str, kind: str) -> np.ndarray:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.preprocessing import StandardScaler

    years = df["year"].to_numpy()
    X, y = df[cols].to_numpy(float), df[target].to_numpy(float)
    pred = np.full(len(df), np.nan)
    for yr in range(2018, int(years.max()) + 1):
        te, tr = years == yr, years < yr
        if te.sum() == 0:
            continue
        sc = StandardScaler().fit(X[tr])
        if kind == "logit":
            m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            pred[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        else:
            m = LinearRegression().fit(sc.transform(X[tr]), y[tr])
            pred[te] = m.predict(sc.transform(X[te]))
    return pred


def loss(y, p, kind):
    if kind == "logit":
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (y - p) ** 2


def boot(diff: np.ndarray, sess: np.ndarray, rng) -> list[float]:
    codes, uniq = pd.factorize(sess)
    s, c = np.bincount(codes, weights=diff), np.bincount(codes)
    out = np.array([s[p].sum() / c[p].sum() for p in (rng.integers(0, len(s), len(s)) for _ in range(BOOT))])
    return [float(diff.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def evaluate(df: pd.DataFrame, base: list[str], aug: list[str], target: str, kind: str, rng, scale: float) -> dict:
    df = df.dropna(subset=list(dict.fromkeys(base + aug + [target]))).reset_index(drop=True)
    pb, pa = walk_forward(df, base, target, kind), walk_forward(df, aug, target, kind)
    y = df[target].to_numpy(float)
    lb, la = loss(y, pb, kind), loss(y, pa, kind)
    res = {"rows": int(len(df))}
    for label, m in (("pooled_2018_2025", (df["year"] >= 2018) & (df["year"] <= 2025)), ("holdout_2026", df["year"] == 2026)):
        m = m.to_numpy() & np.isfinite(pb) & np.isfinite(pa)
        g = boot((lb[m] - la[m]) * scale, df["session"].to_numpy()[m], rng)
        res[label] = {"rows": int(m.sum()), "gain": g, "base_loss": float(lb[m].mean() * scale), "relative_gain": float(g[0] / (lb[m].mean() * scale))}
    res["by_year_gain"] = {int(yr): float(((lb - la) * scale)[(df["year"] == yr).to_numpy() & np.isfinite(pa)].mean())
                           for yr in range(2018, 2027) if ((df["year"] == yr) & np.isfinite(pa)).any()}
    return res


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = {}
    vixy = I.normalize_bars(pd.read_parquet(I.TRAIN_BARS[I.VOL_PROXY]))
    for sym in ("SPY", "QQQ"):
        raw = fetch(sym)
        ext = extended_features(raw)
        ext = ext[~ext["half_day"]]
        cov = ext[EXT].notna().mean().round(3).to_dict()
        # Q1: rest-of-day range at 10:00, base = production intraday-state features
        st = I.session_states(sym, I.normalize_bars(raw), vixy, fomc_days=I.fomc_statement_days(), clocks=[600],
                              with_targets=True, require_full_session=True)
        q1 = st.merge(ext[EXT].reset_index().rename(columns={"index": "session"}), on="session", how="left")
        q1["year"] = q1["session"].dt.year
        base1 = list(I.MODEL_FEATURES)
        r1 = evaluate(q1, base1, base1 + EXT, "y_range", "ols", rng, 1.0)
        # Q2: direction from the open
        q2 = ext.reset_index().rename(columns={"index": "session"})
        q2["year"] = q2["session"].dt.year
        base2 = ["pm_gap"]
        aug2 = ["pm_gap", "pm_range_atr", "pm_vol_ratio", "pm_drift", "ah_ret", "ah_vol_ratio", "d_log_rv20"]
        r2 = evaluate(q2, base2, aug2, "y_up", "logit", rng, 1000.0)
        r2b = evaluate(q2, base2, aug2, "y_up_1h", "logit", rng, 1000.0)
        # descriptive: does the gap itself predict the session? (sign rule, all years)
        g = q2.dropna(subset=["pm_gap", "y_up"])
        res[sym] = {"coverage": cov, "sessions": int(ext.shape[0]),
                    "Q1_range_10am_MSE": r1, "Q2_session_up_millinats": r2, "Q2b_first_hour_up_millinats": r2b,
                    "desc_gap_up_then_session_up": float(g.loc[g["pm_gap"] > 0, "y_up"].mean()),
                    "desc_gap_down_then_session_up": float(g.loc[g["pm_gap"] < 0, "y_up"].mean()),
                    "desc_corr_ah_ret_vs_pm_gap": float(q2[["ah_ret", "pm_gap"]].corr().iloc[0, 1])}
        print(sym, json.dumps(res[sym], indent=1, default=str), flush=True)
    res["HELPS"] = {q: bool(all(res[s][q]["pooled_2018_2025"]["gain"][1] > 0 for s in ("SPY", "QQQ")))
                    for q in ("Q1_range_10am_MSE", "Q2_session_up_millinats", "Q2b_first_hour_up_millinats")}
    (OUT / "01_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res["HELPS"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
