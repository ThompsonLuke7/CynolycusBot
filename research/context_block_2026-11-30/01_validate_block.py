"""Validate context-block@1 before any module uses it (research/retraining_plan_2026-11-30.md).

1. Coverage: the share of each module's decision rows that get a block row (as-of join, the
   previous session for a 10:00 ET decision), per feature, inside the module's training window.
2. Leak screen: the daily cross-sectional rank IC of each stock feature against the NEXT session's
   open->close return, as modules will see it (row t joined to a decision on t+1), next to a deliberately
   leaky control (row t+1 against the same session's return). Market features: the time-series
   correlation with SPY's open->close, same two ways. A lagged |IC| near the control's would be a leak.
3. Distributions: quantiles per feature (sanity, not selection).

    PYTHONPATH=. .venv/bin/python research/context_block_2026-11-30/01_validate_block.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from signals.group_state import feature_block as FB
from signals.group_state.state import load_bars

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "out"
TAG = "context_block_v1"
WINDOWS = {   # training windows (retraining plan / matrix files); validation ends 2026-05-14
    "spy_daytrader": ("2022-04-01", "2026-03-31"),
    "swing_30m": ("2021-02-02", "2026-05-14"),
    "momentum_htf_stage2": ("2020-01-01", "2026-05-14"),
    "meta_ranker": ("2022-11-14", "2026-05-14"),
}
NY = "America/New_York"


def decisions_at_10(df: pd.DataFrame, date_col: str) -> pd.Series:
    d = pd.DatetimeIndex(pd.to_datetime(df[date_col]).dt.normalize()).tz_localize(None)
    return pd.Series((d + pd.Timedelta(hours=10)).tz_localize(NY), index=df.index)


def coverage(rows: pd.DataFrame, stock: pd.DataFrame, market: pd.DataFrame) -> dict:
    j = FB.join_market_block(FB.join_stock_block(rows, stock), market)
    return {"rows": int(len(j)),
            "has_block_row": round(float(j["ctx_block_session"].notna().mean()), 4),
            "non_null": {c: round(float(j[c].notna().mean()), 4) for c in FB.STOCK_FEATURES + FB.MARKET_FEATURES}}


def next_session_returns(stock: pd.DataFrame) -> pd.DataFrame:
    """open->close of every (sec_id, session) in the block, from the same research bars."""
    frames = []
    for sid in stock["sec_id"].unique():
        p = FB.BARS / f"{sid}.parquet"
        if not p.exists():
            continue
        b = load_bars(p, start="2019-05-01")
        frames.append(pd.DataFrame({"sec_id": sid, "session": b.index, "oc": b["close"] / b["open"] - 1.0}))
    r = pd.concat(frames, ignore_index=True)
    return r[np.isfinite(r["oc"]) & (r["oc"].abs() < 0.5)]


def daily_rank_ic(df: pd.DataFrame, feat: str, ret: str) -> float:
    d = df[["session", feat, ret]].dropna()
    d = d[d.groupby("session")[feat].transform("size") >= 50]
    if d.empty:
        return float("nan")
    rf = d.groupby("session")[feat].rank()
    rr = d.groupby("session")[ret].rank()
    ics = pd.DataFrame({"s": d["session"], "a": rf, "b": rr}).groupby("s").apply(
        lambda g: g["a"].corr(g["b"]) if g["a"].nunique() > 1 else np.nan, include_groups=False)
    return float(ics.mean())


def main() -> int:
    stock = pd.read_parquet(FB.OUT / f"{TAG}_stock.parquet")
    market = pd.read_parquet(FB.OUT / f"{TAG}_market.parquet")
    res = {"stock_rows": len(stock), "market_rows": len(market),
           "sessions": [str(stock["session"].min().date()), str(stock["session"].max().date())]}

    # 1. coverage on each module's own decision rows
    cov = {}
    ctx30 = pd.read_parquet(REPO / "strategies/multi_ticker_swing/data/training_export/daily_context_features.parquet",
                            columns=["ticker", "date"])
    lo, hi = WINDOWS["swing_30m"]
    ctx30 = ctx30[(ctx30["date"] >= lo) & (ctx30["date"] <= hi)]
    cov["swing_30m"] = coverage(pd.DataFrame({"ticker": ctx30["ticker"].to_numpy(),
                                              "timestamp": decisions_at_10(ctx30, "date").to_numpy()}), stock, market)
    meta = pd.read_parquet(REPO / "signals/meta_context/meta_ranker/meta_ranker_matrix_research.parquet",
                           columns=["ticker", "date"])
    meta = meta.reset_index() if "ticker" not in meta.columns else meta      # stored as the index
    lo, hi = WINDOWS["meta_ranker"]
    meta = meta[(meta["date"] >= lo) & (meta["date"] <= hi)].drop_duplicates(["ticker", "date"])
    cov["meta_ranker"] = coverage(pd.DataFrame({"ticker": meta["ticker"].to_numpy(),
                                                "timestamp": decisions_at_10(meta, "date").to_numpy()}), stock, market)
    for mod in ("spy_daytrader", "momentum_htf_stage2"):
        lo, hi = WINDOWS[mod]
        m = market[(market["session"] >= lo) & (market["session"] <= hi)]
        s = stock[(stock["session"] >= lo) & (stock["session"] <= hi)]
        cov[mod] = {"market_non_null": {c: round(float(m[c].notna().mean()), 4) for c in FB.MARKET_FEATURES}}
        if mod != "spy_daytrader":
            cov[mod]["stock_non_null_all_pit_rows"] = {c: round(float(s[c].notna().mean()), 4) for c in FB.STOCK_FEATURES}
    res["coverage"] = cov

    # 2. leak screen
    r = next_session_returns(stock)
    sessions = pd.DatetimeIndex(sorted(market["session"].unique()))
    nxt = pd.Series(sessions[1:], index=sessions[:-1])
    s = stock[["sec_id", "session", *FB.STOCK_FEATURES]].copy()
    lag = s.assign(session=s["session"].map(nxt)).dropna(subset=["session"]).merge(r, on=["sec_id", "session"])
    same = s.merge(r, on=["sec_id", "session"])
    res["leak_screen_stock_rank_ic"] = {
        c: {"as_joined_next_session": round(daily_rank_ic(lag, c, "oc"), 4),
            "leaky_same_session_control": round(daily_rank_ic(same, c, "oc"), 4)}
        for c in FB.STOCK_FEATURES}
    spy = load_bars(FB.BARS / "SPY.parquet", start="2019-05-01")
    spy_oc = (spy["close"] / spy["open"] - 1.0).rename("oc")
    mk = market.set_index("session")
    res["leak_screen_market_corr"] = {
        c: {"as_joined_next_session": round(float(mk[c].shift(1).corr(spy_oc.reindex(mk.index))), 4),
            "leaky_same_session_control": round(float(mk[c].corr(spy_oc.reindex(mk.index))), 4)}
        for c in FB.MARKET_FEATURES}

    # 3. distributions
    q = [0.01, 0.25, 0.5, 0.75, 0.99]
    res["quantiles"] = {c: [round(float(x), 4) for x in stock[c].quantile(q)] for c in FB.STOCK_FEATURES} \
        | {c: [round(float(x), 4) for x in market[c].quantile(q)] for c in FB.MARKET_FEATURES}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "01_validate_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
