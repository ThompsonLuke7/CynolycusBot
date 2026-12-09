"""Feasibility check: does Level-1 equity order flow (from historical SIP trades + NBBO quotes)
(a) track contemporaneous SPY price changes (data-validity check), and (b) predict forward
mid-quote returns at 1/5/10/30 minutes, including beyond the candle's own past return?

Data: Alpaca historical stock trades/quotes, feed=sip (free plan serves SIP older than 15 min).
Universe: SPY only. Sessions: 10 mid-month Wednesdays of 2025 (training-era, outside every sealed
test window). Regular session 09:30-16:00 ET only.

Feature definitions (each feature for minute k uses only events with timestamp in
[open + k min, open + (k+1) min) and is available at open + (k+1) min):
  ofi      Cont-Kukanov-Stoikov order-flow imbalance on NBBO updates, summed over the minute.
  sv       Lee-Ready signed trade volume: trade vs the last NBBO strictly before it (above mid = buy,
           below = sell, at mid = tick rule). Allow-listed sale conditions only (see TRADE_KEEP).
  iso_sv   sv restricted to intermarket-sweep trades (condition 'F').
  qi       (bid_size - ask_size) / (bid_size + ask_size) of the last NBBO in the minute.
  ret_past_h  log(mid_end[k] / mid_end[k-h]), the candle baseline.
Targets: fwd_h = log(mid_end[k+h] / mid_end[k]); fwd_skip10 = log(mid_end[k+11] / mid_end[k+1])
(one-minute execution delay). Mid-quote returns avoid bid-ask bounce.

Rules/assumptions documented here: quotes with bid<=0, ask<=0, crossed (ask<bid) or spread >1% of mid
are dropped; locked quotes kept. No fills, costs or positions are simulated - this measures
association only. Raw ticks are cached to --cache (re-fetchable; not a project dataset).

Usage: .venv/bin/python research/order_flow_2026-12-02/01_l1_flow_feasibility.py --cache <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.API.Alpaca_API.core.config import AlpacaConfig  # noqa: E402

ET = ZoneInfo("America/New_York")
BASE = "https://data.alpaca.markets/v2/stocks"
SESSIONS = [date(2025, m, d) for m, d in
            [(1, 15), (2, 12), (3, 12), (4, 16), (5, 14), (6, 11), (7, 16), (8, 13), (9, 10), (10, 15)]]
# CTA/UTP regular-way, sweep, odd-lot, automatic-execution codes. Everything else (average price,
# derivatively priced, contingent, out-of-sequence, official open/close, form-T...) is dropped.
TRADE_KEEP = {" ", "@", "F", "I", "E"}
HORIZONS = (1, 5, 10, 30)
MIN_INTERVAL_S = 0.6  # <=100 requests/min, leaves headroom under the 200/min account limit


class Fetcher:
    def __init__(self) -> None:
        cfg = AlpacaConfig.from_env(str(ROOT / ".env"))
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": cfg.key_id, "APCA-API-SECRET-KEY": cfg.secret_key})
        self.last = 0.0
        self.requests = 0

    def rows(self, sym: str, kind: str, start: datetime, end: datetime) -> list[dict]:
        out, tok = [], None
        while True:
            params = {"start": start.isoformat(), "end": end.isoformat(), "feed": "sip", "limit": 10000}
            if tok:
                params["page_token"] = tok
            for attempt in range(6):
                wait = MIN_INTERVAL_S - (time.time() - self.last)
                if wait > 0:
                    time.sleep(wait)
                self.last = time.time()
                r = self.s.get(f"{BASE}/{sym}/{kind}", params=params, timeout=60)
                self.requests += 1
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            else:
                raise RuntimeError(f"rate-limited repeatedly on {sym} {kind}")
            j = r.json()
            out.extend(j.get(kind) or [])
            tok = j.get("next_page_token")
            if not tok:
                return out


def load_day(f: Fetcher, sym: str, d: date, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    qp, tp = cache / f"{sym}_{d}_quotes.parquet", cache / f"{sym}_{d}_trades.parquet"
    if qp.exists() and tp.exists():
        return pd.read_parquet(qp), pd.read_parquet(tp)
    start = datetime.combine(d, dtime(9, 30), ET)
    end = datetime.combine(d, dtime(16, 0), ET)
    q = pd.DataFrame(f.rows(sym, "quotes", start, end))
    t = pd.DataFrame(f.rows(sym, "trades", start, end))
    q = pd.DataFrame({
        "t": pd.to_datetime(q["t"], utc=True, format="ISO8601"),
        "bp": q["bp"].astype(float), "bs": q["bs"].astype(float),
        "ap": q["ap"].astype(float), "as": q["as"].astype(float),
    })
    t = pd.DataFrame({
        "t": pd.to_datetime(t["t"], utc=True, format="ISO8601"),
        "p": t["p"].astype(float), "s": t["s"].astype(float),
        "c": t["c"].apply(lambda c: "".join(c) if isinstance(c, list) else str(c or "")),
    })
    cache.mkdir(parents=True, exist_ok=True)
    q.to_parquet(qp, index=False)
    t.to_parquet(tp, index=False)
    return q, t


def minute_features(q: pd.DataFrame, t: pd.DataFrame, d: date) -> tuple[pd.DataFrame, dict]:
    open_ns = pd.Timestamp(datetime.combine(d, dtime(9, 30), ET)).tz_convert("UTC").value
    n_min = 390
    raw_q, raw_t = len(q), len(t)

    mid_all = (q["bp"] + q["ap"]) / 2
    ok = (q["bp"] > 0) & (q["ap"] > 0) & (q["ap"] >= q["bp"]) & ((q["ap"] - q["bp"]) < 0.01 * mid_all)
    q = q.loc[ok].sort_values("t", kind="stable").reset_index(drop=True)
    qt = q["t"].astype("int64").to_numpy()
    bp, bs, ap, as_ = (q[c].to_numpy() for c in ("bp", "bs", "ap", "as"))
    mid = (bp + ap) / 2

    # Cont-Kukanov-Stoikov OFI per NBBO update.
    e = np.zeros(len(q))
    e[1:] = ((bp[1:] >= bp[:-1]) * bs[1:] - (bp[1:] <= bp[:-1]) * bs[:-1]
             - (ap[1:] <= ap[:-1]) * as_[1:] + (ap[1:] >= ap[:-1]) * as_[:-1])
    qmin = (qt - open_ns) // 60_000_000_000
    qin = (qmin >= 0) & (qmin < n_min)
    ofi = np.bincount(qmin[qin], weights=e[qin], minlength=n_min)

    # Last NBBO strictly before each minute end -> mid_end, qi, spread.
    ends = open_ns + (np.arange(n_min) + 1) * 60_000_000_000
    idx_end = np.searchsorted(qt, ends, side="left") - 1
    valid_end = idx_end >= 0
    ie = np.where(valid_end, idx_end, 0)
    mid_end = np.where(valid_end, mid[ie], np.nan)
    qi = np.where(valid_end, (bs[ie] - as_[ie]) / np.maximum(bs[ie] + as_[ie], 1e-9), np.nan)
    spread = np.where(valid_end, ap[ie] - bp[ie], np.nan)

    # Lee-Ready signing.
    keep = t["c"].apply(lambda c: set(c) <= TRADE_KEEP)
    t = t.loc[keep].sort_values("t", kind="stable").reset_index(drop=True)
    tt = t["t"].astype("int64").to_numpy()
    p, s = t["p"].to_numpy(), t["s"].to_numpy()
    iq = np.searchsorted(qt, tt, side="left") - 1
    has_q = iq >= 0
    m_at = np.where(has_q, mid[np.maximum(iq, 0)], np.nan)
    sign = np.sign(p - m_at)
    dp = np.diff(p, prepend=np.nan)
    tick = pd.Series(np.sign(dp)).replace(0, np.nan).ffill().fillna(0).to_numpy()
    at_mid_or_missing = (sign == 0) | ~np.isfinite(sign)
    sign = np.where(at_mid_or_missing, tick, sign)
    tmin = (tt - open_ns) // 60_000_000_000
    tin = (tmin >= 0) & (tmin < n_min)
    sv = np.bincount(tmin[tin], weights=(sign * s)[tin], minlength=n_min)
    vol = np.bincount(tmin[tin], weights=s[tin], minlength=n_min)
    is_iso = t["c"].str.contains("F", regex=False).to_numpy()
    iso_sv = np.bincount(tmin[tin], weights=(sign * s * is_iso)[tin], minlength=n_min)

    df = pd.DataFrame({"session": str(d), "minute": np.arange(n_min), "ofi_1": ofi, "sv_1": sv,
                       "iso_sv_1": iso_sv, "vol_1": vol, "qi": qi, "spread": spread, "mid_end": mid_end})
    lm = np.log(df["mid_end"])
    df["ret_1"] = lm.diff()
    for h in (5, 10):
        df[f"ofi_{h}"] = df["ofi_1"].rolling(h, min_periods=h).sum()
        df[f"sv_{h}"] = df["sv_1"].rolling(h, min_periods=h).sum()
        df[f"iso_sv_{h}"] = df["iso_sv_1"].rolling(h, min_periods=h).sum()
        df[f"ret_past_{h}"] = lm - lm.shift(h)
    for h in HORIZONS:
        df[f"fwd_{h}"] = lm.shift(-h) - lm
    df["fwd_skip10"] = lm.shift(-11) - lm.shift(-1)
    # Causal scale for economic buckets: trailing 60-min std of 1-min OFI, known before minute k.
    sd = df["ofi_1"].rolling(60, min_periods=30).std().shift(1)
    df["ofi_10_z"] = df["ofi_10"] / (sd * np.sqrt(10))
    meta = {"session": str(d), "quotes_raw": raw_q, "quotes_kept": int(len(q)), "trades_raw": raw_t,
            "trades_kept": int(len(t)), "trade_vol_kept": float(s.sum()),
            "iso_vol_share": float((s * is_iso).sum() / max(s.sum(), 1)),
            "tick_rule_share": float(at_mid_or_missing.mean()),
            "median_spread_c": float(np.nanmedian(spread) * 100), "minutes_no_quote": int((~valid_end).sum())}
    return df, meta


def spearman_by_day(df: pd.DataFrame, x: str, y: str) -> dict:
    rs = []
    for _, g in df.groupby("session"):
        g = g[[x, y]].dropna()
        if len(g) > 30:
            rs.append(stats.spearmanr(g[x], g[y]).statistic)
    rs = np.array(rs)
    se = rs.std(ddof=1) / np.sqrt(len(rs))
    return {"x": x, "y": y, "mean_rho": rs.mean(), "t_days": rs.mean() / se if se > 0 else np.nan,
            "days_pos": int((rs > 0).sum()), "n_days": len(rs),
            "mde_rho": stats.t.ppf(0.975, len(rs) - 1) * se}


def residual_on(df: pd.DataFrame, x: str, base: str) -> pd.Series:
    """Within-day rank residual of x on base (both ranked), to ask: flow beyond the candle?"""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("session"):
        g = g[[x, base]].dropna()
        rx, rb = g[x].rank(), g[base].rank()
        beta = np.polyfit(rb, rx, 1)
        out.loc[g.index] = rx - np.polyval(beta, rb)
    return out


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--cache", required=True, type=Path)
    ap_.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs")
    ap_.add_argument("--symbol", default="SPY")
    args = ap_.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    f = Fetcher()
    frames, metas = [], []
    for d in SESSIONS:
        t0 = time.time()
        q, t = load_day(f, args.symbol, d, args.cache)
        df, meta = minute_features(q, t, d)
        frames.append(df)
        metas.append(meta)
        print(f"{d}: quotes {meta['quotes_kept']:,} trades {meta['trades_kept']:,} "
              f"({time.time() - t0:.0f}s, {f.requests} req total)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(args.out / f"{args.symbol}_minute_flow.parquet", index=False)

    rows = []
    # (a) Data-validity: contemporaneous fit. Expect strongly positive if flow is measured right.
    for x, y in [("ofi_1", "ret_1"), ("sv_1", "ret_1"), ("iso_sv_1", "ret_1"), ("qi", "ret_1"),
                 ("ofi_10", "ret_past_10"), ("sv_10", "ret_past_10")]:
        rows.append({"block": "contemporaneous", **spearman_by_day(df, x, y)})
    # (b) Forward prediction.
    feats = ["ofi_1", "ofi_10", "sv_1", "sv_10", "iso_sv_10", "qi", "ret_past_10"]
    for y in [f"fwd_{h}" for h in HORIZONS] + ["fwd_skip10"]:
        for x in feats:
            rows.append({"block": "forward", **spearman_by_day(df, x, y)})
    # (c) Beyond the candle: flow residualised on the past 10-min return.
    for x in ("ofi_10", "sv_10", "iso_sv_10"):
        df[f"{x}_resid"] = residual_on(df, x, "ret_past_10")
        for y in ("fwd_1", "fwd_5", "fwd_10", "fwd_skip10"):
            rows.append({"block": "beyond_candle", **spearman_by_day(df, f"{x}_resid", y)})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / f"{args.symbol}_flow_spearman.csv", index=False)

    # (d) Economic size: forward 10-min mid return (bp) by causal OFI z-score decile, pooled.
    g = df.dropna(subset=["ofi_10_z", "fwd_10"]).copy()
    g["dec"] = pd.qcut(g["ofi_10_z"], 10, labels=False)
    econ = g.groupby("dec").agg(n=("fwd_10", "size"), fwd10_bp=("fwd_10", lambda v: 1e4 * v.mean()),
                                skip10_bp=("fwd_skip10", lambda v: 1e4 * v.mean()),
                                past10_bp=("ret_past_10", lambda v: 1e4 * v.mean()))
    econ.to_csv(args.out / f"{args.symbol}_ofi_decile_fwd.csv")
    pd.DataFrame(metas).to_csv(args.out / f"{args.symbol}_session_meta.csv", index=False)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(metas).to_string(index=False))
    print(res.round(3).to_string(index=False))
    print(econ.round(2).to_string())
    print(json.dumps({"requests": f.requests, "median_abs_fwd10_bp": float(1e4 * df["fwd_10"].abs().median()),
                      "median_half_spread_bp": float(1e4 * (df["spread"] / 2 / df["mid_end"]).median())}))


if __name__ == "__main__":
    main()
