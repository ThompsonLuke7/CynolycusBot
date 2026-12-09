"""Experiment 13 (exploratory): does end-of-day options activity predict the next session(s)?

    .venv/bin/python research/fundamentals_2026-12-01/16_eod_options_flow.py > research/fundamentals_2026-12-01/16_results.txt

User (2026-12-04): "can we use options placed at EOD to also assist?" Literature: option volume carries information
about future stock prices (Pan & Poteshman 2006), but their strongest result used non-public data on buyer-initiated
OPENING trades; plain public volume is weaker. Our only broad source is the nightly chain capture
(Data/dealer_positioning/historical_snapshots, started 2026-07-02): per strike call/put volume and open interest after
the close. No buyer/seller side, no open/close flag.

Fixed before the run:
  Window   snapshot dates 2026-07-02 .. 2026-09-17 (bars end 2026-09-24; the Oct-Nov 2026 project test stays sealed).
           This window is after momentum/HTF's 2026-05-15 seal; this is a different signal, and nothing here feeds
           those modules' model selection.
  Rows     symbols in the "through_month" scope (expirations through the next monthly), captured after 16:00 ET on
           the snapshot date or before 09:30 ET the next session, with >= 1,000 contracts traded that day and daily bars.
  Signals  S1 put/call volume ratio  log((put_vol + 1) / (call_vol + 1))          expected sign: negative
           S2 call activity vs open interest  log((call_vol + 1) / (call_oi + 1)) - log((put_vol + 1) / (put_oi + 1))
                                                                                   expected sign: positive
           S3 total volume surge  log(total option volume / its own trailing 10-snapshot median)   two-sided
  Outcome  stock minus SPY from the NEXT session's open to its close (1d) and to the close 5 sessions later (5d).
  Stats    per-date Spearman IC, mean over dates; bootstrap over dates (1d) or 5-date blocks (5d); MDE = 2.8 x SE.
  Reading  exploratory: ~50 dates cannot certify anything. A result is "worth collecting more data for" if the sign
           matches and |t| >= 2; otherwise report the MDE as the smallest effect this window could have shown.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
SNAP = REPO / "Data" / "dealer_positioning" / "historical_snapshots"
BARS = REPO / "Data" / "research" / "bars_1d_sip_adj_pit"
FIRST, LAST = "20260702", "20260917"
SEED = 7


def load_bars(sid: str) -> pd.DataFrame | None:
    f = BARS / f"{sid}.parquet"
    if not f.exists():
        return None
    b = pd.read_parquet(f, columns=["timestamp", "open", "close"])
    b.index = pd.to_datetime(b["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    return b[~b.index.duplicated(keep="last")][["open", "close"]].where(lambda x: x > 0)


def boot(s: pd.Series, block: int) -> dict:
    s = s.dropna()
    rng = np.random.default_rng(SEED)
    blocks = [s.iloc[i:i + block].to_numpy() for i in range(0, len(s), block)]
    k = rng.integers(0, len(blocks), (2000, len(blocks)))
    sums = np.array([b.sum() for b in blocks]); cnts = np.array([len(b) for b in blocks])
    bt = sums[k].sum(1) / cnts[k].sum(1)
    se = bt.std()
    return {"mean": s.mean(), "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5), "t": s.mean() / se,
            "mde": 2.8 * se, "n": len(s)}


def main() -> None:
    days = sorted(p.name for p in SNAP.iterdir() if p.is_dir() and FIRST <= p.name <= LAST)
    frames, skipped = [], []
    for d in days:
        f = SNAP / d / "dealer_strike_ladder.parquet"
        need = {"symbol", "scope", "call_volume", "put_volume", "call_oi", "put_oi"}
        if not f.exists() or not need <= set(pq.read_schema(f).names) or pq.ParquetFile(f).metadata.num_rows == 0:
            skipped.append(d)
            continue
        x = pd.read_parquet(f, columns=sorted(need))
        x = x[x["scope"] == "through_month"]
        g = x.groupby("symbol").agg(call_vol=("call_volume", "sum"), put_vol=("put_volume", "sum"),
                                    call_oi=("call_oi", "sum"), put_oi=("put_oi", "sum")).reset_index()
        # capture time: the ladder files before ~2026-08 have no captured_at column; the level summary always does
        lv = pd.read_parquet(SNAP / d / "dealer_level_summary.parquet")
        tcol = "captured_at" if "captured_at" in lv.columns else "fetched_at"
        lv = lv[lv["scope"] == "through_month"].groupby("symbol")[tcol].first().rename("captured_at")
        g = g.merge(lv, on="symbol", how="left").assign(snapshot_date=pd.Timestamp(d))
        frames.append(g)
    print(f"snapshot folders in window: {len(days)}; skipped (missing or empty ladder file): {len(skipped)} {skipped}")
    s = pd.concat(frames, ignore_index=True)
    s["D"] = pd.to_datetime(s["snapshot_date"])
    cap = pd.to_datetime(s["captured_at"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    s["cap_ok"] = ((cap.dt.normalize() == s["D"]) & (cap.dt.hour >= 16)) | (
        (cap.dt.normalize() > s["D"]) & (cap.dt.normalize() <= s["D"] + pd.Timedelta(days=4))
        & ((cap.dt.hour * 60 + cap.dt.minute) < 570))
    print(f"snapshots {s['D'].nunique()} dates {s['D'].min().date()}..{s['D'].max().date()}, {s['symbol'].nunique()} "
          f"symbols; captured after the close: {s['cap_ok'].mean():.1%} of rows; capture hour ET (median) "
          f"{cap.dt.hour.median():.0f}")
    s = s[s["cap_ok"]].copy()
    s["tot"] = s["call_vol"] + s["put_vol"]
    s = s.sort_values(["symbol", "D"])
    s["tot_med10"] = s.groupby("symbol")["tot"].transform(lambda v: v.shift(1).rolling(10, min_periods=5).median())
    s = s[s["tot"] >= 1000].copy()
    s["S1_pc"] = np.log((s["put_vol"] + 1) / (s["call_vol"] + 1))
    s["S2_callact"] = np.log((s["call_vol"] + 1) / (s["call_oi"] + 1)) - np.log((s["put_vol"] + 1) / (s["put_oi"] + 1))
    s["S3_surge"] = np.log(s["tot"] / s["tot_med10"])

    spy = load_bars("SPY")
    cal = spy.index
    out = []
    for sym, g in s.groupby("symbol"):
        b = load_bars(sym)
        if b is None:
            continue
        b = b.reindex(cal)
        pos = cal.get_indexer(g["D"])
        ok = (pos >= 0) & (pos + 5 < len(cal))
        g, pos = g[ok], pos[ok]
        o1, c1, c5 = b["open"].to_numpy()[pos + 1], b["close"].to_numpy()[pos + 1], b["close"].to_numpy()[pos + 5]
        so1, sc1, sc5 = spy["open"].to_numpy()[pos + 1], spy["close"].to_numpy()[pos + 1], spy["close"].to_numpy()[pos + 5]
        out.append(g.assign(r1=(c1 / o1 - 1) - (sc1 / so1 - 1), r5=(c5 / o1 - 1) - (sc5 / so1 - 1)))
    r = pd.concat(out, ignore_index=True)
    print(f"rows with outcomes: {len(r):,}, {r['D'].nunique()} dates, median names/date {r.groupby('D').size().median():.0f}")
    for sig, exp in (("S1_pc", "-"), ("S2_callact", "+"), ("S3_surge", "?")):
        for tgt, blk in (("r1", 1), ("r5", 5)):
            d = r.dropna(subset=[sig, tgt])
            ic = d.groupby("D").apply(lambda g: g[sig].rank().corr(g[tgt].rank()) if len(g) >= 30 else np.nan,
                                      include_groups=False)
            st = boot(ic, blk)
            q = d.copy()
            q["b"] = q.groupby("D")[sig].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
            m = q.groupby(["D", "b"])[tgt].mean().unstack()
            spread = (m[4] - m[0]).mean()
            print(f"  {sig:<11} (expected {exp}) {tgt}: IC {st['mean']:+.3f} [{st['lo']:+.3f}, {st['hi']:+.3f}] t {st['t']:+.1f}"
                  f"  MDE {st['mde']:.3f}  n {st['n']}   top-bottom fifth {spread:+.2%}")


if __name__ == "__main__":
    main()
