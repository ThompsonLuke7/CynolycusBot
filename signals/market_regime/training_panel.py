"""Daily market-regime panel for TRAINING, 2016 on, so the regime features exist from each unit's first row.

Why (research/training_leak_audit_2026-12-10, "era markers"): the live panel
(``Data/shared/market_regime/daily_regime.parquet``) is built from the live 1d cache, which starts
2020-07-27. Its trailing-252 z-scores begin mid-2021, so Meta's 17 regime features and the context block's
7-vote count were missing before then. A tree can split on "missing = 2019-2021" and fit that era's base
rates. This panel runs the SAME formulas (``build_daily_regime``) on a longer, single-source history.

Inputs (raw, immutable once fetched; ``fetch`` writes them, ``build`` only reads):
  alpaca_sip_split/<SYM>.parquet  Alpaca SIP daily bars, adjustment=split, 2016-01-04 on (Alpaca serves
                                  nothing earlier). Split-only like the live cache: the live cache is
                                  not dividend-adjusted (HYG 85.07 live vs 61.23 adjusted, 2020-08-03),
                                  and an adjusted HYG/IEI ratio drifts differently from the one live
                                  computes. SIP volume: the live cache holds IEX volume (3-7% of SIP)
                                  until 2026Q2 and SIP after, so SIP is live's definition from now on.
  yahoo/<SYM>.parquet             Yahoo daily bars (auto_adjust=False: split-adjusted, not dividend-
                                  adjusted), used ONLY for sessions before Alpaca's first bar, as z-score
                                  warm-up (user 2026-12-14: 2015 is as far back as training needs).
                                  The splice is checked on the overlap first: closes and volumes must
                                  agree with SIP or the build stops.

Output: Data/research/market_regime_training/daily_regime_training.parquet (same columns as the live
panel) plus a manifest with the splice check and a parity table against the live panel.

    PYTHONPATH=. .venv/bin/python -m signals.market_regime.training_panel --fetch --build
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DAILY_REGIME_PATH, REQUIRED_REGIME_SYMBOLS
from .daily_regime import build_daily_regime
from .regime_vote import classify_frame
from .timeutil import atomic_write_parquet

logger = logging.getLogger("market_regime.training_panel")

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "Data/research/regime_bars"
ALPACA_DIR = RAW / "alpaca_sip_split"
YAHOO_DIR = RAW / "yahoo"
OUT_DIR = REPO / "Data/research/market_regime_training"
OUT = OUT_DIR / "daily_regime_training.parquet"
PANEL_VERSION = "regime-training-panel@1"

HISTORY_START = "2015-01-01"        # warm-up; the first full z-scores land in early 2016
ALPACA_START = "2016-01-01"
YAHOO_END = "2016-12-31"            # one year of overlap with SIP for the splice check
# splice check on the overlap (both are consolidated closes, split-adjusted only)
MAX_CLOSE_REL_DIFF = 0.002          # median |Yahoo/SIP - 1| of the close
VOLUME_RATIO_BAND = (0.8, 1.25)     # median Yahoo/SIP volume
PARITY_FROM = "2021-08-01"          # the live panel's z-scores are warm from here
# Distributions Alpaca's split adjustment does not handle (neither does the research cache). XLF paid out
# its real-estate holdings as XLRE shares, ex 2016-09-19: SIP shows a -18.3% "drop" (23.63 -> 19.31) that
# holders never lost. Left in, it inflates sector dispersion and breaks XLF's moving averages, and the
# trailing-252 z-scores carry that into 2017. The factor is Yahoo's (it adjusts for the event), measured
# on the sessions before the ex-date and checked to be constant there and 1 after it.
DISTRIBUTIONS: dict[str, list[str]] = {"XLF": ["2016-09-19"]}
MAX_FACTOR_SPREAD = 0.005           # cent rounding on a ~$20 close is ~0.05%; the event is 18.8%


# ---------------------------------------------------------------------------
# fetch (network; writes raw files)
# ---------------------------------------------------------------------------

def fetch_alpaca(symbols, start: str = ALPACA_START, end: str | None = None) -> dict[str, int]:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from core.API.Alpaca_API.core.config import AlpacaConfig

    cfg = AlpacaConfig.from_env()
    client = StockHistoricalDataClient(cfg.key_id, cfg.secret_key)
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    req = StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day,
                           start=pd.Timestamp(start, tz="UTC").to_pydatetime(), end=end_ts.to_pydatetime(),
                           feed=DataFeed.SIP, adjustment=Adjustment.SPLIT)
    df = client.get_stock_bars(req).df.reset_index()
    ALPACA_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for sym, g in df.groupby("symbol"):
        g = g.drop(columns="symbol").sort_values("timestamp").reset_index(drop=True)
        atomic_write_parquet(g, ALPACA_DIR / f"{sym}.parquet", index=False)
        out[sym] = len(g)
    missing = set(symbols) - set(out)
    if missing:
        raise RuntimeError(f"Alpaca returned no bars for {sorted(missing)}")
    return out


def fetch_yahoo(symbols, start: str = HISTORY_START, end: str = YAHOO_END) -> dict[str, int]:
    import yfinance as yf

    YAHOO_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for sym in symbols:
        d = yf.Ticker(sym).history(start=start, end=(pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                                   interval="1d", auto_adjust=False, timeout=30)
        if d.empty:
            logger.warning("Yahoo returned no rows for %s (it may not have existed yet)", sym)
            continue
        idx = d.index.tz_convert("America/New_York") if d.index.tz is not None else d.index
        d = d[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
        d.insert(0, "session", pd.DatetimeIndex(idx).tz_localize(None).normalize())
        atomic_write_parquet(d.reset_index(drop=True), YAHOO_DIR / f"{sym}.parquet", index=False)
        out[sym] = len(d)
    return out


# ---------------------------------------------------------------------------
# splice (pure)
# ---------------------------------------------------------------------------

def _session_frame(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    out = pd.DataFrame({"close": df["close"].to_numpy(float), "volume": df["volume"].to_numpy(float)},
                       index=pd.DatetimeIndex(ts).normalize())
    return out[~out.index.duplicated(keep="last")].sort_index()


def splice_check(sip: pd.DataFrame, yahoo: pd.DataFrame) -> dict:
    """Agreement of Yahoo with SIP on the sessions both have (session-indexed close/volume frames)."""
    both = sip.index.intersection(yahoo.index)
    if len(both) < 20:
        return {"overlap_sessions": int(len(both)), "ok": False, "reason": "overlap < 20 sessions"}
    c = (yahoo.loc[both, "close"] / sip.loc[both, "close"] - 1).abs()
    v = yahoo.loc[both, "volume"] / sip.loc[both, "volume"].replace(0, np.nan)
    r_s, r_y = np.log(sip["close"]).diff().loc[both], np.log(yahoo["close"]).diff().loc[both]
    res = {"overlap_sessions": int(len(both)), "close_rel_diff_median": float(c.median()),
           "close_rel_diff_max": float(c.max()), "volume_ratio_median": float(v.median()),
           "return_corr": float(r_s.corr(r_y))}
    res["ok"] = bool(res["close_rel_diff_median"] <= MAX_CLOSE_REL_DIFF
                     and VOLUME_RATIO_BAND[0] <= res["volume_ratio_median"] <= VOLUME_RATIO_BAND[1])
    return res


def distribution_factor(sip: pd.DataFrame, yahoo: pd.DataFrame, ex_date: str) -> float:
    """Yahoo/SIP close ratio before ``ex_date`` (the adjustment SIP lacks). Fails unless it is constant
    before the ex-date and ~1 after it, i.e. the two differ by exactly this one event."""
    ex = pd.Timestamp(ex_date)
    both = sip.index.intersection(yahoo.index)
    r = yahoo.loc[both, "close"] / sip.loc[both, "close"]
    pre, post = r[r.index < ex], r[r.index >= ex]
    if len(pre) < 20 or len(post) < 20:
        raise RuntimeError(f"distribution {ex_date}: overlap too short to measure ({len(pre)} / {len(post)})")
    f = float(pre.median())
    if (pre.max() - pre.min()) / f > MAX_FACTOR_SPREAD or abs(float(post.median()) - 1) > MAX_CLOSE_REL_DIFF:
        raise RuntimeError(f"distribution {ex_date}: Yahoo/SIP ratio not one clean step "
                           f"(pre {pre.min():.4f}..{pre.max():.4f}, post median {post.median():.4f})")
    return f


def adjust_distribution(sip: pd.DataFrame, ex_date: str, factor: float) -> pd.DataFrame:
    """Back-adjust sessions before ``ex_date`` like a split: close x factor, volume / factor."""
    out = sip.copy()
    pre = out.index < pd.Timestamp(ex_date)
    out.loc[pre, "close"] = out.loc[pre, "close"] * factor
    out.loc[pre, "volume"] = out.loc[pre, "volume"] / factor
    return out


def splice(sip: pd.DataFrame, yahoo: pd.DataFrame | None) -> pd.DataFrame:
    """SIP from its first session on; Yahoo only for sessions strictly before it (warm-up)."""
    if yahoo is None or yahoo.empty:
        return sip
    early = yahoo[yahoo.index < sip.index.min()]
    return pd.concat([early, sip]).sort_index()


def spliced_bars(symbols=REQUIRED_REGIME_SYMBOLS) -> tuple[dict[str, pd.DataFrame], dict]:
    bars, checks = {}, {}
    for sym in symbols:
        p = ALPACA_DIR / f"{sym}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run with --fetch")
        sip = _session_frame(pd.read_parquet(p), "timestamp")
        yp = YAHOO_DIR / f"{sym}.parquet"
        yahoo = _session_frame(pd.read_parquet(yp), "session") if yp.exists() else None
        chk = {"sip_first": str(sip.index.min().date()), "sip_last": str(sip.index.max().date())}
        for ex in DISTRIBUTIONS.get(sym, []):
            if yahoo is None:
                raise RuntimeError(f"{sym}: distribution {ex} needs the Yahoo bars to measure its factor")
            f = distribution_factor(sip, yahoo, ex)
            sip = adjust_distribution(sip, ex, f)
            chk.setdefault("distributions", {})[ex] = round(f, 6)
        if yahoo is not None and (yahoo.index < sip.index.min()).any():
            chk |= splice_check(sip, yahoo)
            if not chk["ok"]:
                raise RuntimeError(f"{sym}: Yahoo and SIP disagree on the overlap, not splicing: {chk}")
            chk["yahoo_first"] = str(yahoo.index.min().date())
            chk["warmup_sessions"] = int((yahoo.index < sip.index.min()).sum())
        bars[sym] = splice(sip, yahoo)
        checks[sym] = chk
    return bars, checks


def loader_from(bars: dict[str, pd.DataFrame]):
    """A ``load_1d``-shaped loader (UTC index at ET midnight) over the spliced frames."""
    def _load(ticker: str) -> pd.DataFrame:
        f = bars[ticker]
        idx = pd.DatetimeIndex(f.index).tz_localize("America/New_York").tz_convert("UTC")
        return pd.DataFrame({"close": f["close"].to_numpy(), "volume": f["volume"].to_numpy()}, index=idx)
    return _load


# ---------------------------------------------------------------------------
# parity with the live panel (on the sessions where the live z-scores are warm)
# ---------------------------------------------------------------------------

def parity_table(train: pd.DataFrame, live: pd.DataFrame, cols, start: str = PARITY_FROM) -> dict:
    a = train.assign(date=pd.to_datetime(train["date"])).set_index("date")
    b = live.assign(date=pd.to_datetime(live["date"])).set_index("date")
    both = a.index.intersection(b.index)
    both = both[both >= pd.Timestamp(start)]
    out = {"sessions": int(len(both)), "from": str(both.min().date()) if len(both) else None, "columns": {}}
    for c in cols:
        x, y = a.loc[both, c].astype(float), b.loc[both, c].astype(float)
        ok = x.notna() & y.notna()
        if ok.sum() < 20:
            out["columns"][c] = {"n": int(ok.sum())}
            continue
        sd = float(x[ok].std()) or np.nan
        out["columns"][c] = {"n": int(ok.sum()), "corr": round(float(x[ok].corr(y[ok])), 4),
                             "median_abs_diff_sd": round(float((x[ok] - y[ok]).abs().median() / sd), 4),
                             "p95_abs_diff_sd": round(float((x[ok] - y[ok]).abs().quantile(0.95) / sd), 4)}
    va = classify_frame(a.loc[both])["regime_vote_count"]
    vb = classify_frame(b.loc[both])["regime_vote_count"]
    ok = va.notna() & vb.notna()
    out["regime_votes"] = {"n": int(ok.sum()), "same_share": round(float((va[ok] == vb[ok]).mean()), 4),
                           "within_1_share": round(float(((va[ok] - vb[ok]).abs() <= 1).mean()), 4)}
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build(out: Path = OUT) -> dict:
    bars, checks = spliced_bars()
    panel = build_daily_regime(loader=loader_from(bars))
    panel = panel[panel["date"] >= pd.Timestamp(HISTORY_START)].reset_index(drop=True)
    atomic_write_parquet(panel, out, index=False)
    from signals.meta_context.build_meta_ranker_matrix import REGIME_PANEL_COLS

    live = pd.read_parquet(DAILY_REGIME_PATH) if DAILY_REGIME_PATH.exists() else None
    z_cols = [c for c in panel.columns if c.endswith("_z") or c.endswith("_raw") or c in ("credit_risk_ratio",)]
    first_valid = {c: (str(panel.loc[panel[c].first_valid_index(), "date"].date())
                       if panel[c].notna().any() else None) for c in z_cols}
    votes = classify_frame(panel.set_index("date"))["regime_vote_count"]
    manifest = {
        "version": PANEL_VERSION, "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(panel), "span": [str(panel["date"].min().date()), str(panel["date"].max().date())],
        "inputs": {"alpaca": str(ALPACA_DIR.relative_to(REPO)), "yahoo": str(YAHOO_DIR.relative_to(REPO)),
                   "alpaca_feed": "sip", "adjustment": "split", "yahoo_auto_adjust": False},
        "splice": checks, "first_valid": first_valid,
        "regime_votes_first_valid": str(votes.first_valid_index().date()) if votes.notna().any() else None,
        "parity_vs_live": parity_table(panel, live, [*REGIME_PANEL_COLS, "spy_trend_state", "qqq_fast_down",
                                                     "qqq_below_sma50"]) if live is not None else None,
    }
    (out.parent / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="fetch the raw Alpaca and Yahoo bars first")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.fetch:
        logger.info("alpaca: %s", fetch_alpaca(REQUIRED_REGIME_SYMBOLS))
        logger.info("yahoo: %s", fetch_yahoo(REQUIRED_REGIME_SYMBOLS))
    if args.build:
        m = build()
        print(json.dumps({k: m[k] for k in ("rows", "span", "regime_votes_first_valid", "first_valid")}, indent=1))
        print(json.dumps(m["parity_vs_live"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
