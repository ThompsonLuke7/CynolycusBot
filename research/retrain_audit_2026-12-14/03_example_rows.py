"""One real training row per unit on 2025-06-13 (Israel strikes Iran overnight), for the audit's feature examples.

Reads the retrain kit bundles exactly as the notebook trains on them. Prints a readable subset of each row
(every feature block represented); the full rows go to outputs/example_row_<unit>.csv. Read-only.
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "Data/retrain_kit/cynolycus_retrain/bundles"
OUT = Path(__file__).parent / "outputs"
DAY = "2025-06-13"


def one(path: Path, ts_et: str, ticker_col: str | None, ticker: str | None) -> pd.Series:
    t = pd.Timestamp(f"{DAY} {ts_et}", tz="America/New_York").tz_convert("UTC")
    tab = pq.read_table(path, filters=[("timestamp", "=", t)] + ([(ticker_col, "=", ticker)] if ticker else []))
    df = tab.to_pandas()
    if df.empty:
        raise SystemExit(f"no row {DAY} {ts_et} {ticker} in {path.name}")
    return df.iloc[0]


def show(name: str, row: pd.Series, cols: list[str]) -> None:
    row.to_frame("value").to_csv(OUT / f"example_row_{name}.csv")
    print(f"\n== {name}")
    for c in cols:
        v = row.get(c)
        print(f"  {c:34s} {v if not isinstance(v, float) else round(v, 4)}")


# SPY: the 10-minute bar ending 10:00 ET is stamped by its start (09:50); phase 0 file
spy = one(KIT / "spy_daytrader/spy_grid_phase0.parquet", "09:50", None, None)
show("spy_daytrader", spy, ["timestamp", "decision_time", "ret_2", "ret_16", "rv_20", "vwap_dist_pct", "vol_z_20",
                            "minutes_from_open", "RSI_14" if "RSI_14" in spy else "rsilg_gamma", "dist_to_pdl",
                            "ret_16__1h", "ADX_14__4h", "ema_50_ratio__1d", "close_z_50__1d", "vix_z_20", "vix_ret_4",
                            "vix_z_20__1d", "CDL_ENGULFING", "ctx_mkt_regime_votes", "ctx_mkt_breadth20",
                            "long_swing_label", "short_swing_label", "px_fill", "px_exit_h40"])
# momentum / HTF: NVDA at the 16:00 decision
m = one(KIT / "momentum_htf_1h/matrix_2025.parquet", "16:00", "symbol", "NVDA")
show("momentum_htf_1h", m, ["timestamp", "symbol", "adv_rank", "ret_5", "ret_20", "rs_spy_20", "ema_dist_50", "adx_14",
                            "atr_pct_14", "rvol_20", "dist_to_52w_high_atr", "base_range_60_atr", "beta_spy_60",
                            "regime_vix_z", "daily_trend_state", "weekly_ret_4", "xsec_ret_20_rank", "h_ret_open_atr",
                            "h_range_pos", "ctx_stk_rel_vs_sma50", "ctx_sec_breadth20", "ctx_mkt_regime_votes",
                            "y_L2_20", "fret_20", "y_PIV", "fret_10"])
# Meta: the same NVDA 16:00 row with its day-level inputs (stack ranks join in the notebook)
me = one(KIT / "meta_ranker/meta_2025.parquet", "16:00", "symbol", "NVDA")
show("meta_ranker", me, ["timestamp", "symbol", "adv_rank", "daily_atr_pct", "beta_spy_60", "is_pre_earnings_3d",
                         "days_to_high_impact_macro", "treasury_spread_2s10s", "risk_appetite_z", "credit_risk_z",
                         "liquidity_stress_z", "breadth_z", "sector_dispersion_z", "spy_rv20_z", "y_L2_20", "y_L1_20",
                         "fret_20"])
# 30m swing: NVDA, the bar starting 10:30 (decision at 11:00)
files = sorted((KIT / "swing_30m").glob("swing_2025_*.parquet"))
s = None
for f in files:
    try:
        s = one(f, "10:30", "ticker", "NVDA")
        break
    except SystemExit:
        continue
show("swing_30m", s, ["timestamp", "ticker", "ret_1", "ret_16", "rsi_14", "adx_14", "dist_to_vwap", "dist_to_pdl",
                      "gap_pct", "volume_rel_20", "spy_ret_4", "uso_ret_4", "gld_ret_4", "rel_str_spy_16",
                      "daily_trend_state", "distance_to_gap_below", "gap_fill_rate_60d", "sector_id",
                      "session_frac", "ctx_mkt_regime_votes", "y_long", "y_short", "ret_long"])
