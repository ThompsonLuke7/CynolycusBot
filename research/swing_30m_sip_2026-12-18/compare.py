"""IEX vs SIP 30m swing matrix: same pipeline, same universe file, only the bar feed differs.

Checks, on a fixed random sample of tickers (seed 0) plus whole-matrix row counts:
  1. Raw bars: how many bars each feed has, close agreement (bp), SIP/IEX volume ratio by year.
  2. Matrix rows: totals, rows by bar start time (09:30 bars must be present: checklist #47), label mix.
  3. Same (ticker, bar) rows: label agreement and per-feature rank correlation IEX vs SIP.
  4. First-bar blanks: features blank on the 09:30 bar but filled elsewhere (a daily-scope feature bug).

    PYTHONPATH=. .venv/bin/python research/swing_30m_sip_2026-12-18/compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from strategies.multi_ticker_swing.data.load_data import load_raw_30m

REPO = Path(__file__).resolve().parents[2]
IEX_M = REPO / "Data/research/swing_30m_wide_20261214/training_matrix.parquet"
SIP_M = REPO / "Data/research/swing_30m_sip_20261218/training_matrix.parquet"
IEX_RAW = REPO / "strategies/multi_ticker_swing/data/raw/30m"
SIP_RAW = REPO / "Data/research/bars_30m_sip_split"
UNIVERSE = REPO / "Data/research/swing_30m_wide_20261214/universe.csv"
OUT = Path(__file__).resolve().parent / "out"
N_TICKERS = 80
LABEL_COLS = ["target", "sample_weight", "soft_long_label", "soft_short_label", "p_long_state_gate",
              "p_short_state_gate"]


def raw_check(tickers: list[str]) -> dict:
    rows = []
    for t in tickers:
        a, b = IEX_RAW / f"{t}.parquet", SIP_RAW / f"{t}.parquet"
        if not (a.exists() and b.exists()):
            continue
        # the pipeline's own loader: some IEX files keep `timestamp` as a column (12-14 repair), not the index
        i = load_raw_30m(t, IEX_RAW)[["close", "volume"]]
        s = load_raw_30m(t, SIP_RAW)[["close", "volume"]]
        i, s = i[~i.index.duplicated(keep="last")], s[~s.index.duplicated(keep="last")]
        hi = min(i.index.max(), s.index.max())
        i, s = i[i.index <= hi], s[s.index <= hi]
        j = i.join(s, how="inner", lsuffix="_iex", rsuffix="_sip")
        rows.append({"ticker": t, "bars_iex": len(i), "bars_sip": len(s), "both": len(j),
                     "close_bp_med": float((j["close_iex"] / j["close_sip"] - 1).abs().median() * 1e4),
                     "close_bp_p95": float((j["close_iex"] / j["close_sip"] - 1).abs().quantile(0.95) * 1e4),
                     "vol_ratio_med": float((j["volume_sip"] / j["volume_iex"].replace(0, np.nan)).median()),
                     "year_vol_ratio": {int(y): float(g["volume_sip"].sum() / max(g["volume_iex"].sum(), 1))
                                        for y, g in j.groupby(j.index.year)}})
    r = pd.DataFrame(rows)
    years = sorted({y for d in r["year_vol_ratio"] for y in d})
    return {"tickers": int(len(r)),
            "bars_iex_total": int(r["bars_iex"].sum()), "bars_sip_total": int(r["bars_sip"].sum()),
            "share_sip_bars_missing_in_iex": float(1 - r["both"].sum() / r["bars_sip"].sum()),
            "worst_iex_coverage": r.assign(cov=r["both"] / r["bars_sip"]).nsmallest(5, "cov")[
                ["ticker", "bars_iex", "bars_sip", "cov"]].round(3).to_dict("records"),
            "close_bp_median_of_tickers": float(r["close_bp_med"].median()),
            "close_bp_p95_median_of_tickers": float(r["close_bp_p95"].median()),
            "sip_over_iex_volume_median_bar": float(r["vol_ratio_med"].median()),
            "sip_over_iex_volume_by_year_median": {y: float(np.nanmedian([d.get(y, np.nan) for d in r["year_vol_ratio"]]))
                                                   for y in years}}


def clock_mix(m: pd.DataFrame) -> dict:
    et = pd.to_datetime(m["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    return et.value_counts(normalize=True).sort_index().round(4).to_dict()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    u = pd.read_csv(UNIVERSE)["ticker"].tolist()
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(u, size=N_TICKERS, replace=False).tolist())
    res: dict = {"sample_tickers": sample}
    res["raw"] = raw_check(sample)

    fi, fs = pq.ParquetFile(IEX_M), pq.ParquetFile(SIP_M)
    res["rows_total"] = {"iex": fi.metadata.num_rows, "sip": fs.metadata.num_rows}
    res["columns_same"] = fi.schema_arrow.names == fs.schema_arrow.names
    tick = lambda f: len(set(pq.read_table(f, columns=["ticker"]).column("ticker").to_pylist()))  # noqa: E731
    res["tickers_total"] = {"iex": tick(IEX_M), "sip": tick(SIP_M)}

    mi = pd.read_parquet(IEX_M, filters=[("ticker", "in", sample)])
    ms = pd.read_parquet(SIP_M, filters=[("ticker", "in", sample)])
    for m in (mi, ms):
        m["timestamp"] = pd.to_datetime(m["timestamp"], utc=True)
    res["sample_rows"] = {"iex": len(mi), "sip": len(ms)}
    res["clock_mix"] = {"iex": clock_mix(mi), "sip": clock_mix(ms)}
    res["target_mix"] = {k: m["target"].value_counts(normalize=True).sort_index().round(4).to_dict()
                         for k, m in (("iex", mi), ("sip", ms))}
    res["span"] = {k: [str(m["timestamp"].min()), str(m["timestamp"].max())] for k, m in (("iex", mi), ("sip", ms))}

    j = mi.merge(ms, on=["ticker", "timestamp"], suffixes=("_iex", "_sip"))
    res["joined_rows"] = len(j)
    res["target_agreement"] = float((j["target_iex"] == j["target_sip"]).mean())
    feats = [c for c in mi.columns if c not in ("timestamp", "ticker", *LABEL_COLS) and c in ms.columns
             and pd.api.types.is_numeric_dtype(mi[c])]
    sub = j.sample(min(len(j), 300_000), random_state=0)
    corr = {}
    for c in feats:
        a, b = sub[f"{c}_iex"].astype(float), sub[f"{c}_sip"].astype(float)
        ok = a.notna() & b.notna()
        if ok.sum() < 1000 or a[ok].nunique() < 3:
            continue
        corr[c] = float(a[ok].rank().corr(b[ok].rank()))
    cs = pd.Series(corr).sort_values()
    res["feature_rank_corr"] = {"n": int(len(cs)), "median": float(cs.median()),
                                "below_0.9": cs[cs < 0.9].round(3).to_dict(),
                                "share_above_0.95": float((cs > 0.95).mean())}

    et = ms["timestamp"].dt.tz_convert("America/New_York")
    first = (et.dt.hour == 9) & (et.dt.minute == 30)
    flags = {}
    for c in feats:
        n_first, n_rest = ms.loc[first, c].isna().mean(), ms.loc[~first, c].isna().mean()
        if n_first > 0.05 and n_rest < 0.01:
            flags[c] = {"null_09:30": round(float(n_first), 3), "null_other": round(float(n_rest), 4)}
    res["first_bar_blank_flags"] = flags
    res["null_rate_change"] = {c: {"iex": round(float(mi[c].isna().mean()), 4), "sip": round(float(ms[c].isna().mean()), 4)}
                               for c in feats if abs(mi[c].isna().mean() - ms[c].isna().mean()) > 0.01}
    (OUT / "compare.json").write_text(json.dumps(res, indent=1, default=str))
    show = {k: v for k, v in res.items() if k not in ("sample_tickers", "clock_mix")}
    print(json.dumps(show, indent=1, default=str))
    print("09:30 share iex/sip:", res["clock_mix"]["iex"].get("09:30"), res["clock_mix"]["sip"].get("09:30"))


if __name__ == "__main__":
    main()
