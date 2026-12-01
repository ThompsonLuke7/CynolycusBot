"""Mechanical groups for the historical test (PREREG Family B): residual PCA baskets.

At a month start, from the prior ``window`` sessions only: residualise each name's daily returns on
SPY (OLS with intercept), standardise, PCA via SVD; for each of the top ``k`` components the ``n``
largest positive loadings form basket ``pcK+`` and the ``n`` most negative ``pcK-``. These are the
trades the market itself is making that month, found without any outcome or narrative.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pca_baskets(ret: pd.DataFrame, spy: pd.Series, *, k: int = 8, n: int = 30, min_obs: int = 100) -> dict[str, list[str]]:
    r = ret.loc[:, ret.notna().sum() >= min_obs]
    s = spy.reindex(r.index)
    ok_s = s.notna()
    r, s = r.loc[ok_s], s.loc[ok_s]
    if r.shape[1] < 2 * n or len(s) < min_obs:
        return {}
    m = r.notna()
    x = r.fillna(0.0).to_numpy()
    sv = s.to_numpy()[:, None] * m.to_numpy()
    cnt = m.sum().to_numpy()
    mean_x, mean_s = x.sum(0) / cnt, sv.sum(0) / cnt
    cov = ((x - mean_x) * (sv - mean_s) * m.to_numpy()).sum(0) / cnt
    var = (((sv - mean_s) ** 2) * m.to_numpy()).sum(0) / cnt
    beta = np.divide(cov, var, out=np.zeros_like(cov), where=var > 0)
    resid = (x - mean_x - beta * (sv - mean_s)) * m.to_numpy()
    sd = np.sqrt((resid ** 2).sum(0) / np.maximum(cnt - 1, 1))
    z = np.divide(resid, sd, out=np.zeros_like(resid), where=sd > 0)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    cols = np.asarray(r.columns)
    out = {}
    for j in range(min(k, vt.shape[0])):
        order = np.argsort(vt[j])
        out[f"pc{j + 1}+"] = cols[order[::-1][:n]].tolist()
        out[f"pc{j + 1}-"] = cols[order[:n]].tolist()
    return out


SECTOR_ETFS = ("XLK", "XLF", "XLI", "XLY", "XLRE", "XLB", "XLC", "XLV", "XLP", "XLE", "XLU")


def correlation_sectors(ret: pd.DataFrame, etf_ret: pd.DataFrame, month_start: pd.Timestamp, *,
                        window: int = 120, min_obs: int = 60, min_margin: float = 0.05) -> pd.DataFrame:
    """The PIT sector rule of research/sector_history_2026-11-27 (best Pearson correlation of daily
    returns vs the 11 SPDR sector ETFs over the ``window`` sessions BEFORE ``month_start``), with the
    runner-up and a ``confident`` flag (margin >= ``min_margin``, the PREREG Family A filter)."""
    idx = ret.index[ret.index < month_start][-window:]
    e = etf_ret.reindex(idx)
    rows = []
    for t in ret.columns:
        y = ret.loc[idx, t]
        corrs = {}
        for etf in e.columns:
            ok = y.notna() & e[etf].notna()
            if ok.sum() >= min_obs and y[ok].std() > 0 and e.loc[ok, etf].std() > 0:
                corrs[etf] = float(np.corrcoef(y[ok], e.loc[ok, etf])[0, 1])
        if not corrs:
            continue
        ranked = sorted(corrs.items(), key=lambda kv: -kv[1])
        best, ru = ranked[0], ranked[1] if len(ranked) > 1 else (None, np.nan)
        rows.append((t, best[0], best[1], ru[0], ru[1]))
    out = pd.DataFrame(rows, columns=["ticker", "sector_etf", "correlation", "runner_up_etf", "runner_up_corr"])
    out["confident"] = (out["correlation"] - out["runner_up_corr"].fillna(-1.0)) >= min_margin
    return out.set_index("ticker")
