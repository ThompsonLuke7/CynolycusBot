"""Vectorized European Black-Scholes implied volatility (safeguarded Newton inside a bisection bracket).

research.options_lab.pricing.implied_vol_batch solves one contract at a time (~29M solves for the 815-day ladder
history at 5-minute marks). This solves arrays at once with the same model (European BSM, continuous r and q) and
returns NaN where the price is outside the no-arbitrage band or the solve does not converge. Checked against
implied_vol_batch in 02_history_levels.py --check.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

LO, HI = 1e-3, 5.0


def bsm(S, K, T, r, q, sigma, is_call):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    call = S * dq * ndtr(d1) - K * dr * ndtr(d2)
    put = K * dr * ndtr(-d2) - S * dq * ndtr(-d1)
    vega = S * dq * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(T)
    return np.where(is_call, call, put), vega


def implied_vol(price, S, K, T, r, q, is_call, tol: float = 1e-7, iters: int = 60) -> np.ndarray:
    price, S, K, T, is_call = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, S, K, T)),
                                                   np.asarray(is_call, bool))
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    lower = np.where(is_call, np.maximum(S * dq - K * dr, 0.0), np.maximum(K * dr - S * dq, 0.0))
    upper = np.where(is_call, S * dq, K * dr)
    ok = np.isfinite(price) & (price > lower + 1e-9) & (price < upper) & (T > 0)
    lo, hi = np.full(price.shape, LO), np.full(price.shape, HI)
    sig = np.full(price.shape, 0.3)
    done = ~ok
    for _ in range(iters):
        p, v = bsm(S, K, T, r, q, sig, is_call)
        diff = p - price
        conv = np.abs(diff) < tol
        done |= conv
        if done.all():
            break
        hi = np.where(diff > 0, sig, hi)
        lo = np.where(diff <= 0, sig, lo)
        step = np.where(v > 1e-12, sig - diff / np.maximum(v, 1e-12), np.nan)
        inside = np.isfinite(step) & (step > lo) & (step < hi)
        sig = np.where(done, sig, np.where(inside, step, 0.5 * (lo + hi)))
    out = np.where(ok & done, sig, np.nan)
    p, _ = bsm(S, K, T, r, q, np.nan_to_num(out, nan=0.3), is_call)
    return np.where(np.abs(p - price) < 1e-4, out, np.nan)
