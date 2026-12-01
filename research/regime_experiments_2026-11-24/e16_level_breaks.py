"""E16: when SPY/QQQ break a known level, do they run to the next one? (and does regime/volatility matter)

Pre-registered 2026-11-27 ~03:15 ET, before any result was computed. User: "people use levels in SPY,
like if we break 730 there's a gap to support at 720, and it actually drops quickly after breaking
that level. Why can't we use that?" Earlier level work: gamma call walls REJECT price (+9.3pp vs plain
strikes, research/gamma_levels, 41 sessions); fading the edges of a range made nothing
(research/range_fade_2026-11-23). Breaks of ordinary price levels were never tested.

Data: SPY and QQQ 5-minute SIP bars (dividend-adjusted, the research cache through 2026-11-20 plus the
E13 fresh fetch after it; identical on their overlap). Regular sessions, full days only.
Levels, all known before the session opens (from earlier sessions' regular-hours bars):
  PDH / PDL  prior session high / low        PDC  prior session close (both directions)
  5DH / 5DL  highest high / lowest low of the prior 5 sessions
  Unfilled gap zones: a session that opened and stayed above the previous high leaves the untraded
  zone [previous high, its low] below price; mirrored for gaps down. A zone shrinks as later prices
  trade into it and dies when filled; zones older than 60 sessions are dropped.
Event: the FIRST 5-minute bar of a session (bar close 10:00..15:00 ET) whose close is beyond the level
  while the previous bar's close was not. Support levels (PDL, 5DL, PDC from above) break DOWN;
  resistance levels (PDH, 5DH, PDC from below) break UP.
Outcome (from the break bar's close C0, next 12 bars = 60 minutes, same session):
  CONT = price moves D = 0.25 x daily ATR20 further in the break direction before it moves D back
         (a bar touching both counts as NOT continuing: conservative for the claim);
  R60  = 60-minute return in the break direction, in ATR20 units.
Control: pseudo-levels at each true level +/- 0.5 x ATR20 (same direction rule), skipped when within
  0.1 x ATR20 of any true level that session. Any 5-minute close through any price is already a small
  momentum event; the control measures exactly that, so true - pseudo isolates the LEVEL.
Gap test: true breaks with an unfilled gap zone whose near edge lies within 0.5 x ATR20 beyond the level
  ("gap to support") vs true breaks without one; plus how often price reaches the zone within 60 min.
Conditioning (secondary, descriptive): the long-history daily vote of the prior session (BEAR = vote >= 4;
  S&P vote for SPY, Nasdaq-100 vote for QQQ) and the session's realised volatility so far vs normal
  (E5's s_rv_ratio at the break bar, terciles fixed on 2016-2025).
Periods: PRIMARY 2016-02..2025-12. 2026 is reported separately as a holdout (it contains the Oct-Nov
  sealed window: nothing is selected on it).
Decision (fixed now): a level type "runs" if true - pseudo CONT > 0 with a session-bootstrap 95% CI above
  0 after Benjamini-Hochberg across the 6 level types (q 0.05), in the PRIMARY period. The gap effect is
  supported if (gap - no gap) CONT > 0 with CI above 0. Tradable only if mean R60 beats 2 bp of cost.

    PYTHONPATH=. .venv/bin/python -W ignore research/regime_experiments_2026-11-24/e16_level_breaks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_common as rc  # noqa: E402
from core.calendar import is_early_close  # noqa: E402
from signals.market_regime import intraday_state as I  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
FRESH = REPO / "Data" / "research" / "regime_40y" / "bars_5m_e13"
SEED = 20261127
DRAWS = 1000
D_ATR = 0.25
HORIZON = 12
PSEUDO_OFFSET = 0.5
GAP_NEAR = 0.5
GAP_MAX_AGE = 60
PRIMARY_END = pd.Timestamp("2025-12-31")
TYPES = ("PDH_up", "PDL_down", "PDC_up", "PDC_down", "5DH_up", "5DL_down")


def load_bars(sym: str) -> pd.DataFrame:
    cache = pd.read_parquet(I.TRAIN_BARS[sym])
    fresh = pd.read_parquet(FRESH / f"{sym}.parquet")
    fresh = fresh[pd.to_datetime(fresh["timestamp"], utc=True) > pd.to_datetime(cache["timestamp"], utc=True).max()]
    return I.normalize_bars(pd.concat([cache, fresh], ignore_index=True))


def prior_votes(index_name: str) -> pd.Series:
    fr, _ = rc.build_frame(index_name)
    fr = fr.loc[:, ~fr.columns.duplicated()]
    return fr["vote7"].dropna()


def first_break(close: np.ndarray, end_min: np.ndarray, level: float, direction: int) -> int:
    side = direction * (close - level)
    for k in range(1, len(close)):
        if 600 <= end_min[k] <= 900 and side[k] > 0 and side[k - 1] <= 0:
            return k
    return -1


def outcome(k: int, close, hi, lo, direction: int, d: float, atr: float) -> tuple[float, float, int]:
    c0 = close[k]
    end = min(len(close) - 1, k + HORIZON)
    for j in range(k + 1, end + 1):
        fav = (lo[j] <= c0 - d) if direction < 0 else (hi[j] >= c0 + d)
        adv = (hi[j] >= c0 + d) if direction < 0 else (lo[j] <= c0 - d)
        if fav and adv:
            return 0.0, direction * (close[end] - c0) / atr, 1
        if fav:
            return 1.0, direction * (close[end] - c0) / atr, 0
        if adv:
            return 0.0, direction * (close[end] - c0) / atr, 0
    return 0.0, direction * (close[end] - c0) / atr, 0


def events_for(sym: str, bars: pd.DataFrame, votes: pd.Series) -> pd.DataFrame:
    ctx = I.daily_context(bars)
    day = bars.groupby("session").agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    pdh, pdl, pdc = day["h"].shift(1), day["l"].shift(1), day["c"].shift(1)
    h5, l5 = day["h"].rolling(5).max().shift(1), day["l"].rolling(5).min().shift(1)
    vote_idx = votes.index
    zones_below: list[list[float]] = []  # [bottom, top, born_index] unfilled gap-up zones
    zones_above: list[list[float]] = []  # gap-down zones
    sessions = list(day.index)
    by_session = {k: g for k, g in bars.groupby("session")}
    out = []
    for i, sess in enumerate(sessions):
        if i >= 1:
            # zones created by the previous session's open relative to the one before it
            prev, prev2 = sessions[i - 1], sessions[i - 2] if i >= 2 else None
            if prev2 is not None:
                if day.at[prev, "l"] > day.at[prev2, "h"]:
                    zones_below.append([day.at[prev2, "h"], day.at[prev, "l"], i - 1])
                if day.at[prev, "h"] < day.at[prev2, "l"]:
                    zones_above.append([day.at[prev, "h"], day.at[prev2, "l"], i - 1])
            # previous session's trading fills zones
            pl, ph = day.at[prev, "l"], day.at[prev, "h"]
            zones_below = [[b, min(t, pl), a] for b, t, a in zones_below if pl > b and i - a <= GAP_MAX_AGE]
            zones_above = [[max(b, ph), t, a] for b, t, a in zones_above if ph < t and i - a <= GAP_MAX_AGE]
        c = ctx.loc[sess]
        if is_early_close(sess.date()):
            continue
        if not I._full_session(c, half_day=False):
            continue
        atr = c["atr20"]
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(h5.get(sess, np.nan)) and np.isfinite(c["sd5"])):
            continue
        g = by_session[sess]
        close, hi, lo = g["close"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float)
        end_min = g["end_min"].to_numpy(int)
        lr = np.diff(np.log(close), prepend=np.log(g["open"].iloc[0]))
        rv_ratio = np.log(np.sqrt(np.cumsum(lr ** 2) / np.arange(1, len(lr) + 1)) / c["sd5"])
        vpos = int(np.searchsorted(vote_idx.asi8, sess.value, side="left")) - 1  # strictly before the session
        vote = float(votes.iloc[vpos]) if vpos >= 0 else np.nan
        true_levels = [("PDH_up", pdh[sess], +1), ("PDL_down", pdl[sess], -1), ("PDC_up", pdc[sess], +1),
                       ("PDC_down", pdc[sess], -1), ("5DH_up", h5[sess], +1), ("5DL_down", l5[sess], -1)]
        true_prices = np.array([lv for _, lv, _ in true_levels])
        cands = [(t, lv, dr, True) for t, lv, dr in true_levels]
        for t, lv, dr in true_levels:
            for off in (-PSEUDO_OFFSET, PSEUDO_OFFSET):
                p = lv + off * atr
                if np.min(np.abs(true_prices - p)) >= 0.1 * atr:
                    cands.append((t, p, dr, False))
        for t, lv, dr, is_true in cands:
            k = first_break(close, end_min, lv, dr)
            if k < 0:
                continue
            cont, r60, amb = outcome(k, close, hi, lo, dr, D_ATR * atr, atr)
            # gap zone beyond the level, as of the break (today's prices before the break bar fill it)
            gap_near, reach_gap = 0, np.nan
            if is_true:
                if dr < 0:
                    low_so_far = lo[:k].min() if k > 0 else np.inf
                    zs = [(b, min(tp, low_so_far)) for b, tp, _ in zones_below if min(tp, low_so_far) > b]
                    near = [tp for b, tp in zs if lv - GAP_NEAR * atr <= tp <= lv]
                    if near:
                        gap_near = 1
                        reach_gap = float(lo[k + 1:k + 1 + HORIZON].min() <= max(near)) if k + 1 < len(lo) else np.nan
                else:
                    high_so_far = hi[:k].max() if k > 0 else -np.inf
                    zs = [(max(b, high_so_far), tp) for b, tp, _ in zones_above if tp > max(b, high_so_far)]
                    near = [b for b, tp in zs if lv <= b <= lv + GAP_NEAR * atr]
                    if near:
                        gap_near = 1
                        reach_gap = float(hi[k + 1:k + 1 + HORIZON].max() >= min(near)) if k + 1 < len(hi) else np.nan
            out.append({"symbol": sym, "session": sess, "type": t, "true": is_true, "dir": dr, "clock": int(end_min[k]),
                        "cont": cont, "r60": r60, "ambiguous": amb, "gap_near": gap_near, "reach_gap": reach_gap,
                        "vote": vote, "rv_ratio": rv_ratio[k], "r60_bp": r60 * atr / close[k] * 1e4})
    return pd.DataFrame(out)


def boot_diff(df: pd.DataFrame, a: pd.Series, b: pd.Series, col: str, rng) -> tuple[float, float, float, int, int]:
    sess = df["session"].to_numpy()
    codes, uniq = pd.factorize(sess)
    y = df[col].to_numpy(float)
    am, bm = a.to_numpy(), b.to_numpy()
    sa, ca = np.bincount(codes[am], y[am], len(uniq)), np.bincount(codes[am], minlength=len(uniq))
    sb, cb = np.bincount(codes[bm], y[bm], len(uniq)), np.bincount(codes[bm], minlength=len(uniq))
    est = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    out = np.empty(DRAWS)
    for k in range(DRAWS):
        pick = rng.integers(0, len(uniq), len(uniq))
        out[k] = sa[pick].sum() / max(ca[pick].sum(), 1) - sb[pick].sum() / max(cb[pick].sum(), 1)
    return float(est), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), int(am.sum()), int(bm.sum())


def bh(pvals: list[float], q: float = 0.05) -> list[bool]:
    p = np.asarray(pvals)
    order = np.argsort(p)
    thresh = q * (np.arange(1, len(p) + 1)) / len(p)
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    res = np.zeros(len(p), bool)
    res[order[:k]] = True
    return res.tolist()


def analyse(ev: pd.DataFrame, rng, label: str, rv_edges=None) -> dict:
    res: dict = {"label": label, "sessions": int(ev["session"].nunique()), "events_true": int(ev["true"].sum()),
                 "events_pseudo": int((~ev["true"]).sum()), "ambiguous_share": float(ev["ambiguous"].mean())}
    rows, pvals = [], []
    for t in TYPES:
        e = ev[ev["type"] == t]
        tr, ps = e["true"], ~e["true"]
        est, lo, hi, na, nb = boot_diff(e, tr, ps, "cont", rng)
        se = (hi - lo) / 3.92 if hi > lo else np.nan
        from math import erf, sqrt
        p_one = 0.5 * (1 - erf((est / se) / sqrt(2))) if se and np.isfinite(se) else 1.0
        r_est, r_lo, r_hi, _, _ = boot_diff(e, tr, ps, "r60", rng)
        rows.append({"type": t, "n_true": na, "n_pseudo": nb, "cont_true": float(e.loc[tr, "cont"].mean()),
                     "cont_pseudo": float(e.loc[ps, "cont"].mean()), "diff": est, "ci": [lo, hi], "p_one_sided": p_one,
                     "r60_true_atr": float(e.loc[tr, "r60"].mean()), "r60_true_bp": float(e.loc[tr, "r60_bp"].mean()),
                     "r60_diff_atr": r_est, "r60_ci": [r_lo, r_hi]})
        pvals.append(p_one)
    for r, ok in zip(rows, bh(pvals)):
        r["bh_pass"] = bool(ok and r["diff"] > 0 and r["ci"][0] > 0)
    res["by_type"] = rows
    t = ev[ev["true"]]
    est, lo, hi, na, nb = boot_diff(t, t["gap_near"] == 1, t["gap_near"] == 0, "cont", rng)
    res["gap_vs_nogap_cont"] = {"diff": est, "ci": [lo, hi], "n_gap": na, "n_nogap": nb,
                                "cont_gap": float(t.loc[t.gap_near == 1, "cont"].mean()) if na else None,
                                "cont_nogap": float(t.loc[t.gap_near == 0, "cont"].mean()),
                                "reach_gap_within_60m": float(t.loc[t.gap_near == 1, "reach_gap"].mean()) if na else None,
                                "r60_gap_bp": float(t.loc[t.gap_near == 1, "r60_bp"].mean()) if na else None}
    # pseudo events with the same "gap" flag are not defined; compare gap breaks to pseudo of the same types
    if na:
        gt = t[t.gap_near == 1]
        ps = ev[(~ev["true"]) & ev["type"].isin(gt["type"].unique())]
        both = pd.concat([gt, ps])
        e2, l2, h2, _, _ = boot_diff(both, both["true"], ~both["true"], "cont", rng)
        res["gap_vs_pseudo_cont"] = {"diff": e2, "ci": [l2, h2]}
    # conditioning: BEAR vote and session volatility, true minus pseudo by cell
    cells = {}
    ev = ev.assign(bear=(ev["vote"] >= 4), rv_t=pd.cut(ev["rv_ratio"], [-np.inf, *rv_edges, np.inf], labels=["low", "mid", "high"]))
    for name, mask in (("BEAR", ev["bear"]), ("not_BEAR", ~ev["bear"]),
                       ("vol_low", ev["rv_t"] == "low"), ("vol_mid", ev["rv_t"] == "mid"), ("vol_high", ev["rv_t"] == "high")):
        e = ev[mask]
        if e["true"].sum() < 30:
            continue
        for side, dm in (("down", e["dir"] < 0), ("up", e["dir"] > 0)):
            es = e[dm]
            d, l3, h3, na3, nb3 = boot_diff(es, es["true"], ~es["true"], "cont", rng)
            cells[f"{name}_{side}"] = {"n_true": na3, "cont_true": float(es.loc[es["true"], "cont"].mean()),
                                       "cont_pseudo": float(es.loc[~es["true"], "cont"].mean()), "diff": d, "ci": [l3, h3],
                                       "r60_true_bp": float(es.loc[es["true"], "r60_bp"].mean())}
    res["cells_true_minus_pseudo"] = cells
    return res


def main() -> int:
    rng = np.random.default_rng(SEED)
    allev = []
    for sym, idx in (("SPY", "spx"), ("QQQ", "ndx")):
        ev = events_for(sym, load_bars(sym), prior_votes(idx))
        print(sym, "events", len(ev), "true", int(ev["true"].sum()), ev["session"].min().date(), ev["session"].max().date(), flush=True)
        allev.append(ev)
    ev = pd.concat(allev, ignore_index=True)
    ev.to_parquet(OUT / "e16_events.parquet")
    prim = ev[ev["session"] <= PRIMARY_END]
    edges = list(np.nanpercentile(prim["rv_ratio"], [100 / 3, 200 / 3]))
    res = {"rv_tercile_edges": edges}
    for sym in ("SPY", "QQQ", "both"):
        e = prim if sym == "both" else prim[prim["symbol"] == sym]
        res[f"primary_{sym}"] = analyse(e, rng, f"primary {sym}", edges)
    res["holdout_2026_both"] = analyse(ev[ev["session"] > PRIMARY_END], rng, "holdout 2026 both", edges)
    (OUT / "e16_level_breaks_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
