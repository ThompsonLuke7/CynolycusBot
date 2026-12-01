"""SPY daytrader: replay the live policy on honest scores and test regime-based side, size, hold and stop rules.

Pre-registered 2026-11-29, before any replay result was computed (user: "test different regimes"
for the short-timeframe modules; "volatility makes the trades bigger, right?").

Scores: 01_walkforward_oof.py (walk-forward, leak-free features; long = the live long recipe, short = the
same recipe on short_swing_label, a stand-in for the live short model), 2022-01..2026-04-01. A second,
descriptive-only block uses the ACTUAL live models' honest frozen scores, 2026-04-02..06-18
(backtests/20260619_spy_competition/prediction_frame.parquet; 54 sessions, no decision is made on it).

Live policy, reproduced (core/API/Alpaca_API/inference/live_inference.py LiveIndependentMetaXGBAgent):
  * long and short sides are independent;
  * enter when the side's score clears its threshold and that side is flat;
  * soft exit after >= 2 bars held, once the score has been below the threshold for 2 consecutive bars;
  * positions carry overnight (no session flatten);
  * not reproduced: the urgent exit from the meta exit model (its scores are conditional on another
    entry source) and the 1-minute breakout confirmation; profit protection is off live.
Thresholds: live long fires when the calibrated percentile >= 0.85 (14.9% of bars in the honest window);
  live short fires when its probability >= 0.50 (9.4% of bars). Here a score's percentile is taken among
  the previous 60 sessions' scores (causal), and the thresholds are 0.85 (long) and 0.906 (short), so the
  replay fires as often as live. The first 60 sessions only warm up the percentile.
Execution: decide at a 10-minute bar's close, fill at the next bar's open; exits likewise. P&L is the SPY
  move in the trade's direction minus 2 bp round trip. Live trades options; option P&L is NOT modelled
  (no honest intraday option marks), so this measures the signal and timing on the underlying.
Regime inputs (all known before the decision): the live 7-vote of the previous session (by available_at);
  the session's realised volatility so far vs normal at the decision bar (E5's s_rv_ratio; terciles fixed
  on 2022-2023); SPY 20-day realised volatility at the prior close.

Rules (each vs P0 = the live-like policy):
  SIDE_BEAR_NO_LONG   vote >= 4: no long entries.
  SIDE_TREND          vote >= 4: shorts only; vote <= 3: longs only.
  SIZE_BEAR_HALF      size 0.5 when vote >= 4.
  SIZE_VOLTARGET      size = min(1, 15% / SPY 20-day realised vol) at entry (E2's index rule).
  SIZE_SESSVOL_HALF   size 0.5 when the session's realised vol so far is in its top tercile.
  HOLD_BEAR_SHORTS    vote >= 4: shorts skip the soft exit and close at the session's last bar.
  STOP_HALF_ATR       hard stop 0.5 x daily ATR20 from the fill (bar high/low; gap fills at the open).
  FLATTEN_EOD         every position closes at the session's last bar.
Metrics: daily P&L (bp, by exit session) Sharpe x sqrt(252), mean bp per trade, win rate, max drawdown,
  by side; halves 2022-04..2023-12 and 2024-01..2026-03.
Controls: vote-based rules: circular shift of the daily vote series (>= 60 sessions, 500 draws); the vol
  target: shift of the RV series; session-vol sizing: the half size given to the same share of random
  trades. Paired session-bootstrap CI of the Sharpe difference for every rule.
Decision (fixed now): a rule is SUPPORTED only if Sharpe - P0 > 0 with the bootstrap CI above 0, at or
  above its control's 95th percentile (where defined), and positive in both halves.

    PYTHONPATH=. .venv/bin/python -W ignore research/spy_regime_replay_2026-11-29/02_regime_replay.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
MATRIX = REPO / "Data/processed/spy/training_export/spy_daytrader_context_matrix.parquet"
OOF = REPO / "Data/research/spy_regime_replay/oof_scores.parquet"
FROZEN = REPO / "backtests/20260619_spy_competition/prediction_frame.parquet"
OUT = Path(__file__).resolve().parent / "out"
SEED = 20261129
DRAWS = 500
COST_BP = 2.0
WINDOW_SESSIONS = 60
THR = {"long": 0.85, "short": 0.906}
MIN_HOLD, SOFT_CONFIRM = 2, 2
H1_END = pd.Timestamp("2023-12-31")
RULES = ("P0", "SIDE_BEAR_NO_LONG", "SIDE_TREND", "SIZE_BEAR_HALF", "SIZE_VOLTARGET", "SIZE_SESSVOL_HALF",
         "HOLD_BEAR_SHORTS", "STOP_HALF_ATR", "FLATTEN_EOD")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_bars() -> pd.DataFrame:
    d = pd.read_parquet(MATRIX, columns=["timestamp", "bar_date", "raw_open", "raw_high", "raw_low", "raw_close"])
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d["session"] = pd.to_datetime(d["bar_date"]).dt.normalize()
    d = d.rename(columns={"raw_open": "open", "raw_high": "high", "raw_low": "low", "raw_close": "close"})
    return d.drop(columns=["bar_date"]).reset_index(drop=True)


def session_context(bars: pd.DataFrame) -> pd.DataFrame:
    day = bars.groupby("session").agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    prev_c = day["c"].shift(1)
    tr = pd.concat([day["h"] - day["l"], (day["h"] - prev_c).abs(), (day["l"] - prev_c).abs()], axis=1).max(axis=1)
    lr10 = np.log(bars["close"]).groupby(bars["session"]).diff()
    ctx = pd.DataFrame({
        "atr20": tr.rolling(20, min_periods=20).mean().shift(1),
        "rv20_ann": np.log(day["c"]).diff().rolling(20, min_periods=20).std().shift(1) * np.sqrt(252),
        "sd10": lr10.groupby(bars["session"]).std().shift(1).rolling(20, min_periods=20).mean(),
    })
    return ctx


def session_rv_ratio(bars: pd.DataFrame, ctx: pd.DataFrame) -> np.ndarray:
    first_open = bars.groupby("session")["open"].transform("first")
    prev_close = bars.groupby("session")["close"].shift(1)
    lr = np.log(bars["close"] / prev_close.fillna(first_open))
    n = bars.groupby("session").cumcount() + 1
    rv = np.sqrt((lr ** 2).groupby(bars["session"]).cumsum() / n)
    return np.log(rv / bars["session"].map(ctx["sd10"])).to_numpy()


def prior_votes(sessions: pd.Index) -> pd.Series:
    from signals.market_regime.config import DAILY_REGIME_PATH
    from signals.market_regime.regime_vote import classify_frame

    d = pd.read_parquet(DAILY_REGIME_PATH)
    v = classify_frame(d)["regime_vote_count"]
    s = pd.Series(v.to_numpy(), index=pd.to_datetime(d["date"]).dt.normalize()).dropna().sort_index()
    pos = np.searchsorted(s.index.asi8, pd.DatetimeIndex(sessions).asi8, side="left") - 1  # strictly before
    return pd.Series(np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan), index=sessions)


def trailing_percentile(scores: np.ndarray, sessions: np.ndarray) -> np.ndarray:
    """Percentile of each bar's score among all scores of the previous WINDOW_SESSIONS sessions."""
    out = np.full(len(scores), np.nan)
    uniq = pd.unique(sessions)
    starts = {s: i for i, s in enumerate(uniq)}
    idx_by_s = pd.Series(np.arange(len(scores))).groupby(sessions).apply(np.array)
    for s in uniq:
        k = starts[s]
        if k < WINDOW_SESSIONS:
            continue
        hist = np.concatenate([idx_by_s[uniq[j]] for j in range(k - WINDOW_SESSIONS, k)])
        ref = np.sort(scores[hist][np.isfinite(scores[hist])])
        cur = idx_by_s[s]
        out[cur] = np.searchsorted(ref, scores[cur], side="right") / len(ref)
    return out


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def replay(f: pd.DataFrame, rule: str, vote_by_session: dict, voltarget: np.ndarray, sess_high: np.ndarray,
           *, rng=None, half_share_random: float | None = None) -> pd.DataFrame:
    """One pass of the independent long/short state machine. Returns one row per trade."""
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    sess = f["session"].to_numpy()
    last_bar = np.r_[sess[1:] != sess[:-1], True]
    atr = f["atr20"].to_numpy()
    trades = []
    for side, sign in (("long", 1), ("short", -1)):
        pct = f[f"pct_{side}"].to_numpy()
        thr = THR[side]
        active, held, soft, entry_i, entry_px, size, stop_px, hold_eod = False, -1, 0, -1, np.nan, 1.0, np.nan, False
        pending_entry, pending_exit = False, False
        for i in range(len(f)):
            # fills at this bar's open from the previous bar's decision
            if pending_exit and active:
                trades.append((side, entry_i, i, entry_px, o[i], size, "soft"))
                active, pending_exit = False, False
            if pending_entry and not active:
                active, held, soft, entry_i, entry_px = True, 0, 0, i, o[i]
                stop_px = entry_px - sign * 0.5 * atr[i] if rule == "STOP_HALF_ATR" and np.isfinite(atr[i]) else np.nan
                pending_entry = False
            elif pending_entry:
                pending_entry = False
            if active and np.isfinite(stop_px):
                hit = (l[i] <= stop_px) if sign > 0 else (h[i] >= stop_px)
                if hit:
                    px = min(o[i], stop_px) if sign > 0 else max(o[i], stop_px)
                    trades.append((side, entry_i, i, entry_px, px, size, "stop"))
                    active, pending_exit = False, False
                    continue
            if not np.isfinite(pct[i]):
                continue
            vote = vote_by_session.get(sess[i], np.nan)
            bear = vote >= 4
            if active:
                held += 1 if i > entry_i else 0
                if (rule == "FLATTEN_EOD" or hold_eod) and last_bar[i]:
                    trades.append((side, entry_i, i, entry_px, c[i], size, "eod"))
                    active = False
                    continue
                if hold_eod:
                    continue
                soft = soft + 1 if (held >= MIN_HOLD and pct[i] < thr) else 0
                if soft >= SOFT_CONFIRM:
                    pending_exit = True
            elif pct[i] >= thr:
                allowed = True
                if rule == "SIDE_BEAR_NO_LONG" and side == "long" and bear:
                    allowed = False
                if rule == "SIDE_TREND":
                    allowed = (side == "short") if bear else (side == "long")
                if not np.isfinite(vote) and rule.startswith("SIDE"):
                    allowed = True
                if allowed:
                    pending_entry = True
                    size = 1.0
                    if rule == "SIZE_BEAR_HALF" and bear:
                        size = 0.5
                    elif rule == "SIZE_VOLTARGET" and np.isfinite(voltarget[i]):
                        size = voltarget[i]
                    elif rule == "SIZE_SESSVOL_HALF":
                        if half_share_random is not None:
                            size = 0.5 if rng.random() < half_share_random else 1.0
                        elif sess_high[i]:
                            size = 0.5
                    hold_eod = rule == "HOLD_BEAR_SHORTS" and side == "short" and bear
    t = pd.DataFrame(trades, columns=["side", "i_in", "i_out", "px_in", "px_out", "size", "exit"])
    if t.empty:
        return t
    sgn = np.where(t["side"] == "long", 1, -1)
    t["bp"] = (sgn * (t["px_out"] / t["px_in"] - 1) * 1e4 - COST_BP) * t["size"]
    t["exit_session"] = sess[t["i_out"].to_numpy()]
    t["entry_session"] = sess[t["i_in"].to_numpy()]
    t["bars_held"] = t["i_out"] - t["i_in"]
    return t


def summarize(t: pd.DataFrame, sessions: np.ndarray) -> dict:
    daily = t.groupby("exit_session")["bp"].sum().reindex(sessions, fill_value=0.0)
    cum = daily.cumsum()
    out = {"trades": int(len(t)), "mean_bp": float(t["bp"].mean()) if len(t) else np.nan,
           "win_rate": float((t["bp"] > 0).mean()) if len(t) else np.nan, "total_bp": float(daily.sum()),
           "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else np.nan,
           "max_dd_bp": float((cum - cum.cummax()).min()), "median_bars_held": float(t["bars_held"].median()) if len(t) else np.nan}
    for side in ("long", "short"):
        s = t[t["side"] == side]
        out[side] = {"trades": int(len(s)), "mean_bp": float(s["bp"].mean()) if len(s) else np.nan,
                     "win_rate": float((s["bp"] > 0).mean()) if len(s) else np.nan, "total_bp": float(s["bp"].sum())}
    return out


def daily_series(t: pd.DataFrame, sessions: np.ndarray) -> np.ndarray:
    return t.groupby("exit_session")["bp"].sum().reindex(sessions, fill_value=0.0).to_numpy()


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else np.nan


def build_frame(scores: pd.DataFrame, bars: pd.DataFrame, ctx: pd.DataFrame, *, percentile: bool) -> pd.DataFrame:
    f = bars.merge(scores, on="timestamp", how="inner").reset_index(drop=True)
    f["atr20"] = f["session"].map(ctx["atr20"])
    f["rv20_ann"] = f["session"].map(ctx["rv20_ann"])
    f["rv_ratio"] = session_rv_ratio_for(f, bars, ctx)
    if percentile:
        for side in ("long", "short"):
            f[f"pct_{side}"] = trailing_percentile(f[f"score_{side}"].to_numpy(), f["session"].to_numpy())
    return f


def session_rv_ratio_for(f: pd.DataFrame, bars: pd.DataFrame, ctx: pd.DataFrame) -> np.ndarray:
    full = pd.Series(session_rv_ratio(bars, ctx), index=bars["timestamp"])
    return full.reindex(f["timestamp"]).to_numpy()


def run_block(f: pd.DataFrame, label: str, rng, *, controls: bool, rv_edges=None) -> dict:
    f = f.dropna(subset=["pct_long", "pct_short"]).reset_index(drop=True)
    sessions = pd.unique(f["session"])
    votes = prior_votes(pd.Index(sessions))
    vote_by_session = dict(zip(sessions, votes.to_numpy()))
    voltarget = np.minimum(1.0, 0.15 / f["rv20_ann"].to_numpy())
    if rv_edges is None:
        h1 = f[f["session"] <= H1_END]
        rv_edges = float(np.nanpercentile(h1["rv_ratio"], 200 / 3))
    sess_high = (f["rv_ratio"].to_numpy() >= rv_edges)
    res = {"label": label, "sessions": int(len(sessions)), "first": str(pd.Timestamp(sessions[0]).date()),
           "last": str(pd.Timestamp(sessions[-1]).date()), "rv_top_tercile_edge": rv_edges,
           "bear_share_of_sessions": float(np.nanmean(votes.to_numpy() >= 4))}
    trades = {r: replay(f, r, vote_by_session, voltarget, sess_high) for r in RULES}
    daily = {r: daily_series(trades[r], sessions) for r in RULES}
    res["rules"] = {r: summarize(trades[r], sessions) for r in RULES}
    # P0 by regime x side (where the signal earns)
    p0 = trades["P0"].assign(bear=lambda t: [vote_by_session.get(s, np.nan) >= 4 for s in t["entry_session"]],
                             sess_hi=lambda t: sess_high[t["i_in"].to_numpy() - 1].astype(bool))
    res["P0_cells"] = {f"{side}_{'BEAR' if b else 'notBEAR'}": {"trades": int(len(g)), "mean_bp": float(g["bp"].mean()), "win_rate": float((g["bp"] > 0).mean())}
                       for (side, b), g in p0.groupby(["side", "bear"])}
    res["P0_cells_sessvol"] = {f"{side}_{'sessvol_high' if b else 'sessvol_low_mid'}": {"trades": int(len(g)), "mean_bp": float(g["bp"].mean()), "abs_bp": float(g["bp"].abs().mean())}
                               for (side, b), g in p0.groupby(["side", "sess_hi"])}
    if not controls:
        return res
    sess_arr = np.asarray(sessions)
    h1 = sess_arr <= np.datetime64(H1_END)
    base = daily["P0"]
    n = len(sessions)
    vote_arr = votes.to_numpy()
    for r in RULES[1:]:
        d = daily[r]
        diff = sharpe(d) - sharpe(base)
        boot = np.empty(DRAWS)
        for k in range(DRAWS):
            pick = rng.integers(0, n, n)
            boot[k] = sharpe(d[pick]) - sharpe(base[pick])
        info = {"sharpe_minus_P0": diff, "ci": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
                "H1_diff": sharpe(d[h1]) - sharpe(base[h1]), "H2_diff": sharpe(d[~h1]) - sharpe(base[~h1])}
        null = []
        if r in ("SIDE_BEAR_NO_LONG", "SIDE_TREND", "SIZE_BEAR_HALF", "HOLD_BEAR_SHORTS"):
            for s in rng.integers(60, n - 60, DRAWS // 5):
                vb = dict(zip(sessions, np.roll(vote_arr, s)))
                null.append(sharpe(daily_series(replay(f, r, vb, voltarget, sess_high), sessions)) - sharpe(base))
        elif r == "SIZE_VOLTARGET":
            for s in rng.integers(60, len(f) - 60, DRAWS // 5):
                null.append(sharpe(daily_series(replay(f, r, vote_by_session, np.roll(voltarget, s), sess_high), sessions)) - sharpe(base))
        elif r == "SIZE_SESSVOL_HALF":
            share = float((trades[r]["size"] < 1).mean())
            for _ in range(DRAWS // 5):
                null.append(sharpe(daily_series(replay(f, r, vote_by_session, voltarget, sess_high, rng=rng, half_share_random=share), sessions)) - sharpe(base))
        if null:
            null = np.array(null)
            info["control_p95"] = float(np.nanpercentile(null, 95))
            info["control_pct"] = float((null < diff).mean() * 100)
        info["SUPPORTED"] = bool(diff > 0 and info["ci"][0] > 0 and info["H1_diff"] > 0 and info["H2_diff"] > 0
                                 and ("control_p95" not in info or diff >= info["control_p95"]))
        res["rules"][r]["test"] = info
    return res


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    bars = load_bars()
    ctx = session_context(bars)
    oof = pd.read_parquet(OOF)
    oof["timestamp"] = pd.to_datetime(oof["timestamp"], utc=True)
    f = build_frame(oof[["timestamp", "score_long", "score_short"]], bars, ctx, percentile=True)
    res = {"walk_forward": run_block(f, "walk-forward OOF 2022-2026Q1", rng, controls=True)}
    # descriptive: the actual live models, honest frozen window (no decision). The window starts after the
    # training matrix ends, so its own bars are appended to the history for ATR / volatility context.
    fr = pd.read_parquet(FROZEN)
    fr.index = pd.to_datetime(fr.index, utc=True)
    extra = pd.DataFrame({"timestamp": fr.index, "open": fr["open"].to_numpy(), "high": fr["high"].to_numpy(),
                          "low": fr["low"].to_numpy(), "close": fr["close"].to_numpy()})
    extra["session"] = extra["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    extra = extra[extra["timestamp"] > bars["timestamp"].max()]
    bars_all = pd.concat([bars, extra], ignore_index=True)
    ctx_all = session_context(bars_all)
    frozen = pd.DataFrame({"timestamp": fr.index, "pct_long": fr["candidate_long"].to_numpy(),
                           "pct_short": np.where(fr["active_short"].to_numpy() >= 0.5, 1.0, 0.0)})
    fb = bars_all.merge(frozen, on="timestamp", how="inner").reset_index(drop=True)
    fb["atr20"] = fb["session"].map(ctx_all["atr20"])
    fb["rv20_ann"] = fb["session"].map(ctx_all["rv20_ann"])
    fb["rv_ratio"] = session_rv_ratio_for(fb, bars_all, ctx_all)
    saved = dict(THR)
    THR["short"] = 0.5  # live rule: short probability >= 0.50 (pct_short is that indicator)
    res["frozen_live_models"] = run_block(fb, "actual live models 2026-04-02..06-18 (descriptive)", rng,
                                          controls=False, rv_edges=res["walk_forward"]["rv_top_tercile_edge"])
    THR.update(saved)
    (OUT / "02_summary.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
