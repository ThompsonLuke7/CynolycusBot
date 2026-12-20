"""Evaluate the pre-registered intraday V-reversal arms (design and decision rule: PREREGISTRATION.md).

    PYTHONPATH=. .venv/bin/python research/intraday_reversal_2026-12-19/evaluate.py --period dev
    PYTHONPATH=. .venv/bin/python research/intraday_reversal_2026-12-19/evaluate.py --period test   # once

Inputs come from fetch_data.py (Data/research/intraday_reversal). Outputs:
    Data/research/intraday_reversal/derived/day_volume.parquet, pace_curve.parquet   (pass 1 cache, per session)
    Data/research/intraday_reversal/trades_{period}.parquet                           (one row per arm entry)
    research/intraday_reversal_2026-12-19/results_{period}.json
The test outputs refuse to overwrite (the test is run once).

Time correctness: a decision at minute offset j (minutes after 09:30 ET) reads only bars that started before j; the
entry is the open of bar j (or the first bar within the next 5 minutes). Daily inputs are through the prior session.
The volume baseline and the time-of-day pace use the prior 20 sessions only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_mod
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from core.calendar import session_close_time  # noqa: E402
from fetch_data import ETFS, OUT as DATA  # noqa: E402
from scripts.research_data.fetch_research_bars_1m_ext import ET, trading_days  # noqa: E402

DERIVED = DATA / "derived"
IDENTITY = REPO / "Data" / "research" / "sector_identity" / "sector_identity_pit.parquet"
PERIODS = {"dev": (date(2021, 7, 1), date(2022, 12, 30)), "test": (date(2023, 1, 3), date(2026, 9, 15))}
TEST_YEARS = (2023, 2024, 2025, 2026)
HORIZONS = (0, 1, 5, 10)
PRIMARY = 5
SLIP = 0.0005
FULL_MIN = 390
DECISIONS = tuple(range(30, FULL_MIN - 30 + 1, 5))        # 10:00 .. 15:30 ET
BASE_N, BASE_MIN = 20, 15                                  # prior sessions for volume baseline / pace
ENTRY_WAIT = 5                                             # minutes to find an entry bar
OPEN_CHECK = 0.02                                          # daily open vs first minute open (adjustment snapshot)
MAX_RET, MIN_RET = 2.0, -0.95

# ---- frozen rule constants (PREREGISTRATION.md) ----
DEPTH, STRETCH, NEWLOW_BAND, RETEST_ATR = 4.0, 1.5, 0.25, 0.02
B0_CLV, B0_LIFT, B0_RVOL, MIN_PACE = 0.6, 0.5, 1.2, 0.08
E1_AGE, E1_LIFT = 15, 0.25
E3_AGE, E3_LIFT, FADE_RATIO, FADE_BEFORE = 10, 0.15, 0.5, 20
RECOVER_CLV, PEER_SHARE, MIN_PEERS = 0.5, 0.6, 3
ARMS = ("B0", "E1", "E2", "E3", "B1", "C0")
TESTED = ("B0", "E1", "E2", "E3")


# ------------------------------------------------------------------------------------------------ data
def minute_path(day: date) -> Path:
    return DATA / "minute" / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet"


def session_minutes(day: date) -> int:
    c = session_close_time(day)
    return (c.hour * 60 + c.minute) - (9 * 60 + 30)


def load_minutes(day: date) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    return matrices(pd.read_parquet(minute_path(day), columns=["symbol", "timestamp", "open", "high", "low", "close",
                                                               "volume"]), day)


def matrices(df: pd.DataFrame, day: date) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Symbols and (symbols x minutes) matrices of one session's regular-hours 1-minute bars: open/high/low/close
    (NaN where no bar) and volume (0 where no bar)."""
    n_min = session_minutes(day)
    open_ts = pd.Timestamp(datetime.combine(day, time(9, 30)), tz=ET)
    off = ((df["timestamp"] - open_ts) / pd.Timedelta(minutes=1)).to_numpy()
    if ((off % 1) != 0).any() or (off < 0).any() or (off >= n_min).any():
        raise ValueError(f"{day}: bar timestamps off the minute grid or outside the session")
    syms = np.array(sorted(df["symbol"].unique()))
    r, c = np.searchsorted(syms, df["symbol"].to_numpy()), off.astype(int)
    M = {}
    for k in ("open", "high", "low", "close"):
        a = np.full((len(syms), n_min), np.nan)
        a[r, c] = df[k].to_numpy(float)
        M[k] = a
    v = np.zeros((len(syms), n_min))
    v[r, c] = df["volume"].to_numpy(float)
    M["volume"] = v
    return syms, M


def daily_features(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prior-session daily inputs (as in core/swing_watchlist/setups.py) and forward closes, indexed (session, symbol).
    ``d``: daily bars with symbol/session/open/high/low/close (default: this study's daily.parquet)."""
    if d is None:
        d = pd.read_parquet(DATA / "daily.parquet")
        d["session"] = d["timestamp"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    d = d.sort_values(["symbol", "session"]).reset_index(drop=True)
    if d.duplicated(["symbol", "session"]).any():
        raise ValueError("duplicate daily rows")
    g = d.groupby("symbol", sort=False)
    pc = g["close"].shift(1)
    tr = np.fmax(d["high"] - d["low"], np.fmax((d["high"] - pc).abs(), (d["low"] - pc).abs()))
    atr = tr.groupby(d["symbol"]).transform(lambda s: s.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean())
    ema20 = g["close"].transform(lambda s: s.ewm(span=20, adjust=False, min_periods=20).mean())
    out = d[["session", "symbol", "open", "close"]].copy()
    out["prev_close"] = pc
    out["atr"] = atr.groupby(d["symbol"]).shift(1)
    out["ema20"] = ema20.groupby(d["symbol"]).shift(1)
    out["high60"] = g["high"].transform(lambda s: s.shift(1).rolling(60).max())
    out["low10"] = g["low"].transform(lambda s: s.shift(1).rolling(10).min())
    for k in HORIZONS:
        out[f"close{k}"] = g["close"].shift(-k)
    out["atr_pct"] = out["atr"] / out["prev_close"]
    return out.set_index(["session", "symbol"]).sort_index()


def pass_one(days: list[date], pools: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-session regular-hours volume per symbol and the pool-median cumulative volume share at each decision."""
    DERIVED.mkdir(parents=True, exist_ok=True)
    vp, cp = DERIVED / "day_volume.parquet", DERIVED / "pace_curve.parquet"
    vol = pd.read_parquet(vp) if vp.exists() else pd.DataFrame(columns=["day", "symbol", "rth_vol", "n_bars"])
    cur = pd.read_parquet(cp) if cp.exists() else pd.DataFrame(columns=["day", *map(str, DECISIONS)])
    done = set(pd.to_datetime(cur["day"]).dt.date) if len(cur) else set()
    pool_by = {s.date(): set(g["symbol"]) for s, g in pools.groupby("session")}
    new_v, new_c = [], []
    for day in days:
        if day in done or not minute_path(day).exists():
            continue
        syms, M = load_minutes(day)
        tot = M["volume"].sum(1)
        new_v.append(pd.DataFrame({"day": pd.Timestamp(day), "symbol": syms, "rth_vol": tot,
                                   "n_bars": np.isfinite(M["close"]).sum(1)}))
        row = {"day": pd.Timestamp(day)}
        if session_minutes(day) == FULL_MIN:
            sel = np.isin(syms, list(pool_by.get(day, ()))) & (tot > 0)
            cum = np.cumsum(M["volume"][sel], axis=1)
            for j in DECISIONS:
                row[str(j)] = float(np.median(cum[:, j - 1] / tot[sel])) if sel.any() else np.nan
        new_c.append(row)
    if new_v:
        vol = pd.concat(([vol] if len(vol) else []) + new_v, ignore_index=True)
        cur = pd.concat(([cur] if len(cur) else []) + [pd.DataFrame(new_c)], ignore_index=True)
        vol.to_parquet(vp, index=False)
        cur.to_parquet(cp, index=False)
    vol["day"], cur["day"] = pd.to_datetime(vol["day"]), pd.to_datetime(cur["day"])
    return vol, cur


def baselines(vol: pd.DataFrame, cur: pd.DataFrame, sessions: list[date]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Volume baseline (mean RTH volume, prior 20 sessions, >= 15 present) and pace (median curve, prior 20 full
    sessions, >= 15 present), indexed by session."""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in sessions])
    wide = vol.pivot(index="day", columns="symbol", values="rth_vol").reindex(idx)
    vbase = wide.shift(1).rolling(BASE_N, min_periods=BASE_MIN).mean()
    c = cur.set_index("day").sort_index().reindex(idx).astype(float)
    pace = c.shift(1).rolling(BASE_N, min_periods=BASE_MIN).median()
    return vbase, pace


def peer_groups(ident: pd.DataFrame, month: pd.Timestamp, pool: list[str], universe: list[str]) -> dict[str, list[str]]:
    """Peers per pool name: same PIT industry among ``universe`` (>= 3), else same sector (amendment 1: the
    session's own pool, never names that join it later)."""
    snap = ident[ident["snapshot_month"] == month].drop_duplicates("sec_id").set_index("sec_id")
    names = [u for u in universe if u not in ETFS and u in snap.index]
    ind, sec = snap.loc[names, "modern_industry"], snap.loc[names, "modern_sector"]
    out = {}
    for s in pool:
        if s not in snap.index:
            out[s] = []
            continue
        same = [u for u in names if u != s and ind[u] == snap.at[s, "modern_industry"]]
        if len(same) < MIN_PEERS:
            same = [u for u in names if u != s and sec[u] == snap.at[s, "modern_sector"]]
        out[s] = same
    return out


# ------------------------------------------------------------------------------------------------ rules
def evaluate_day(day: date, syms: np.ndarray, M: dict, feats: pd.DataFrame, pool: list[str], vbase: pd.Series,
                 pace: pd.Series, peers: dict[str, list[str]], decisions=DECISIONS) -> tuple[list[dict], dict]:
    """Arm entries for one session. ``feats``: daily inputs for this session indexed by symbol."""
    S = len(syms)
    pos = {s: i for i, s in enumerate(syms)}
    O, H, L, C, V = M["open"], M["high"], M["low"], M["close"], M["volume"]
    Lrun = np.minimum.accumulate(np.where(np.isnan(L), np.inf, L), axis=1)
    Hrun = np.maximum.accumulate(np.where(np.isnan(H), -np.inf, H), axis=1)
    Cff = pd.DataFrame(C).ffill(axis=1).to_numpy()
    Vcum = np.cumsum(V, axis=1)
    f = feats.reindex(syms)
    prev_c = f["prev_close"].to_numpy(float)
    ref = np.concatenate([prev_c[:, None], Cff[:, :-1]], axis=1)
    with np.errstate(invalid="ignore"):
        dlt = C - ref
    down = np.where(dlt < 0, V, np.where(dlt == 0, 0.5 * V, 0.0))
    up = np.where(dlt > 0, V, np.where(dlt == 0, 0.5 * V, 0.0))
    Dcum, Ucum = np.cumsum(down, axis=1), np.cumsum(up, axis=1)

    # pool rows with usable inputs and a consistent adjustment snapshot (daily open vs first minute open: known at 09:31)
    first_open = np.array([O[i][np.isfinite(O[i])][0] if np.isfinite(O[i]).any() else np.nan for i in range(S)])
    atr = f["atr"].to_numpy(float)
    stats = {"pool": len(pool), "missing_minutes": 0, "open_mismatch": 0, "bad_inputs": 0}
    P = []
    for s in pool:
        i = pos.get(s)
        if i is None:
            stats["missing_minutes"] += 1
            continue
        r = f.iloc[i]
        if not np.isfinite([r["atr"], r["ema20"], r["high60"], r["low10"], r["prev_close"]]).all() or r["atr"] <= 0:
            stats["bad_inputs"] += 1
            continue
        if not np.isfinite(first_open[i]) or abs(first_open[i] / r["open"] - 1) > OPEN_CHECK:
            stats["open_mismatch"] += 1
            continue
        P.append(i)
    P = np.array(P, int)
    stats["valid"] = len(P)
    if not len(P):
        return [], stats
    vb = vbase.reindex(syms[P]).to_numpy(float)
    peer_idx = [np.array([pos[u] for u in peers.get(syms[i], []) if u in pos], int) for i in P]
    q = pos.get("QQQ")
    high60, ema20, low10 = (f[k].to_numpy(float)[P] for k in ("high60", "ema20", "low10"))
    a = atr[P]
    tol = RETEST_ATR * a

    first: dict[str, dict[int, dict]] = {k: {} for k in ARMS}
    for j in decisions:
        Lj_all, Hj_all, Cj_all = Lrun[:, j - 1], Hrun[:, j - 1], Cff[:, j - 1]
        traded = np.isfinite(Cj_all) & np.isfinite(Lj_all) & np.isfinite(Hj_all)
        with np.errstate(invalid="ignore", divide="ignore"):
            clv_all = np.where(Hj_all > Lj_all, (Cj_all - Lj_all) / (Hj_all - Lj_all), 0.5)
        clv_all = np.where(traded, clv_all, np.nan)
        Lj, Cj, clv = Lj_all[P], Cj_all[P], clv_all[P]
        ok = traded[P]
        with np.errstate(invalid="ignore"):
            ctx = ok & ((high60 - Lj) / a >= DEPTH) & ((ema20 - Lj) / a >= STRETCH) & (Lj <= low10 + NEWLOW_BAND * a)
        if not ctx.any():
            continue
        lift = (Cj - Lj) / a
        # anchor: latest bar before j whose low is within RETEST_ATR of the running low
        Lw = L[P, :j]
        hit = np.where(np.isnan(Lw), False, Lw <= (Lj + tol)[:, None])
        anchor = j - 1 - np.argmax(hit[:, ::-1], axis=1)
        age = j - 1 - anchor
        pj = float(pace.get(str(j), np.nan))
        rvol = Vcum[P, j - 1] / (vb * pj) if np.isfinite(pj) and pj >= MIN_PACE else np.full(len(P), np.nan)
        qclv = clv_all[q] if q is not None else np.nan
        index_ok = bool(np.isfinite(qclv) and qclv >= RECOVER_CLV)
        for n in np.flatnonzero(ctx):
            i = P[n]
            pk = peer_idx[n]
            pc = clv_all[pk] if len(pk) else np.array([])
            pc = pc[np.isfinite(pc)]
            share = float((pc >= RECOVER_CLV).mean()) if len(pc) else np.nan
            peers_ok = len(pc) >= MIN_PEERS and share >= PEER_SHARE
            an = anchor[n]
            lo = max(0, an - FADE_BEFORE + 1)
            down_b = Dcum[i, an] - (Dcum[i, lo - 1] if lo > 0 else 0.0)
            rate_b = down_b / (an - lo + 1)
            mins_after = age[n]
            if mins_after > 0:
                down_a, up_a = Dcum[i, j - 1] - Dcum[i, an], Ucum[i, j - 1] - Ucum[i, an]
                fade = (down_a / mins_after <= FADE_RATIO * rate_b) and up_a > down_a
            else:
                down_a = up_a = 0.0
                fade = False
            b0 = clv[n] >= B0_CLV and lift[n] >= B0_LIFT and np.isfinite(rvol[n]) and rvol[n] >= B0_RVOL
            e1 = age[n] >= E1_AGE and lift[n] >= E1_LIFT
            fired = {"B0": b0, "E1": e1, "E2": e1 and peers_ok and index_ok,
                     "E3": age[n] >= E3_AGE and lift[n] >= E3_LIFT and fade and peers_ok and index_ok,
                     "B1": b0 and peers_ok and index_ok, "C0": age[n] >= E1_AGE}
            for arm, yes in fired.items():
                if yes and i not in first[arm]:
                    first[arm][i] = {"j": j, "low": Lj[n], "close_sig": Cj[n], "clv": clv[n], "lift": lift[n],
                                     "low_age": int(age[n]), "low_at": int(an), "rvol": rvol[n], "peers_n": len(pc),
                                     "peers_share": share, "qqq_clv": qclv, "down_before": rate_b,
                                     "down_after": down_a / mins_after if mins_after > 0 else np.nan,
                                     "up_after": up_a / mins_after if mins_after > 0 else np.nan}
    # entries and the matched control at each decision minute used
    deciles = pd.qcut(pd.Series(f["atr_pct"].to_numpy(float)[P]).rank(method="first"), 10, labels=False).to_numpy() \
        if len(P) >= 10 else np.zeros(len(P), int)
    dec_of = dict(zip(P, deciles))
    closes = {k: f[f"close{k}"].to_numpy(float) for k in HORIZONS}

    def entry_at(i: int, j: int) -> float:
        w = O[i, j:j + ENTRY_WAIT]
        w = w[np.isfinite(w)]
        return float(w[0]) * (1 + SLIP) if len(w) else np.nan

    def rets(i: int, e: float) -> dict[int, float]:
        out = {}
        for k in HORIZONS:
            r = closes[k][i] * (1 - SLIP) / e - 1 if np.isfinite(e) else np.nan
            out[k] = r if np.isfinite(r) and MIN_RET <= r <= MAX_RET else np.nan
        return out

    ctl_cache: dict[int, dict[int, dict[int, float]]] = {}
    rows = []
    for arm, hits in first.items():
        for i, h in hits.items():
            j = h["j"]
            if j not in ctl_cache:
                ctl_cache[j] = {p: rets(p, entry_at(p, j)) for p in P}
            e = entry_at(i, j)
            r = rets(i, e)
            mates = [p for p in P if p != i and dec_of[p] == dec_of[i]]
            row = {"day": pd.Timestamp(day), "symbol": syms[i], "arm": arm, "decision": j,
                   "time": f"{(570 + j) // 60:02d}:{(570 + j) % 60:02d}", "entry": e, "prev_close": prev_c[i],
                   "atr": atr[i], "atr_pct": f["atr_pct"].iloc[i], "decile": int(dec_of[i]), **h}
            for k in HORIZONS:
                c = [ctl_cache[j][p][k] for p in mates]
                c = [x for x in c if np.isfinite(x)]
                row[f"ret{k}"], row[f"ctl{k}"] = r[k], (float(np.mean(c)) if c else np.nan)
                row[f"exc{k}"] = r[k] - row[f"ctl{k}"]
            rows.append(row)
    return rows, stats


# ------------------------------------------------------------------------------------------------ statistics
def newey_west(x: np.ndarray, lags: int) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 5:
        return float("nan"), float("nan")
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean()), float(np.sqrt(var / n))


def p_two(t: float) -> float:
    from math import erf, sqrt
    return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))) if np.isfinite(t) else float("nan")


def session_series(tr: pd.DataFrame, col: str) -> pd.Series:
    return tr.dropna(subset=[col]).groupby("day")[col].mean().sort_index()


def summarize(tr: pd.DataFrame, k: int) -> dict:
    col = f"exc{k}"
    per = session_series(tr, col)
    lags = max(1, k)
    m, se = newey_west(per.to_numpy(), lags)
    t = m / se if se else float("nan")
    out = {"trades": int(tr[col].notna().sum()), "sessions": int(len(per)), "mean_excess": m, "se": se, "t": t,
           "p": p_two(t), "lo95": m - 1.96 * se, "hi95": m + 1.96 * se, "mde80": 2.8 * se,
           "mean_raw": float(tr[f"ret{k}"].mean()), "mean_control": float(tr[f"ctl{k}"].mean()),
           "hit_vs_control": float((tr[col] > 0).mean()) if tr[col].notna().any() else float("nan")}
    out["by_year"] = {}
    for y, g in per.groupby(per.index.year):
        ym, yse = newey_west(g.to_numpy(), lags)
        out["by_year"][int(y)] = {"sessions": int(len(g)), "mean": float(g.mean()), "t": ym / yse if yse else None}
    top5 = per.sort_values(ascending=False).index[:5]
    rest = per.drop(top5)
    rm, rse = newey_west(rest.to_numpy(), lags)
    out["drop_best5"] = {"mean": rm, "t": rm / rse if rse else None}
    return out


def versus(tr: pd.DataFrame, arm: str, base: str, k: int) -> dict:
    col = f"exc{k}"
    a = session_series(tr[tr["arm"] == arm], col)
    b = session_series(tr[tr["arm"] == base], col)
    idx = a.index.union(b.index)
    diff = a.reindex(idx).fillna(0.0) - b.reindex(idx).fillna(0.0)
    m, se = newey_west(diff.to_numpy(), max(1, k))
    # same name-day pairs: how much earlier/cheaper the arm bought
    x = tr[tr["arm"] == arm].set_index(["day", "symbol"])
    y = tr[tr["arm"] == base].set_index(["day", "symbol"])
    both = x.join(y, how="inner", lsuffix="_a", rsuffix="_b")
    only = x.index.difference(y.index)
    return {"sessions": int(len(idx)), "mean_diff": m, "se": se, "t": m / se if se else None,
            "pairs_same_name_day": int(len(both)),
            "pair_minutes_earlier_median": float((both["decision_b"] - both["decision_a"]).median()) if len(both) else None,
            "pair_price_advantage_median": float((both["entry_b"] / both["entry_a"] - 1).median()) if len(both) else None,
            "arm_only_name_days": int(len(only)),
            "arm_only_mean_excess": float(x.loc[only, col].mean()) if len(only) else None,
            "arm_in_pairs_mean_excess": float(both[f"{col}_a"].mean()) if len(both) else None,
            "base_in_pairs_mean_excess": float(both[f"{col}_b"].mean()) if len(both) else None}


def verdict(s: dict, holm_p: float, years: tuple[int, ...]) -> str:
    m, hi, mde = s["mean_excess"], s["hi95"], s["mde80"]
    yrs = [s["by_year"].get(y, {}).get("mean") for y in years]
    pos_years = sum(1 for v in yrs if v is not None and v > 0)
    if (m > 0 and holm_p < 0.05 and pos_years >= min(3, len(years)) and (s["drop_best5"]["mean"] or 0) > 0):
        return "Works"
    if hi < 0.005 or (m <= 0 and mde <= 0.01):
        return "Doesn't work"
    eff = max(abs(m), 0.005)
    need = int(np.ceil(s["sessions"] * (2.8 * s["se"] / eff) ** 2)) - s["sessions"]
    return f"Can't tell yet (needs about {max(need, 0)} more sessions with trades)"


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, ps[k] * (len(order) - r)))
        out[k] = run
    return out


def describe_timing(tr: pd.DataFrame) -> dict:
    out = {}
    for arm, g in tr.groupby("arm"):
        out[arm] = {"entries": int(len(g)), "name_days": int(g[["day", "symbol"]].drop_duplicates().shape[0]),
                    "median_time": str(g["time"].sort_values().iloc[len(g) // 2]),
                    "median_minutes_after_low": float(g["low_age"].median()),
                    "median_entry_off_low_pct": float((g["entry"] / g["low"] - 1).median() * 100),
                    "median_entry_off_low_atr": float(((g["entry"] - g["low"]) / g["atr"]).median()),
                    "median_drop_at_low_pct": float((g["low"] / g["prev_close"] - 1).median() * 100)}
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--period", choices=sorted(PERIODS), required=True)
    args = ap.parse_args()
    first, last = PERIODS[args.period]
    trades_path = DATA / f"trades_{args.period}.parquet"
    results_path = HERE / f"results_{args.period}.json"
    if args.period == "test" and (trades_path.exists() or results_path.exists()):
        raise SystemExit("test outputs exist; the test is run once")
    t0 = time_mod.time()
    pools = pd.read_parquet(DATA / "pools.parquet")
    sessions = trading_days(date(2021, 6, 1), last)
    vol, cur = pass_one(sessions, pools)
    vbase, pace = baselines(vol, cur, sessions)
    feats = daily_features()
    feat_days = set(feats.index.get_level_values(0))
    ident = pd.read_parquet(IDENTITY, columns=["sec_id", "snapshot_month", "modern_sector", "modern_industry"])
    ident["snapshot_month"] = pd.to_datetime(ident["snapshot_month"])
    pool_by = {s.date(): list(g["symbol"]) for s, g in pools.groupby("session")}
    days = [d for d in trading_days(first, last) if d in pool_by]
    rows, stats, skipped = [], [], {"half_day": 0, "no_minutes": 0}
    print(f"setup {time_mod.time() - t0:.0f}s; {len(days)} sessions", flush=True)
    for n, day in enumerate(days, 1):
        if session_minutes(day) != FULL_MIN:
            skipped["half_day"] += 1
            continue
        if not minute_path(day).exists():
            skipped["no_minutes"] += 1
            continue
        ts = pd.Timestamp(day)
        syms, M = load_minutes(day)
        if ts not in feat_days:
            skipped["no_minutes"] += 1
            continue
        pg = peer_groups(ident, ts.replace(day=1), pool_by[day], pool_by[day])   # peers from the session's own pool
        r, st = evaluate_day(day, syms, M, feats.loc[ts], pool_by[day], vbase.loc[ts], pace.loc[ts], pg)
        rows.extend(r)
        stats.append({"day": ts, **st, "peers_ge3": sum(len(v) >= MIN_PEERS for v in pg.values())})
        if n % 100 == 0:
            print(f"  {n}/{len(days)} sessions, {len(rows)} entries, {time_mod.time() - t0:.0f}s", flush=True)
    tr = pd.DataFrame(rows)
    st = pd.DataFrame(stats)
    tr.to_parquet(trades_path, index=False)
    years = tuple(y for y in TEST_YEARS) if args.period == "test" else (2021, 2022)
    res = {"period": args.period, "first": str(first), "last": str(last), "sessions": len(st), "skipped": skipped,
           "pool_rows": int(st["pool"].sum()), "valid_rows": int(st["valid"].sum()),
           "missing_minutes": int(st["missing_minutes"].sum()), "open_mismatch": int(st["open_mismatch"].sum()),
           "bad_inputs": int(st["bad_inputs"].sum()), "pool_names_with_3_peers_share": float(st["peers_ge3"].sum()
                                                                                             / st["pool"].sum()),
           "dropped_returns": {k: int(tr[f"ret{k}"].isna().sum()) for k in HORIZONS},
           "timing": describe_timing(tr), "arms": {}, "versus_B0": {}}
    for arm in ARMS:
        g = tr[tr["arm"] == arm]
        res["arms"][arm] = {k: summarize(g, k) for k in HORIZONS}
    ps = {a: res["arms"][a][PRIMARY]["p"] if res["arms"][a][PRIMARY]["mean_excess"] > 0 else 1.0 for a in TESTED}
    hp = holm(ps)
    res["holm_p_primary"] = hp
    res["verdicts_primary"] = {a: verdict(res["arms"][a][PRIMARY], hp[a], years) for a in TESTED}
    for arm in ("E1", "E2", "E3", "B1", "C0"):
        res["versus_B0"][arm] = {k: versus(tr, arm, "B0", k) for k in HORIZONS}
    res["elapsed_s"] = round(time_mod.time() - t0)
    results_path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verdicts": res["verdicts_primary"], "timing": res["timing"]}, indent=1, default=float))
    for arm in ARMS:
        s = res["arms"][arm]
        print(arm, " | ".join(f"d+{k}: {s[k]['mean_excess'] * 100:+.2f}% (t {s[k]['t']:+.1f}, n {s[k]['trades']}, "
                                f"MDE {s[k]['mde80'] * 100:.2f}%)" for k in HORIZONS))


if __name__ == "__main__":
    main()
