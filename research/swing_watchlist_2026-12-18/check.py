"""Historical check of the Swing Watchlist rules (design: PREREGISTRATION.md in this folder).

Run from the repository root:
    PYTHONPATH=. .venv/bin/python research/swing_watchlist_2026-12-18/check.py                  # original run
    PYTHONPATH=. .venv/bin/python research/swing_watchlist_2026-12-18/check.py --pool 100 --liquidity sip   # addendum A
    PYTHONPATH=. .venv/bin/python research/swing_watchlist_2026-12-18/check.py --pool 1000 --liquidity sip  # addendum B

``--liquidity cache`` (original) ranks on the shared cache's close x volume, which mixes IEX and SIP across names
before 2026-06-03. ``--liquidity sip`` ranks on ``scan.spliced_dollar_volume`` (SIP research cache before the
switch, overlap-checked per name) and leaves funds/ETFs and SPY/QQQ/IWM out of the pool, as the page now does.

Uses the page's own code (compute_feature_arrays, extract_arrays, rank_session), so each session's list is the list
the page would have shown with completed bars. Writes per-pick rows to Data/research/swing_watchlist/check_2026-12-18/
and a summary to results.txt next to this file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.corporate_actions import suspect_sessions  # noqa: E402
from core.swing_watchlist import scan as S  # noqa: E402
from core.swing_watchlist.setups import RULES, columns, compute_feature_arrays  # noqa: E402

START, END = pd.Timestamp("2021-07-01"), pd.Timestamp("2026-09-30")
HOLDS = (5, 10)
OUT_DIR = REPO / "Data" / "research" / "swing_watchlist" / "check_2026-12-18"
HERE = Path(__file__).resolve().parent
MIN_PRICE, TOP_N = S.MIN_PRICE, S.TOP_N
CA_LOOKBACK = S.CA_LOOKBACK
MAX_RET, MIN_RET = 2.0, -0.95


def _flag_positions(df: pd.DataFrame) -> np.ndarray:
    f = suspect_sessions(df.reset_index(drop=True))
    if f.empty:
        return np.array([], int)
    return f.loc[~f["organic"].astype(bool), "idx"].to_numpy(int)


def pass_one(args):
    """Dollar volume, close and eligibility per session (for the pool), no features yet."""
    path, liquidity = args
    try:
        df = S.read_daily(path)
    except Exception:  # noqa: BLE001
        return None
    if df is None or len(df) < RULES.min_history + 2:
        return None
    c, v = df["close"].to_numpy(), df["volume"].to_numpy()
    if liquidity == "sip":
        daily, status = S.spliced_dollar_volume(df, S.read_sip_daily(path.stem))
        daily = daily.to_numpy()
    else:
        daily, status = c * v, "cache"
    dv = pd.Series(daily).shift(1).rolling(S.ADV_SESSIONS).mean().to_numpy()   # all 20 prior sessions present
    n = np.arange(1, len(df) + 1)
    flags = _flag_positions(df)
    ca = np.zeros(len(df), bool)
    for p in flags:   # a flag at row p blocks rows p .. p+CA_LOOKBACK-1 (the page's 250-session lookback)
        ca[p:p + CA_LOOKBACK] = True
    ok = (n >= RULES.min_history + 1) & (c >= MIN_PRICE) & np.isfinite(dv) & ~ca
    sel = ok & (df.index >= START) & (df.index <= END)
    return path.stem, pd.DataFrame({"session": df.index[sel], "dv": dv[sel]}), status


def pass_two(args):
    """Features, list rows and forward outcomes for the sessions where the name is in the pool."""
    path, sessions = args
    df = S.read_daily(path)
    A = columns(compute_feature_arrays(df, RULES))
    idx = df.index
    pos = np.flatnonzero(idx.isin(sessions))
    if not len(pos):
        return None
    rows = pd.DataFrame(S.extract_arrays(A, pos, RULES))
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    flags = _flag_positions(df)
    for hold in HOLDS:
        entry_i, exit_i = pos + 1, pos + hold
        ok = exit_i < n
        ret = np.full(len(pos), np.nan)
        ret[ok] = c[exit_i[ok]] / o[entry_i[ok]] - 1
        bad = np.zeros(len(pos), bool)
        for p in flags:  # a share-count jump inside the forward window (entry .. exit)
            bad |= (p >= entry_i) & (p <= exit_i)
        ret[bad | (ret > MAX_RET) | (ret < MIN_RET)] = np.nan
        rows[f"ret{hold}"] = ret
        rows[f"ca{hold}"] = bad
    rows["atr_pct"] = A["atr_prev"][pos] / c[pos]
    # Plan race for live setups: stop vs first target on daily bars from the next open, 10 sessions.
    for fam in ("pivot", "cont"):
        race_r, race_out = np.full(len(pos), np.nan), np.full(len(pos), "", dtype=object)
        for i, p in enumerate(pos):
            plan = rows.at[i, f"{fam}_plan"]
            if plan is None or p + 10 >= n or not plan["targets"]:
                continue
            entry, stop, t1 = o[p + 1], plan["stop"], plan["targets"][0]["price"]
            risk = entry - stop
            if risk <= 0:            # gapped through the stop at the open
                race_r[i], race_out[i] = -1.0, "gap_stop"
                continue
            res, r = "time", (c[p + 10] - entry) / risk
            for j in range(p + 1, p + 11):
                if l[j] <= stop:     # stop first when both print the same day (conservative)
                    res, r = "stop", -1.0
                    break
                if h[j] >= t1:
                    res, r = "target", (t1 - entry) / risk
                    break
            race_r[i], race_out[i] = r, res
        rows[f"race_r_{fam}"], rows[f"race_out_{fam}"] = race_r, race_out
    rows["ticker"] = path.stem
    keep = [c_ for c_ in rows.columns if not c_.endswith("_plan")]
    return rows[keep]


def newey_west(x: np.ndarray, lags: int = 10) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 5:
        return float("nan"), float("nan")
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    se = np.sqrt(var / n)
    return float(x.mean()), float(se)


def summarize(picks: pd.DataFrame, col: str) -> dict:
    per = picks.groupby("session")[col].mean()
    mean, se = newey_west(per.to_numpy())
    return {"picks": int(picks[col].notna().sum()), "sessions": int(per.notna().sum()), "mean": mean, "se": se,
            "t": mean / se if se else float("nan"), "lo95": mean - 1.96 * se, "hi95": mean + 1.96 * se,
            "hit": float((picks[col] > 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=int, default=1000, help="liquid pool size per session")
    ap.add_argument("--liquidity", choices=("cache", "sip"), default="cache")
    ap.add_argument("--tag", default=None, help="output suffix (default: none for the original run, else pool<N>_<liq>)")
    args = ap.parse_args()
    pool_n = args.pool
    original = args.liquidity == "cache" and pool_n == 1000
    tag = args.tag if args.tag is not None else ("" if original else f"pool{pool_n}_{args.liquidity}")
    out_dir = OUT_DIR / tag if tag else OUT_DIR
    results_path = HERE / (f"results_{tag}.json" if tag else "results.json")
    t0 = time.time()
    paths = sorted(S.BARS_DIR.glob("*.parquet"))
    with ProcessPoolExecutor(max_workers=3) as ex:
        first = [r for r in ex.map(pass_one, [(p_, args.liquidity) for p_ in paths], chunksize=32) if r is not None]
    long = pd.concat([d.assign(ticker=t) for t, d, _ in first], ignore_index=True)
    splice = pd.Series([st for _, _, st in first]).str.split().str[0].value_counts().to_dict()
    excluded_names: set[str] = set()
    if args.liquidity == "sip":
        excluded_names = set(S.fund_symbols(S.load_universe())) | set(S.BENCHMARKS)
        long = long[~long["ticker"].isin(excluded_names) & np.isfinite(long["dv"])]
    long["rank"] = long.groupby("session")["dv"].rank(ascending=False, method="first")
    pool = long[long["rank"] <= pool_n]
    print(f"pass 1: {len(paths)} files, {len(first)} usable, {pool['session'].nunique()} sessions, "
          f"{time.time() - t0:.0f}s", flush=True)
    by_ticker = pool.groupby("ticker")["session"].apply(lambda s: pd.DatetimeIndex(s))
    jobs = [(S.BARS_DIR / f"{t}.parquet", s) for t, s in by_ticker.items()]
    for b in S.BENCHMARKS:
        if b not in by_ticker.index:
            jobs.append((S.BARS_DIR / f"{b}.parquet", pd.DatetimeIndex(pool["session"].unique())))
    with ProcessPoolExecutor(max_workers=3) as ex:
        parts = [r for r in ex.map(pass_two, jobs, chunksize=8) if r is not None]
    xs_all = pd.concat(parts, ignore_index=True)
    print(f"pass 2: {len(xs_all):,} pool rows, {time.time() - t0:.0f}s", flush=True)

    spy = xs_all[xs_all["ticker"] == "SPY"].set_index("session")
    xs = xs_all.merge(pool[["ticker", "session", "dv"]], on=["ticker", "session"])   # pool rows only
    if args.liquidity == "sip":
        xs["dollar_vol20"] = xs["dv"]          # one-feed liquidity for the spotlight term, as on the page
    switch = pd.Timestamp(S.FEED_SWITCH)
    sessions = sorted(xs["session"].unique())
    sess_idx = pd.DatetimeIndex(sessions)
    straddle = (sess_idx >= switch) & (sess_idx <= sess_idx[min(len(sess_idx) - 1, sess_idx.searchsorted(switch) + 21)])
    excluded = set(sess_idx[straddle])
    # matched control: ATR%-decile mean forward return within the session's pool
    xs["decile"] = xs.groupby("session")["atr_pct"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    for hold in HOLDS:
        xs[f"ctl{hold}"] = xs.groupby(["session", "decile"])[f"ret{hold}"].transform("mean")
        xs[f"pool{hold}"] = xs.groupby("session")[f"ret{hold}"].transform("mean")

    actives = []
    for sess, g in xs.groupby("session"):
        if sess in excluded:
            continue
        g = g.set_index("ticker")
        spy_ret63 = float(spy.loc[sess, "ret63"]) if sess in spy.index else 0.0
        cand = S.rank_session(g, spy_ret63, RULES)
        if cand.empty:
            continue
        cand = cand.join(g[[c for c in g.columns if c.startswith(("ret", "ctl", "pool", "ca", "race"))] + ["atr_pct"]])
        cand["session"] = sess
        cand["spy_above50"] = bool(spy.loc[sess, "close"] > spy.loc[sess, "ema50"]) if sess in spy.index else None
        cand["pos"] = np.arange(1, len(cand) + 1)
        piv = cand["family"].eq("pivot")
        cand["race_r"] = np.where(piv, cand["race_r_pivot"], cand["race_r_cont"])
        cand["race_out"] = np.where(piv, cand["race_out_pivot"], cand["race_out_cont"])
        actives.append(cand)
    act = pd.concat(actives).reset_index().rename(columns={"index": "ticker"})
    for hold in HOLDS:
        act[f"ex{hold}"] = act[f"ret{hold}"] - act[f"ctl{hold}"]
        act[f"exp{hold}"] = act[f"ret{hold}"] - act[f"pool{hold}"]
    top = act[act["pos"] <= TOP_N]
    out_dir.mkdir(parents=True, exist_ok=True)
    act.to_parquet(out_dir / "active_setups.parquet", index=False)

    res: dict = {"rules": RULES.__class__.__name__, "pool_n": pool_n, "liquidity": args.liquidity,
                 "names_excluded_funds_benchmarks": len(excluded_names), "splice_status_files": splice,
                 "pool_names_ever": int(pool["ticker"].nunique()),
                 "sessions_used": int(top["session"].nunique()),
                 "sessions_excluded_feed_switch": len(excluded), "ca_dropped_top10": int(top["ca10"].sum()),
                 "elapsed_s": round(time.time() - t0)}
    res["primary_top10_ex10"] = summarize(top, "ex10")
    res["top10_ex5"] = summarize(top, "ex5")
    res["top10_vs_pool10"] = summarize(top, "exp10")
    res["top10_raw10"] = summarize(top, "ret10")
    res["all_active_ex10"] = summarize(act, "ex10")
    res["by_family_ex10"] = {f: summarize(top[top["family"] == f], "ex10") for f in ("pivot", "cont")}
    res["by_kind_ex10"] = {k: summarize(top[top["kind"] == k], "ex10") for k in ("pivot", "pullback", "breakout")}
    res["by_state_ex10"] = {k: summarize(top[top["state"] == k], "ex10") for k in ("trigger", "confirmed")}
    res["by_year_ex10"] = {str(y): summarize(top[top["session"].dt.year == y], "ex10") for y in sorted(top["session"].dt.year.unique())}
    res["by_market_ex10"] = {("spy_above_ema50" if k else "spy_below_ema50"): summarize(top[top["spy_above50"] == k], "ex10")
                             for k in (True, False)}
    res["by_family_market_ex10"] = {f"{f}|{'above' if k else 'below'}": summarize(top[(top["family"] == f) & (top["spy_above50"] == k)], "ex10")
                                    for f in ("pivot", "cont") for k in (True, False)}
    # score ordering inside the live setups: top 10 vs ranks 11+ on the same days
    rest = act[act["pos"] > TOP_N]
    both = top.groupby("session")["ex10"].mean().to_frame("top").join(rest.groupby("session")["ex10"].mean().rename("rest"), how="inner")
    m, se = newey_west((both["top"] - both["rest"]).to_numpy())
    res["top10_minus_rest_ex10"] = {"sessions": len(both), "mean": m, "se": se, "t": m / se if se else None}
    race = top[top["race_out"].astype(str) != ""]
    res["plan_race_top10"] = {"n": int(len(race)), "mean_R": float(race["race_r"].mean()),
                              "outcomes": race["race_out"].value_counts(normalize=True).round(3).to_dict(),
                              "by_family_mean_R": race.groupby("family")["race_r"].mean().round(3).to_dict()}
    res["top10_median_ex10"] = float(top["ex10"].median())
    results_path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
