"""Pre-registered historical test of group-state@1: H1, H2 (Families A and B) and H4 (stock level).

Spec: research/group_state_2026-11-30/PREREG.md (rules fixed 2026-11-30 01:20 ET; H4/H5 16:45 ET,
before this file ran). VALIDATION ONLY: decision dates 2017-01-01 .. 2026-05-14 minus h sessions;
the sealed window is never read. Writes out/03_results.json and out/03_report.md.

    PYTHONPATH=. .venv/bin/python research/group_state_2026-11-30/03_historical_test.py
"""
from __future__ import annotations

import json
import math
import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from signals.group_state import state as S  # noqa: E402
from signals.group_state.mechanical import pca_baskets  # noqa: E402

BARS = REPO / "Data/research/bars_1d_sip_adj_pit"
SECURITIES = REPO / "Data/research/pit_universe/securities.parquet"
SECTORS = REPO / "Data/research/sector_history_pit/sector_assignments_pit.parquet"
OUT = Path(__file__).resolve().parent / "out"
VAL_START, VAL_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2026-05-14")
HORIZONS = (10, 20)
LIQUID_N, MIN_PX = 1500, 5.0
LOOKBACK = 150            # sessions of history before a month for the rolling components
N_BOOT, N_PLACEBO, N_PLACEBO_H4 = 1000, 1000, 200
MIN_SHIFT = 63
BLOCKS = [("pre_2022", None, "2022-01-01"), ("2022_bear", "2022-01-01", "2023-01-01"),
          ("2023_recovery", "2023-01-01", "2024-01-01"), ("2024_trend", "2024-01-01", "2025-01-01"),
          ("2025_chop", "2025-01-01", "2026-01-01"), ("2026_rotation", "2026-01-01", "2026-05-15")]
RNG = np.random.default_rng(20261130)


def log(msg):
    print(f"[{_time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ data
def load_all():
    sec = pd.read_parquet(SECURITIES)
    sec = sec[(sec["kind"] == "stock") & sec["alias_of"].isna()]
    bars = {}
    for sid in sec["sec_id"]:
        p = BARS / f"{sid}.parquet"
        if p.exists():
            d = S.load_bars(p, start="2016-01-01")
            if len(d) >= 60:
                bars[sid] = d
    spy = S.load_bars(BARS / "SPY.parquet", start="2016-01-01")
    return bars, spy


def monthly_liquid(bars, sessions, months):
    """Per month start: top LIQUID_N by median dollar volume of the 60 sessions before it, lagged close >= $5."""
    close = pd.DataFrame({t: d["close"] for t, d in bars.items()}).reindex(sessions)
    dv = pd.DataFrame({t: d["close"] * d["volume"] for t, d in bars.items()}).reindex(sessions)
    out = {}
    for m in months:
        prior = sessions[sessions < m]
        if len(prior) < 60:
            continue
        w = prior[-60:]
        med = dv.loc[w].median()
        cnt = dv.loc[w].notna().sum()
        px = close.loc[prior[-1]]
        ok = (cnt >= 40) & (px >= MIN_PX)
        out[m] = med[ok].sort_values(ascending=False).head(LIQUID_N).index.tolist()
    return out


def forward_returns(bars, sessions, spy, h):
    """open(t+1) -> close(t+h) per ticker (delisted: last close), corporate-action windows void; minus SPY."""
    opn = pd.DataFrame({t: d["open"] for t, d in bars.items()}).reindex(sessions)
    cls = pd.DataFrame({t: d["close"] for t, d in bars.items()}).reindex(sessions)
    # Corporate-action flags from each ticker's OWN bars: a missing day (halt, delisting, not yet
    # listed) is not a flag. (A first draft flagged reindexed gaps, which would have voided every
    # window past a delisting instead of exiting at the last close: survivorship. Fixed before any
    # result was produced.)
    flag = pd.DataFrame({t: (d["close"].pct_change(fill_method=None).notna() & S.guarded_returns(d).isna()).astype(float)
                         for t, d in bars.items()}).reindex(sessions).fillna(0.0)
    entry = opn.shift(-1)
    exit_ = cls.ffill().shift(-h)
    fwd = exit_ / entry - 1.0
    void = flag[::-1].rolling(h, min_periods=1).sum()[::-1].shift(-1) > 0     # flagged session in t+1..t+h
    fwd = fwd.where(~void)
    s_fwd = spy["close"].reindex(sessions).shift(-h) / spy["open"].reindex(sessions).shift(-1) - 1.0
    return fwd, s_fwd


# ------------------------------------------------------------------ groups
def build_groups(panel, liquid, months, sessions, spy_ret):
    """{(family, group_id, month): members} for Family B (PCA) and Family A (confident sectors)."""
    groups = {}
    sec = pd.read_parquet(SECTORS)
    sec["snapshot_month"] = pd.to_datetime(sec["snapshot_month"])
    sec = sec[(sec["correlation"] - sec["runner_up_corr"].fillna(-1)) >= 0.05]
    for m in months:
        if m not in liquid:
            continue
        names = [t for t in liquid[m] if t in panel["ret"].columns]
        prior = sessions[sessions < m][-120:]
        for gid, mem in pca_baskets(panel["ret"].loc[prior, names], spy_ret.loc[prior]).items():
            groups[("B", gid, m)] = mem
        sm = sec[sec["snapshot_month"] == m]
        sm = sm[sm["sec_id"].isin(set(names))]
        for etf, g in sm.groupby("sector_etf"):
            if len(g) >= 20:
                groups[("A", etf, m)] = g["sec_id"].tolist()
    return groups


def group_rows(panel, groups, sessions, spy_ret, fwd, s_fwd):
    rows = []
    month_sessions = {}
    for (fam, gid, m), mem in groups.items():
        if m not in month_sessions:
            end = m + pd.offsets.MonthBegin(1)
            in_m = sessions[(sessions >= m) & (sessions < end)]
            start_i = max(0, sessions.get_loc(in_m[0]) - LOOKBACK) if len(in_m) else 0
            month_sessions[m] = (in_m, sessions[start_i: sessions.get_loc(in_m[-1]) + 1] if len(in_m) else in_m)
        in_m, span = month_sessions[m]
        if not len(in_m):
            continue
        sub = {k: v.loc[span, mem] for k, v in panel.items()}
        c = S.group_components(sub, mem, spy_ret.loc[span], min_members=20).loc[in_m]
        for h in HORIZONS:
            g = fwd[h].loc[in_m, mem]
            c[f"fwd{h}"] = g.mean(axis=1).where(g.notna().sum(axis=1) >= 20) - s_fwd[h].loc[in_m]
        c["family"], c["group_id"], c["month"] = fam, gid, m
        rows.append(c[["family", "group_id", "month", "state", "n_flags", "rel_slope20", "rel_ret_60",
                       "fwd10", "fwd20"]])
    return pd.concat(rows).rename_axis("session").reset_index()


# ------------------------------------------------------------------ statistics
def in_validation(df, sessions, h):
    last_ok = sessions[sessions <= VAL_END][-(h + 1)]          # t + h sessions stays inside validation
    return df[(df["session"] >= VAL_START) & (df["session"] <= last_ok)]


def week_blocks(dates: pd.Series, h: int) -> np.ndarray:
    wk = (dates - pd.Timestamp("2016-12-26")).dt.days // 7
    return (wk // math.ceil(h / 5)).to_numpy()


def boot_mean(values, blocks, n=N_BOOT):
    v = pd.Series(values).reset_index(drop=True)
    b = pd.Series(blocks).reset_index(drop=True)
    sums, cnts = v.groupby(b).sum(), v.groupby(b).count()
    ub = sums.index.to_numpy()
    draws = RNG.integers(0, len(ub), size=(n, len(ub)))
    s, c = sums.to_numpy()[draws].sum(1), cnts.to_numpy()[draws].sum(1)
    est = s / c
    return float(v.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), float(est.std())


def boot_diff(a_vals, a_blocks, b_vals, b_blocks, n=N_BOOT):
    A = pd.DataFrame({"v": a_vals, "b": a_blocks}).groupby("b")["v"].agg(["sum", "count"])
    B = pd.DataFrame({"v": b_vals, "b": b_blocks}).groupby("b")["v"].agg(["sum", "count"])
    ub = np.union1d(A.index, B.index)
    A, B = A.reindex(ub, fill_value=0), B.reindex(ub, fill_value=0)
    draws = RNG.integers(0, len(ub), size=(n, len(ub)))
    est = A["sum"].to_numpy()[draws].sum(1) / A["count"].to_numpy()[draws].sum(1) \
        - B["sum"].to_numpy()[draws].sum(1) / B["count"].to_numpy()[draws].sum(1)
    point = float(np.mean(a_vals) - np.mean(b_vals))
    return point, float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), float(est.std())


def placebo_breakdown_mean(df, h, sessions, n=N_PLACEBO):
    """Shift each group's state series (all validation sessions) by >= 63 sessions, circularly."""
    val = sessions[(sessions >= VAL_START) & (sessions <= VAL_END)]
    pos = pd.Series(np.arange(len(val)), index=val)
    piv = df.pivot_table(index="session", columns="group_id", values="state", aggfunc="first").reindex(val)
    fw = df.pivot_table(index="session", columns="group_id", values=f"fwd{h}", aggfunc="first").reindex(val)
    st, fv = piv.to_numpy(), fw.to_numpy()
    T = len(val)
    out = np.empty(n)
    for i in range(n):
        shifts = RNG.integers(MIN_SHIFT, T - MIN_SHIFT, size=st.shape[1])
        rolled = np.column_stack([np.roll(st[:, j], shifts[j]) for j in range(st.shape[1])])
        mask = (rolled == "BREAKDOWN") & ~np.isnan(fv)
        out[i] = fv[mask].mean() if mask.any() else np.nan
    return out


def h1(df, sessions, fam):
    res = {}
    for h in HORIZONS:
        d = in_validation(df[df["family"] == fam], sessions, h).dropna(subset=[f"fwd{h}"])
        d = d[d["state"] != "UNKNOWN"]
        blocks = week_blocks(d["session"], h)
        bd, nm = d["state"] == "BREAKDOWN", d["state"] == "NORMAL"
        m, lo, hi, se = boot_mean(d.loc[bd, f"fwd{h}"], blocks[bd.to_numpy()])
        dm, dlo, dhi, dse = boot_diff(d.loc[bd, f"fwd{h}"], blocks[bd.to_numpy()], d.loc[nm, f"fwd{h}"], blocks[nm.to_numpy()])
        plac = placebo_breakdown_mean(d, h, sessions)
        by_block = {}
        for name, lo_d, hi_d in BLOCKS:
            sel = bd & (d["session"] < pd.Timestamp(hi_d)) & ((d["session"] >= pd.Timestamp(lo_d)) if lo_d else True)
            by_block[name] = {"n": int(sel.sum()), "mean": float(d.loc[sel, f"fwd{h}"].mean()) if sel.any() else None}
        by_state = d.groupby("state")[f"fwd{h}"].agg(["count", "mean"]).to_dict(orient="index")
        res[h] = {"n_rows": int(len(d)), "n_breakdown": int(bd.sum()), "share_breakdown": float(bd.mean()),
                  "breakdown_mean": m, "ci": [lo, hi], "mde": 2.8 * se,
                  "breakdown_minus_normal": dm, "diff_ci": [dlo, dhi], "diff_mde": 2.8 * dse,
                  "placebo_pct": float(np.nanmean(plac > m) * 100), "placebo_mean": float(np.nanmean(plac)),
                  "by_block": by_block, "neg_blocks": int(sum(1 for v in by_block.values() if v["mean"] is not None and v["mean"] < 0)),
                  "by_state": {k: {"n": int(v["count"]), "mean": float(v["mean"])} for k, v in by_state.items()}}
        res[h]["pass_rule"] = bool(h == 20 and hi < 0 and res[h]["placebo_pct"] >= 95 and res[h]["neg_blocks"] >= 4)
    return res


def h2(df, sessions, fam, h=20):
    d = in_validation(df[df["family"] == fam], sessions, h).dropna(subset=[f"fwd{h}", "n_flags", "rel_slope20", "rel_ret_60"])
    coefs = []
    for s, g in d.groupby("session"):
        if len(g) < 8:
            continue
        X = np.column_stack([np.ones(len(g)), g["n_flags"], g["rel_slope20"], g["rel_ret_60"]])
        y = g[f"fwd{h}"].to_numpy()
        try:
            b = np.linalg.lstsq(X, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        coefs.append((s, b[1], b[2], b[3]))
    c = pd.DataFrame(coefs, columns=["session", "b_flags", "b_rel20", "b_rel60"])
    blocks = week_blocks(c["session"], h)
    m, lo, hi, se = boot_mean(c["b_flags"], blocks)
    return {"n_dates": int(len(c)), "b_flags": m, "ci": [lo, hi], "mde": 2.8 * se,
            "b_rel20": float(c["b_rel20"].mean()), "b_rel60": float(c["b_rel60"].mean()), "pass_rule": bool(hi < 0)}


def h4(panel, sector_rows, liquid, groups, sessions, spy_ret, fwd, s_fwd, h=20):
    sc = S.stock_components(panel, spy_ret)
    code = sc["state_code"]
    # membership: stock -> its confident sector, per month
    mem = []
    for (fam, gid, m), ms in groups.items():
        if fam == "A":
            mem.extend((m, t, gid) for t in ms)
    mem = pd.DataFrame(mem, columns=["month", "ticker", "sector"])
    sec_state = sector_rows[sector_rows["family"] == "A"][["session", "group_id", "state"]].rename(
        columns={"group_id": "sector", "state": "sector_state"})
    val = sessions[(sessions >= VAL_START) & (sessions <= sessions[sessions <= VAL_END][-(h + 1)])]
    rel = fwd[h].sub(s_fwd[h], axis=0)
    long = []
    for m, g in mem.groupby("month"):
        end = m + pd.offsets.MonthBegin(1)
        in_m = val[(val >= m) & (val < end)]
        if not len(in_m):
            continue
        cols = [t for t in g["ticker"] if t in code.columns]
        st = code.loc[in_m, cols].stack().rename("stock_code")
        fr = rel.loc[in_m, cols].stack().rename("fwd")
        x = pd.concat([st, fr], axis=1).dropna().reset_index()
        x.columns = ["session", "ticker", "stock_code", "fwd"]
        x["sector"] = x["ticker"].map(dict(zip(g["ticker"], g["sector"])))
        long.append(x)
    L = pd.concat(long).merge(sec_state, on=["session", "sector"], how="inner")
    L = L[L["stock_code"] != S.STATE_CODES["UNKNOWN"]]
    blocks = week_blocks(L["session"], h)
    in_bd = (L["sector_state"] == "BREAKDOWN").to_numpy()
    s_bd = (L["stock_code"] == S.STATE_CODES["BREAKDOWN"]).to_numpy()
    s_ok = L["stock_code"].isin([S.STATE_CODES["NORMAL"], S.STATE_CODES["STRONG"]]).to_numpy()
    a, b = in_bd & s_bd, in_bd & s_ok
    dm, lo, hi, se = boot_diff(L.loc[a, "fwd"], blocks[a], L.loc[b, "fwd"], blocks[b])
    by_block = {}
    for name, lo_d, hi_d in BLOCKS:
        t = (L["session"] < pd.Timestamp(hi_d)) & ((L["session"] >= pd.Timestamp(lo_d)) if lo_d else True)
        t = t.to_numpy()
        if (a & t).any() and (b & t).any():
            by_block[name] = float(L.loc[a & t, "fwd"].mean() - L.loc[b & t, "fwd"].mean())
    # placebo: shift each stock's own state series by >= 63 sessions
    piv = code.loc[val]
    T = len(val)
    pos = {s: i for i, s in enumerate(val)}
    Lp = L.assign(i=L["session"].map(pos), j=L["ticker"].map({t: k for k, t in enumerate(piv.columns)}))
    arr = piv.to_numpy()
    plac = []
    for _ in range(N_PLACEBO_H4):
        sh = RNG.integers(MIN_SHIFT, T - MIN_SHIFT, size=arr.shape[1])
        new_i = (Lp["i"].to_numpy() - sh[Lp["j"].to_numpy()]) % T
        sc_p = arr[new_i, Lp["j"].to_numpy()]
        ap = in_bd & (sc_p == S.STATE_CODES["BREAKDOWN"])
        bp = in_bd & np.isin(sc_p, [S.STATE_CODES["NORMAL"], S.STATE_CODES["STRONG"]])
        if ap.any() and bp.any():
            plac.append(L["fwd"].to_numpy()[ap].mean() - L["fwd"].to_numpy()[bp].mean())
    plac = np.asarray(plac)
    out_bd = ~in_bd & s_bd & L["sector_state"].isin(["NORMAL", "STRONG"]).to_numpy()
    res = {"n_rows": int(len(L)), "n_stock_bd_in_sector_bd": int(a.sum()), "n_stock_ok_in_sector_bd": int(b.sum()),
           "diff": dm, "ci": [lo, hi], "mde": 2.8 * se, "placebo_pct": float(np.mean(plac > dm) * 100),
           "placebo_mean": float(plac.mean()), "by_block": by_block,
           "neg_blocks": int(sum(1 for v in by_block.values() if v < 0)),
           "mean_stock_bd_in_sector_bd": float(L.loc[a, "fwd"].mean()),
           "mean_stock_ok_in_sector_bd": float(L.loc[b, "fwd"].mean()),
           "h4b_stock_bd_sector_ok_mean": float(L.loc[out_bd, "fwd"].mean()) if out_bd.any() else None,
           "h4b_n": int(out_bd.sum())}
    res["pass_rule"] = bool(hi < 0 and res["placebo_pct"] >= 95 and res["neg_blocks"] >= 4)
    return res


def main() -> int:
    OUT.mkdir(exist_ok=True)
    log("loading PIT bars")
    bars, spy = load_all()
    sessions = spy.loc["2016-01-01":"2026-09-30"].index
    spy_ret = spy["close"].pct_change().reindex(sessions)
    months = pd.date_range("2017-01-01", "2026-05-01", freq="MS")
    log(f"{len(bars)} securities; liquid universe per month")
    liquid = monthly_liquid(bars, sessions, months)
    names = sorted(set().union(*liquid.values()))
    bars = {t: bars[t] for t in names}
    log(f"{len(names)} names ever liquid; panel + forward returns")
    panel = S.build_panel(bars)
    panel = {k: v.reindex(sessions) for k, v in panel.items()}
    fwd, s_fwd = {}, {}
    for h in HORIZONS:
        fwd[h], s_fwd[h] = forward_returns(bars, sessions, spy, h)
    log("groups (PCA baskets + confident sectors)")
    groups = build_groups(panel, liquid, months, sessions, spy_ret)
    log(f"{len(groups)} group-months; components")
    rows = group_rows(panel, groups, sessions, spy_ret, fwd, s_fwd)
    rows.to_parquet(OUT / "03_group_rows.parquet", index=False)
    results = {"spec": "PREREG.md group-state@1", "validation": [str(VAL_START.date()), str(VAL_END.date())],
               "n_group_months": len(groups)}
    for fam in ("B", "A"):
        log(f"H1 family {fam}")
        results[f"H1_{fam}"] = h1(rows, sessions, fam)
        log(f"H2 family {fam}")
        results[f"H2_{fam}"] = h2(rows, sessions, fam)
    log("H4 stock level")
    results["H4"] = h4(panel, rows, liquid, groups, sessions, spy_ret, fwd, s_fwd)
    (OUT / "03_results.json").write_text(json.dumps(results, indent=2, default=str))
    log("done")
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
