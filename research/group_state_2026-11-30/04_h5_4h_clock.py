"""H5 (PREREG extension, registered 2026-11-30 16:45 ET): does a 4H clock flag group breakdowns earlier,
and at what cost in false alarms? VALIDATION ONLY. Family A (confident correlation sectors).

Same group-state@1 code on 4H bars (two per session; first bar starts 10:00 ET, the afternoon bar may
carry an after-hours print; known gaps), same bar COUNTS as the daily rule, so every window covers about
half the calendar time. Decisions at each 4H close; outcome = next 4H open -> daily close of session
t+h, minus SPY over the same span. Compared with the daily clock's rows from 03 (same sectors, months).

    PYTHONPATH=. .venv/bin/python research/group_state_2026-11-30/04_h5_4h_clock.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("hist", HERE / "03_historical_test.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
S = H.S
from strategies.momentum_expansion.data.bars import resample_1h_to_4h  # noqa: E402

BARS_1H = H.REPO / "Data/research/bars_1h_sip_adj"
OUT = HERE / "out"
MIN_SHIFT_BARS = 2 * H.MIN_SHIFT


def load_4h(tickers):
    out = {}
    for t in tickers:
        p = BARS_1H / f"{t}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["timestamp", "open", "high", "low", "close", "volume"])
        d = d.set_index(pd.to_datetime(d["timestamp"], utc=True)).drop(columns="timestamp").sort_index()
        d = d[d.index >= "2016-06-01"]
        if len(d) < 200:
            continue
        b = resample_1h_to_4h(d)
        b.index = pd.DatetimeIndex(b.index).tz_convert("America/New_York").tz_localize(None)
        out[t] = b[~b.index.duplicated(keep="last")]
    return out


def onsets(state: pd.Series, quiet: int) -> pd.DatetimeIndex:
    """First BREAKDOWN after >= ``quiet`` consecutive non-BREAKDOWN observations."""
    bd = (state == "BREAKDOWN").to_numpy()
    out, run = [], quiet
    for i, x in enumerate(bd):
        if x and run >= quiet:
            out.append(state.index[i])
        run = 0 if x else run + 1
    return pd.DatetimeIndex(out)


def main() -> int:
    H.log("daily data + Family A groups (as in 03)")
    bars, spy = H.load_all()
    sessions = spy.loc["2016-01-01":"2026-09-30"].index
    spy_ret = spy["close"].pct_change().reindex(sessions)
    months = pd.date_range("2017-01-01", "2026-05-01", freq="MS")
    liquid = H.monthly_liquid(bars, sessions, months)
    names = sorted(set().union(*liquid.values()))
    dbars = {t: bars[t] for t in names}
    dpanel = {k: v.reindex(sessions) for k, v in S.build_panel(dbars).items()}
    groups = {k: v for k, v in H.build_groups(dpanel, liquid, months, sessions, spy_ret).items() if k[0] == "A"}
    members = sorted({t for v in groups.values() for t in v})
    H.log(f"{len(groups)} sector-months, {len(members)} names; loading 1H -> 4H")
    b4 = load_4h(members + ["SPY"])
    if "SPY" not in b4:
        raise RuntimeError("SPY 1H bars missing")
    idx4 = b4["SPY"].index
    panel4 = {k: v.reindex(idx4) for k, v in S.build_panel({t: b for t, b in b4.items() if t != "SPY"}).items()}
    spy4 = b4["SPY"]["close"].pct_change(fill_method=None)
    sess_of_bar = pd.Series(pd.DatetimeIndex(idx4).normalize(), index=idx4)
    # outcome: next 4H open -> daily close of session(bar) + h; void if a flagged session in the window
    dclose = pd.DataFrame({t: dbars[t]["close"] for t in members if t in dbars}).reindex(sessions)
    dflag = pd.DataFrame({t: (dbars[t]["close"].pct_change(fill_method=None).notna() & S.guarded_returns(dbars[t]).isna()).astype(float)
                          for t in members if t in dbars}).reindex(sessions).fillna(0.0)
    open4 = pd.DataFrame({t: b4[t]["open"] for t in panel4["ret"].columns}).reindex(idx4)
    entry = open4.shift(-1)
    spy_entry = b4["SPY"]["open"].shift(-1)
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    rows = []
    month_span = {}
    for (fam, gid, m), mem in groups.items():
        mem = [t for t in mem if t in panel4["ret"].columns]
        if len(mem) < 20:
            continue
        end = m + pd.offsets.MonthBegin(1)
        in_m = idx4[(idx4 >= m) & (idx4 < end)]
        if not len(in_m):
            continue
        i0 = max(0, idx4.get_loc(in_m[0]) - 2 * H.LOOKBACK)
        span = idx4[i0: idx4.get_loc(in_m[-1]) + 1]
        sub = {k: v.loc[span, mem] for k, v in panel4.items()}
        c = S.group_components(sub, mem, spy4.loc[span], min_members=20).loc[in_m]
        sess = sess_of_bar.loc[in_m]
        for h in H.HORIZONS:
            p_exit = pos.reindex(sess).to_numpy() + h
            ok = p_exit < len(sessions)
            exit_sess = np.where(ok, sessions[np.minimum(p_exit, len(sessions) - 1)], pd.NaT)
            ex = dclose.ffill().reindex(pd.DatetimeIndex(exit_sess))[mem].to_numpy()
            en = entry.loc[in_m, mem].to_numpy()
            fr = ex / en - 1.0
            # void windows containing a flagged session (session(bar) .. exit]
            cum = dflag[mem].cumsum()
            f_end = cum.reindex(pd.DatetimeIndex(exit_sess)).to_numpy()
            f_start = cum.reindex(sess).to_numpy()
            fr[(f_end - f_start) > 0] = np.nan
            g = pd.DataFrame(fr, index=in_m)
            spy_ex = spy["close"].reindex(pd.DatetimeIndex(exit_sess)).to_numpy()
            spy_fr = spy_ex / spy_entry.loc[in_m].to_numpy() - 1.0
            c[f"fwd{h}"] = (g.mean(axis=1).where(g.notna().sum(axis=1) >= 20) - spy_fr).to_numpy()
        c["family"], c["group_id"], c["month"], c["session_of_bar"] = "A", gid, m, sess.to_numpy()
        rows.append(c[["family", "group_id", "month", "session_of_bar", "state", "n_flags", "fwd10", "fwd20"]])
    r4 = pd.concat(rows).rename_axis("bar").reset_index()
    r4.to_parquet(OUT / "04_group_rows_4h.parquet", index=False)

    H.log("H1 on the 4H clock")
    res = {}
    last_ok = sessions[sessions <= H.VAL_END][-(20 + 1)]
    v = r4[(r4["session_of_bar"] >= H.VAL_START) & (r4["session_of_bar"] <= last_ok)].dropna(subset=["fwd20"])
    v = v[v["state"] != "UNKNOWN"]
    blocks = H.week_blocks(v["session_of_bar"], 20)
    bd = (v["state"] == "BREAKDOWN").to_numpy()
    m_, lo, hi, se = H.boot_mean(v.loc[bd, "fwd20"], blocks[bd])
    # placebo: shift each sector's 4H state series by >= 126 bars
    piv = v.pivot_table(index="bar", columns="group_id", values="state", aggfunc="first")
    fw = v.pivot_table(index="bar", columns="group_id", values="fwd20", aggfunc="first").reindex(piv.index)
    st, fv = piv.to_numpy(), fw.to_numpy()
    T = len(piv)
    plac = []
    for _ in range(H.N_PLACEBO):
        sh = H.RNG.integers(MIN_SHIFT_BARS, T - MIN_SHIFT_BARS, size=st.shape[1])
        rolled = np.column_stack([np.roll(st[:, j], sh[j]) for j in range(st.shape[1])])
        mask = (rolled == "BREAKDOWN") & ~np.isnan(fv)
        plac.append(fv[mask].mean())
    plac = np.asarray(plac)
    by_block = {}
    for name, lo_d, hi_d in H.BLOCKS:
        sel = bd & (v["session_of_bar"] < pd.Timestamp(hi_d)).to_numpy() & ((v["session_of_bar"] >= pd.Timestamp(lo_d)).to_numpy() if lo_d else True)
        by_block[name] = float(v.loc[sel, "fwd20"].mean()) if sel.any() else None
    res["h1_4h"] = {"n_rows": int(len(v)), "breakdown_mean": m_, "ci": [lo, hi], "mde": 2.8 * se,
                    "placebo_pct": float(np.nanmean(plac > m_) * 100), "by_block": by_block,
                    "neg_blocks": int(sum(1 for x in by_block.values() if x is not None and x < 0)),
                    "by_state": v.groupby("state")["fwd20"].agg(["count", "mean"]).to_dict(orient="index")}
    res["h1_4h"]["pass_rule"] = bool(hi < 0 and res["h1_4h"]["placebo_pct"] >= 95 and res["h1_4h"]["neg_blocks"] >= 4)

    H.log("lead time + false alarms vs the daily clock")
    d = pd.read_parquet(OUT / "03_group_rows.parquet")
    d = d[(d["family"] == "A") & (d["session"] >= H.VAL_START) & (d["session"] <= last_ok)]
    leads, fa_daily, fa_4h, n_on_d, n_on_4 = [], [], [], 0, 0
    for gid, g in d.groupby("group_id"):
        g = g.sort_values("session").drop_duplicates("session").set_index("session")
        g4 = v[v["group_id"] == gid].sort_values("bar").drop_duplicates("bar").set_index("bar")
        on_d = onsets(g["state"], 5)
        on_4 = onsets(g4["state"], 10)
        n_on_d += len(on_d); n_on_4 += len(on_4)
        fa_daily += [bool(g.loc[o, "fwd20"] > 0) for o in on_d if pd.notna(g.loc[o, "fwd20"])]
        fa_4h += [bool(g4.loc[o, "fwd20"] > 0) for o in on_4 if pd.notna(g4.loc[o, "fwd20"])]
        bd4_sess = pd.DatetimeIndex(g4.index[g4["state"] == "BREAKDOWN"]).normalize()
        for o in on_d:
            po = pos.get(o)
            if po is None:
                continue
            lo_s = sessions[max(0, po - 20)]
            w = bd4_sess[(bd4_sess >= lo_s) & (bd4_sess <= o)]
            leads.append(int(po - pos[w.min()]) if len(w) else None)
    lead_vals = [x for x in leads if x is not None]
    res["lead"] = {"daily_onsets": n_on_d, "with_4h_flag_in_prior_20": len(lead_vals),
                   "median_lead_sessions": float(np.median(lead_vals)) if lead_vals else None,
                   "lead_distribution": pd.Series(lead_vals).describe().round(2).to_dict() if lead_vals else None}
    res["false_alarm"] = {"daily_onsets_scored": len(fa_daily), "daily_rate": float(np.mean(fa_daily)) if fa_daily else None,
                          "4h_onsets_scored": len(fa_4h), "4h_rate": float(np.mean(fa_4h)) if fa_4h else None}
    rd = json.loads((OUT / "03_results.json").read_text()).get("H1_A", {}).get("20", {}) if (OUT / "03_results.json").exists() else {}
    res["daily_h1_A_20"] = {k: rd.get(k) for k in ("breakdown_mean", "ci", "placebo_pct", "pass_rule")}
    fa_ok = (res["false_alarm"]["4h_rate"] is not None and res["false_alarm"]["daily_rate"] is not None
             and res["false_alarm"]["4h_rate"] <= res["false_alarm"]["daily_rate"] + 0.10)
    res["prefer_4h"] = bool(res["h1_4h"]["pass_rule"] and (res["lead"]["median_lead_sessions"] or 0) >= 1 and fa_ok)
    (OUT / "04_results.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
