"""Run the frozen tests of 03_preregistration.md once (TA / OPT / confluence / dwell, plus the expiry-scope comparison).

Event rule, outcome, shifted-copy fakes and the bootstrap come unchanged from
research/level_noise_2026-12-08/02_noise_filters.py (visit rule at 1-minute closes).

    .venv/bin/python research/level_scope_2026-12-09/04_tests.py --workers 6
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("nf", REPO / "research/level_noise_2026-12-08/02_noise_filters.py")
nf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(nf)
ET = ZoneInfo("America/New_York")
LEVELS = REPO / "Data" / "research" / "level_scope" / "levels"
MINUTES = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"
OUT = HERE / "outputs"
SCOPES = ("D0", "D01", "D012", "D5", "WEEK")
CONF_K = 0.10
B, SEED = 2000, 7


def bars_for(day: date) -> tuple[pd.DataFrame, int]:
    """Regular-session 1-minute bars on a 0..n-1 minute grid (index i = bar 09:30+i, ending 09:31+i), gaps filled
    flat from the last close; also the count of real (unfilled) bars for the 380-bar early-close rule."""
    b = pd.read_parquet(MINUTES / f"{day:%Y-%m}.parquet", columns=["timestamp", "open", "high", "low", "close"])
    et = b["timestamp"].dt.tz_convert(ET)
    b = b[(et.dt.date == day) & (et.dt.strftime("%H:%M") >= "09:30") & (et.dt.strftime("%H:%M") <= "15:59")]
    m = ((b["timestamp"].dt.tz_convert(ET) - pd.Timestamp(datetime.combine(day, time(9, 30), ET))).dt.total_seconds() // 60)
    b = b.assign(m=m.astype(int)).set_index("m")[["open", "high", "low", "close"]]
    full = b.reindex(range(int(b.index.max()) + 1)) if len(b) else b
    full["close"] = full["close"].ffill()
    for c in ("open", "high", "low"):
        full[c] = full[c].fillna(full["close"])
    return full, len(b)


def ta_tracks(day: date, bars: pd.DataFrame, row: pd.Series) -> list[dict]:
    n = len(bars)
    always, after_or = np.ones(n, bool), np.arange(n) >= 29
    out = [{"name": k, "layer": "TA", "price": float(row[k]), "active": always} for k in ("PDH", "PDL", "PDC")]
    pm = pd.read_parquet(nf.LN / "premarket" / f"{day}.parquet")
    if len(pm):
        out += [{"name": "PMH", "layer": "TA", "price": float(pm["high"].max()), "active": always},
                {"name": "PML", "layer": "TA", "price": float(pm["low"].min()), "active": always}]
    out += [{"name": "ORH", "layer": "TA", "price": float(bars["high"].iloc[:30].max()), "active": after_or},
            {"name": "ORL", "layer": "TA", "price": float(bars["low"].iloc[:30].min()), "active": after_or}]
    return out


def opt_tracks(lv: pd.DataFrame, n: int) -> tuple[list[dict], np.ndarray]:
    """Strike tracks per scope; levels at mark m are active for bars ending after m up to the next mark (incl.).
    Also returns D012 total GEX by bar (NaN before the first mark) for the gamma-sign split."""
    out, gex = [], np.full(n, np.nan)
    lv = lv.assign(bm=[(int(h[:2]) * 60 + int(h[3:])) - (9 * 60 + 30) - 1 for h in lv["mark"]])
    for scope, g in lv.groupby("scope"):
        g = g.sort_values("bm")
        starts = g["bm"].to_numpy() + 1
        ends = np.append(g["bm"].to_numpy()[1:] + 1, n)
        roles: dict[float, np.ndarray] = {}
        names: dict[float, set] = {}
        for (_, r), s0, s1 in zip(g.iterrows(), starts, ends):
            for key, nm in (("call_wall", "CW"), ("put_wall", "PW"), ("nearest_magnet", "MAG"),
                            ("next_magnet_above", "MAG"), ("next_magnet_below", "MAG")):
                k = r[key]
                if pd.notna(k):
                    roles.setdefault(float(k), np.zeros(n, bool))[s0:min(s1, n)] = True
                    names.setdefault(float(k), set()).add(nm)
            if scope == "D012":
                gex[s0:min(s1, n)] = r["total_gex"]
        out += [{"name": "/".join(sorted(names[k])) + f" {k:g}", "layer": f"OPT_{scope}", "price": k, "active": a}
                for k, a in roles.items()]
    return out, gex


def one_day(args: tuple) -> tuple[list, list] | str:
    day, row = args
    lp = LEVELS / f"{day}.parquet"
    if not lp.exists():
        return "no levels"
    bars, n_real = bars_for(day)
    if n_real < 380:
        return "short session"
    atr = float(row["ATR14"])
    if not np.isfinite(atr):
        return "no ATR"
    lv = pd.read_parquet(lp)
    n = len(bars)
    ta = ta_tracks(day, bars, row)
    opt, gex = opt_tracks(lv, n)
    tracks = [{**t, "copy": 0} for t in ta + opt]
    rng = np.random.default_rng([nf.SEED, day.toordinal()])
    fakes = nf.fake_tracks(ta + opt, atr, rng)
    per = len(ta + opt)
    for k in range(nf.N_FAKE):
        for t in fakes[k * per:(k + 1) * per]:
            tracks.append({**t, "copy": k + 1})
    H, band = nf.K_H * atr, np.full(n, nf.K_BAND * atr)
    ends, hi, lo, cl = nf.coarse(bars, 1, 0)
    close = bars["close"].to_numpy()
    ev = []
    by_copy_opt = {}
    for t in tracks:
        if t["layer"] == "OPT_D012":
            by_copy_opt.setdefault(t["copy"], []).append(t)
    for t in tracks:
        for e, side in nf.events(t["price"], t["active"], ends, hi, lo, cl, band, H, "visit"):
            conf = False
            if t["layer"] == "TA":
                conf = any(o["active"][e] and abs(o["price"] - t["price"]) <= CONF_K * atr for o in by_copy_opt.get(t["copy"], []))
            ev.append((day, t["copy"], t["layer"], t["name"], int(e), int(side), nf.outcome(close, e, t["price"], side, H),
                       conf, float(gex[e]) if np.isfinite(gex[e]) else np.nan))
    dw = []
    s10, rest = close[29], close[29:]
    for t in opt:
        if not t["active"][29]:
            continue
        mirror = 2 * s10 - t["price"]
        same = [u["price"] for u in ta + opt if u["layer"] in ("TA", t["layer"]) and u["active"][29]]
        if np.min(np.abs(np.array(same) - mirror)) <= 2 * nf.K_BAND * atr:
            continue
        dw.append((day, t["layer"], float((np.abs(rest - t["price"]) <= nf.K_BAND * atr).mean()),
                   float((np.abs(rest - mirror) <= nf.K_BAND * atr).mean())))
    return ev, dw


# ------------------------------------------------------------------------------------------------ statistics
def excess_boot(g: pd.DataFrame, days: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Real minus fake hold rate, pooled; bootstrap over the given day resamples (rows of idx index `days`)."""
    by = g.groupby(["day", "real"])["held"].agg(["sum", "size"]).unstack("real").reindex(days).fillna(0)
    hr, nr = by[("sum", True)].to_numpy(), by[("size", True)].to_numpy()
    hf, nf_ = by[("sum", False)].to_numpy(), by[("size", False)].to_numpy()
    point = hr.sum() / nr.sum() - hf.sum() / nf_.sum()
    bs = hr[idx].sum(1) / nr[idx].sum(1) - hf[idx].sum(1) / nf_[idx].sum(1)
    return float(point), bs


def summarize(pt: float, bs: np.ndarray, floor_pp: float) -> dict:
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"pp": round(100 * pt, 2), "lo": round(100 * lo, 2), "hi": round(100 * hi, 2),
            "p_one_sided": float((bs <= 0).mean()), "mde80_pp": round(100 * 2.8 * bs.std(ddof=1), 2), "floor_pp": floor_pp}


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, ps[k] * (len(order) - i)))
        out[k] = run
    return out


def verdict(r: dict, p_adj: float) -> str:
    if p_adj < 0.05 and r["lo"] > 0:
        return "Works"
    if r["hi"] < r["floor_pp"]:
        return "Doesn't work"
    return "Can't tell yet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    prereg = (HERE / "03_preregistration.md").read_bytes()
    print("pre-registration sha256", hashlib.sha256(prereg).hexdigest()[:16])
    days = [date.fromisoformat(d) for d in (REPO / "research/options_levels_2026-12-08/history_days.txt").read_text().split()]
    hold = {date.fromisoformat(d) for d in (REPO / "research/es_absorption_2026-12-08/buy_days.txt").read_text().split()}
    daily = nf.daily_table()
    todo = [(d, daily.loc[d]) for d in days if d not in hold and d in daily.index]
    excluded = {"holdout": len([d for d in days if d in hold]), "no daily": len([d for d in days if d not in daily.index])}
    ev_rows, dw_rows = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for (d, _), res in zip(todo, ex.map(one_day, todo, chunksize=8)):
            if isinstance(res, str):
                excluded[res] = excluded.get(res, 0) + 1
                continue
            ev_rows += res[0]
            dw_rows += res[1]
    ev = pd.DataFrame(ev_rows, columns=["day", "copy", "layer", "name", "e", "side", "held", "conf", "gex"])
    dw = pd.DataFrame(dw_rows, columns=["day", "layer", "dwell_real", "dwell_mirror"])
    ev.to_parquet(OUT / "events.parquet", index=False)
    dw.to_parquet(OUT / "dwell.parquet", index=False)
    n_days = ev["day"].nunique()
    print(f"sessions used {n_days}; excluded {excluded}; events {len(ev)}, unresolved {(ev.held < 0).mean():.1%}")

    res = ev[ev.held >= 0].assign(real=lambda x: x["copy"] == 0)
    days_u = np.array(sorted(res["day"].unique()))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(days_u), (B, len(days_u)))
    results = {}
    for name, g, floor in (("H1 TA", res[res.layer == "TA"], 3.0), ("H2 OPT D012", res[res.layer == "OPT_D012"], 3.0),
                           ("H3 confluence", res[(res.layer == "TA") & res.conf], 3.0)):
        pt, bs = excess_boot(g, days_u, idx)
        results[name] = summarize(pt, bs, floor)
        results[name].update({"n_real": int(g.real.sum()), "hold_real": round(g.loc[g.real, "held"].mean(), 4),
                              "hold_fake": round(g.loc[~g.real, "held"].mean(), 4)})
    d012 = dw[dw.layer == "OPT_D012"].groupby("day")[["dwell_real", "dwell_mirror"]].mean()
    diff = (d012.dwell_real - d012.dwell_mirror).reindex(days_u).to_numpy()
    ok = np.isfinite(diff)
    dd = diff[ok]
    ridx = rng.integers(0, len(dd), (B, len(dd)))
    results["H4 dwell D012"] = summarize(float(dd.mean()), dd[ridx].mean(1), 1.0)
    results["H4 dwell D012"].update({"n_levels": int((dw.layer == "OPT_D012").sum()),
                                     "dwell_real": round(d012.dwell_real.mean(), 4), "dwell_mirror": round(d012.dwell_mirror.mean(), 4)})
    adj = holm({k: v["p_one_sided"] for k, v in results.items()})
    print("\nPrimary (Holm over 4; one-sided p, directional hypotheses):")
    for k, v in results.items():
        v["p_holm"], v["verdict"] = round(adj[k], 4), verdict(v, adj[k])
        print(f"  {k}: {v}")

    print("\nScope comparison (secondary):")
    scope_rows = []
    base_pt, base_bs = excess_boot(res[res.layer == "OPT_D012"], days_u, idx)
    for s in SCOPES:
        g = res[res.layer == f"OPT_{s}"]
        if g.empty:
            continue
        have = np.array(sorted(g["day"].unique()))
        sub_idx = rng.integers(0, len(have), (B, len(have)))
        pt, bs = excess_boot(g, have, sub_idx)
        gb = res[(res.layer == "OPT_D012") & res["day"].isin(have)]
        bpt, bbs = excess_boot(gb, have, sub_idx)
        dws = dw[dw.layer == f"OPT_{s}"].groupby("day")[["dwell_real", "dwell_mirror"]].mean()
        dws_b = dw[(dw.layer == "OPT_D012")].groupby("day")[["dwell_real", "dwell_mirror"]].mean()
        common = sorted(set(dws.index) & set(dws_b.index))
        dif_s = (dws.dwell_real - dws.dwell_mirror).reindex(common).to_numpy()
        dif_b = (dws_b.dwell_real - dws_b.dwell_mirror).reindex(common).to_numpy()
        j = rng.integers(0, len(common), (B, len(common)))
        scope_rows.append({
            "scope": s, "sessions": len(have), "events/day": round(g.real.sum() / len(have), 1),
            "excess pp": round(100 * pt, 2), "95%": f"[{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]",
            "minus D012 pp": round(100 * (pt - bpt), 2),
            "diff 95%": f"[{100 * np.percentile(bs - bbs, 2.5):+.2f}, {100 * np.percentile(bs - bbs, 97.5):+.2f}]",
            "dwell diff pp": round(100 * np.nanmean(dif_s), 2),
            "dwell minus D012": f"{100 * (np.nanmean(dif_s) - np.nanmean(dif_b)):+.2f} [{100 * np.percentile(np.nanmean(dif_s[j], 1) - np.nanmean(dif_b[j], 1), 2.5):+.2f}, {100 * np.percentile(np.nanmean(dif_s[j], 1) - np.nanmean(dif_b[j], 1), 97.5):+.2f}]"})
    st = pd.DataFrame(scope_rows)
    print(st.to_string(index=False))
    st.to_csv(OUT / "scope_comparison.csv", index=False)

    # agreement with D012 and gamma share by expiry (structure; no outcomes)
    lv = pd.concat([pd.read_parquet(LEVELS / f"{d}.parquet").assign(day=d) for d in days_u if (LEVELS / f"{d}.parquet").exists()])
    base = lv[lv.scope == "D012"].set_index(["day", "mark"])
    agree = []
    for s in SCOPES:
        x = lv[lv.scope == s].set_index(["day", "mark"]).join(base, rsuffix="_b", how="inner")
        agree.append({"scope": s, "marks": len(x), "expiries": x["n_expiries"].median(),
                      **{k: f"{(x[k] == x[f'{k}_b']).mean():.0%}" for k in ("call_wall", "put_wall", "nearest_magnet")}})
    print("\nSame level as D012 (share of 5-minute marks):\n" + pd.DataFrame(agree).to_string(index=False))
    sh = lv[lv.scope == "D012"].assign(wd=lambda x: pd.to_datetime(x["day"]).dt.strftime("%a"),
                                       yr=lambda x: pd.to_datetime(x["day"]).dt.year)
    have34 = sh[sh["share_3"].fillna(0) + sh["share_4"].fillna(0) > 0]
    cols = [f"share_{k}" for k in range(5)]
    print("\nShare of near-spot gamma by expiry (trading weekdays out; sessions with days 3-4 bought):")
    print((100 * have34.groupby("wd")[cols].mean()).round(1).reindex(["Mon", "Tue", "Wed", "Thu", "Fri"]).to_string())
    print((100 * have34.groupby("yr")[cols].mean()).round(1).to_string())

    print("\nDescriptive (excess pp, real vs fake): by year / weekday / D012 gamma sign")
    res["yr"] = pd.to_datetime(res["day"]).dt.year
    res["wd"] = pd.to_datetime(res["day"]).dt.strftime("%a")
    res["gsign"] = np.where(res["gex"] > 0, "pos", np.where(res["gex"] < 0, "neg", "na"))
    for col in ("yr", "wd", "gsign"):
        for layer in ("TA", "OPT_D012"):
            parts = []
            for v, g in res[res.layer == layer].groupby(col):
                if g.real.sum() < 30:
                    continue
                parts.append(f"{v} {100 * (g.loc[g.real, 'held'].mean() - g.loc[~g.real, 'held'].mean()):+.1f} (n {int(g.real.sum())})")
            print(f"  {col:5s} {layer:8s}: " + "; ".join(parts))
    json.dump({"primary": results, "excluded": excluded, "sessions": int(n_days)},
              open(OUT / "tests.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
