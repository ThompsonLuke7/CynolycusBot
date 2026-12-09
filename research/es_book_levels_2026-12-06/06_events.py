"""Levels, touches and decision-time measures for the walls-at-levels test, per 03_preregistration.md. NO outcomes.

Reads the ES products of 05_session_artifacts.py, the Alpaca bars of 04_fetch_inputs.py, Amethyst SPY ladder snapshots,
Yahoo ^VIX daily closes and the daily regime vote, as amended (Amendment 1: E16 placebo; Amendment 2: WALL vs the same distance from the best quote earlier in the session). Writes Data/research/es_book_levels/events_k{005,010,020}.parquet
(REAL and PLACEBO events) and events_sessions.json (per-session counts and exclusions).

Implementation details that the pre-registration leaves open (logged in the README):
  * Strike-based options levels (CW, PW, magnets) are tracked by strike: a strike is an active level while the current
    snapshot gives it any of those roles, and keeps its arming state across snapshots. FLIP is one track whose price
    follows the snapshot. TA levels are tracked by type; RND by strike.
  * A SPY-denominated level's ES price is recomputed at every bar with the ratio at that bar; book and volume
    measures for an event use the level's ES price at the event bar.
  * ER and ETF returns use the last bar at or before t (a minute with no trades has no bar).

    .venv/bin/python research/es_book_levels_2026-12-06/06_events.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from signals.market_regime.regime_vote import classify_frame  # noqa: E402
from strategies.dealer_positioning.levels import _core_levels_from_ladder  # noqa: E402

ET = ZoneInfo("America/New_York")
DATA = ROOT / "Data" / "research" / "es_book_levels"
ES_DIR = DATA / "es_sessions"
SNAP_DIR = ROOT / "Data" / "dealer_positioning" / "SPY" / "snapshots"
VIX_PATH = ROOT / "Data" / "research" / "regime_40y" / "raw" / "20261204T2253" / "yahoo_vix.parquet"
REGIME_PATH = ROOT / "Data" / "shared" / "market_regime" / "daily_regime.parquet"
ETFS = ["QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLC", "XLRE", "SMH"]
KS = (0.10, 0.05, 0.20)
SEED = 20261206
NS_MIN = 60_000_000_000
TICK = 0.25
OPT_ORDER = {"CW": 0, "PW": 1, "FLIP": 2, "MAG": 3}
TA_ORDER = {"PDH": 0, "PDL": 1, "PDC": 2, "ONH": 3, "ONL": 4, "ORH": 5, "ORL": 6, "RND": 7}
LAYER_ORDER = {"OPT": 0, "TA": 1, "PLACEBO": 2}


def ns(day: date, hh: int, mm: int) -> int:
    return int(pd.Timestamp(datetime.combine(day, time(hh, mm), ET)).tz_convert("UTC").value)


# ---------------------------------------------------------------------------------------------------- inputs
def minute_closes(day: date) -> tuple[pd.DataFrame, pd.Series]:
    """Close by bar end (UTC ns) per symbol, and each symbol's 09:30 open."""
    m = pd.read_parquet(DATA / "minute_bars" / f"{day.isoformat()}.parquet")
    m["bar_end"] = m["ts"].astype("int64") + NS_MIN
    first = m.sort_values("ts").groupby("symbol").first()
    opens = first["open"].where(first["ts"].astype("int64") == ns(day, 9, 30))
    return m.pivot_table(index="bar_end", columns="symbol", values="close"), opens


def spy_daily() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "spy_daily_raw.parquet")
    d["session"] = d["ts"].dt.tz_convert(ET).dt.date
    d = d.set_index("session").sort_index()
    tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - d["close"].shift()).abs(),
                                                     (d["low"] - d["close"].shift()).abs()))
    return pd.DataFrame({"PDH": d["high"].shift(), "PDL": d["low"].shift(), "PDC": d["close"].shift(),
                         "ATR14": tr.rolling(14).mean().shift()})


def vix_pct() -> pd.Series:
    v = pd.read_parquet(VIX_PATH)["close"].dropna()
    pct = v.rolling(252).apply(lambda w: (w <= w[-1]).mean(), raw=True)
    return pct.set_axis(pd.to_datetime(v.index).date)


def regime_votes() -> pd.Series:
    d = pd.read_parquet(REGIME_PATH)
    c = classify_frame(d)
    return pd.Series(c["regime_vote_count"].to_numpy(), index=pd.to_datetime(d["date"]).dt.date)


def prior(series: pd.Series, day: date):
    s = series[[i < day for i in series.index]]
    return (s.iloc[-1], s.index[-1]) if len(s) else (np.nan, None)


def snapshots(day: date) -> pd.DataFrame:
    """Options levels per snapshot: ts (UTC ns), strikes {strike: roles}, flip."""
    rows = []
    for f in sorted(SNAP_DIR.glob(f"gamma_ladder_{day:%Y%m%d}T*.csv")):
        lad = pd.read_csv(f)
        if lad.empty:
            continue
        core = _core_levels_from_ladder(lad, float(lad["spot"].iloc[0]), 0.9)
        strikes: dict[float, set] = {}
        for key, role in (("call_wall", "CW"), ("put_wall", "PW"), ("nearest_magnet", "MAG"),
                          ("next_magnet_above", "MAG"), ("next_magnet_below", "MAG")):
            if core.get(key) is not None and np.isfinite(core[key]):
                strikes.setdefault(float(core[key]), set()).add(role)
        rows.append({"ts": int(pd.Timestamp(lad["timestamp"].iloc[0]).value), "strikes": strikes,
                     "flip": core.get("gamma_flip")})
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True) if rows else pd.DataFrame(columns=["ts", "strikes", "flip"])


def calibration_cuts() -> tuple[pd.Series, pd.Series]:
    """Median ER and AGREE by minutes since 09:30 across the 160 calibration sessions (no ES, no outcomes)."""
    days = [date.fromisoformat(x) for x in (HERE.parent / "order_flow_2026-12-02" / "03_spy_sessions.txt").read_text().split()]
    ers, ags = [], []
    for d in days:
        closes, opens = minute_closes(d)
        er, ag = context_series(closes, opens, d)
        ers.append(er.set_axis((er.index - ns(d, 9, 30)) // NS_MIN))
        ags.append(ag.set_axis((ag.index - ns(d, 9, 30)) // NS_MIN))
    return pd.concat(ers, axis=1).median(axis=1), pd.concat(ags, axis=1).median(axis=1)


def context_series(closes: pd.DataFrame, opens: pd.Series, day: date) -> tuple[pd.Series, pd.Series]:
    """ER_t and AGREE_t at every bar end 09:31..16:00 (last bar at or before t)."""
    grid = np.arange(ns(day, 9, 31), ns(day, 16, 0) + 1, NS_MIN)
    c = closes.reindex(closes.index.union(grid)).sort_index().ffill().reindex(grid)
    spy = pd.concat([pd.Series([opens["SPY"]], index=[ns(day, 9, 30)]), c["SPY"]])
    path = spy.diff().abs().cumsum().iloc[1:]
    er = ((spy.iloc[1:] - opens["SPY"]).abs() / path).replace([np.inf], np.nan)
    spy_sign = np.sign(c["SPY"] - opens["SPY"])
    etf = [s for s in ETFS if s in c and np.isfinite(opens.get(s, np.nan))]
    same = pd.concat([(np.sign(c[s] - opens[s]) == spy_sign) & (spy_sign != 0) for s in etf], axis=1)
    return er, same.mean(axis=1)


# ---------------------------------------------------------------------------------------------------- session state
@dataclass
class Session:
    day: date
    marks: pd.DataFrame
    bars: pd.DataFrame
    book: dict
    aggr: pd.DataFrame
    info: dict
    ratio: pd.Series
    atr: float
    spy_open: float
    pd_levels: dict
    snaps: pd.DataFrame
    er: pd.Series
    agree: pd.Series
    vixy_ret: pd.Series
    vix_pct: float
    regime: float
    mid: dict
    mark_idx: dict
    cache: dict
    excluded: str | None = None


def load_session(day: date, daily: pd.DataFrame, vix: pd.Series, reg: pd.Series) -> Session:
    d = ES_DIR / day.isoformat()
    marks = pd.read_parquet(d / "marks.parquet")
    bars = pd.read_parquet(d / "bars.parquet").set_index("bar_end")
    book_df = pd.read_parquet(d / "book.parquet")
    book = {(m, s): (g["price"].to_numpy(), g["size"].to_numpy()) for (m, s), g in book_df.groupby(["mark", "side"])}
    info = json.loads((d / "session.json").read_text())
    closes, opens = minute_closes(day)
    spy_c = closes["SPY"]
    mid = marks.set_index("mark")["mid"]
    r = (mid / spy_c.reindex(mid.index)).dropna()
    r = r[r.index >= ns(day, 9, 31)]
    ratio = r.expanding().median()
    er, agree = context_series(closes, opens, day)
    grid = er.index
    vixy = closes["VIXY"].reindex(closes.index.union(grid)).sort_index().ffill().reindex(grid) / opens["VIXY"] - 1
    excluded = None
    if info.get("cancel_unknown", 0) > 0 or (marks["ba"] <= marks["bb"]).any():
        excluded = "ES rebuild anomaly"
    elif spy_c.notna().sum() < 380:
        excluded = "SPY bars < 380"
    dl = daily.loc[day]
    return Session(day, marks, bars, book, pd.read_parquet(d / "aggr_volume.parquet"), info, ratio, float(dl["ATR14"]),
                   float(opens["SPY"]), {k: float(dl[k]) for k in ("PDH", "PDL", "PDC")}, snapshots(day), er, agree,
                   vixy, prior(vix, day)[0], prior(reg, day)[0], dict(zip(marks["mark"], marks["mid"])),
                   {m: i for i, m in enumerate(marks["mark"])}, {}, excluded)


def levels_at(s: Session, e: int, with_placebo: bool) -> list[tuple]:
    """Active levels at bar end e: (layer, ident, type, es_price, order_key).

    PLACEBO (Amendment 1, E16 design): every real anchor shifted by ±0.5 ATR_es, kept only if >= 0.10 ATR_es from every
    real level at e."""
    r = s.ratio.get(e)
    if r is None or not np.isfinite(r):
        return []
    real = _real_levels(s, e, r)
    if not with_placebo:
        return real
    atr_es, out = s.atr * r, []
    for _, ident, typ, L, order in real:
        for sign in (1, -1):
            p = L + sign * 0.5 * atr_es
            if all(abs(p - L2) >= 0.10 * atr_es for _, _, _, L2, _ in real):
                out.append(("PLACEBO", ("PLACEBO", str(ident), sign), f"PLACEBO_{typ}", p, (2, order[1], p)))
    return out


def _real_levels(s: Session, e: int, r: float) -> list[tuple]:
    out = []
    for t in ("PDH", "PDL", "PDC"):
        out.append(("TA", ("TA", t), t, s.pd_levels[t] * r, (1, TA_ORDER[t], 0)))
    out.append(("TA", ("TA", "ONH"), "ONH", s.info["onh"], (1, TA_ORDER["ONH"], 0)))
    out.append(("TA", ("TA", "ONL"), "ONL", s.info["onl"], (1, TA_ORDER["ONL"], 0)))
    if e >= ns(s.day, 10, 0):
        orb = s.bars.loc[s.bars.index <= ns(s.day, 10, 0)]
        out.append(("TA", ("TA", "ORH"), "ORH", float(orb["high"].max()), (1, TA_ORDER["ORH"], 0)))
        out.append(("TA", ("TA", "ORL"), "ORL", float(orb["low"].min()), (1, TA_ORDER["ORL"], 0)))
    lo, hi = s.spy_open - 2 * s.atr, s.spy_open + 2 * s.atr
    for k in range(int(np.ceil(lo / 5)), int(np.floor(hi / 5)) + 1):
        out.append(("TA", ("RND", 5.0 * k), "RND", 5.0 * k * r, (1, TA_ORDER["RND"], 5.0 * k)))
    if len(s.snaps):
        i = int(np.searchsorted(s.snaps["ts"].to_numpy(), e, side="right")) - 1
        if i >= 0 and e - s.snaps["ts"].iat[i] <= 15 * NS_MIN:
            for strike, roles in s.snaps["strikes"].iat[i].items():
                typ = min(roles, key=OPT_ORDER.get)
                out.append(("OPT", ("STRIKE", strike), "+".join(sorted(roles, key=OPT_ORDER.get)), strike * r,
                            (0, OPT_ORDER[typ], strike)))
            f = s.snaps["flip"].iat[i]
            if f is not None and np.isfinite(f):
                out.append(("OPT", ("OPT", "FLIP"), "FLIP", float(f) * r, (0, OPT_ORDER["FLIP"], 0)))
    return out


# ---------------------------------------------------------------------------------------------------- touches
def touches(s: Session, k: float, placebo: bool) -> tuple[list[dict], int]:
    state: dict = {}
    found, gaps = [], 0
    first_decision, last_decision = ns(s.day, 10, 1), ns(s.day, 15, 30)
    for e in s.bars.index[(s.bars.index >= ns(s.day, 9, 31)) & (s.bars.index <= last_decision)]:
        if e not in s.ratio.index:
            continue
        atr_es = s.atr * s.ratio[e]
        b, a = k * atr_es, 2.5 * k * atr_es
        bar = s.bars.loc[e]
        for layer, ident, typ, L, order in levels_at(s, e, placebo):
            st = state.setdefault(ident, {"armed": False, "s": 0, "n": 0})
            touched = False
            if st["armed"] and e >= first_decision and st["n"] < 3:
                reach = bar.high >= L - b if st["s"] > 0 else bar.low <= L + b
                if reach:
                    touched, st["armed"] = True, False
                    far = bar.close > L + b if st["s"] > 0 else bar.close < L - b
                    if far:
                        gaps += 1
                    else:
                        st["n"] += 1
                        ext = bar.high if st["s"] > 0 else bar.low
                        dist = max(0.0, L - ext) if st["s"] > 0 else max(0.0, ext - L)
                        found.append({"bar_end": int(e), "s": st["s"], "layer": layer, "ident": str(ident), "type": typ,
                                      "L": float(L), "dist": dist, "order": order, "b": b, "atr_es": atr_es,
                                      "ratio": float(s.ratio[e])})
            if not st["armed"] and not touched and abs(bar.close - L) >= a:
                st["armed"], st["s"] = True, (1 if bar.close < L else -1)
    return found, gaps


def group_events(found: list[dict]) -> list[dict]:
    """Same bar and side: anchor = closest to the bar extreme (then layer/type order); members within b of the anchor."""
    events = []
    key = lambda t: (t["bar_end"], t["s"])
    for (_, _), grp in pd.DataFrame(found).groupby(["bar_end", "s"]) if found else []:
        rest = sorted(grp.to_dict("records"), key=lambda t: (t["dist"], t["order"]))
        while rest:
            anc = rest.pop(0)
            members = [t for t in rest if abs(t["L"] - anc["L"]) <= anc["b"]]
            rest = [t for t in rest if abs(t["L"] - anc["L"]) > anc["b"]]
            anc["members"] = "|".join(f"{t['layer']}:{t['type']}" for t in members)
            anc["n_members"] = len(members)
            events.append(anc)
    return events


# ---------------------------------------------------------------------------------------------------- measures
def zone(s: Session, mark: int, side: str, L: float, b: float) -> tuple[float, float, float, float]:
    """On one side at one mark: (Z = largest level size within b of L, its price, med = median level size within 50 pts
    of mid, pct = share of same-width zones centred on each tick between mid and mid ± 50 pts whose maximum <= Z)."""
    px, sz = s.book.get((mark, side), (np.array([]), np.array([])))
    mid = s.mid.get(mark, np.nan)
    near = np.abs(px - mid) <= 50
    med = float(np.median(sz[near])) if near.any() else np.nan
    inb = np.abs(px - L) <= b
    Z, P = (float(sz[np.argmax(np.where(inb, sz, -1))]), float(px[np.argmax(np.where(inb, sz, -1))])) if inb.any() else (0.0, np.nan)
    lo, hi = (mid, mid + 50) if side == "A" else (mid - 50, mid)
    g0 = np.ceil(lo / TICK) * TICK
    n = int(np.floor((hi - g0) / TICK)) + 1
    grid = np.zeros(max(n, 1))
    on = (px >= g0) & (px <= hi)
    grid[np.round((px[on] - g0) / TICK).astype(int)] = sz[on]
    zc = maximum_filter1d(grid, size=2 * int(np.floor(b / TICK + 1e-9)) + 1, mode="constant", cval=0)
    return Z, P, med, float((zc <= Z).mean())


OFF_MAX = 240  # ticks (60 points) from the facing best quote


def _offset_grid(s: Session, side: str) -> np.ndarray:
    """Per mark (rows, in mark order): resting size at 0..OFF_MAX ticks from the facing best quote (ask up, bid down)."""
    key = ("grid", side)
    if key not in s.cache:
        marks = s.marks["mark"].to_numpy()
        ref = s.marks["ba" if side == "A" else "bb"].to_numpy()
        g = np.zeros((len(marks), OFF_MAX + 1))
        for i, m in enumerate(marks):
            px, sz = s.book.get((m, side), (np.array([]), np.array([])))
            off = np.round(((px - ref[i]) if side == "A" else (ref[i] - px)) / TICK).astype(int)
            ok = (off >= 0) & (off <= OFF_MAX)
            g[i, off[ok]] = sz[ok]
        s.cache[key] = g
    return s.cache[key]


def zone_history_pct(s: Session, mark: int, side: str, L: float, b: float) -> float:
    """Amendment 2: share of earlier marks this session whose same-width zone maximum at the same distance (ticks) from
    the facing best quote is <= the zone maximum at L now. NaN beyond OFF_MAX or with no earlier mark."""
    w = int(np.floor(b / TICK + 1e-9))
    key = ("zc", side, w)
    if key not in s.cache:
        g = np.pad(_offset_grid(s, side), ((0, 0), (w, w)))
        s.cache[key] = maximum_filter1d(g, size=2 * w + 1, axis=1, mode="constant", cval=0)
    zc = s.cache[key]
    i = s.mark_idx[mark]
    ref = s.marks["ba" if side == "A" else "bb"].iat[i]
    off = int(round(((L - ref) if side == "A" else (ref - L)) / TICK))
    if off > OFF_MAX or i == 0:
        return np.nan
    col = max(off, -w) + w
    return float((zc[:i, col] <= zc[i, col]).mean())


def measures(s: Session, ev: dict, real_levels_at) -> dict:
    e, L, b, sgn = ev["bar_end"], ev["L"], ev["b"], ev["s"]
    side = "A" if sgn > 0 else "B"
    Z, P, M, Q = {}, {}, {}, {}
    for j in range(0, 6):
        Z[j], P[j], M[j], Q[j] = zone(s, e - j * NS_MIN, side, L, b)
    pre_reg = all(np.isfinite(M[j]) and Z[j] >= 3 * M[j] for j in range(1, 6))   # as registered (reported only)
    wall_reg = pre_reg and np.isfinite(M[0]) and Z[0] >= 5 * M[0]
    pre_a1 = all(Q[j] >= 0.75 for j in range(1, 6))                               # Amendment 1 (reported only)
    wall_a1 = pre_a1 and Q[0] >= 0.90
    H = {j: zone_history_pct(s, e - j * NS_MIN, side, L, b) for j in range(0, 6)}  # Amendment 2 (deciding)
    pre = all(np.isfinite(H[j]) and H[j] >= 0.75 for j in range(1, 6))
    wall = pre and np.isfinite(H[0]) and H[0] >= 0.90
    mu_book = max(0.0, 1 - abs(P[0] - L) / b) if wall else 0.0
    av = s.aggr[(s.aggr.bar_end == e) & (s.aggr.side == ("B" if sgn > 0 else "A")) & ((s.aggr.price - L).abs() <= b)]
    vol = float(av["size"].sum())
    absorbed = pre and vol >= Z[1] and Z[0] >= 0.5 * Z[1]
    mus = {"TA": 0.0, "OPT": 0.0}
    for layer, _, _, L2, _ in real_levels_at:
        if layer in mus:
            mus[layer] = max(mus[layer], max(0.0, 1 - abs(L2 - L) / b))
    if ev["layer"] in mus:
        mus[ev["layer"]] = 1.0
    S = mus["TA"] + mus["OPT"] + mu_book
    return {"Z_e": Z[0], "Z_e1": Z[1], "Z_e5": Z[5], "med_e": M[0], "pct_a1_e": Q[0], "wall_a1": wall_a1, "prewall_a1": pre_a1, "pct_e": H[0], "pct_min_prior": min(H[j] for j in range(1, 6)),
            "wall_reg": wall_reg, "prewall_reg": pre_reg, "wall": wall, "mu_book": mu_book, "prewall": pre,
            "held": pre and Z[0] >= 0.5 * Z[5], "absorbed": absorbed, "aggr_vol_toward": vol,
            "mu_ta": mus["TA"], "mu_opt": mus["OPT"], "S": S,
            "layers": int(mus["TA"] > 0) + int(mus["OPT"] > 0) + int(mu_book > 0)}


def context(s: Session, e: int, er_cut: pd.Series, ag_cut: pd.Series) -> dict:
    minute = (e - ns(s.day, 9, 30)) // NS_MIN
    er, ag = s.er.get(e, np.nan), s.agree.get(e, np.nan)
    return {"er": er, "er_cut": er_cut.get(minute, np.nan), "chop": bool(er < er_cut.get(minute, np.nan)),
            "agree": ag, "agree_cut": ag_cut.get(minute, np.nan), "vixy_ret": s.vixy_ret.get(e, np.nan),
            "vix_pct": s.vix_pct, "regime_votes": s.regime}


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    days = [date.fromisoformat(x) for x in (HERE / "level_days.txt").read_text().split()]
    days = [d for d in days if (ES_DIR / d.isoformat()).exists()]
    daily, vix, reg = spy_daily(), vix_pct(), regime_votes()
    er_cut, ag_cut = calibration_cuts()
    sessions = [load_session(d, daily, vix, reg) for d in days]
    active = [s for s in sessions if s.excluded is None]
    summary = {"sessions_total": len(days), "excluded": {s.day.isoformat(): s.excluded for s in sessions if s.excluded},
               "missing_es": sorted(set((HERE / "level_days.txt").read_text().split()) - {d.isoformat() for d in days})}
    for k in KS:
        rows, counts = [], {}
        for s in active:
            for placebo in (False, True):
                found, gaps = touches(s, k, placebo)
                evs = group_events(found)
                counts[f"{s.day}|{'PLACEBO' if placebo else 'REAL'}"] = {"touches": len(found), "gap_through": gaps, "events": len(evs)}
                for ev in evs:
                    real_lv = levels_at(s, ev["bar_end"], False)
                    rows.append({"session": s.day.isoformat(), "k": k, "set": "PLACEBO" if placebo else "REAL",
                                 **{c: ev[c] for c in ("bar_end", "s", "layer", "ident", "type", "L", "dist", "b",
                                                       "atr_es", "ratio", "members", "n_members")},
                                 "mu_anchor": max(0.0, 1 - ev["dist"] / ev["b"]),
                                 **measures(s, ev, real_lv), **context(s, ev["bar_end"], er_cut, ag_cut)})
        df = pd.DataFrame(rows)
        df.to_parquet(DATA / f"events_k{int(round(k * 100)):03d}.parquet", index=False)
        summary[f"k={k}"] = {"events_real": int((df["set"] == "REAL").sum()) if len(df) else 0,
                             "events_placebo": int((df["set"] == "PLACEBO").sum()) if len(df) else 0,
                             "per_session": counts}
        print(f"k={k}: {summary[f'k={k}']['events_real']} real events, {summary[f'k={k}']['events_placebo']} placebo, "
              f"{len(active)} sessions", flush=True)
    (DATA / "events_sessions.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
