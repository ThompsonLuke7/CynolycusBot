"""Event table for the explanation, the context splits and the level ML unit (exploratory; after the frozen run).

Rebuilds the frozen test's visit events (same sessions, levels, fake copies and seeds as 04_tests.py) for the TA levels
and the D0 / D012 options levels, and adds what the frozen output did not keep: the level price, the entry and exit
closes, the trade result, and context features known at the event bar's close.

Point in time: every feature uses bars 0..e only (bar e ends at 09:31 + e ET; the event is decided at its close), the
day's pre-open open interest, the prior sessions' daily bars and the options levels of the latest 5-minute mark at
or before bar e. Fake rows carry the descriptors of the real level they were copied from (type, options role, strike
open interest), so real and fake differ only in where the line sits.

Trade: fade the touch (long when price came down to the level, short when it came up); exit when a close first reaches
the hold or break barrier (+-0.10 ATR from the level). pnl_atr fills at those closes; pnl_exec_atr fills at the next
minute's open after the touch and after the barrier close (what a market order gets). ATR units, before costs.

    .venv/bin/python research/level_scope_2026-12-09/05_event_table.py --workers 6
Output: Data/research/level_scope/event_table.parquet (derived)
"""
from __future__ import annotations

import argparse
import importlib.util
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t4 = _load("t4", HERE / "04_tests.py")
hl = _load("hl", HERE / "02_history_levels.py")
nf = t4.nf
OUT = REPO / "Data" / "research" / "level_scope" / "event_table.parquet"
LAYERS = ("TA", "OPT_D0", "OPT_D012")
ROLE_KEYS = {"CW": ("call_wall",), "PW": ("put_wall",),
             "MAG": ("nearest_magnet", "next_magnet_above", "next_magnet_below")}
NEAR_K = 0.25


def mark_index(lv: pd.DataFrame, n: int) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """Per scope: for each bar e, the row (position) of the latest mark whose levels are active at e (-1 = none)."""
    out = {}
    for scope, g in lv.groupby("scope"):
        g = g.assign(bm=[(int(h[:2]) * 60 + int(h[3:])) - 571 for h in g["mark"]]).sort_values("bm").reset_index(drop=True)
        idx = np.searchsorted(g["bm"].to_numpy() + 1, np.arange(n), side="right") - 1
        out[scope] = (idx, g)
    return out


def roles_at(marks: dict, scope: str, e: int, strike: float) -> dict[str, int]:
    idx, g = marks.get(scope, (None, None))
    if idx is None or idx[e] < 0:
        return {r: 0 for r in ROLE_KEYS}
    row = g.iloc[idx[e]]
    return {r: int(any(pd.notna(row[k]) and abs(row[k] - strike) < 1e-6 for k in keys)) for r, keys in ROLE_KEYS.items()}


def strike_oi(day: date) -> pd.DataFrame:
    """Pre-open open interest per strike for 0-2 weekday DTE (calls, puts; and same-day only)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = hl.rc.contracts(day, "ladder")
    wk = {e: i for i, e in enumerate(hl.rc_weekdays(day, 3))}
    c = c[c["expiration"].isin(wk)]
    c = c.assign(d0=c["expiration"] == day, call=c["option_type"].str.upper().str.startswith("C"))
    g = c.groupby("strike")
    return pd.DataFrame({"oi_call": g.apply(lambda x: x.loc[x.call, "open_interest"].sum()),
                         "oi_put": g.apply(lambda x: x.loc[~x.call, "open_interest"].sum()),
                         "oi_d0": g.apply(lambda x: x.loc[x.d0, "open_interest"].sum())})


def first_exit(close: np.ndarray, e: int, L: float, side: int, H: float) -> int:
    d = side * (close[e:] - L)
    hit = np.flatnonzero((d >= H) | (d <= -H))
    return int(e + hit[0]) if len(hit) else -1


def one_day(args: tuple) -> list[dict] | str:
    day, row = args
    lp = t4.LEVELS / f"{day}.parquet"
    if not lp.exists():
        return "no levels"
    bars, n_real = t4.bars_for(day)
    if n_real < 380:
        return "short session"
    atr = float(row["ATR14"])
    if not np.isfinite(atr):
        return "no ATR"
    lv = pd.read_parquet(lp)
    n = len(bars)
    ta = t4.ta_tracks(day, bars, row)
    opt, gex = t4.opt_tracks(lv, n)
    base = ta + opt                                   # exactly the frozen test's track list and order
    rng = np.random.default_rng([nf.SEED, day.toordinal()])
    fakes = nf.fake_tracks(base, atr, rng)
    per = len(base)
    tracks = [{**t, "copy": 0, "orig": t["price"], "tid": i} for i, t in enumerate(base)]
    for k in range(nf.N_FAKE):
        for i, t in enumerate(fakes[k * per:(k + 1) * per]):
            tracks.append({**t, "copy": k + 1, "orig": base[i]["price"], "tid": i})
    tracks = [t for t in tracks if t["layer"] in LAYERS]

    H, band = nf.K_H * atr, np.full(n, nf.K_BAND * atr)
    ends, hi_c, lo_c, cl_c = nf.coarse(bars, 1, 0)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    vol = pd.read_parquet(t4.MINUTES / f"{day:%Y-%m}.parquet", columns=["timestamp", "volume"])
    et = vol["timestamp"].dt.tz_convert(t4.ET)
    vol = vol[et.dt.date == day]
    m = ((vol["timestamp"].dt.tz_convert(t4.ET) - pd.Timestamp(f"{day} 09:30", tz=t4.ET)).dt.total_seconds() // 60).astype(int)
    v = pd.Series(vol["volume"].to_numpy(float), index=m.to_numpy()).groupby(level=0).sum().reindex(range(n)).fillna(0).to_numpy()
    typ = (h + l + c) / 3
    cum_v = np.cumsum(v)
    vwap = np.where(cum_v > 0, np.cumsum(typ * v) / np.maximum(cum_v, 1), c)
    hi_so, lo_so = np.maximum.accumulate(h), np.minimum.accumulate(l)
    dc = np.diff(c, prepend=c[0])
    marks = mark_index(lv, n)
    oi = strike_oi(day)
    oi_rank = oi[["oi_call", "oi_put"]].sum(axis=1).rank(pct=True)
    d012_idx, d012 = marks.get("D012", (np.full(n, -1), None))
    pdc = float(row["PDC"])

    rows, seen = [], set()
    for t in tracks:
        L = t["price"]
        evs = nf.events(L, t["active"], ends, hi_c, lo_c, cl_c, band, H, "visit")
        for j, (e, side) in enumerate(evs):
            key = (t["copy"], e, round(L, 6))
            if key in seen:                           # the same strike as a D0 and a D012 level: one event
                continue
            seen.add(key)
            x = first_exit(c, e, L, side, H)
            held = -1 if x < 0 else int(side * (c[x] - L) >= H)
            is_opt = t["layer"] != "TA"
            r0 = roles_at(marks, "D0", e, t["orig"]) if is_opt else {r: 0 for r in ROLE_KEYS}
            r2 = roles_at(marks, "D012", e, t["orig"]) if is_opt else {r: 0 for r in ROLE_KEYS}
            same_copy = [u for u in tracks if u["copy"] == t["copy"] and u is not t and u["active"][e]]
            near = [u for u in same_copy if abs(u["price"] - L) <= NEAR_K * atr and abs(u["price"] - L) > 1e-9]
            mrow = d012.iloc[d012_idx[e]] if d012 is not None and d012_idx[e] >= 0 else None
            spot = c[e]
            w30 = dc[max(1, e - 29):e + 1]
            rows.append({
                "day": day, "copy": t["copy"], "real": t["copy"] == 0, "tid": t["tid"], "layer": t["layer"],
                "kind": t["name"] if t["layer"] == "TA" else "OPT", "level": L, "orig_level": t["orig"],
                "e": int(e), "side": int(side), "held": held, "exit_e": x,
                "pnl_atr": np.nan if x < 0 else side * (c[x] - spot) / atr, "atr": atr,
                # executable version: market in at the next minute's open, market out at the open after the barrier
                # close (the barrier bar's close if it is the session's last bar)
                "pnl_exec_atr": np.nan if x < 0 or e + 1 >= n else
                side * ((o[x + 1] if x + 1 < n else c[x]) - o[e + 1]) / atr,
                # where the entry sits inside the band, and the random-walk chance of reaching the hold side first
                "entry_off": side * (spot - L) / atr,
                "rw_hold": (H + side * (spot - L)) / (2 * H),
                # options role and strike open interest of the ORIGINAL level (fakes inherit them)
                "d0_cw": r0["CW"], "d0_pw": r0["PW"], "d0_mag": r0["MAG"],
                "d012_cw": r2["CW"], "d012_pw": r2["PW"], "d012_mag": r2["MAG"],
                "oi_call": float(oi["oi_call"].get(t["orig"], np.nan)) if is_opt else np.nan,
                "oi_put": float(oi["oi_put"].get(t["orig"], np.nan)) if is_opt else np.nan,
                "oi_d0": float(oi["oi_d0"].get(t["orig"], np.nan)) if is_opt else np.nan,
                "oi_rank": float(oi_rank.get(t["orig"], np.nan)) if is_opt else np.nan,
                # visit history of this line today
                "visit_no": j + 1, "mins_since_prev": float(e - evs[j - 1][0]) if j else np.nan,
                # other lines of the same copy close by (confluence counts)
                "n_near_ta": sum(u["layer"] == "TA" for u in near),
                "n_near_opt": sum(u["layer"] == "OPT_D012" for u in near),
                # approach and day context (side-signed: positive = moved toward the level / on the approach side)
                "minute": int(e + 1), "dow": day.weekday(),
                "mv5": -side * (spot - c[max(0, e - 5)]) / atr, "mv15": -side * (spot - c[max(0, e - 15)]) / atr,
                "mv30": -side * (spot - c[max(0, e - 30)]) / atr,
                "rv30": float(np.std(w30)) / atr * np.sqrt(30),
                "range_so_far": (hi_so[e] - lo_so[e]) / atr,
                "pos_in_range": (spot - lo_so[e]) / max(hi_so[e] - lo_so[e], 1e-9),
                "trend_into": -side * (spot - o[0]) / atr,
                "vwap_side": side * (spot - vwap[e]) / atr,
                "gap_toward": -side * (o[0] - pdc) / atr,
                "lvl_from_open": side * (L - o[0]) / atr,
                "vol5_rel": v[max(0, e - 4):e + 1].sum() / max(cum_v[e] / (e + 1) * 5, 1.0),
                "atr_pct": atr / o[0],
                "gex_sign": float(np.sign(gex[e])) if np.isfinite(gex[e]) else np.nan,
                "flip_side": side * (spot - mrow["gamma_flip"]) / atr if mrow is not None and pd.notna(mrow["gamma_flip"]) else np.nan,
                "cw_dist": (mrow["call_wall"] - spot) / atr if mrow is not None and pd.notna(mrow["call_wall"]) else np.nan,
                "pw_dist": (spot - mrow["put_wall"]) / atr if mrow is not None and pd.notna(mrow["put_wall"]) else np.nan,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--days", type=int, default=0, help="first N sessions only (code check)")
    a = ap.parse_args()
    days = [date.fromisoformat(d) for d in (REPO / "research/options_levels_2026-12-08/history_days.txt").read_text().split()]
    hold = {date.fromisoformat(d) for d in (REPO / "research/es_absorption_2026-12-08/buy_days.txt").read_text().split()}
    daily = nf.daily_table()
    todo = [(d, daily.loc[d]) for d in days if d not in hold and d in daily.index]
    if a.days:
        todo = todo[:a.days]
    rows, skipped = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        for (d, _), res in zip(todo, ex.map(one_day, todo, chunksize=4)):
            if isinstance(res, str):
                skipped[res] = skipped.get(res, 0) + 1
            else:
                rows += res
    df = pd.DataFrame(rows)
    out = OUT if not a.days else OUT.with_name("event_table_check.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{df['day'].nunique()} sessions, {len(df)} events ({df.real.sum()} real), skipped {skipped} -> {out}")


if __name__ == "__main__":
    main()
