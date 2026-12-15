"""Rebuild SPY options levels for every bought history session, every 5 minutes, for each expiry scope.

Inputs per session (raw OPRA, research/options_levels_2026-12-08/01_fetch_ladder.py):
    ladder   0-2 weekday DTE, +-45 strikes, OI + full-day cbbo-1m
    d34      3-4 weekday DTE, +-45 strikes, OI + 09:30-10:00 cbbo-1m (sessions without it get no D5 / Mon-Tue WEEK)
Marks: bar ends 09:35, 09:40, ..., 15:55 ET. Spot: SIP SPY close of the bar ending at the mark.
IV: 0-2 DTE from the mid at the mark ("minute" mode of the rebuild check); 3-4 DTE from the 09:45 mid held fixed
(sticky strike; their gamma changes slowly). Black-Scholes, r 4%, q 1.2%, time to the expiry's close (half days
respected), floored at 10 minutes as in the live zero-gamma code.
Scopes: D0 {0}, D01 {0,1}, D012 {0,1,2} (live runner), D5 {0..4}, WEEK (through the Friday of the first expiry's week,
the Amethyst page default). Contracts within +-4% of spot -> build_gamma_ladder -> _core_levels_from_ladder (0.90).
Output: Data/research/level_scope/levels/{day}.parquet (derived; rebuilt only if missing). share_k = expiry k's share
of gross near-spot gamma (OI x gamma, +-4%) at the mark, over all expiries bought for that session.

    .venv/bin/python research/level_scope_2026-12-09/02_history_levels.py --check     # solver + parity check
    .venv/bin/python research/level_scope_2026-12-09/02_history_levels.py --workers 6
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from core.calendar import session_close_time  # noqa: E402
from ivvec import implied_vol as iv_vec  # noqa: E402
from research.options_lab.pricing import bsm_greeks  # noqa: E402
from strategies.dealer_positioning.levels import _core_levels_from_ladder, build_gamma_ladder  # noqa: E402

_s = importlib.util.spec_from_file_location("rc", REPO / "research/options_levels_2026-12-08/02_rebuild_check.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)

ET = ZoneInfo("America/New_York")
OUT = REPO / "Data" / "research" / "level_scope" / "levels"
R, Q, WINDOW, MAG_Q = 0.04, 0.012, 0.04, 0.90
MARKS = [time(h, m) for h in range(9, 16) for m in range(0, 60, 5) if time(9, 35) <= time(h, m) <= time(15, 55)]
KEYS = ("call_wall", "put_wall", "nearest_magnet", "next_magnet_above", "next_magnet_below", "gamma_flip",
        "vega_wall", "total_gex")


def raw_exists(tag: str, day: date) -> bool:
    return all((rc.RAW / s / f"SPY_{tag}" / f"{day}.dbn.zst").exists() for s in ("definition", "statistics", "cbbo-1m"))


def mids_wide(day: date, tag: str) -> pd.DataFrame:
    m = rc.mids(day, tag)
    m["hm"] = m["t"].dt.tz_convert(ET).dt.strftime("%H:%M")
    return m.pivot_table(index="hm", columns="symbol", values="mid", aggfunc="last")


def years_left(expiry: np.ndarray, at: datetime) -> np.ndarray:
    close = np.array([datetime.combine(e, session_close_time(e), ET).timestamp() for e in expiry])
    return np.maximum(close - at.timestamp(), 600.0) / (365.0 * 86400.0)


def scope_masks(c: pd.DataFrame, day: date) -> dict[str, np.ndarray]:
    exp = c["expiration"].to_numpy()
    first = min(exp)
    week_end = first + timedelta(days=4 - first.weekday())
    off = c["offset"].to_numpy()
    out = {"D0": off == 0, "D01": off <= 1, "D012": off <= 2}
    has34 = bool((off >= 3).any())
    if has34:
        out["D5"] = off <= 4
    if has34 or week_end <= max(e for e, o in zip(exp, off) if o <= 2):
        out["WEEK"] = np.array([e <= week_end for e in exp])
    return out


def build_day(day: date) -> str:
    path = OUT / f"{day}.parquet"
    if path.exists():
        return "exists"
    if not raw_exists("ladder", day):
        return "no ladder"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = rc.contracts(day, "ladder")
        c["offset"] = c["expiration"].map({e: i for i, e in enumerate(
            sorted(rc_weekdays(day, 5)))}).fillna(-1).astype(int)
        w = mids_wide(day, "ladder")
        c34 = None
        if raw_exists("d34", day):
            c34 = rc.contracts(day, "d34")
            c34["offset"] = c34["expiration"].map({e: i for i, e in enumerate(sorted(rc_weekdays(day, 5)))}).fillna(-1).astype(int)
            w34 = mids_wide(day, "d34")
        spy = rc.spy_at(day)
    t45 = datetime.combine(day, time(9, 45), ET)
    s45 = float(spy.loc[:t45.astimezone(spy.index.tz)].iloc[-1])
    iv34 = None
    if c34 is not None and "09:45" in w34.index:
        m45 = w34.loc["09:45"].reindex(c34["symbol"]).to_numpy(float)
        iv34 = iv_vec(m45, s45, c34["strike"].to_numpy(float), years_left(c34["expiration"].to_numpy(), t45), R, Q,
                      c34["option_type"].to_numpy() == "C")
    allc = c if c34 is None else pd.concat([c, c34], ignore_index=True)
    masks = scope_masks(allc, day)
    rows = []
    for mk in MARKS:
        hm = mk.strftime("%H:%M")
        at = datetime.combine(day, mk, ET)
        spot_s = spy.loc[:at.astimezone(spy.index.tz)]
        if hm not in w.index or spot_s.empty:
            continue
        spot = float(spot_s.iloc[-1])
        mid = w.loc[hm].reindex(c["symbol"]).to_numpy(float)
        iv = iv_vec(mid, spot, c["strike"].to_numpy(float), years_left(c["expiration"].to_numpy(), at), R, Q,
                    c["option_type"].to_numpy() == "C")
        if c34 is not None:
            iv = np.concatenate([iv, iv34 if iv34 is not None else np.full(len(c34), np.nan)])
        T = years_left(allc["expiration"].to_numpy(), at)
        g = bsm_greeks(spot, allc["strike"].to_numpy(float), T, R, Q, np.nan_to_num(iv, nan=0.0), allc["option_type"].to_numpy())
        ok = np.isfinite(iv)
        frame = allc.assign(gamma=np.where(ok, g.gamma, 0.0), vega=np.where(ok, g.vega / 100, 0.0), delta=g.delta,
                            iv=iv * 100, volume=0.0, symbol="SPY", timestamp=at.isoformat(),
                            expiration=allc["expiration"].astype(str), dte=0, expiry_bucket="")
        near = (frame["strike"] - spot).abs().to_numpy() <= spot * WINDOW
        gross = (frame["open_interest"] * frame["gamma"] * 100 * spot).to_numpy() * near
        by_off = {k: float(gross[frame["offset"].to_numpy() == k].sum()) for k in range(5)}
        tot = sum(by_off.values()) or np.nan
        shares = {f"share_{k}": by_off[k] / tot for k in range(5)}
        for name, msk in masks.items():
            sub = frame[msk & near]
            if sub.empty:
                continue
            lad = build_gamma_ladder(sub, spot=spot)
            lv = _core_levels_from_ladder(lad, spot, MAG_Q)
            rows.append({"mark": hm, "scope": name, "spot": spot, "n_contracts": int(len(sub)),
                         "n_expiries": int(sub["expiration"].nunique()), **{k: lv[k] for k in KEYS}, **shares})
    if not rows:
        return "no rows"
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.rename(path)
    return f"ok {len(rows)}"


def rc_weekdays(day: date, n: int) -> list[date]:
    """The next n weekdays from `day` (inclusive): the live runner's weekday-based DTE buckets."""
    out, d = [], day
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def check() -> None:
    """(1) ivvec vs implied_vol_batch on one check day; (2) D012 levels vs live ladders at the check times."""
    from research.options_lab.pricing import implied_vol_batch
    day = date(2026, 9, 10)
    c = rc.contracts(day, "ladder")
    w = mids_wide(day, "ladder")
    at = datetime.combine(day, time(11, 0), ET)
    spot = float(rc.spy_at(day).loc[:at.astimezone(ZoneInfo("UTC"))].iloc[-1])
    mid = w.loc["11:00"].reindex(c["symbol"]).to_numpy(float)
    T = years_left(c["expiration"].to_numpy(), at)
    a = iv_vec(mid, spot, c["strike"].to_numpy(float), T, R, Q, c["option_type"].to_numpy() == "C")
    ok = np.isfinite(mid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = implied_vol_batch(mid[ok], spot, c["strike"].to_numpy(float)[ok], T[ok], R, Q, c["option_type"].to_numpy()[ok])
    b = np.array([np.nan if v is None else float(v) for v in b])
    aa = a[ok]
    both = np.isfinite(aa) & np.isfinite(b)
    print(f"IV check {day} 11:00: solved vec {np.isfinite(aa).mean():.1%} vs reference {np.isfinite(b).mean():.1%}; "
          f"both {both.sum()}, max |diff| {np.nanmax(np.abs(aa[both] - b[both])):.2e}")
    chk = pd.read_csv(REPO / "research/options_levels_2026-12-08/outputs/rebuild_check.csv")
    agree = []
    for d in sorted(chk["day"].unique()):
        dd = date.fromisoformat(d)
        if not (OUT / f"{d}.parquet").exists():
            print(build_day(dd))
        lv = pd.read_parquet(OUT / f"{d}.parquet")
        lv = lv[lv.scope == "D012"].set_index("mark")
        for _, r in chk[chk.day == d].iterrows():
            if r["time"] in lv.index:
                x = lv.loc[r["time"]]
                agree.append({"cw": x["call_wall"] == r["live_cw"], "pw": x["put_wall"] == r["live_pw"],
                              "mag": x["nearest_magnet"] == r["live_mag"]})
    a = pd.DataFrame(agree)
    print(f"D012 vs live ladders at {len(a)} check times: call wall {a.cw.mean():.0%}, put wall {a.pw.mean():.0%}, "
          f"nearest magnet {a.mag.mean():.0%} (rebuild check minute mode: 98/92/92)")


def safe_build(day: date) -> str:
    """build_day, but a failing session is reported (and left unbuilt) instead of stopping the pool."""
    try:
        return build_day(day)
    except Exception as exc:  # noqa: BLE001 - reported per session in the log; tests count it as excluded
        return f"error: {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--need-d34", action="store_true", help="only sessions whose days-3-4 pull is on disk (build the rest later)")
    args = ap.parse_args()
    if args.check:
        check()
        return
    days = [date.fromisoformat(d) for d in (REPO / "research/options_levels_2026-12-08/history_days.txt").read_text().split()]
    days += [date.fromisoformat(d) for d in (REPO / "research/options_levels_2026-12-08/check_days.txt").read_text().split()]
    todo = [d for d in days if not (OUT / f"{d}.parquet").exists() and raw_exists("ladder", d)
            and (raw_exists("d34", d) or not args.need_d34)]
    print(f"{len(todo)} sessions to build ({len(days)} listed)", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (d, res) in enumerate(zip(todo, ex.map(safe_build, todo, chunksize=4)), 1):
            if not res.startswith("ok"):
                print(f"  {d}: {res}", flush=True)
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print("done", len(list(OUT.glob("*.parquet"))), "sessions on disk")


if __name__ == "__main__":
    main()
