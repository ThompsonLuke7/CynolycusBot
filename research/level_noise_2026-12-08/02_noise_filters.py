"""Which way of counting level touches separates real SPY levels from fake ones? (EXPLORATORY, 2026-12-08)

User question: wicks cross levels constantly; would 2-3 minute candles, or other noise filters, show the level
behaviour more cleanly? Every outcome on these days has been looked at before (ES study, Level Replay page), so
this ranks filters for a later fixed test on the bought history; it proves nothing by itself.

Sessions: the 62 ES-study level days (live Amethyst ladders, June-Sept + Dec 1-4 2026; sealed Oct-Nov excluded).
Levels (SPY prices, each known at the bar end where it is used):
    TA   PDH PDL PDC (prior session), PMH PML (04:00-09:29 SIP), ORH ORL (09:30-09:59, usable from 10:00)
    OPT  strikes holding a call wall / put wall / magnet role in the latest live ladder snapshot <= t (15-min max
         age), via _core_levels_from_ladder(ladder, spot, 0.90). A strike is a level only while it holds a role.
    VOL  the 3 strikes with the most option volume so far today in that snapshot (the page's Volume #1-3).
         Built from today's trading, so reported separately and kept out of TA/OPT.
Fake levels: the whole day's level set shifted by one offset +-U(0.15, 0.50) x ATR14 (spacing and active minutes
kept), 3 shifted copies per day (seed 20261208). A first version shifted levels one by one and kept them 2 bands from
every real level; that pushed fakes away from where price trades (20x fewer touches) and was replaced before any
hold rate was read.

Event rules (each run at 1, 2, 3 and 5-minute bars; coarse bars at every start offset):
    wick       bar high/low within the band of the level; re-armed after a close more than 1 band away
    wick_H     same, re-armed only after a close a full outcome barrier (H) away
    close      bar CLOSE within the band; re-armed after a close more than 1 band away
    visit      one event per visit: starts at the first close inside the band, ends only when a close reaches
               a barrier (+-H) on either side; nothing inside the visit counts again (hysteresis)
Band: k = 0.05 x ATR14 ("atr"), or an intraday version ("ivol": c x the mean 1-minute range of the last 30 bars,
c set so its median equals the atr band) at 1-minute bars.
Outcome (same for every rule): from the event bar's close, the first 1-minute close at least H beyond the level on
the approach side (held) or H through it (broke), H = 0.10 x ATR14; still open at 15:59 = unresolved (dropped).
Events start 10:00-15:30.

Score: excess hold = hold rate (real) - hold rate (fake), with a 95% interval from resampling days (2,000, seed 7).
Also dwell: share of 10:00-15:59 closes within the band of levels fixed at 10:00, vs the level mirrored around the
10:00 price (same distance from the start).

    .venv/bin/python research/level_noise_2026-12-08/02_noise_filters.py
"""
from __future__ import annotations

import sys
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from strategies.dealer_positioning.levels import _core_levels_from_ladder  # noqa: E402

ET = ZoneInfo("America/New_York")
SNAP = REPO / "Data" / "dealer_positioning" / "SPY" / "snapshots"
LN = REPO / "Data" / "research" / "level_noise"
ESB = REPO / "Data" / "research" / "es_book_levels" / "minute_bars"
OUT = HERE / "outputs"
K_BAND, K_H = 0.05, 0.10
START, LAST = 30, 360          # event bar end in minutes after 09:30: 10:00 .. 15:30
N_FAKE, SEED = 3, 20261208
RULES = ("wick", "wick_H", "close", "visit")
RES = (1, 2, 3, 5)


# ------------------------------------------------------------------------------------------------ inputs
def regular_bars(day: date) -> pd.DataFrame:
    p = ESB / f"{day}.parquet"
    df = pd.read_parquet(p if p.exists() else LN / "regular" / f"{day}.parquet")
    df = df[df["symbol"] == "SPY"].sort_values("ts")
    m = ((df["ts"].dt.tz_convert(ET) - pd.Timestamp(datetime.combine(day, time(9, 30), ET))).dt.total_seconds() // 60)
    df = df.assign(m=m.astype(int)).set_index("m")[["open", "high", "low", "close"]]
    n = int(df.index.max()) + 1
    full = df.reindex(range(n))
    full["close"] = full["close"].ffill()
    for c in ("open", "high", "low"):
        full[c] = full[c].fillna(full["close"])
    return full


def daily_table() -> pd.DataFrame:
    d = pd.read_parquet(LN / "spy_daily_raw.parquet")
    d["session"] = d["ts"].dt.tz_convert(ET).dt.date
    d = d.set_index("session").sort_index()
    tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - d["close"].shift()).abs(),
                                                     (d["low"] - d["close"].shift()).abs()))
    return pd.DataFrame({"PDH": d["high"].shift(), "PDL": d["low"].shift(), "PDC": d["close"].shift(),
                         "ATR14": tr.rolling(14).mean().shift()})


def snapshot_roles(day: date, n: int) -> tuple[list[dict], list[dict]]:
    """Per minute index i (bar end = 09:31 + i): {strike: role} for OPT and for VOL, from the latest snapshot."""
    files = sorted(SNAP.glob(f"gamma_ladder_{day:%Y%m%d}T*.csv"))
    stamps = np.array([datetime.strptime(f.name[13:28], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).timestamp()
                       for f in files])
    cache: dict[int, tuple[dict, dict]] = {}
    opt, vol = [], []
    for i in range(n):
        t = datetime.combine(day, time(9, 31), ET).timestamp() + 60 * i
        j = int(np.searchsorted(stamps, t, side="right")) - 1
        if j < 0 or t - stamps[j] > 900:
            opt.append({}), vol.append({})
            continue
        if j not in cache:
            lad = pd.read_csv(files[j])
            spot = float(lad["spot"].iloc[0])
            lv = _core_levels_from_ladder(lad, spot, 0.90)
            roles = {}
            for key, name in (("call_wall", "CW"), ("put_wall", "PW"), ("nearest_magnet", "MAG"),
                              ("next_magnet_above", "MAG"), ("next_magnet_below", "MAG")):
                if lv[key] is not None:
                    roles.setdefault(float(lv[key]), name)
            v = (lad["call_volume"] + lad["put_volume"]).to_numpy()
            top = lad["strike"].to_numpy()[np.argsort(-v)[:3]]
            cache[j] = (roles, {float(k): f"VOL{r + 1}" for r, k in enumerate(top) if v.max() > 0})
        opt.append(cache[j][0]), vol.append(cache[j][1])
    return opt, vol


def level_tracks(day: date, bars: pd.DataFrame, daily: pd.DataFrame) -> list[dict]:
    """Each track: name, layer, price (float), active (bool array over minute index; True = known at that bar end)."""
    n = len(bars)
    pm = pd.read_parquet(LN / "premarket" / f"{day}.parquet")
    pm = pm[pm["symbol"] == "SPY"] if "symbol" in pm else pm
    row = daily.loc[day]
    always = np.ones(n, bool)
    after_or = np.arange(n) >= 29          # ORH/ORL known at the 10:00 bar end (index 29)
    tracks = [{"name": k, "layer": "TA", "price": float(row[k]), "active": always} for k in ("PDH", "PDL", "PDC")]
    if len(pm):
        tracks += [{"name": "PMH", "layer": "TA", "price": float(pm["high"].max()), "active": always},
                   {"name": "PML", "layer": "TA", "price": float(pm["low"].min()), "active": always}]
    tracks += [{"name": "ORH", "layer": "TA", "price": float(bars["high"].iloc[:30].max()), "active": after_or},
               {"name": "ORL", "layer": "TA", "price": float(bars["low"].iloc[:30].min()), "active": after_or}]
    opt, vol = snapshot_roles(day, n)
    for layer, per_min in (("OPT", opt), ("VOL", vol)):
        strikes = sorted({k for d in per_min for k in d})
        for k in strikes:
            act = np.array([k in d for d in per_min])
            names = {d[k] for d in per_min if k in d}
            tracks.append({"name": "/".join(sorted(names)) + f" {k:g}", "layer": layer, "price": k, "active": act})
    return tracks


def fake_tracks(tracks: list[dict], atr: float, rng: np.random.Generator) -> list[dict]:
    """N_FAKE shifted copies of the whole level set: one offset +-U(0.15, 0.50) x ATR14 per copy, so spacing and
    active minutes are kept and only the alignment with price is broken."""
    out = []
    for _ in range(N_FAKE):
        d = rng.choice((-1, 1)) * rng.uniform(0.15, 0.50) * atr
        out += [{**t, "price": t["price"] + d, "fake": True} for t in tracks]
    return out


# ------------------------------------------------------------------------------------------------ events
def coarse(bars: pd.DataFrame, r: int, phase: int) -> tuple[np.ndarray, ...]:
    """Bars of r minutes starting at minute `phase` (+k*r). Returns end index (last minute), high, low, close."""
    n = len(bars)
    starts = np.arange(phase, n, r)
    ends = np.minimum(starts + r, n) - 1
    hi = np.array([bars["high"].to_numpy()[s:e + 1].max() for s, e in zip(starts, ends)])
    lo = np.array([bars["low"].to_numpy()[s:e + 1].min() for s, e in zip(starts, ends)])
    return ends, hi, lo, bars["close"].to_numpy()[ends]


def events(L: float, active: np.ndarray, ends, hi, lo, cl, band: np.ndarray, H: float, rule: str) -> list[tuple]:
    out, armed, in_visit, side_last = [], True, False, 0
    rearm = H if rule == "wick_H" else None
    for b in range(len(ends)):
        e, c, bd = ends[b], cl[b], band[ends[b]]
        if not active[e]:
            armed, in_visit = True, False
            if abs(c - L) > bd:
                side_last = 1 if c > L else -1
            continue
        if rule == "visit":
            if in_visit:
                if abs(c - L) >= H:
                    in_visit = False
            elif abs(c - L) <= bd and side_last and START - 1 <= e <= LAST - 1:
                out.append((e, side_last))
                in_visit = True
        else:
            hit = (lo[b] - bd <= L <= hi[b] + bd) if rule.startswith("wick") else abs(c - L) <= bd
            if armed and hit and side_last and START - 1 <= e <= LAST - 1:
                out.append((e, side_last))
                armed = False
            elif not armed and abs(c - L) > (rearm if rearm else bd):
                armed = True
        if abs(c - L) > bd:
            side_last = 1 if c > L else -1
    return out


def outcome(close: np.ndarray, e: int, L: float, side: int, H: float) -> int:
    """1 held, 0 broke, -1 unresolved by 15:59."""
    d = side * (close[e:] - L)
    up, dn = np.flatnonzero(d >= H), np.flatnonzero(d <= -H)
    if not len(up) and not len(dn):
        return -1
    return 1 if (len(up) and (not len(dn) or up[0] < dn[0])) else 0


# ------------------------------------------------------------------------------------------------ run
def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    days = sorted(date.fromisoformat(d) for d in (REPO / "research/es_book_levels_2026-12-06/level_days.txt").read_text().split())
    daily = daily_table()
    ev_rows, dwell_rows, calib = [], [], []
    per_day = {}
    for day in days:
        bars = regular_bars(day)
        atr = float(daily.loc[day, "ATR14"])
        rng1 = (bars["high"] - bars["low"]).to_numpy()
        roll = pd.Series(rng1).rolling(30, min_periods=30).mean().shift(1).to_numpy()   # prior 30 bars only
        per_day[day] = (bars, atr, roll, level_tracks(day, bars, daily))
        calib.append(roll[START - 1:LAST] / atr)
    c_ivol = K_BAND / np.nanmedian(np.concatenate(calib))          # ivol band median = atr band median
    print(f"{len(days)} days; ivol band = {c_ivol:.2f} x mean 1-min range of the prior 30 bars", flush=True)
    for day, (bars, atr, roll, tracks) in per_day.items():
        rng = np.random.default_rng([SEED, day.toordinal()])
        H, band_atr = K_H * atr, np.full(len(bars), K_BAND * atr)
        band_ivol = np.where(np.isfinite(roll), c_ivol * roll, K_BAND * atr) * 1.0
        alltr = [{**t, "fake": False} for t in tracks] + fake_tracks(tracks, atr, rng)
        close = bars["close"].to_numpy()
        for r in RES:
            for phase in range(r):
                ends, hi, lo, cl = coarse(bars, r, phase)
                for bname, band in (("atr", band_atr), ("ivol", band_ivol)):
                    if bname == "ivol" and r != 1:
                        continue
                    for rule in RULES:
                        for t in alltr:
                            for e, side in events(t["price"], t["active"], ends, hi, lo, cl, band, H, rule):
                                ev_rows.append((day, r, phase, bname, rule, t["layer"], t["fake"], t["name"], e, side,
                                                outcome(close, e, t["price"], side, H)))
        # dwell with levels fixed at 10:00 (bar end index 29), vs mirror around the 10:00 close
        s10 = close[29]
        rest = close[29:]
        fixed = [t for t in tracks if t["active"][29]]
        for t in fixed:
            mirror = 2 * s10 - t["price"]
            if np.min(np.abs(np.array([u["price"] for u in fixed]) - mirror)) <= 2 * K_BAND * atr:
                continue
            dwell_rows.append((day, t["layer"], t["name"], abs(t["price"] - s10) / atr,
                               float((np.abs(rest - t["price"]) <= K_BAND * atr).mean()),
                               float((np.abs(rest - mirror) <= K_BAND * atr).mean())))
    ev = pd.DataFrame(ev_rows, columns=["day", "res", "phase", "band", "rule", "layer", "fake", "name", "e", "side", "held"])
    dw = pd.DataFrame(dwell_rows, columns=["day", "layer", "name", "dist_atr", "dwell_real", "dwell_mirror"])
    return ev, dw


def boot_excess(g: pd.DataFrame, rng: np.random.Generator, B: int = 2000) -> tuple[float, float, float]:
    """Excess hold (real - fake) with a day-resampled 95% interval. g: resolved events of one variant."""
    by = g.groupby(["day", "fake"])["held"].agg(["sum", "size"]).unstack("fake").fillna(0)
    days = by.index.to_numpy()
    hr, nr, hf, nf = (by[("sum", False)].to_numpy(), by[("size", False)].to_numpy(),
                      by[("sum", True)].to_numpy(), by[("size", True)].to_numpy())
    point = hr.sum() / nr.sum() - hf.sum() / nf.sum()
    idx = rng.integers(0, len(days), (B, len(days)))
    bs = hr[idx].sum(1) / nr[idx].sum(1) - hf[idx].sum(1) / nf[idx].sum(1)
    return float(point), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarize(ev: pd.DataFrame, dw: pd.DataFrame) -> None:
    rng = np.random.default_rng(7)
    res = ev[ev["held"] >= 0]
    print(f"events {len(ev)}, unresolved {(ev['held'] < 0).mean():.1%}\n")
    rows = []
    for (r, bname, rule, layer), g in res[res["layer"] != "VOL"].assign(layer="TA+OPT").groupby(
            ["res", "band", "rule", "layer"]):
        per_phase = [boot_excess(gp, rng)[0] for _, gp in g.groupby("phase")]
        pt, lo, hi = boot_excess(g, rng)
        n_real = int((~g["fake"]).sum()) / g["phase"].nunique() / g["day"].nunique()
        rows.append({"bars": f"{r}m", "band": bname, "rule": rule, "events/day": round(n_real, 1),
                     "hold real": round(g.loc[~g.fake, "held"].mean(), 3), "hold fake": round(g.loc[g.fake, "held"].mean(), 3),
                     "excess pp": round(100 * pt, 1), "95%": f"[{100 * lo:+.1f}, {100 * hi:+.1f}]",
                     "phase range pp": f"{100 * min(per_phase):+.1f}..{100 * max(per_phase):+.1f}" if r > 1 else ""})
    tab = pd.DataFrame(rows)
    print("TA + OPT levels, all filters (excess = real hold - fake hold; coarse bars pool every start offset):")
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "filters_summary.csv", index=False)

    print("\nBy layer, 1-minute bars, atr band:")
    for rule in RULES:
        for layer in ("TA", "OPT", "VOL"):
            g = res[(res.res == 1) & (res.band == "atr") & (res.rule == rule) & (res.layer == layer)]
            pt, lo, hi = boot_excess(g, rng)
            print(f"  {rule:7s} {layer:4s} n_real {int((~g.fake).sum()):5d}  hold {g.loc[~g.fake, 'held'].mean():.3f} vs "
                  f"{g.loc[g.fake, 'held'].mean():.3f}  excess {100 * pt:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]")

    print("\nDwell (share of 10:00-15:59 closes within 0.05 ATR of a level fixed at 10:00) vs the mirrored level:")
    for layer, g in dw.groupby("layer"):
        d = g.groupby("day")[["dwell_real", "dwell_mirror"]].mean()
        diff = (d.dwell_real - d.dwell_mirror).to_numpy()
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        print(f"  {layer:4s} levels {len(g):4d}: real {g.dwell_real.mean():.3f}, mirror {g.dwell_mirror.mean():.3f}, "
              f"ratio {g.dwell_real.mean() / g.dwell_mirror.mean():.2f}, day-mean diff {100 * diff.mean():+.2f} pp "
              f"[{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}], "
              f"median distance at 10:00 {g.dist_atr.median():.2f} ATR")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ev, dw = run()
    ev.to_parquet(OUT / "events.parquet", index=False)
    dw.to_parquet(OUT / "dwell.parquet", index=False)
    summarize(ev, dw)


if __name__ == "__main__":
    main()
