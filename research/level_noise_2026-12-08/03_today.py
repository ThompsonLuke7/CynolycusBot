"""Today's (2026-12-08) SPY chart, reviewed with the same machinery as 02 (user's circled screenshot).

1. When each options level existed: the live ladder's call wall / put wall / magnets / volume top-3 through the day.
   The Amethyst page draws the CURRENT levels across the whole day, so a morning touch can look like a reaction to
   a level that only appeared in the afternoon.
2. Visits (02's visit rule, 1-minute closes, band 0.05 x ATR14) at the levels known at each minute, with outcomes,
   and the same count for the 3 shifted copies of the level set.
3. Coverage: share of 10:00-15:59 minutes when price was within the page's confluence band (0.10 x ATR14) of any
   drawn level, real vs shifted copies.

    .venv/bin/python research/level_noise_2026-12-08/03_today.py
"""
from __future__ import annotations

import importlib.util
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("nf", HERE / "02_noise_filters.py")
nf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(nf)
DAY = date(2026, 12, 8)


def hm(i: int) -> str:
    return (datetime.combine(DAY, time(9, 31)) + timedelta(minutes=int(i))).strftime("%H:%M")


def main() -> None:
    daily = nf.daily_table()
    bars = nf.regular_bars(DAY)
    atr = float(daily.loc[DAY, "ATR14"])
    tracks = nf.level_tracks(DAY, bars, daily)
    close = bars["close"].to_numpy()
    print(f"{DAY}: {len(bars)} bars, ATR14 {atr:.2f}, band 0.05 ATR = ${0.05 * atr:.2f}, outcome barrier 0.10 ATR = "
          f"${0.10 * atr:.2f}; close range {close.min():.2f}..{close.max():.2f}")

    print("\n1. When each level existed (minutes active; spans by bar end ET):")
    for t in sorted(tracks, key=lambda t: (t["layer"], -t["price"])):
        a = np.flatnonzero(t["active"])
        if len(a):
            runs = np.split(a, np.flatnonzero(np.diff(a) > 1) + 1)
            spans = ", ".join(f"{hm(r[0])}-{hm(r[-1])}" for r in runs[:4]) + (" ..." if len(runs) > 4 else "")
            print(f"  {t['layer']:3s} {t['name']:22s} {t['price']:8.2f}  {len(a):3d} min: {spans}")

    H, band = 0.10 * atr, np.full(len(bars), 0.05 * atr)
    ends, hi, lo, cl = nf.coarse(bars, 1, 0)
    print("\n2. Visits (one per entry; outcome = first close 0.10 ATR beyond on either side):")
    real = []
    for t in tracks:
        for e, side in nf.events(t["price"], t["active"], ends, hi, lo, cl, band, H, "visit"):
            real.append((e, t, side, nf.outcome(close, e, t["price"], side, H)))
    for e, t, side, o in sorted(real, key=lambda x: x[0]):
        print(f"  {hm(e)}  {t['layer']:3s} {t['name']:22s} {t['price']:8.2f} from {'above' if side > 0 else 'below'}  "
              f"-> {['broke', 'held'][o] if o >= 0 else 'open at close'}")
    rr = [o for *_, o in real if o >= 0]
    print(f"  real: {len(real)} visits, held {np.mean(rr):.0%} of {len(rr)} resolved")
    fakes = nf.fake_tracks(tracks, atr, np.random.default_rng([nf.SEED, DAY.toordinal()]))
    copies = [fakes[k * len(tracks):(k + 1) * len(tracks)] for k in range(nf.N_FAKE)]
    for k, copy in enumerate(copies, 1):
        ev = [nf.outcome(close, e, t["price"], s, H) for t in copy
              for e, s in nf.events(t["price"], t["active"], ends, hi, lo, cl, band, H, "visit")]
        res = [o for o in ev if o >= 0]
        print(f"  shifted copy {k} (all levels {copy[0]['price'] - tracks[0]['price']:+.2f}): {len(ev)} visits, "
              f"held {np.mean(res):.0%} of {len(res)}")

    print("\n3. Minutes 10:00-15:59 within the page's confluence band (0.10 ATR) of any drawn level:")

    def coverage(ts: list[dict]) -> float:
        m = np.arange(29, len(bars))
        near = np.zeros(len(m), bool)
        for t in ts:
            near |= t["active"][m] & (np.abs(close[m] - t["price"]) <= 0.10 * atr)
        return float(near.mean())

    print(f"  real levels {coverage(tracks):.0%}; shifted copies " + ", ".join(f"{coverage(c):.0%}" for c in copies))


if __name__ == "__main__":
    main()
