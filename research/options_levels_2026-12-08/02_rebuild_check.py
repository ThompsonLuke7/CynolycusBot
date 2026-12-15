"""Gate for the history purchase: do options levels rebuilt from Databento OPRA match the live Amethyst ladders?

For each check day (check_days.txt: 5 seeded days from the 51 pre-October days with full live ladders) and each half
hour 10:00..15:30 ET, compare the live ladder (Data/dealer_positioning/SPY/snapshots/gamma_ladder_*.csv, the last
snapshot at or before the time) with a rebuild from OPRA:
    open interest   statistics stat_type 9 (published 06:30 ET; identical across venues)
    gamma / vega    Black-Scholes from the cbbo-1m mid, at the SIP SPY close at the time
                    mode "minute": IV from the mid at that minute
                    mode "open":   IV from the 09:45 mid held fixed per contract (sticky strike); only gamma/vega
                                   are recomputed for the current spot and time. This is what the history purchase
                                   (opening quotes only) can support.
Both sides then go through the live code: build_gamma_ladder + _core_levels_from_ladder (magnet quantile 0.90), with
the live runner's +-4% strike window and 0-2 weekday expiries.

Pass rule (fixed before running, 2026-12-08 ~17:05 ET): history is bought in "open" mode if, over all check times,
call wall, put wall and nearest magnet each match exactly >= 80% of the time and the gamma flip is within $1 on
>= 80%. Otherwise compare with "minute" mode and re-quote with full-day quotes.

    .venv/bin/python research/options_levels_2026-12-08/02_rebuild_check.py
"""
from __future__ import annotations

import sys
import warnings
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from research.options_lab.pricing import bsm_greeks, implied_vol_batch  # noqa: E402
from strategies.dealer_positioning.levels import _core_levels_from_ladder, build_gamma_ladder  # noqa: E402

ET = ZoneInfo("America/New_York")
RAW = REPO / "Data" / "research" / "databento" / "OPRA.PILLAR"
SNAP = REPO / "Data" / "dealer_positioning" / "SPY" / "snapshots"
MINUTES = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"
OUT = HERE / "outputs"
TIMES = [time(h, m) for h in range(10, 16) for m in (0, 30)]
OPEN_IV_AT = time(9, 45)
OI_CUTOFF = time(9, 35)      # open interest must be known before the first level mark
R, Q = 0.04, 0.012          # flat rate / SPY dividend yield; second-order for 0-2 DTE
WINDOW_PCT, MAGNET_Q = 0.04, 0.90


def load_store(schema: str, tag: str, day: date) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return db.DBNStore.from_file(RAW / schema / f"SPY_{tag}" / f"{day.isoformat()}.dbn.zst").to_df()


def contracts(day: date, tag: str = "ladder") -> pd.DataFrame:
    """One row per listed contract: symbol, strike, expiry date, right, open interest (0 when OPRA sent none).

    Open interest = messages received before OI_CUTOFF (09:35 ET, the first level mark). OPRA publishes it at 06:30
    ET (stamped 09:31 ET in the backfill before 2023-03-28); venues must agree. Later messages are ignored: the only
    ones in 2023-03..2026-06 are post-close zeros on the 2023-07-03 and 2023-11-24 half days (checked 2026-12-10).
    """
    d = load_store("definition", tag, day).drop_duplicates("symbol")
    c = pd.DataFrame({"symbol": d["symbol"].to_numpy(), "strike": d["strike_price"].to_numpy(float),
                      "expiration": pd.to_datetime(d["expiration"]).dt.date.to_numpy(),
                      "option_type": d["instrument_class"].astype(str).to_numpy()})
    st = load_store("statistics", tag, day)
    st = st[(st["stat_type"] == 9) & (st.index < pd.Timestamp(datetime.combine(day, OI_CUTOFF, ET)))]
    oi = st.groupby("symbol")["quantity"].first()
    if (st.groupby("symbol")["quantity"].nunique() > 1).any():
        raise ValueError(f"{day}: venues disagree on pre-open open interest")
    c["open_interest"] = c["symbol"].map(oi).fillna(0.0).astype(float)
    c["has_oi_record"] = c["symbol"].isin(oi.index)
    return c


def mids(day: date, tag: str = "ladder") -> pd.DataFrame:
    """Mid per symbol per minute, indexed by bar end (UTC); only two-sided, uncrossed quotes."""
    q = load_store("cbbo-1m", tag, day)
    ok = (q["bid_px_00"] > 0) & (q["ask_px_00"] >= q["bid_px_00"])
    q = q[ok]
    return pd.DataFrame({"symbol": q["symbol"].to_numpy(), "t": q.index,
                         "mid": ((q["bid_px_00"] + q["ask_px_00"]) / 2).to_numpy()})


def spy_at(day: date) -> pd.Series:
    """SPY SIP price known at each minute mark (UTC): the close of the bar that ended there."""
    b = pd.read_parquet(MINUTES / f"{day:%Y-%m}.parquet", columns=["timestamp", "close"])
    b = b[b["timestamp"].dt.tz_convert(ET).dt.date == day]
    return pd.Series(b["close"].to_numpy(), index=b["timestamp"] + pd.Timedelta(minutes=1))


def years_left(expiry: np.ndarray, at: datetime) -> np.ndarray:
    close = np.array([datetime.combine(e, time(16, 0), ET).timestamp() for e in expiry])
    return np.maximum(close - at.timestamp(), 600.0) / (365.0 * 86400.0)


def iv_of(c: pd.DataFrame, mid: pd.Series, spot: float, at: datetime) -> np.ndarray:
    m = c["symbol"].map(mid).to_numpy(float)
    T = years_left(c["expiration"].to_numpy(), at)
    out = np.full(len(c), np.nan)
    ok = np.isfinite(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = implied_vol_batch(m[ok], spot, c["strike"].to_numpy(float)[ok], T[ok], R, Q,
                                c["option_type"].to_numpy()[ok], american=False)
    out[ok] = [np.nan if v is None else float(v) for v in raw]
    return out


def rebuild_ladder(c: pd.DataFrame, iv: np.ndarray, spot: float, at: datetime) -> pd.DataFrame:
    T = years_left(c["expiration"].to_numpy(), at)
    g = bsm_greeks(spot, c["strike"].to_numpy(float), T, R, Q, np.nan_to_num(iv, nan=0.0), c["option_type"].to_numpy())
    rows = c.assign(gamma=np.where(np.isfinite(iv), g.gamma, 0.0), vega=np.where(np.isfinite(iv), g.vega / 100.0, 0.0),
                    delta=g.delta, iv=iv * 100.0, volume=0.0, symbol="SPY", timestamp=at.isoformat(),
                    expiration=c["expiration"].astype(str), dte=0, expiry_bucket="")
    rows = rows[(rows["strike"] - spot).abs() <= spot * WINDOW_PCT]
    return build_gamma_ladder(rows, spot=spot)


def live_ladder(day: date, at: datetime) -> tuple[pd.DataFrame, datetime] | None:
    files = sorted(SNAP.glob(f"gamma_ladder_{day:%Y%m%d}T*.csv"))
    stamps = [datetime.strptime(f.name[13:28], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for f in files]
    before = [(s, f) for s, f in zip(stamps, files) if s <= at and (at - s).total_seconds() <= 180]
    if not before:
        return None
    s, f = before[-1]
    return pd.read_csv(f), s


def magnets(ladder: pd.DataFrame) -> set[float]:
    thr = float(ladder["abs_net_gex"].quantile(MAGNET_Q))
    return set(ladder.loc[ladder["abs_net_gex"] >= thr, "strike"].astype(float))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    days = [date.fromisoformat(x) for x in (HERE / "check_days.txt").read_text().split()]
    rec = []
    for day in days:
        c = contracts(day)
        exp_live = sorted({e for e in c["expiration"]})
        mid = mids(day)
        spy = spy_at(day)
        t_open = datetime.combine(day, OPEN_IV_AT, ET).astimezone(timezone.utc)
        s_open = float(spy.loc[:t_open].iloc[-1])
        iv_open = iv_of(c, mid[mid["t"] == t_open].set_index("symbol")["mid"], s_open, t_open)
        print(f"{day}: {len(c)} contracts, expiries {exp_live}, OI records {c['has_oi_record'].mean():.0%}, "
              f"IV at 09:45 solved {np.isfinite(iv_open).mean():.0%}", flush=True)
        for tt in TIMES:
            at = datetime.combine(day, tt, ET).astimezone(timezone.utc)
            got = live_ladder(day, at)
            if got is None:
                continue
            live, stamp = got
            s_live = float(live["spot"].iloc[0])
            spot = float(spy.loc[:at].iloc[-1])
            lv = _core_levels_from_ladder(live, s_live, MAGNET_Q)
            row = {"day": day, "time": tt.strftime("%H:%M"), "spot_live": s_live, "spot_sip": spot,
                   "live_cw": lv["call_wall"], "live_pw": lv["put_wall"], "live_mag": lv["nearest_magnet"],
                   "live_flip": lv["gamma_flip"], "live_vega": lv["vega_wall"]}
            m_now = mid[mid["t"] == at].set_index("symbol")["mid"]
            for mode, iv in (("minute", iv_of(c, m_now, spot, at)), ("open", iv_open)):
                rb = rebuild_ladder(c, iv, spot, at)
                lr = _core_levels_from_ladder(rb, spot, MAGNET_Q)
                both = live.merge(rb, on="strike", suffixes=("_l", "_r"))
                row.update({
                    f"{mode}_cw": lr["call_wall"], f"{mode}_pw": lr["put_wall"], f"{mode}_mag": lr["nearest_magnet"],
                    f"{mode}_flip": lr["gamma_flip"], f"{mode}_vega": lr["vega_wall"],
                    f"{mode}_mag_jaccard": len(magnets(live) & magnets(rb)) / max(1, len(magnets(live) | magnets(rb))),
                    f"{mode}_netgex_corr": float(np.corrcoef(both["net_gex_l"], both["net_gex_r"])[0, 1]),
                })
                if mode == "minute":
                    row["oi_exact_call"] = float((both["call_oi_l"] == both["call_oi_r"]).mean())
                    row["oi_exact_put"] = float((both["put_oi_l"] == both["put_oi_r"]).mean())
                    row["strikes_live"], row["strikes_both"] = len(live), len(both)
                    iv_l = both["call_iv_l"].replace(0, np.nan)
                    row["call_iv_med_diff_pts"] = float((both["call_iv_r"] - iv_l).abs().median())
            rec.append(row)
    df = pd.DataFrame(rec)
    df.to_csv(OUT / "rebuild_check.csv", index=False)
    print(f"\n{len(df)} comparisons over {df['day'].nunique()} days")
    print(f"spot: live - SIP median |diff| ${(df.spot_live - df.spot_sip).abs().median():.3f}")
    print(f"open interest identical per strike: calls {df.oi_exact_call.mean():.1%}, puts {df.oi_exact_put.mean():.1%}; "
          f"strikes matched {df.strikes_both.sum() / df.strikes_live.sum():.1%}; call IV median |diff| "
          f"{df.call_iv_med_diff_pts.median():.2f} vol pts")
    for mode in ("minute", "open"):
        out = {k: float((df[f"live_{k}"] == df[f"{mode}_{k}"]).mean()) for k in ("cw", "pw", "mag", "vega")}
        flip_ok = float(((df["live_flip"] - df[f"{mode}_flip"]).abs() <= 1.0).mean())
        print(f"{mode:6s}: call wall {out['cw']:.0%}, put wall {out['pw']:.0%}, nearest magnet {out['mag']:.0%}, "
              f"vega wall {out['vega']:.0%}, flip within $1 {flip_ok:.0%}, magnet-set Jaccard "
              f"{df[f'{mode}_mag_jaccard'].mean():.2f}, net GEX corr {df[f'{mode}_netgex_corr'].median():.3f}")
        passed = min(out["cw"], out["pw"], out["mag"], flip_ok) >= 0.80
        print(f"        pass rule (>=80% on CW, PW, magnet, flip): {'PASS' if passed else 'FAIL'}")
    print("\nper day (open mode exact-match share: cw, pw, mag):")
    print(df.groupby("day").apply(lambda g: pd.Series({k: (g[f'live_{k}'] == g[f'open_{k}']).mean()
                                                       for k in ('cw', 'pw', 'mag')})).round(2).to_string())


if __name__ == "__main__":
    main()
