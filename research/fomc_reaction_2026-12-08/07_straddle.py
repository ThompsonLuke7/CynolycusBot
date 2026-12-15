"""Does buying an at-the-money SPY straddle into the 14:00 FOMC statement pay? (plan fixed in README, 18:14 ET)

Per day: the nearest listed expiry on or after the day; the strike nearest SPY at 13:55 with two-sided call and put
quotes. Buy call + put at the 13:55 ask (Databento OPRA cbbo-1m, minute ending 13:55); sell at the bid at 14:30,
15:00, 15:55 (missing bid = 0). Also mid-to-mid. Meeting days use the `fomc` pull; the control is every non-meeting
Wednesday 2023-03..2026-05 from the `ladder` history pull, same clock and rule.

    .venv/bin/python research/fomc_reaction_2026-12-08/07_straddle.py
"""
from __future__ import annotations

import importlib.util
import warnings
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ET = ZoneInfo("America/New_York")
RAW = REPO / "Data" / "research" / "databento" / "OPRA.PILLAR"
MINUTES = REPO / "Data" / "research" / "minute_bars_sip_split" / "SPY"
_s = importlib.util.spec_from_file_location("t", HERE / "04_tests.py")
t = importlib.util.module_from_spec(_s)
_s.loader.exec_module(t)
ENTRY = time(13, 55)
EXITS = {"14:30": time(14, 30), "15:00": time(15, 0), "15:55": time(15, 55)}


def store(schema: str, tag: str, day: date) -> pd.DataFrame | None:
    p = RAW / schema / f"SPY_{tag}" / f"{day}.dbn.zst"
    if not p.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return db.DBNStore.from_file(p).to_df()


def spy_marks(day: date) -> pd.Series:
    """SPY SIP price known at each minute mark (ET wall time HH:MM): close of the bar that ended there."""
    b = pd.read_parquet(MINUTES / f"{day:%Y-%m}.parquet", columns=["timestamp", "close"])
    et = b["timestamp"].dt.tz_convert(ET)
    b = b[et.dt.date == day]
    return pd.Series(b["close"].to_numpy(), index=(et[et.dt.date == day] + pd.Timedelta(minutes=1)).dt.strftime("%H:%M"))


def one_day(day: date, tag: str) -> dict | None:
    d, q = store("definition", tag, day), store("cbbo-1m", tag, day)
    if d is None or q is None:
        return None
    d = d.drop_duplicates("symbol")
    defs = pd.DataFrame({"symbol": d["symbol"].to_numpy(), "strike": d["strike_price"].to_numpy(float),
                         "exp": pd.to_datetime(d["expiration"]).dt.date.to_numpy(),
                         "cp": d["instrument_class"].astype(str).to_numpy()})
    defs = defs[defs["exp"] >= day]
    if defs.empty:
        return None
    exp = defs["exp"].min()
    q = q.assign(hm=q.index.tz_convert(ET).strftime("%H:%M"))
    spy = spy_marks(day)
    if "13:55" not in spy.index or "15:55" not in spy.index:
        return None
    s0 = float(spy["13:55"])
    at = q[q["hm"] == "13:55"].set_index("symbol")
    two = at[(at["bid_px_00"] > 0) & (at["ask_px_00"] >= at["bid_px_00"])]
    legs = defs[(defs["exp"] == exp) & defs["symbol"].isin(two.index)]
    both = legs.groupby("strike")["cp"].nunique()
    strikes = both[both == 2].index.to_numpy()
    if not len(strikes):
        return None
    k = float(strikes[np.argmin(np.abs(strikes - s0))])
    c = legs[(legs.strike == k) & (legs.cp == "C")]["symbol"].iloc[0]
    p = legs[(legs.strike == k) & (legs.cp == "P")]["symbol"].iloc[0]

    def quote(hm: str, sym: str) -> tuple[float, float]:
        r = q[(q["hm"] == hm) & (q["symbol"] == sym)]
        if r.empty:
            return np.nan, np.nan
        return float(r["bid_px_00"].iloc[0]), float(r["ask_px_00"].iloc[0])

    cb, ca = quote("13:55", c)
    pb, pa = quote("13:55", p)
    out = {"day": day, "tag": tag, "expiry": exp, "dte": (exp - day).days, "strike": k, "spy_1355": s0,
           "cost_ask": ca + pa, "mid_1355": (cb + ca + pb + pa) / 2, "call_mid_1355": (cb + ca) / 2}
    for name in EXITS:
        xcb, xca = quote(name, c)
        xpb, xpa = quote(name, p)
        out[f"bid_{name}"] = np.nan_to_num(xcb) + np.nan_to_num(xpb)
        out[f"mid_{name}"] = (xcb + xca + xpb + xpa) / 2
        out[f"call_mid_{name}"] = (xcb + xca) / 2
        out[f"spy_{name}"] = float(spy.get(name, np.nan))
    return out


def report(df: pd.DataFrame, label: str) -> None:
    for name in EXITS:
        pl = 100 * (df[f"bid_{name}"] / df["cost_ask"] - 1)
        pm = 100 * (df[f"mid_{name}"] / df["mid_1355"] - 1)
        b = t.boot(pl.to_numpy())
        print(f"  {label} exit {name}: ask->bid {b['mean_bp']:+.1f}% [{b['lo']:+.1f}, {b['hi']:+.1f}] hit {b['hit']:.0%} "
              f"n {b['n']} | mid->mid {pm.mean():+.1f}% (median {pm.median():+.1f}%)")


def main() -> None:
    m = pd.read_parquet(HERE / "outputs" / "meetings_scored.parquet")
    fomc_days = sorted(d.date() for d in m["date"])
    rows = [r for d in fomc_days if (r := one_day(d, "fomc"))]
    hist = [date.fromisoformat(x) for x in (REPO / "research/options_levels_2026-12-08/history_days.txt").read_text().split()]
    weds = [d for d in hist if d.weekday() == 2 and d not in set(fomc_days)]
    ctrl = [r for d in weds if (r := one_day(d, "ladder"))]
    f, c = pd.DataFrame(rows), pd.DataFrame(ctrl)
    print(f"meeting days with a straddle: {len(f)} of {len(fomc_days)}; DTE counts {f['dte'].value_counts().sort_index().to_dict()}")
    print(f"control Wednesdays: {len(c)} of {len(weds)}")

    pd.concat([f, c]).to_parquet(HERE / "outputs" / "straddle_days.parquet", index=False)

    # data check: the option prices must track SPY
    both = pd.concat([f, c])
    rc = both["call_mid_14:30"] / both["call_mid_1355"] - 1
    rs = both["spy_14:30"] / both["spy_1355"] - 1
    rst = both["mid_14:30"] / both["mid_1355"] - 1
    ok = rc.notna() & rs.notna() & rst.notna()
    c1, c2 = np.corrcoef(rc[ok], rs[ok])[0, 1], np.corrcoef(rst[ok], rs[ok].abs())[0, 1]
    print(f"original check, pooled (13:55->14:30, n {ok.sum()}): corr(call %, SPY %) {c1:+.2f} [failed < 0.8 on "
          f"2026-12-10; replaced, see README]; corr(straddle, |SPY|) {c2:+.2f}")
    # replacement gate (README "Data-check amendment", fixed 2026-12-10 00:43 ET before computing it)
    passed = True
    for label, g in (("meetings", f), ("controls", c)):
        dc, ds = g["call_mid_14:30"] - g["call_mid_1355"], g["spy_14:30"] - g["spy_1355"]
        pc, ps = g["call_mid_14:30"] / g["call_mid_1355"] - 1, g["spy_14:30"] / g["spy_1355"] - 1
        mk = dc.notna() & ds.notna()
        cd = np.corrcoef(dc[mk], ds[mk])[0, 1]
        sp = pd.Series(pc[mk].to_numpy()).corr(pd.Series(ps[mk].to_numpy()), method="spearman")
        same = float((g.loc[mk, "call_mid_14:30"] == g.loc[mk, "call_mid_1355"]).mean())
        ok_g = cd >= 0.8 and sp >= 0.8 and same < 0.05
        passed &= ok_g
        print(f"  data check {label} (n {mk.sum()}): corr($ call, $ SPY) {cd:+.2f}; Spearman % {sp:+.2f}; "
              f"identical mid {same:.1%} -> {'pass' if ok_g else 'FAIL'}")
    if not passed:
        raise SystemExit("data check failed: option mids do not track SPY (results withdrawn)")

    print("\nPrimary + exits (P&L in % of premium):")
    report(f, "FOMC")
    f23 = f[f["day"] >= date(2023, 3, 1)]
    f23 = f23[f23["day"] <= date(2026, 5, 29)]
    print("\nSame window as the control (2023-03..2026-05):")
    report(f23, "FOMC 2023-26")
    report(c, "other Wed")
    for name, frame in (("FOMC", f), ("other Wed", c)):
        realized = (frame["spy_15:55"] - frame["spy_1355"]).abs()
        print(f"  {name}: straddle mid at 13:55 = {100 * (frame['mid_1355'] / frame['spy_1355']).median():.2f}% of SPY "
              f"(median); realized |13:55->15:55| / straddle mid: median {(realized / frame['mid_1355']).median():.2f}, "
              f"mean {(realized / frame['mid_1355']).mean():.2f}")
    sc = m.set_index(m["date"].dt.date)
    f["regime"] = np.where((f["day"].map(sc["cycle"]) == "hiking") & (f["day"].map(sc["cpi_yoy_lag2"]) > 3),
                           "hiking+CPI>3", "other")
    f["vix_hi"] = f["day"].map(sc["vix_prev"]) > sc["vix_prev"].median()
    print("\nExploratory splits (exit 15:55, ask->bid):")
    for col in ("regime", "vix_hi"):
        for v, g in f.groupby(col):
            b = t.boot((100 * (g["bid_15:55"] / g["cost_ask"] - 1)).to_numpy())
            print(f"  {col}={v}: {b['mean_bp']:+.1f}% [{b['lo']:+.1f}, {b['hi']:+.1f}] n {b['n']}")
    f.to_parquet(HERE / "outputs" / "straddles_fomc.parquet", index=False)
    c.to_parquet(HERE / "outputs" / "straddles_control_wed.parquet", index=False)


if __name__ == "__main__":
    main()
