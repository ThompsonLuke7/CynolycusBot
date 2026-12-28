"""E4: two pre-registered 30m hypotheses (00_preregistration.md) on the 30m SIP store (split-adjusted, no dividends).

E4a same-half-hour seasonality (Heston, Korajczyk & Sadka 2010); E4b short-term reversal by SPY volatility state
(Nagel 2012). Universe = the store's names (survivor-shaped: names that were alive when the store was built).
Rules applied to the data:
- regular slots 09:30..15:30 ET only (the 16:00 bar is after the close);
- half-days dropped: sessions whose SPY 15:30 bar volume is < 20% of SPY's median 15:30 volume (those bars are
  after the 13:00 close);
- sealed data (2026-10-01 and later) is dropped at load.
Writes outputs/e4_30m.csv.

Run: .venv/bin/python -I research/retrain_followups_2026-12-22/e4_30m_hypotheses.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "research" / "retrain_review_2026-12-21"))

import numpy as np
import pandas as pd

from common import week_block_ci

OUT = HERE / "outputs"
SRC = REPO / "Data" / "research" / "bars_30m_sip_split"
SEALED = "2026-10-01"
SEL_END = "2026-01-01"
COST_BP = 10.0
SLOTS = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 30) if "09:30" <= f"{h:02d}:{m:02d}"]  # 13 bars


def load_panel() -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(p for p in SRC.glob("*.parquet"))
    frames = {}
    for p in files:
        d = pd.read_parquet(p, columns=["open", "close", "volume"])
        et = d.index.tz_convert("America/New_York")
        d = d.assign(date=et.strftime("%Y-%m-%d"), slot=et.strftime("%H:%M"))
        d = d[(d["date"] < SEALED) & d["slot"].isin(SLOTS)]
        frames[p.stem] = d
    spy = frames["SPY"]
    v1530 = spy[spy["slot"] == "15:30"].set_index("date")["volume"]
    dates = sorted(set(spy["date"]))
    half = set(v1530[v1530 < 0.2 * v1530.median()].index) | (set(dates) - set(v1530.index))
    dates = [d for d in dates if d not in half]
    di = {d: i for i, d in enumerate(dates)}
    si = {s: j for j, s in enumerate(SLOTS)}
    names = sorted(frames)
    C = np.full((len(dates), len(SLOTS), len(names)), np.nan, dtype=np.float64)
    O = np.full((len(dates), len(names)), np.nan, dtype=np.float64)
    for k, n in enumerate(names):
        d = frames[n]
        d = d[d["date"].isin(di)]
        C[d["date"].map(di).to_numpy(), d["slot"].map(si).to_numpy(), k] = d["close"].to_numpy(float)
        o = d[d["slot"] == "09:30"]
        O[o["date"].map(di).to_numpy(), k] = o["open"].to_numpy(float)
    print(f"{len(names)} names, {len(dates)} sessions ({len(half)} half-days/missing dropped), {dates[0]}..{dates[-1]}")
    return pd.DatetimeIndex(pd.to_datetime(dates)), names, C, O, np.array(names)


def summarize(x: pd.Series, test: str, window: str) -> dict:
    lo, hi = week_block_ci(x)
    se = x.std() / np.sqrt(len(x))
    return {"test": test, "window": window, "n": len(x), "gross_excess_bp": x.mean() * 1e4,
            "net_excess_bp": x.mean() * 1e4 - COST_BP, "gross_lo_bp": lo * 1e4, "gross_hi_bp": hi * 1e4,
            "net_lo_bp": lo * 1e4 - COST_BP, "mde_gross_bp": 2.8 * se * 1e4}


def e4a(dates, C) -> pd.Series:
    """Per (session, slot): top-decile excess return of the same-slot 20-session signal."""
    R = C[:, 1:, :] / C[:, :-1, :] - 1                 # slots 10:00..15:30 vs the previous bar
    ok = np.isfinite(R)
    cs = np.cumsum(np.where(ok, R, 0.0), axis=0)
    cn = np.cumsum(ok, axis=0)
    out, idx = [], []
    for d in range(21, len(dates)):
        s_sum = cs[d - 1] - cs[d - 21]                 # days d-20 .. d-1
        s_n = cn[d - 1] - cn[d - 21]
        sig = np.where(s_n >= 15, s_sum / np.maximum(s_n, 1), np.nan)
        for h in range(R.shape[1]):
            r, s = R[d, h], sig[h]
            v = np.isfinite(r) & np.isfinite(s)
            if v.sum() < 50:
                continue
            top = s[v] >= np.quantile(s[v], 0.9)
            out.append(r[v][top].mean() - r[v].mean())
            idx.append(dates[d] + pd.Timedelta(hours=10 + h // 2, minutes=30 * (h % 2)))
    return pd.Series(out, index=pd.DatetimeIndex(idx).tz_localize("America/New_York").tz_convert("UTC"))


def e4b(dates, C, O, names) -> pd.DataFrame:
    close = C[:, -1, :]                                 # 15:30 bar close = the session close
    spy = close[:, list(names).index("SPY")]
    spy_ret = np.r_[np.nan, spy[1:] / spy[:-1] - 1]
    rv20 = pd.Series(spy_ret).rolling(20, min_periods=20).std().to_numpy() * np.sqrt(252)
    rows = []
    for d in range(5, len(dates) - 2):
        sig = close[d] / close[d - 5] - 1
        ret = close[d + 2] / O[d + 1] - 1               # enter d+1 open, exit d+2 close
        v = np.isfinite(sig) & np.isfinite(ret)
        if v.sum() < 50 or not np.isfinite(rv20[d]):
            continue
        losers = sig[v] <= np.quantile(sig[v], 0.1)
        rows.append((dates[d], ret[v][losers].mean() - ret[v].mean(), rv20[d]))
    df = pd.DataFrame(rows, columns=["date", "excess", "rv20"]).set_index("date")
    df.index = df.index.tz_localize("UTC")
    sel = df[df.index < pd.Timestamp(SEL_END, tz="UTC")]
    cuts = np.quantile(sel["rv20"], [1 / 3, 2 / 3])     # fixed on the selection window only
    df["state"] = np.select([df["rv20"] <= cuts[0], df["rv20"] <= cuts[1]], ["low vol", "mid vol"], "high vol")
    df.attrs["cuts"] = cuts
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dates, names, C, O, arr = load_panel()
    sel = pd.Timestamp(SEL_END, tz="UTC")
    rows = []
    a = e4a(dates, C)
    for window, part in (("selection", a[a.index < sel]), ("holdout", a[a.index >= sel])):
        rows.append(summarize(part, "E4a same-slot seasonality, top decile, 30-min hold", window))
    b = e4b(dates, C, O, arr)
    print("E4b SPY rv20 tercile cut-offs (selection):", np.round(b.attrs["cuts"], 4))
    for state in ("high vol", "mid vol", "low vol"):
        s = b[b["state"] == state]["excess"]
        for window, part in (("selection", s[s.index < sel]), ("holdout", s[s.index >= sel])):
            rows.append(summarize(part, f"E4b 5-session losers, 2-session hold, {state}", window))
    df = pd.DataFrame(rows)
    for r in df.itertuples():
        print(f"{r.test} | {r.window}: n={r.n} gross {r.gross_excess_bp:.2f} bp (CI {r.gross_lo_bp:.2f}..{r.gross_hi_bp:.2f})"
              f" net {r.net_excess_bp:.2f} MDE {r.mde_gross_bp:.2f}", flush=True)
    for test in ("E4a same-slot seasonality, top decile, 30-min hold", "E4b 5-session losers, 2-session hold, high vol"):
        s = df[(df.test == test) & (df.window == "selection")].iloc[0]
        h = df[(df.test == test) & (df.window == "holdout")].iloc[0]
        works = s.net_lo_bp > 0 and h.net_excess_bp > 0
        df.loc[df.test == test, "works"] = works
        print(test, "->", "Works" if works else "Doesn't work (pre-registered rule)")
    df.to_csv(OUT / "e4_30m.csv", index=False)
    print("wrote", OUT / "e4_30m.csv")


if __name__ == "__main__":
    main()
