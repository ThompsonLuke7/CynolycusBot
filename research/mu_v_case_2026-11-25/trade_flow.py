"""Buy/sell pressure in MU on 2026-11-25 from SIP trades signed against the NBBO (descriptive case study).

There is no order-book depth for this day (our Schwab book recordings start 2026-12-03), so this is the closest
substitute: every regular-session trade, signed as a buy when it printed above the prevailing NBBO midpoint and
a sell below it (Lee-Ready quote rule; trades exactly at the midpoint take the tick rule), with the quote taken
strictly before the trade. Quote sizes are the best venue's only, so they are not depth and are not used.

Excluded prints (condition codes, CTA/UTP): average-price (W), out-of-sequence (Z, U), extended-hours (T),
prior-reference (P), derivatively priced (4), qualified contingent / contingent (7, V), cash / next-day / seller
(C, N, R), official open / close reports (Q, M) and price-variation (H). Kept: regular, odd-lot (I), intermarket
sweep (F, an aggressive order that takes several venues at once), opening/closing crosses.

    PYTHONPATH=. .venv/bin/python research/mu_v_case_2026-11-25/trade_flow.py
Writes Data/research/case_studies/mu_20261125/flow_1m.parquet (refuses to overwrite) and prints the summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TICKS = REPO / "Data" / "research" / "sip_ticks" / "MU"
OUT = REPO / "Data" / "research" / "case_studies" / "mu_20261125" / "flow_1m.parquet"
DAY = "2026-11-25"
EXCLUDE = set("WZUTP47VCNRQMH")
BIG_SHARES = 10_000


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(TICKS / f"{DAY}_trades.parquet")
    qt = pd.read_parquet(TICKS / f"{DAY}_quotes.parquet", columns=["t", "bp", "ap", "bs", "as"])
    return tr, qt


def sign_trades(tr: pd.DataFrame, qt: pd.DataFrame) -> pd.DataFrame:
    codes = tr["c"].fillna("").astype(str)
    keep = ~codes.apply(lambda c: bool(set(c) & EXCLUDE))
    tr = tr[keep & (tr["s"] > 0) & (tr["p"] > 0)].sort_values("t").reset_index(drop=True)
    q = qt[(qt["bp"] > 0) & (qt["ap"] > 0) & (qt["ap"] >= qt["bp"])].sort_values("t")
    q = q.assign(mid=(q["bp"] + q["ap"]) / 2, spread=q["ap"] - q["bp"])[["t", "mid", "spread", "bp", "ap"]]
    m = pd.merge_asof(tr, q, on="t", direction="backward", allow_exact_matches=False)
    tick = np.sign(m["p"].diff()).replace(0, np.nan).ffill().fillna(0)
    side = np.where(m["p"] > m["mid"], 1.0, np.where(m["p"] < m["mid"], -1.0, tick))
    m["side"] = np.where(m["mid"].isna(), tick, side)
    m["iso"] = m["c"].astype(str).str.contains("F")
    m["offx"] = m["x"].astype(str).eq("D")
    m["et"] = m["t"].dt.tz_convert("America/New_York")
    return m


def per_minute(m: pd.DataFrame) -> pd.DataFrame:
    g = m.assign(minute=m["et"].dt.floor("1min"), buy=np.where(m["side"] > 0, m["s"], 0.0),
                 sell=np.where(m["side"] < 0, m["s"], 0.0),
                 iso_buy=np.where(m["iso"] & (m["side"] > 0), m["s"], 0.0),
                 iso_sell=np.where(m["iso"] & (m["side"] < 0), m["s"], 0.0),
                 big_buy=np.where((m["s"] >= BIG_SHARES) & (m["side"] > 0), m["s"], 0.0),
                 big_sell=np.where((m["s"] >= BIG_SHARES) & (m["side"] < 0), m["s"], 0.0),
                 notional=m["p"] * m["s"])
    f = g.groupby("minute").agg(trades=("s", "size"), volume=("s", "sum"), buy=("buy", "sum"), sell=("sell", "sum"),
                                iso_buy=("iso_buy", "sum"), iso_sell=("iso_sell", "sum"), big_buy=("big_buy", "sum"),
                                big_sell=("big_sell", "sum"), notional=("notional", "sum"), low=("p", "min"),
                                high=("p", "max"), close=("p", "last"), spread=("spread", "median"))
    f["vwap"] = f["notional"] / f["volume"]
    f["delta"] = f["buy"] - f["sell"]
    f["cum_delta"] = f["delta"].cumsum()
    f["imbalance"] = f["delta"] / (f["buy"] + f["sell"]).replace(0, np.nan)
    return f


def window(f: pd.DataFrame, a: str, b: str) -> pd.Series:
    w = f.between_time(a, b, inclusive="left")
    buy, sell = w["buy"].sum(), w["sell"].sum()
    return pd.Series({"volume_m": w["volume"].sum() / 1e6, "buy_share": buy / (buy + sell), "delta_m": (buy - sell) / 1e6,
                      "iso_buy_share": w["iso_buy"].sum() / max(w["iso_buy"].sum() + w["iso_sell"].sum(), 1),
                      "big_buy_m": w["big_buy"].sum() / 1e6, "big_sell_m": w["big_sell"].sum() / 1e6,
                      "spread_c": 100 * w["spread"].median(), "price_from": w["close"].iat[0], "price_to": w["close"].iat[-1]})


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    tr, qt = load()
    m = sign_trades(tr, qt)
    print(f"trades {len(tr):,} -> kept {len(m):,}; quotes {len(qt):,}; first {m['et'].min()} last {m['et'].max()}")
    print(f"unsigned by quote (tick rule): {m['mid'].isna().mean():.2%}; at the midpoint: {(m['p'] == m['mid']).mean():.1%}; "
          f"off-exchange share of volume: {m.loc[m['offx'], 's'].sum() / m['s'].sum():.1%}")
    f = per_minute(m)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.reset_index().to_parquet(OUT, index=False)
    pd.set_option("display.width", 220)
    wins = [("09:30", "10:00"), ("10:00", "11:00"), ("11:00", "11:30"), ("11:30", "11:53"), ("11:53", "12:15"),
            ("12:15", "13:00"), ("13:00", "14:00"), ("14:00", "15:00"), ("15:00", "16:00")]
    print(pd.DataFrame({f"{a}-{b}": window(f, a, b) for a, b in wins}).T.round(3).to_string())
    f5 = f.resample("5min").agg({"volume": "sum", "buy": "sum", "sell": "sum", "iso_buy": "sum", "iso_sell": "sum",
                                 "low": "min", "close": "last"})
    f5["buy_share"] = f5["buy"] / (f5["buy"] + f5["sell"])
    f5["cum_delta_m"] = (f5["buy"] - f5["sell"]).cumsum() / 1e6
    print(f5.between_time("11:00", "13:00").assign(volume=lambda d: d["volume"] / 1e3)[
        ["close", "low", "volume", "buy_share", "iso_buy", "iso_sell", "cum_delta_m"]].round(3).to_string())


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    main()
