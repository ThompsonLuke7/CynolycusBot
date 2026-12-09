"""X4: trend days vs chop days. Do the X3 credit spreads (and the X1 fades) lose on trend days, and can that
be seen at entry time? Exploratory, in-sample, the same 62 SPY sessions as X1-X3.

Fixed 2026-12-07 ~16:35 ET, before any of these splits was computed (the user's hypothesis: spreads win on chop
days, lose on trend days, because the sold strike sits in the trend's path):

Trades
  spreads  X3 REAL touches, 0DTE $2 credit spread beyond the level, held to expiry, base costs (n=493), plus
           the X3 matched random-minute controls (same shape, same session; n=1,039).
  fades    X1 "study race" fades of REAL touches, priced as 100 SPY shares with a 1-cent round trip.

Ex post (descriptive only; needs the close)
  trend ratio = |close - open| / (high - low) of the session (RTH), split into terciles over the 62 sessions:
  chop / middle / trend.  "Into the day's move": a call spread on a session that closed above its open, a
  put spread on one that closed below (the sold strike in the move's path).

Ex ante (known at entry; each split tested once, as is)
  F1 calm vs busy: the frozen intraday range state (signals.market_regime.intraday_state, model fit
     2016-2024, never refit, so 2026 is out of sample) at the latest 30-minute clock at or before entry.
     calm = QUIET/NORMAL, busy = ACTIVE/VOLATILE. Assumes real-time bars at the clock; the live publisher
     waits 16 minutes for SIP bars.
  F2 away vs into: entry price vs the 09:30 open. "away" = the spread is on the side the day is moving away
     from (put spread while up on the day, call spread while down); "into" = the other.
     For fades: "with the day" = long while up on the day, short while down.
  F3 dealer gamma: the sum of net GEX on the latest archived SPY ladder at or before entry (at most 5 minutes
     old). positive vs negative.
  Predictions: calm > busy, away > into, GEX+ > GEX- for spreads; calm > busy, with > against, GEX+ > GEX- for
  fades. Statistic: the difference in mean dollars per trade, 95% range clustered by session.

    PYTHONPATH=. .venv/bin/python -W ignore research/level_confluence_trades_2026-12-07/04_day_type.py
"""
from __future__ import annotations

import functools
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("x1", HERE / "01_spy_trades.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

from signals.market_regime import intraday_state as I  # noqa: E402
from strategies.level_fade_shadow.levels import ladder_index  # noqa: E402

ET = x1.ET
BARS_5M = REPO / "Data" / "research" / "level_confluence_trades" / "bars_5m"   # immutable once written
E13_CACHE = REPO / "Data" / "research" / "regime_40y" / "bars_5m_e13"
LADDER_MAX_AGE_S = 300


@functools.lru_cache(maxsize=None)
def bars_of(session: str) -> pd.DataFrame:
    return x1.spy_bars(session)


def clustered_diff(y: np.ndarray, d: np.ndarray, g: np.ndarray) -> tuple[float, float, float]:
    """Mean(y | d=1) - mean(y | d=0) with a session-clustered 95% range (OLS on [1, d], CR1 sandwich)."""
    X = np.column_stack([np.ones(len(y)), d.astype(float)])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((2, 2))
    groups = pd.Series(range(len(y))).groupby(g).indices
    for idx in groups.values():
        s = X[idx].T @ e[idx]
        meat += np.outer(s, s)
    k = len(groups)
    v = xtx_inv @ meat @ xtx_inv * k / (k - 1)
    se = math.sqrt(v[1, 1])
    return float(beta[1]), float(beta[1] - 1.96 * se), float(beta[1] + 1.96 * se)


def five_minute_bars(symbol: str) -> pd.DataFrame:
    """E13's immutable fresh SIP cache (..2026-11-25) plus a one-time fetch of 2026-11-20..12-05."""
    BARS_5M.mkdir(parents=True, exist_ok=True)
    extra = BARS_5M / f"{symbol}_20261120_20261205.parquet"
    if not extra.exists():
        b = I._fetch_5m(symbol, datetime(2026, 11, 20, tzinfo=timezone.utc), datetime(2026, 12, 5, 23, tzinfo=timezone.utc), feed="sip")
        b = b.reset_index() if "timestamp" not in b.columns else b
        b.to_parquet(extra)
    old = pd.read_parquet(E13_CACHE / f"{symbol}.parquet")
    new = pd.read_parquet(extra)
    both = pd.concat([old, new[old.columns.intersection(new.columns)]], ignore_index=True)
    both["timestamp"] = pd.to_datetime(both["timestamp"], utc=True)
    return both.drop_duplicates("timestamp", keep="first").sort_values("timestamp")


def range_states(sessions: list[str]) -> pd.DataFrame:
    spy, vixy = I.normalize_bars(five_minute_bars("SPY")), I.normalize_bars(five_minute_bars("VIXY"))
    rows = I.session_states("SPY", spy, vixy, fomc_days=I.fomc_statement_days(),
                            sessions=[pd.Timestamp(s) for s in sessions])
    out = I.apply_model(rows, I.load_model())
    out["session"] = out["session"].dt.strftime("%Y-%m-%d")
    return out[["session", "clock_min", "range_state", "range_ratio", "s_range_atr"]]


def state_at(states: pd.DataFrame, session: str, minute: int) -> str:
    s = states[(states.session == session) & (states.clock_min <= minute)]
    return str(s.sort_values("clock_min")["range_state"].iloc[-1]) if len(s) else "none"


def net_gex_at(session: str, at: pd.Timestamp, cache: dict) -> float:
    idx = cache.setdefault(session, ladder_index("SPY", pd.Timestamp(session).date()))
    at_utc = at.tz_convert("UTC").to_pydatetime()
    ok = [(t, p) for t, p in idx if t <= at_utc and (at_utc - t).total_seconds() <= LADDER_MAX_AGE_S]
    if not ok:
        return float("nan")
    return float(pd.read_csv(ok[-1][1], usecols=["net_gex"])["net_gex"].sum())


def day_stats(sessions: list[str]) -> pd.DataFrame:
    rows = []
    for s in sessions:
        b = bars_of(s)
        o, c, h, l = float(b["open"].iloc[0]), float(b["close"].iloc[-1]), float(b["high"].max()), float(b["low"].min())
        rows.append({"session": s, "open": o, "close": c, "range": h - l, "trend_ratio": abs(c - o) / (h - l),
                     "day_dir": int(np.sign(c - o))})
    d = pd.DataFrame(rows)
    d["day_type"] = pd.qcut(d["trend_ratio"], 3, labels=["chop", "middle", "trend"]).astype(str)
    return d


def annotate(df: pd.DataFrame, days: pd.DataFrame, states: pd.DataFrame, side_sign: pd.Series) -> pd.DataFrame:
    """side_sign: +1 = the trade loses if price rises (call spread / short fade), -1 the mirror."""
    out = df.merge(days, on="session", how="left")
    ladders: dict = {}
    st, gex, away = [], [], []
    for r in out.itertuples():
        at = pd.Timestamp(f"{r.session} {r.t}", tz=ET)
        bars = bars_of(r.session)
        px = float(bars.loc[bars.index <= at - pd.Timedelta(minutes=1), "close"].iloc[-1])
        st.append(state_at(states, r.session, at.hour * 60 + at.minute))
        gex.append(net_gex_at(r.session, at, ladders))
        away.append(int(np.sign(px - r.open)))
    out["state"] = st
    out["calm"] = out["state"].isin(["QUIET", "NORMAL"])
    out["net_gex"] = gex
    out["up_so_far"] = away
    out["side_sign"] = side_sign.to_numpy()
    # away: the trade's losing direction is opposite to the day's direction so far
    out["away"] = out["side_sign"] * out["up_so_far"] < 0
    out["into_close_move"] = out["side_sign"] * out["day_dir"] > 0
    return out


def report(label: str, df: pd.DataFrame, col: str = "pnl") -> dict:
    res: dict = {"n": int(len(df)), "sessions": int(df.session.nunique())}
    print(f"\n=== {label}: n={len(df)}, sessions={df.session.nunique()} ===")

    def line(name: str, g: pd.DataFrame) -> None:
        m = x1.clustered(g[col], g.session)
        res[name] = {"n": int(len(g)), "days": int(g.session.nunique()), "mean": m[0], "lo": m[1], "hi": m[2],
                     "win": float((g[col] > 0).mean())}
        print(f"  {name:34s} n={len(g):4d} days={g.session.nunique():2d} win {(g[col] > 0).mean() * 100:3.0f}%  "
              f"${m[0]:+7.1f} [{m[1]:+7.1f},{m[2]:+7.1f}]  worst {g[col].min():+.0f}")

    for t in ("chop", "middle", "trend"):
        line(f"ex post {t} day", df[df.day_type == t])
    for t in ("chop", "middle", "trend"):
        for into in (False, True):
            g = df[(df.day_type == t) & (df.into_close_move == into)]
            if len(g):
                line(f"  {t}, {'into' if into else 'away from'} the day's move", g)
    print("  ex ante splits (difference, session-clustered 95% range):")
    for name, mask, a, b in (
        ("F1 calm - busy", df.state != "none", "calm", None),
        ("F2 away - into", pd.Series(True, index=df.index), "away", None),
        ("F3 GEX+ - GEX-", df.net_gex.notna(), "gex_pos", None),
    ):
        g = df[mask].copy()
        g["gex_pos"] = g["net_gex"] > 0
        d = g[a].astype(bool).to_numpy()
        if d.all() or not d.any():
            print(f"    {name}: one side empty")
            continue
        diff = clustered_diff(g[col].to_numpy(float), d, g.session.to_numpy())
        line(f"{name.split()[0]} {a}", g[d])
        line(f"{name.split()[0]} not {a}", g[~d])
        res[name] = {"diff": diff[0], "lo": diff[1], "hi": diff[2], "n_yes": int(d.sum()), "n_no": int((~d).sum())}
        print(f"    {name}: {diff[0]:+.1f} [{diff[1]:+.1f}, {diff[2]:+.1f}]")
    return res


def main() -> None:
    spreads = pd.read_parquet(x1.OUT / "spy_credit_spreads.parquet")
    spreads = spreads[(spreads.status == "ok") & (spreads.dte == "0DTE") & (spreads.exit == "expiry") & (spreads.set == "REAL")]
    ctl = pd.read_parquet(x1.OUT / "spy_credit_spread_controls.parquet")
    ctl = ctl[(ctl.kind == "matched control") & (ctl.hs == 0.005)]
    fades = pd.read_parquet(x1.OUT / "spy_trades.parquet")
    fades = fades[(fades.k_target == "race") & (fades.set == "REAL")].copy()
    fades["pnl"] = fades["pts"] * 100 - 1.0
    sessions = sorted(set(spreads.session) | set(fades.session))
    days = day_stats(sessions)
    states = range_states(sessions)
    print("day types:", days.day_type.value_counts().to_dict(), " trend-ratio tercile edges:",
          np.round(days.trend_ratio.quantile([1 / 3, 2 / 3]).to_numpy(), 2).tolist())
    print("range states at entry clocks available for", states.session.nunique(), "of", len(sessions), "sessions")
    sp = annotate(spreads, days, states, spreads["side"].map({"call spread": 1, "put spread": -1}))
    cs = annotate(ctl, days, states, ctl["side"].map({"call": 1, "put": -1}))
    fd = annotate(fades, days, states, fades["side"].map({"short": 1, "long": -1}))
    # for a fade, "away" already means "with the day": a long while up on the day loses only if price falls
    out = {
        "spreads_at_levels": report("Credit spreads at levels ($ per spread)", sp),
        "spreads_random_minutes": report("Matched controls, random minutes ($ per spread)", cs),
        "fades_shares": report("Fades at levels, study race ($ per 100 shares; F2 'away' = with the day)", fd),
        "day_types": days.to_dict("records"),
    }
    sp.to_parquet(x1.OUT / "x4_spreads_annotated.parquet")
    cs.to_parquet(x1.OUT / "x4_controls_annotated.parquet")
    fd.to_parquet(x1.OUT / "x4_fades_annotated.parquet")
    (x1.OUT / "x4_day_type_summary.json").write_text(json.dumps(out, indent=1, default=str))
    worst = sp.groupby("session")["pnl"].sum().sort_values().head(6)
    print("\nworst sessions for spreads at levels ($, summed):")
    for s, v in worst.items():
        r = days[days.session == s].iloc[0]
        print(f"  {s} {v:+7.0f}  day {r.day_type:6s} trend ratio {r.trend_ratio:.2f} range {r['range']:.2f}")


if __name__ == "__main__":
    main()
