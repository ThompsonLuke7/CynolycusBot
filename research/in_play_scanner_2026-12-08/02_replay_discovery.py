"""Replay SIP minute bars through the LIVE OpeningMomentumCandidateFeed (read-only research).

Why: live opening discovery compares IEX-stream session volume against a SIP 20-day ADV from
the 1d bar cache (since the 2026-11-24 baseline fix), so volume_pace reads ~2-7% of truth and
nothing has passed min_volume_pace=1.25 since 11-25. This replay keeps the rule code unchanged
and only makes the units consistent (SIP session volume vs SIP ADV), to ask: if the scanner
had worked, what would its flagged names have done?

Rule: the live class's observe(), default live policy (cap 60 per session). Scan 09:30-11:00
RTH only (live also scans 04:00-09:30 pre-market, not replayed here).
Entry: open of the first minute after the trigger bar (signal on bar close).
Exit: last regular-session minute close. Side from the candidate direction (long/short).
Control: the equal-weight mean of every other universe name over the same window, same sign
("a random liquid name bought at the same moment").
Costs: none applied (gross); a ~5-10 bp round trip is realistic for these liquid names.

Outputs: outputs/emissions.csv, outputs/caps.csv
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import glob
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from strategies.intraday_structure.candidate_sources import (  # noqa: E402
    DiscoveryBaseline,
    OpeningMomentumCandidateFeed,
)
from strategies.intraday_structure.config import load_config  # noqa: E402
from strategies.intraday_structure.models import Bar  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE, OUT = HERE / "cache", HERE / "outputs"
TZ = "America/New_York"
# The replay feeds SIP minute bars, so its pace denominator is the SIP 1d cache (stream_feed="sip").
# POLICY pins the scanner as it was live on 2026-12-08 (the outputs/ files come from it); the live
# config has since gained window budgets, a 15:00 scan end and the reclaim trigger (NEW_POLICY).
_LIVE = load_config(REPO / "strategies/intraday_structure/config/intraday_structure_v1.json").opening_discovery
POLICY = dataclasses.replace(
    _LIVE, stream_feed="sip", scan_end_hour_et=11, max_candidates_per_session=60,
    opening_budget=60, window_budget=60, reclaim_enabled=False,
)
NEW_POLICY = dataclasses.replace(_LIVE, stream_feed="sip")


def load_daily() -> pd.DataFrame:
    daily = pd.concat([pd.read_parquet(CACHE / "daily_spring.parquet"),
                       pd.read_parquet(CACHE / "daily_dec.parquet")])
    daily["day"] = pd.to_datetime(daily.timestamp).dt.tz_convert(TZ).dt.date
    daily["dv"] = daily.close * daily.volume
    return daily.drop_duplicates(["symbol", "day"])


def baselines(daily: pd.DataFrame, session: dt.date) -> dict[str, DiscoveryBaseline]:
    """Prior close + 20-session SIP ADV, strictly before the session (causal)."""
    prior = daily[daily.day < session].sort_values("day")
    out = {}
    for sym, g in prior.groupby("symbol"):
        if len(g) >= 20:
            out[sym] = DiscoveryBaseline(sym, float(g.close.iloc[-1]), float(g.dv.tail(20).mean()), g.day.iloc[-1])
    return out


def replay_session(path: str, daily: pd.DataFrame, policy=POLICY) -> tuple[list[dict], tuple]:
    session = dt.date.fromisoformat(Path(path).stem[3:])
    m = pd.read_parquet(path)
    m["ts"] = pd.to_datetime(m.timestamp, utc=True)
    m = m.sort_values(["ts", "symbol"])
    m["et"] = m.ts.dt.tz_convert(TZ)

    feed = OpeningMomentumCandidateFeed(policy, now=dt.datetime.combine(session, dt.time(12), dt.timezone.utc))
    feed._session_date = session  # session already "started": skip the 1d-cache reload in observe()
    feed.baselines = baselines(daily, session)
    feed._next_baseline_retry = None

    emits = []
    for r in m[m.et.dt.hour < policy.scan_end_hour_et].itertuples():
        bar = Bar(symbol=r.symbol, timestamp=r.ts.to_pydatetime(), open=r.open, high=r.high, low=r.low,
                  close=r.close, volume=r.volume, trade_count=None, vwap=None)
        for cand in feed.observe(bar, observed_at=bar.timestamp + dt.timedelta(minutes=1)):
            emits.append((cand, r.ts))

    opens = m.pivot_table(index="ts", columns="symbol", values="open")
    last_close = m.groupby("symbol").close.last()
    to_close = last_close / opens - 1.0  # every name: return from each minute's open to the close
    by_sym = {s: g.set_index("ts") for s, g in m.groupby("symbol")}

    rows = []
    for cand, t0 in emits:
        later = opens.index[opens.index > t0]
        x = by_sym[cand.ticker]
        x = x[x.index >= later[0]] if len(later) else x.iloc[0:0]
        if len(x) < 5:
            continue
        sign = 1.0 if cand.direction.name == "LONG" else -1.0
        entry, exit_ = float(x.open.iloc[0]), float(x.close.iloc[-1])
        ret = sign * (exit_ / entry - 1.0)
        ctrl = sign * float(to_close.loc[later[0]].drop(cand.ticker, errors="ignore").mean())
        mfe = (x.high.max() / entry - 1.0) if sign > 0 else (1.0 - x.low.min() / entry)
        mae = (x.low.min() / entry - 1.0) if sign > 0 else (1.0 - x.high.max() / entry)
        md = cand.metadata
        rows.append(dict(
            day=str(session), ticker=cand.ticker, side=cand.direction.name,
            t=t0.tz_convert(TZ).strftime("%H:%M"), trigger=md["discovery_trigger"],
            pace=md["volume_pace"], window=md.get("budget_window"), move_from_prior_close=md["return_from_prior_close"],
            rs=md["relative_strength_pct"], ret=ret, ctrl=ctrl, excess=ret - ctrl, mfe=mfe, mae=mae,
        ))
    last = emits[-1][1].tz_convert(TZ).strftime("%H:%M") if emits else None
    return rows, (str(session), len(emits), last)


def main() -> None:
    if sys.argv[1:2] == ["new-policy-20261208"]:
        # Descriptive only (sealed window): the 12-08 session through the current live policy.
        rows, cap = replay_session(str(CACHE / "m1_2026-12-08.parquet"), load_daily(), NEW_POLICY)
        pd.DataFrame(rows).to_csv(OUT / "emissions_20261208_new_policy_descriptive.csv", index=False)
        print(cap, len(rows))
        return
    daily = load_daily()
    rows, caps = [], []
    for path in sorted(glob.glob(str(CACHE / "m1_*.parquet"))):
        r, c = replay_session(path, daily)
        rows += r
        caps.append(c)
        print(c, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "emissions.csv", index=False)
    pd.DataFrame(caps, columns=["day", "n_emitted", "last_emit_et"]).to_csv(OUT / "caps.csv", index=False)
    print("done", len(rows))


if __name__ == "__main__":
    main()
