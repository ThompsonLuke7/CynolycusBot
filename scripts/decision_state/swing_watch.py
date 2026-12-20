"""Replayable shadow watch. Run from repository root. No client, execution or outcome reads."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from core.calendar import next_trading_day, prev_trading_day, session_close_time
from core.decision_state_archive import list_partitions, write_immutable
from signals.group_state.watch_evidence import evidence_at, observed_groups, stories

MODULES = ("momentum_expansion", "multi_ticker_swing_htf", "meta_ranker")
ET = "America/New_York"
ROOT = Path("Data/research/swing_watch_v1")
COLS = "module run_id model_hash run_meta_json decision_ts inference_start inference_end bar_ts ticker score rank selected gate_reason action".split()


def expiry(day):
    for _ in range(3):
        day = next_trading_day(day)
    return day


@lru_cache(maxsize=64)
def liquid_names(day, snapshot):
    required = {"ticker","is_eligible","px_as_of","asset_type","avg_dollar_volume_20d"}
    data = pd.read_csv(snapshot, usecols=lambda col: col in required)
    if not required.issubset(data):
        return None
    prior = prev_trading_day(day).isoformat()
    mask = data.is_eligible.eq(True) & data.px_as_of.eq(prior) & data.asset_type.ne("etf")
    rows = data[mask & data.avg_dollar_volume_20d.gt(0)]
    if rows.ticker.duplicated().any():
        raise ValueError("ambiguous watchlist ticker")
    return frozenset(rows.nlargest(250,"avg_dollar_volume_20d").ticker) if len(rows) >= 250 else None


def active_watch(prior, model_hash, day):
    if prior and prior["through"] >= day and prior["model"] == model_hash:
        return prior
    return None


def qualifying_updates(prior, facts, cutoff):
    if prior is None:
        return []
    return [
        e for e in facts if prior["last"] < pd.Timestamp(e["ready"]) <= cutoff
        and (e["kind"] == "story" or e["breadth_change"] > 0)
    ]


def transition(prior, row, facts, now):
    """One state per module and ticker. The last top-decile rejection refreshes the three-session expiry."""
    day = now.date()
    prior = active_watch(prior, row.model_hash, day)
    if row.selected:
        return None, "selected", []
    if not prior and not row.pct >= .90:
        return None, "outside", []
    triggers = [e["key"] for e in qualifying_updates(prior, facts, now)]
    state = dict(model=row.model_hash, last=now, since=prior["since"] if prior else now,
                 through=expiry(day) if row.pct >= .90 else prior["through"])
    return state, ("review" if triggers else "retained" if prior else "added"), triggers


def frames(end, *, start="2026-11-17"):
    news_path = Path("signals/news/data/processed/live_catalyst_records.parquet")
    news = stories(pd.read_parquet(news_path)) if news_path.exists() else None
    root = Path("Data/research/group_state_shadow")
    g, s = root/"group_state_log.parquet", root/"stock_state_log.parquet"
    groups, stocks = observed_groups(pd.read_parquet(g), pd.read_parquet(s)) if g.exists() and s.exists() else (None,None)
    snapshots = sorted((pd.Timestamp(f.stem.split("_")[-1].split(".")[0]), f)
                       for f in Path("Data/shared/universe/snapshots").glob("shared_universe_*Z.csv.gz"))
    for module in MODULES:
        active, seen = {}, set()
        last = None
        for path in list_partitions(module=module, start=start, end=end):
            x = pd.read_parquet(path, columns=COLS)
            if json.loads(x.run_meta_json.iloc[0])["pass_kind"] != "scheduled":
                continue
            if x.ticker.duplicated().any() or x.run_id.nunique()!=1 or x.decision_ts.nunique()!=1:
                raise ValueError(f"invalid decision keys in {path}")
            now = x.decision_ts.iloc[0].tz_convert(ET)
            if x.run_id.iloc[0] in seen or (last is not None and now <= last):
                raise ValueError(f"duplicate or out-of-order decision in {path}")
            seen.add(x.run_id.iloc[0])
            last = now
            if x.model_hash.isna().any() or (x.bar_ts > now).any():
                raise ValueError(f"missing model or future bar in {path}")
            close = session_close_time(now.date())
            expected = min(14 if now.hour < 16 else 16, close.hour)
            stamp = x.bar_ts.dt.tz_convert(ET)
            x["fresh"] = (stamp.dt.date == now.date()) & (stamp.dt.hour == (10 if expected<=14 else 14))
            x["endpoint"] = now.replace(hour=expected,minute=0,second=0,microsecond=0,nanosecond=0)
            if (x.endpoint > now).any():
                raise ValueError(f"incomplete bar at {path}")
            snapshot = next((p for ts,p in reversed(snapshots) if ts<=now),None)
            liquid = liquid_names(now.date(),snapshot) if snapshot else None
            x["snapshot"] = snapshot.name if liquid else None
            x["liquid"] = x.ticker.isin(liquid) if liquid else None
            x["liquid_rank"] = x["rank"].where(x.liquid.eq(True)).rank(method="min")
            x["pct"] = x.score.rank(pct=True)
            facts = evidence_at(news,groups,stocks,now)
            output = []
            for r in x.itertuples():
                evidence = facts.get(r.ticker,[])
                state = active.get(r.ticker)
                if not r.fresh or pd.isna(r.score):
                    action, triggers = "unavailable", []
                else:
                    state, action, triggers = transition(state,r,evidence,now)
                    if state is None:
                        active.pop(r.ticker,None)
                    else:
                        active[r.ticker] = state
                output.append((action, state["since"] if state else None, json.dumps(triggers),
                               json.dumps(evidence,sort_keys=True)))
            x[["watch","since","triggers","evidence"]] = pd.DataFrame(output,index=x.index)
            x["news_file"] = news is not None
            x["group_files"] = groups is not None
            yield x.drop(columns="run_meta_json").reset_index(drop=True)


def publish(end, root=ROOT):
    count = saved = 0
    for x in frames(end):
        r = x.iloc[0]
        day = r.decision_ts.tz_convert(ET).date()
        dest = root/r.module/str(day)/(r.run_id+".parquet")
        if dest.exists():
            old = pd.read_parquet(dest)
            pd.testing.assert_frame_equal(old,x,check_exact=True,check_dtype=False)
        else:
            write_immutable(x,dest)
            saved += 1
        count += 1
    print(f"{count} scheduled snapshots checked, {saved} new")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--end",required=True,type=lambda s: pd.Timestamp(s).date().isoformat())
    publish(parser.parse_args().end)
