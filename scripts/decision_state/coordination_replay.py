"""Build a versioned shadow ledger from archived decisions and recorded paper lineage."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.decision_state_archive import (
    GATE_PREFIX, archive_root, decision_orders, list_partitions, order_plan_actions, write_immutable,
)
from core.calendar import next_trading_day, session_close_time
from scripts.decision_state.swing_watch import (
    ET, MODULES, ROOT, active_watch, expiry, qualifying_updates, transition,
)
from scripts.decision_state.watch_events import load_events, recheck

INFERENCE = Path("Data/inference")
FIRST_DAY = "2026-11-17"
CASE_NAMES = "MU AMD APP AAPL LLY GE WMT".split()
KEY = ["module", "run_id", "ticker"]


def lines(path):
    if path.exists():
        with path.open() as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def lineage(asof):
    attempts = decision_orders()
    attempts["recorded_at"] = pd.to_datetime(attempts.recorded_at, utc=True, format="mixed")
    for field in ("first_fill_at", "last_fill_at"):
        attempts[field] = pd.to_datetime(attempts[field], utc=True, format="mixed")
    attempts = attempts[
        attempts.module.isin(MODULES) & attempts.side.eq("buy") &
        attempts.decision_id.notna() & attempts.recorded_at.le(asof)
    ].copy()
    attempts = attempts.sort_values("recorded_at", kind="stable")
    if attempts.last_fill_at.gt(asof).any():
        raise ValueError("a fill aggregate crosses the lineage freeze; freeze raw activities first")
    orders = defaultdict(list)
    for row in attempts.to_dict("records"):
        reason = row.pop("reject_message", None)
        row["buying_power_rejection"] = isinstance(reason, str) and "buying power" in reason.lower()
        orders[row["module"], row["decision_id"], row["ticker"]].append(row)

    plans, exits = defaultdict(list), defaultdict(list)
    for module in MODULES:
        root = INFERENCE / module
        for plan in order_plan_actions(root / "live_signal_audit.jsonl").to_dict("records"):
            # Legacy plan audits have no event time. Restrict to the original
            # decision key and keep their clock explicitly unknown.
            recorded = plan["plan_recorded_at"]
            if pd.isna(recorded) or pd.Timestamp(recorded) <= asof:
                plans[module, plan["decision_run_id"], plan["ticker"]].append(plan)
        for plan in lines(root / "pending_open_audit.jsonl"):
            if pd.Timestamp(plan["recorded_at"]) <= asof:
                plans[module, plan["decision_run_id"], plan["ticker"]].append({
                    "plan_recorded_at": plan["recorded_at"],
                    "flush_run_id": plan["flush_run_id"],
                    "planned_qty": plan["planned_qty"],
                    "route_action": plan["route_action"],
                    "disposition": plan["disposition"],
                })
        for close in lines(root / "closed_trades.jsonl"):
            if close.get("entry_order_id") and pd.Timestamp(close["ts"]) <= asof:
                exits[module, close["entry_order_id"]].append({
                    "order_id": close.get("order_id"), "recorded_at": close["ts"],
                    "exit_submitted_at": close.get("exit_submitted_at"),
                    "reason": close.get("exit_reason"), "qty": close.get("qty"),
                })
    return attempts, orders, plans, exits


def prepare(source_root, end):
    paths = sorted(p for module in MODULES for p in list_partitions(
        root=source_root, module=module, start=FIRST_DAY, end=end))
    if not paths:
        raise ValueError("no archived watches in requested window")
    frames = []
    gate_columns = set()
    for path in paths:
        watch = pd.read_parquet(path)
        directory = archive_root().joinpath(*path.parts[-3:-1])
        candidates = list(directory.glob(f"*_{path.stem[:12]}.parquet"))
        if len(candidates) != 1:
            raise ValueError(f"missing or ambiguous archive for {path}")
        raw_path = candidates[0]
        schema = pq.ParquetFile(raw_path).schema_arrow.names
        gates = [g for g in schema if g.startswith(GATE_PREFIX)]
        raw = pd.read_parquet(raw_path, columns=KEY + ["eligible"] + gates)
        gate_columns.update(gates)
        joined = watch.merge(raw, validate="1:1", on=KEY, how="left", indicator=True)
        if len(raw) != len(joined) or not joined.pop("_merge").eq("both").all():
            raise ValueError(f"watch and candidate archive mismatch in {path}")
        frames.append(joined)
    x = pd.concat(frames, ignore_index=True).sort_values("decision_ts", kind="stable")
    if x.duplicated(KEY).any():
        raise ValueError("duplicate archived candidate")
    for gate in gate_columns:
        x[gate] = x[gate].astype("boolean")
    return x, len(paths)


def transitions(x, events=None):
    """Record both sides of each transition and an independent frozen-cutoff check."""
    active = {}
    output = []
    events_by_key, event_keys_by_ticker = defaultdict(list), defaultdict(set)
    for event in events or ():
        events_by_key[event.key].append(event)
        for ticker in (event.security,) if event.security else event.members:
            event_keys_by_ticker[ticker].add(event.key)
    event_index = {ticker: [event for key in keys for event in events_by_key[key]]
                   for ticker, keys in event_keys_by_ticker.items()}
    for row in x.itertuples():
        key = (row.module, row.ticker)
        now = row.decision_ts.tz_convert(ET)
        prior = active_watch(active.get(key), row.model_hash, now.date())
        state, updates, frozen, proposal = prior, [], [], None
        if row.fresh and pd.notna(row.score):
            facts = json.loads(row.evidence) if prior else []
            updates = qualifying_updates(prior, facts, now)
            if pd.notna(row.inference_start):
                frozen = qualifying_updates(prior, facts, row.inference_start)
                if key[1] in event_index:
                    proposal = recheck(
                        event_index[key[1]], prior=prior, security=row.ticker,
                        module=row.module, model_hash=row.model_hash, run_id=row.run_id,
                        cutoff=row.inference_start, bar_end=row.endpoint,
                    )
            state, action, old_triggers = transition(prior, row, facts, now)
            if action != row.watch or old_triggers != json.loads(row.triggers):
                raise ValueError("base transition differs from the archived baseline")
        if state is None:
            active.pop(key, None)
        else:
            active[key] = state
        output.append((
            prior is not None, json.dumps([e["key"] for e in updates]),
            json.dumps([e["key"] for e in frozen]), state is not None,
            min((pd.Timestamp(e["ready"]) for e in frozen), default=pd.NaT),
            proposal["proposal_id"] if proposal else None,
            json.dumps(proposal, default=str) if proposal else None,
        ))
    fields = ["watched_before", "new_evidence_ids", "before_inference_proxy_ids", "watch_after",
              "first_notice_proxy", "proposal_id", "proposal_json"]
    result = pd.DataFrame(output, index=x.index, columns=fields)
    result["first_notice_proxy"] = pd.to_datetime(result.first_notice_proxy, utc=True)
    result["visibility_coverage"] = "not_observed" if events is None else "event_journal_only"
    return x.join(result)


def join_lineage(x, orders, plans, exits, asof):
    disposition_history = defaultdict(list)
    records = []
    for row in x.itertuples():
        key = (row.module, row.run_id, row.ticker)
        local, attempts = plans[key] if key in plans else [], orders[key] if key in orders else []
        closes = [close for a in attempts if a["order_id"] for close in
                  exits.get((row.module, a["order_id"]), [])]
        selected_day = row.decision_ts.tz_convert(ET).date()
        through = expiry(selected_day) if row.selected and (attempts or local) else None
        capacity_declines = [a["recorded_at"] for a in attempts
                             if a["status"] == "rejected" and a["buying_power_rejection"]]
        local_declines = [p for p in local if p.get("disposition") == "insufficient_options_buying_power"]
        for p in local_declines:
            if pd.notna(p["plan_recorded_at"]):
                capacity_declines.append(pd.Timestamp(p["plan_recorded_at"]))
        accepted = [a["recorded_at"] for a in attempts if a.get("order_id")]
        history = disposition_history[row.module, row.ticker, row.model_hash]
        if through:
            if not accepted:
                history.extend((at, through.isoformat()) for at in capacity_declines)
            history.extend((at, "") for at in accepted)
        unfunded = row.selected and not accepted and (capacity_declines or local_declines)
        records.append((
            json.dumps(local, default=str), json.dumps(attempts, default=str),
            json.dumps(closes, default=str), len(local), len(attempts), len(closes),
            through.isoformat() if unfunded else None,
        ))
    columns = ["plan_json", "order_json", "exit_json", "plans_n", "attempts_n", "exits_n",
               "unfunded_watch_through"]
    for history in disposition_history.values():
        history.sort()
    active = []
    for row in x.itertuples():
        history = disposition_history.get((row.module, row.ticker, row.model_hash), ())
        position = bisect_right(history, (row.decision_ts, "9999")) - 1
        active.append(position >= 0 and str(row.decision_ts.tz_convert(ET).date()) <= history[position][1])
    return x.join(pd.DataFrame(records, index=x.index, columns=columns)).assign(
        lineage_asof=asof, unfunded_watch_active=active)


def maturity_clock(decisions):
    """Earliest scheduled 20-session result, before validating fills or data."""
    lookup = {}
    for day in decisions.dt.tz_convert(ET).dt.date.unique():
        end = day
        for _ in range(20):
            end = next_trading_day(end)
        lookup[day] = pd.Timestamp.combine(end, session_close_time(end)).tz_localize(ET)
    return decisions.dt.tz_convert(ET).dt.date.map(lookup).dt.tz_convert("UTC")


def capacity_coverage(attempts):
    snapshots = []
    for path in sorted((INFERENCE / "account_snapshots").glob("broker_equity_*_paper.jsonl")):
        for snap in lines(path):
            account = snap.get("account") or {}
            snapshots.append({
                "snapshot_ts": pd.Timestamp(snap["captured_at_utc"]),
                "options_power_present": account.get("options_buying_power") is not None,
                "reservations_present": all("reserved" in o for o in snap.get("open_orders", []))
                and "open_orders" in snap and snap.get("reservations_observed", False),
            })
    if not snapshots:
        raise ValueError("no account snapshots")
    candidates = pd.DataFrame(snapshots).sort_values("snapshot_ts")
    joined = pd.merge_asof(attempts.sort_values("recorded_at"), candidates,
                           left_on="recorded_at", right_on="snapshot_ts", direction="backward")
    joined["snapshot_age_min"] = (joined.recorded_at - joined.snapshot_ts).dt.total_seconds() / 60
    joined["same_run_snapshot"] = False  # independent snapshots carry no decision/run identity
    detail = [json.loads(item) for item in joined.reject_capacity_json.dropna()]
    print("Broker refusal capacity evidence", len(detail),
          {key: sum(key in record for record in detail)
           for key in ("cost_basis", "buying_power", "options_buying_power")})
    print("A. Linked buy sequence", len(joined), joined.status.value_counts().to_dict())
    print("Capacity coverage", int(joined.snapshot_ts.notna().sum()),
          int(joined.options_power_present.eq(True).sum()),
          int(joined.reservations_present.eq(True).sum()),
          int(joined.same_run_snapshot.sum()))
    print("Snapshot age min/median/max, minutes", joined.snapshot_age_min.agg(["min","median","max"]).round(2).to_dict())
    return joined[["module", "decision_id", "ticker", "status", "recorded_at", "snapshot_ts",
                   "snapshot_age_min", "options_power_present", "reservations_present", "same_run_snapshot",
                   "reject_capacity_json"]]


def diagnostics(x):
    fresh = x[x.fresh & x.score.notna()]
    print("Ledger", len(x), "fresh", len(fresh), "gate columns", sum(c.startswith(GATE_PREFIX) for c in x))
    print("Selected/watched/evidence")
    print(fresh.groupby(["selected", "watched_before", fresh.new_evidence_ids.ne("[]")]).size())
    print("Lineage rows", x[["plans_n", "attempts_n", "exits_n"]].gt(0).sum().to_dict())
    print("Unfunded watches", x.unfunded_watch_through.notna().sum())
    print("Known active unfunded watches at later passes", x.unfunded_watch_active.sum())
    selected = fresh[fresh.selected]
    print("Cases")
    print(selected[selected.ticker.isin(CASE_NAMES)].groupby(
        ["ticker","module"], sort=True).agg(selected=("ticker","size"), attempts=("attempts_n","sum"),
                                          exits=("exits_n","sum")).to_string())
    noticed = fresh[fresh.first_notice_proxy.notna()]
    leads = (noticed.decision_ts - noticed.first_notice_proxy).dt.total_seconds()/60
    inference = (noticed.inference_start - noticed.first_notice_proxy).dt.total_seconds()/60
    print("B. Proxy notices", len(leads), "ticker/bar pairs",
          noticed.groupby(["ticker", "endpoint"]).ngroups, "minutes to decision",
          leads.quantile([.1,.5,.9]).round(2).to_dict(), "minutes to inference",
          inference.quantile([.1,.5,.9]).round(2).to_dict(),
          "verified proposals", x.proposal_id.notna().sum())

    # Match update rows without replacement inside each scheduled pass,
    # eligibility and raw-score decile. Controls count observed selections only.
    watched = fresh[fresh.watched_before].copy()
    watched["decile"] = (watched.pct * 10).clip(upper=9.999).astype(int)
    rng = np.random.default_rng(20261217)
    treatments, controls = [], []
    strata = ["module", "run_id", "eligible", "decile"]
    for _, group in watched.groupby(strata, sort=True):
        treatment = group.first_notice_proxy.notna()
        a, b = group[treatment], group[~treatment]
        size = min(len(a), len(b))
        if size:
            treatments.extend(rng.choice(a.index, size, replace=False))
            controls.extend(rng.choice(b.index, size, replace=False))
    print("C. Matched diagnostic rows per arm", len(treatments),
          "already selected", int(x.loc[treatments].selected.sum()),
          int(x.loc[controls].selected.sum()))
    # Fixed rank/score tie-break only inside an already eligible cross-section.
    ties = fresh[fresh.eligible].groupby(["module","run_id","rank","score"], dropna=True)
    contest = ties.selected.transform("any") & ~ties.selected.transform("all")
    print("C. Eligible rank/score ties crossing selection cutoff", int(contest.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", required=True)
    parser.add_argument("--lineage-asof", required=True, type=pd.Timestamp)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--events", type=Path)
    args = parser.parse_args()
    if args.events is not None and not args.events.is_dir():
        raise FileNotFoundError(args.events)
    events = load_events(args.events) if args.events else None
    x, partitions = prepare(ROOT, args.end)
    attempts, orders, plans, exits = lineage(args.lineage_asof)
    result = join_lineage(transitions(x, events), orders, plans, exits, args.lineage_asof)
    result["scheduled_outcome_maturity_20"] = maturity_clock(result.decision_ts)
    match = attempts.merge(result[KEY], left_on=["module", "decision_id", "ticker"], right_on=KEY,
                           how="inner", validate="m:1")
    print("Snapshots", partitions)
    diagnostics(result)
    coverage = capacity_coverage(match)
    write_immutable(result.reset_index(drop=True), args.out / "watch.parquet")
    write_immutable(coverage, args.out / "capacity_coverage.parquet")


if __name__ == "__main__":
    main()
