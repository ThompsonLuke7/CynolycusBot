"""Research scan of earnings releases, selloff severity and subsequent recovery."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import is_trading_day, session_close_time
from signals.events.forward_guidance.config import REPO_ROOT
from signals.events.forward_guidance.features.guidance_language import (
    annual_ranges,
    classify_guidance,
    compare_annual_ranges,
)
from signals.events.sec_earnings_releases import MANIFEST, RAW_DIR
from signals.events.yahoo_earnings import NY, load_yahoo_earnings

BARS_DIR = REPO_ROOT / "Data" / "research" / "bars_1d_sip_adj"
HORIZONS = (5, 20, 63)
SELL_OFF_PCT = -5.0


def close_timestamp(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(day.date(), session_close_time(day.date()), NY)).tz_convert("UTC")


def load_closes(path: Path) -> pd.Series:
    bars = pd.read_parquet(path, columns=["timestamp", "close"])
    dates = bars["timestamp"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    if dates.duplicated().any():
        raise ValueError(f"Multiple daily bars for the same session in {path}")
    closes = bars.set_index(dates)["close"].sort_index()
    return closes.where(np.isfinite(closes) & closes.gt(0))


def reaction(closes: pd.Series, benchmark: pd.Series, day: pd.Timestamp) -> dict:
    """One regular-session close-to-close move plus trailing 20-session severity."""
    i = benchmark.index.get_loc(day)
    window = benchmark.iloc[max(0, i - 21):i + 1]
    stock = closes.reindex(window.index)
    if len(stock) < 2 or stock.iloc[-2:].isna().any():
        return {"price_status": "missing_reaction_bars"}
    log_excess = np.log(stock).diff() - np.log(window).diff()
    vol = log_excess.iloc[1:-1].std() if len(window) == 22 and stock.notna().all() else np.nan
    return {
        "price_status": "ok",
        "pre_report_close": stock.iloc[-2],
        "reaction_close": stock.iloc[-1],
        "reaction_pct": 100 * (stock.iloc[-1] / stock.iloc[-2] - 1),
        "reaction_vs_spy_pp": 100 * (stock.iloc[-1] / stock.iloc[-2] - window.iloc[-1] / window.iloc[-2]),
        "reaction_vol_units": log_excess.iloc[-1] / vol if vol > 0 else np.nan,
    }


def read_release(matches: pd.DataFrame | None, raw_dir: Path, cutoff: pd.Timestamp) -> tuple[dict, str]:
    if matches is None:
        return {"text_status": "no_same_day_exhibit"}, ""
    available = matches[matches["acceptance_ts"].le(cutoff)]
    if available.empty:
        return {"text_status": "exhibit_pending"}, ""
    if len(available) > 1:
        return {"text_status": "ambiguous_exhibits"}, ""
    row = available.iloc[0]
    source = f"https://www.sec.gov/Archives/edgar/data/{int(row.cik)}/{row.accession.replace('-', '')}/{row.exhibit}"
    result = {"release_source": source, "release_available_at": row.acceptance_ts}
    try:
        with gzip.open(raw_dir / row.ticker / f"{row.accession}.txt.gz", "rt", encoding="utf-8") as f:
            release = f.read()
    except FileNotFoundError:
        return {**result, "text_status": "missing_exhibit_file"}, ""
    if not release.strip():
        return {**result, "text_status": "empty_exhibit"}, ""
    return {**result, "text_status": "ok"}, release


def guidance_at_cutoff(matches: pd.DataFrame | None, prior_matches: pd.DataFrame | None,
                       raw_dir: Path, cutoff: pd.Timestamp) -> dict:
    result, release = read_release(matches, raw_dir, cutoff)
    if not release:
        return result
    direction, evidence = classify_guidance(release)
    current = annual_ranges(release)
    if current and prior_matches is not None:
        prior, prior_text = read_release(prior_matches, raw_dir, result["release_available_at"])
        revisions = compare_annual_ranges(current, annual_ranges(prior_text))
        if revisions:
            result["prior_release_source"] = prior["release_source"]
            result["annual_guidance_revisions"] = json.dumps(revisions)
            changes = [r["midpoint_change_pct"] for r in revisions]
            directions = {direction} - {"no_revision_detected", "reaffirmed"}
            directions.update("raised" if change > 0 else "lowered" for change in changes if change)
            if directions:
                direction = next(iter(directions)) if len(directions) == 1 else "mixed"
    return {**result, "guidance_direction": direction,
            "guidance_evidence": json.dumps([asdict(item) for item in evidence], ensure_ascii=False)}


def watch_class(reaction_pct: float, eps_delta: float, guidance: str | None) -> str:
    if not np.isfinite(reaction_pct):
        return "awaiting_data"
    if reaction_pct > SELL_OFF_PCT:
        return "no_selloff"
    if guidance in {"lowered", "withdrawn"} or (eps_delta < 0 and guidance != "raised"):
        return "downside_review"
    if eps_delta > 0 and guidance in {"raised", "reaffirmed"}:
        return "reversal_review"
    return "needs_context"


def recovery(closes: pd.Series, benchmark: pd.Series, day: pd.Timestamp,
             next_report: pd.Timestamp, pre_close: float) -> dict:
    """Post-reaction outcomes. Stop at the next report date, 63 sessions or a data gap."""
    i = benchmark.index.get_loc(day)
    stop = min(i + HORIZONS[-1] + 1, len(benchmark))
    if pd.notna(next_report):
        stop = min(stop, benchmark.index.searchsorted(next_report))
    future = closes.reindex(benchmark.index[i + 1:stop])
    if future.isna().any():
        future = future.iloc[:int(future.isna().to_numpy().argmax())]
    hits = future[future.ge(pre_close)]
    n = len(future)
    first = hits.index[0] if not hits.empty else pd.NaT
    hit_in = benchmark.index.get_loc(first) - i if pd.notna(first) else None
    last = future.index[-1] if n else day
    res = {
        "outcome_last_session": last,
        "outcome_sessions_observed": n,
        "outcome_first_recovery": first,
        "outcome_sessions_to_recovery": hit_in,
        "outcome_last_vs_pre_report_pct": 100 * (closes.at[last] / pre_close - 1),
    }
    for h in HORIZONS:
        res[f"outcome_recovered_by_{h}d"] = True if hit_in is not None and hit_in <= h else False if n >= h else pd.NA
        res[f"outcome_vs_spy_{h}d_pp"] = (
            100 * (future.iloc[h - 1] / closes.at[day] - benchmark.iloc[i + h] / benchmark.iloc[i])
            if n >= h else np.nan
        )
    return res


def scan(events: pd.DataFrame, manifest: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
         as_of: pd.Timestamp, bars_dir: Path, raw_dir: Path) -> pd.DataFrame:
    """Classify reports from the calendar and measure close-to-close BMO/AMC reactions."""
    calendar = events[events["report_date"].le(as_of)]
    cohort = calendar[calendar["report_date"].between(start, end)]
    if cohort.empty:
        raise ValueError("No Yahoo reports in the requested window")
    benchmark_all = load_closes(bars_dir / "SPY.parquet")
    sessions = pd.DatetimeIndex([d for d in pd.date_range(start - pd.Timedelta(days=45), as_of)
                                 if is_trading_day(d.date())])
    benchmark = benchmark_all.reindex(sessions)
    if as_of not in sessions or benchmark.isna().any():
        raise ValueError("A complete SPY daily bar series through the requested as-of session is required")

    releases = manifest[manifest["status"].eq("ok") & manifest["form"].eq("8-K")].copy()
    releases["report_date"] = releases["acceptance_ts"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    releases = releases[releases["report_date"].between(start - pd.Timedelta(days=150), end)]
    sources = dict(tuple(releases.groupby(["ticker", "report_date"], sort=False)))
    report_dates = {t: pd.DatetimeIndex(sorted(g["report_date"].unique()))
                    for t, g in calendar[calendar["ticker"].isin(cohort["ticker"])].groupby("ticker")}
    bar_paths = {f.stem: f for f in bars_dir.glob("*.parquet")}
    records = []
    for ticker, group in cohort.groupby("ticker", sort=False):
        closes = load_closes(bar_paths[ticker]) if ticker in bar_paths else None
        ambiguous = group["report_date"].duplicated(keep=False)
        dates = report_dates[ticker]
        for event, ambiguous_day in zip(group.itertuples(index=False), ambiguous):
            prev = dates.searchsorted(event.report_date - pd.Timedelta(days=7)) - 1
            previous_date = dates[prev] if prev >= 0 else pd.NaT
            row = scan_event(event, ambiguous_day, previous_date, closes, benchmark, sources, raw_dir, as_of)
            if row.get("reaction_pct", 0) <= SELL_OFF_PCT:
                j = dates.searchsorted(event.report_date + pd.Timedelta(days=7), side="right")
                next_report = dates[j] if j < len(dates) else pd.NaT
                row.update(recovery(closes, benchmark, event.available_date, next_report, row["pre_report_close"]))
            records.append(row)
    return pd.DataFrame.from_records(records).sort_values(["report_date", "ticker", "report_ts"])


def scan_event(event, ambiguous_day: bool, previous_date: pd.Timestamp, closes: pd.Series | None, benchmark: pd.Series,
               releases: dict, raw_dir: Path, as_of: pd.Timestamp) -> dict:
    day = event.available_date
    timed = event.timing in {"bmo", "amc"} and is_trading_day(event.report_date.date())
    reaction_at = close_timestamp(day) if timed else pd.NaT
    cutoff = min(reaction_at, close_timestamp(as_of)) if timed else close_timestamp(as_of)
    eps_delta = event.reported_eps - event.eps_estimate
    row = {
        "ticker": event.ticker, "report_date": event.report_date, "report_ts": event.report_ts,
        "timing": event.timing, "reaction_session": day if timed else pd.NaT, "reaction_at": reaction_at,
        "eps_estimate": event.eps_estimate, "reported_eps": event.reported_eps, "eps_delta": eps_delta,
        "yahoo_observed_at": event.observed_at, "as_of_session": as_of,
    }
    if ambiguous_day:
        row.update(text_status="ambiguous_calendar", price_status="ambiguous_calendar")
    else:
        prior = releases.get((event.ticker, previous_date)) if event.report_date - previous_date <= pd.Timedelta(days=150) else None
        row.update(guidance_at_cutoff(releases.get((event.ticker, event.report_date)), prior, raw_dir, cutoff))
        if not timed:
            row["price_status"] = "unsupported_report_timing"
        elif day > as_of:
            row["price_status"] = "reaction_pending"
        elif closes is None:
            row["price_status"] = "no_price_file"
        else:
            row.update(reaction(closes, benchmark, day))
    row["watch_class"] = watch_class(row.get("reaction_pct", np.nan), eps_delta, row.get("guidance_direction"))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=pd.Timestamp)
    parser.add_argument("--end", required=True, type=pd.Timestamp)
    parser.add_argument("--as-of", required=True, type=pd.Timestamp, help="Last complete market session")
    parser.add_argument("--bars-dir", type=Path, default=BARS_DIR)
    parser.add_argument("--output", type=Path, required=True, help="New research CSV path")
    args = parser.parse_args()
    dates = (args.start, args.end, args.as_of)
    if any(d.tz is not None or d != d.normalize() for d in dates) or not args.start <= args.end <= args.as_of:
        parser.error("Expected calendar dates ordered start <= end <= as-of")
    rows = scan(load_yahoo_earnings(), pd.read_parquet(MANIFEST), *dates, args.bars_dir, RAW_DIR)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False, mode="x")
    for column in ("text_status", "price_status", "watch_class"):
        print(rows[column].value_counts().to_string())
    print(f"{len(rows):,} reports written to {args.output}")


if __name__ == "__main__":
    main()
