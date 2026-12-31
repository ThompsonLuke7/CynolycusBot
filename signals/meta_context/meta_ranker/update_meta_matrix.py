"""
Incremental Meta Ranker matrix updater (live).

Instead of rebuilding the full 2022-> matrix, this scores ONLY the new 4H bars with
the *deployed* base models (momentum ExpansionRanker + HTF scorer) -- not OOF -- then
joins the same context feeds and APPENDS to a rolling ~1yr matrix window. This is the
live analogue of build_meta_ranker_matrix.py and is what the 4H loop calls.

Reuses skew-free training code: build_ticker_features_4h (feature construction), the
deployed base scorers, and build_meta_ranker_matrix's join helpers/constants.

  PYTHONPATH=. python signals/meta_context/meta_ranker/update_meta_matrix.py
  PYTHONPATH=. python signals/meta_context/meta_ranker/update_meta_matrix.py --tickers NVDA MU INTC  # quick test

Output: overwrites meta_ranker_matrix.parquet (rolling window) with new bars appended.
"""
from __future__ import annotations

from collections.abc import Sequence

import argparse
import logging
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from core.live_readiness import (
    four_hour_bar_end,
    intraday_bars_fetched_through,
    is_half_day_after_hours_bar,
)
from core.shared_universe.universe import shared_tickers
from strategies.momentum_expansion.config.momentum_config import CONTEXT_TICKERS, SECTOR_ETFS
from strategies.momentum_expansion.data.session_open import SessionOpenDailyLoader
from strategies.momentum_expansion.data.universe import filter_context_only_tickers
from strategies.momentum_expansion.features.feature_matrix_4h import research_ticker_meta
from strategies.momentum_expansion.features.live_feature_panel_4h import (
    assert_manifest_coverage,
    build_live_feature_panel_4h,
)
from strategies.momentum_expansion.inference.ranker import ExpansionRanker
from strategies.multi_ticker_swing_htf.inference.scorer import HTFSwingScorer
from signals.meta_context import build_meta_ranker_matrix as B
from signals.meta_context.build_forward_guidance_signal import FG_FEATURE_COLS

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BARS_4H = REPO / "Data/shared/bars/4h"
BARS_1D = REPO / "Data/shared/bars/1d"


def _atomic_to_parquet(df: pd.DataFrame, out_path, **kwargs) -> None:
    """Write via temp file + atomic rename so a concurrent reader (the 4H loops)
    or a second writer (SharedDataRefresher / nightly job overlap) never sees a
    torn/partial parquet file."""
    out_path = Path(out_path)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    df.to_parquet(tmp, **kwargs)
    tmp.replace(out_path)
MATRIX = HERE / "meta_ranker_matrix.parquet"
ROLL_DAYS = 400  # rolling window kept in the matrix (long-lookback features need ~1yr)
REFERENCE_BAR_TICKERS = ("SPY", "QQQ")


def _read_bars(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    b = pd.read_parquet(path)
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True)
    return b.drop_duplicates("timestamp").sort_values("timestamp")


def _load_context() -> dict[str, pd.DataFrame]:
    ctx = {}
    for sym in list(CONTEXT_TICKERS) + list(SECTOR_ETFS):
        b = _read_bars(BARS_4H / f"{sym}.parquet")
        if b is not None:
            ctx[sym] = b.set_index("timestamp")
    return ctx


def rebuild_staleness_reason(
    *,
    new_max_ts,
    latest_reference_ts,
    previous_max_ts,
) -> str | None:
    """Return why a completed rebuild should be reported as failed, or None.

    Exit zero used to be returned even when the rebuild incorporated nothing,
    so a stale matrix looked like a healthy run and the 4H runner scored it.
    """

    if latest_reference_ts is None:
        return None
    if new_max_ts < latest_reference_ts:
        return (
            f"matrix max ts {new_max_ts} is behind the newest input bar "
            f"{latest_reference_ts}: the rebuild did not incorporate available data"
        )
    if previous_max_ts is not None and new_max_ts == previous_max_ts \
            and latest_reference_ts > previous_max_ts:
        return "matrix did not advance despite newer input bars"
    return None


#: Bars sampled to establish the expected per-bar breadth of the matrix.
_BREADTH_LOOKBACK_BARS = 40

#: Coverage bar for a half-day's 14:00 ET bar. The session closed at 13:00, so it holds only
#: after-hours prints: 927 names on 2026-11-27 and 914 on 12-24, against ~2,800 normally.
_HALF_DAY_MIN_FRACTION = 0.15


def last_covered_timestamp(
    existing: pd.DataFrame, *, min_fraction: float = 0.5
) -> pd.Timestamp | None:
    """Timestamp of the newest *fully populated* bar in the matrix.

    Not the same as ``max(timestamp)``, and the difference is load-bearing. A
    single-ticker append — a ``--tickers NVDA`` smoke test, or one of the
    off-grid bars illiquid names like CUB emit into Data/shared/bars/4h — sets
    the maximum for the whole universe. Every later run then sees
    ``max_ts >= latest_reference_ts``, reports "no new reference-market 4H bar
    to add", and exits 0 with the real bar never incorporated.

    That is not hypothetical: 2026-07-09 18:00 UTC holds exactly one row (CUB)
    against 2,874 at 14:00, and the ~2,850 missing ticker-rows were never
    recovered. 2026-06-22 and 06-23 have the same shape at 242 and 136 rows.

    A bar counts as covered when it carries at least ``min_fraction`` of the
    median breadth of the last ``_BREADTH_LOOKBACK_BARS`` bars. On a matrix
    whose bars are all genuinely thin this degrades to the newest bar, which is
    the old behaviour.

    A half-day's 14:00 ET bar has its own, lower bar (_HALF_DAY_MIN_FRACTION). Under the
    normal rule it never counted, so every run until the next full bar rebuilt the whole
    panel (~9 min) to add nothing: on 2026-12-28 four such passes pushed the real bar to
    14:41:52 and HTF's 14:25 run had already given up at 14:40.
    """
    if existing.empty:
        return None
    counts = existing.groupby("timestamp").size().sort_index()
    expected = float(counts.tail(_BREADTH_LOOKBACK_BARS).median())
    if not expected > 0:
        return counts.index[-1]
    need = pd.Series(min_fraction * expected, index=counts.index)
    recent = counts.index[-_BREADTH_LOOKBACK_BARS:]
    half_day = [ts for ts in recent if is_half_day_after_hours_bar(pd.Timestamp(ts))]
    need.loc[half_day] = min(min_fraction, _HALF_DAY_MIN_FRACTION) * expected
    covered = counts[counts >= need]
    return covered.index[-1] if len(covered) else None


def complete_bars_only(panel: pd.DataFrame, *, fetched_through, now=None) -> pd.DataFrame:
    """Drop (timestamp, ticker) rows whose 4H bar was not complete when the bars were fetched.

    A matrix bar is appended once and never revisited ("no new reference-market 4H bar"),
    so appending the 10:00 ET bar from the ~13:45 refresher cycle froze it without its
    13:00 hour: Meta and HTF then scored that row at 14:20/14:25. Keep a bar only when
    the last successful universe catch-up (``core.live_readiness`` stamp) fetched through
    its end. Without a stamp, fall back to the wall clock less the SIP delay.

    A half-day's 14:00 ET bar (after-hours prints only) is never kept: it is not a
    decision bar (core.live_readiness.is_half_day_after_hours_bar).
    """
    if panel.empty:
        return panel
    fetched_through = _complete_cutoff(fetched_through, now=now)
    starts = pd.DatetimeIndex(panel.index.get_level_values(0)).unique()
    starts = starts[[not is_half_day_after_hours_bar(ts) for ts in starts]]
    ok = {ts for ts in starts if four_hour_bar_end(pd.Timestamp(ts).to_pydatetime()) <= fetched_through}
    dropped = [ts for ts in starts if ts not in ok]
    if dropped:
        logger.info("matrix: holding back incomplete 4H bar(s) %s (bars fetched through %s)",
                    [str(t) for t in dropped], fetched_through)
    return panel[panel.index.get_level_values(0).isin(list(ok))]


def _complete_cutoff(fetched_through, *, now=None):
    """The instant a 4H bar must have ended by to count as complete (see complete_bars_only)."""
    if fetched_through is None:
        return (now or datetime.now(timezone.utc)) - timedelta(minutes=20)
    return fetched_through


def _latest_reference_bar_timestamp(*, fetched_through=None, now=None) -> pd.Timestamp | None:
    """Newest reference-market (SPY/QQQ) 4H bar that was COMPLETE when the bars were fetched.

    The forming bar must not count: complete_bars_only() holds it back, so measuring the
    rebuild against it reported every 14:00-16:00 ET refresher cycle as a failed rebuild
    after the matrix had been written (2026-12-04: 7 of 17 matrix steps "FAILED"), and each
    of those cycles built ~13 minutes of features only to discard them.
    """
    cutoff = _complete_cutoff(fetched_through, now=now)
    latest: list[pd.Timestamp] = []
    for ticker in REFERENCE_BAR_TICKERS:
        bars = _read_bars(BARS_4H / f"{ticker}.parquet")
        if bars is not None and not bars.empty:
            stamps = pd.to_datetime(bars["timestamp"], utc=True)
            done = [ts for ts in stamps.tail(8)
                    if four_hour_bar_end(pd.Timestamp(ts).to_pydatetime()) <= cutoff
                    and not is_half_day_after_hours_bar(ts)]
            if done:
                latest.append(max(done))
    return max(latest) if latest else None


def _load_4h_for_panel(ticker: str) -> pd.DataFrame:
    b = _read_bars(BARS_4H / f"{ticker}.parquet")
    if b is None or b.empty:
        raise FileNotFoundError(ticker)
    return b.set_index("timestamp")


def _load_1d_for_panel(ticker: str) -> pd.DataFrame | None:
    b = _read_bars(BARS_1D / f"{ticker}.parquet")
    return None if b is None else b.set_index("timestamp")


def matrix_universe() -> list[str]:
    """The names the research file ranks over: shared eligible, minus context-only ETFs.

    The xsec_* ranks depend on who is in the panel. Building over the whole universe file let
    ~200 ineligible names in on any rebuild that followed the nightly full catch-up (intraday
    they have no fresh bar) and shifted every rank the momentum and HTF models read."""
    return sorted(filter_context_only_tickers(shared_tickers(eligible_only=True, rebuild=False)))


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--matrix", default=str(MATRIX))
    ap.add_argument("--roll-days", type=int, default=ROLL_DAYS)
    args = ap.parse_args(argv)

    existing = pd.read_parquet(args.matrix).reset_index()
    existing["timestamp"] = pd.to_datetime(existing["timestamp"], utc=True)
    max_ts = existing["timestamp"].max()
    # Resume from the last FULLY POPULATED bar, not the raw maximum: a stray
    # single-ticker row must not convince us the whole universe is up to date.
    covered_ts = last_covered_timestamp(existing)
    max_ts = covered_ts if covered_ts is not None else max_ts
    print(f"existing matrix: {len(existing):,} rows, max ts {existing['timestamp'].max()}")
    if covered_ts is not None and covered_ts != existing["timestamp"].max():
        print(f"  last fully-populated bar: {covered_ts} (resuming from there)")

    fetched_through = intraday_bars_fetched_through()
    latest_reference_ts = _latest_reference_bar_timestamp(fetched_through=fetched_through)
    if latest_reference_ts is not None and max_ts >= latest_reference_ts:
        print(
            "no new reference-market 4H bar to add "
            f"(matrix={max_ts}, latest reference={latest_reference_ts})."
        )
        # A genuine no-op: the matrix already covers the newest bar. This is
        # success, unlike a rebuild that failed to incorporate available data.
        return 0

    if args.tickers:
        tickers = [t.upper() for t in args.tickers]
    else:
        tickers = matrix_universe()
    ctx_4h = _load_context()
    logger.info("building live features for %d tickers since %s ...", len(tickers), max_ts)
    result = build_live_feature_panel_4h(
        tickers=tickers, load_4h_bars=_load_4h_for_panel,
        # Today's open and the metadata encodings, as the research build has them. Without
        # them every live row since 2026-06 had market cap/sector/type/ETF = 0 and the
        # previous session's gap in its momentum, HTF and Meta inputs (found 2026-12-30).
        load_1d_bars=SessionOpenDailyLoader(tickers, base=_load_1d_for_panel),
        ctx_4h=ctx_4h, since=max_ts, ticker_meta=research_ticker_meta(),
    )
    if result.panel.empty:
        print("no new bars to add — matrix already current.")
        return
    feat_idx = complete_bars_only(result.panel, fetched_through=fetched_through)
    if feat_idx.empty:
        print("no COMPLETE new bars yet (the newest bar's hours are still being fetched) — "
              "matrix left as is.")
        return 0
    feats = feat_idx.reset_index()
    print(f"new feature rows: {len(feats):,}  bars: {feats['timestamp'].nunique()}  "
          f"range {feats['timestamp'].min()} -> {feats['timestamp'].max()}")

    # ---- base scores from DEPLOYED models (not OOF) ----
    # feat_idx already carries every xsec_*/earnings column (build_live_feature_panel_4h
    # bundles both post-processing steps unconditionally -- see its docstring and
    # LIVING_SUMMARY.md 2026-07-19 for the audit that found both were previously
    # missing live, silently, at this exact call site).
    mom_ranker = ExpansionRanker()
    htf_scorer = HTFSwingScorer()
    assert_manifest_coverage(scorer=mom_ranker, panel=feat_idx, label="update_meta_matrix/momentum")
    assert_manifest_coverage(scorer=htf_scorer, panel=feat_idx, label="update_meta_matrix/htf")
    mom = mom_ranker.score(feat_idx)
    htf = htf_scorer.score(feat_idx)
    spine = pd.DataFrame({"mom_score": mom.values, "htf_score": htf.values}, index=feat_idx.index).reset_index()
    spine["date"] = B._norm_date(spine["timestamp"])
    # forward-label columns are unknown for live bars
    for c in ["fwd_close_return", "fwd_max_drawdown", "fwd_atr_adj_return", "trend_persistence",
              "fwd_max_return", "fwd_max_alpha", "meta_good", "meta_upside"]:
        spine[c] = np.nan
    # ticker meta + regime come straight from the feature frame (point-in-time)
    meta_present = [c for c in B.META_COLS if c in feats.columns]
    spine = spine.merge(feats[["timestamp", "ticker"] + meta_present], on=["timestamp", "ticker"], how="left")

    # ---- theme context (as-of prior day) ----
    # Shared with the research builder so the two cannot drift; it also applies
    # THEME_MAX_CARRY_DAYS, which this path previously lacked entirely.
    spine, _ = B.join_theme_context(spine, verbose=False)

    # ---- news catalyst (as-of prior day) ----
    if B.NEWS_CATALYST_SIGNAL.exists():
        ncs = pd.read_parquet(B.NEWS_CATALYST_SIGNAL)
        ncs["date"] = pd.to_datetime(ncs["timestamp"], utc=True).dt.tz_localize(None).dt.normalize()
        avail = [c for c in B.NEWS_CATALYST_COLS if c in ncs.columns]
        spine = B._asof_prior_day_ticker(spine, ncs[["ticker", "date"] + avail].sort_values(["ticker", "date"]))

    # ---- calendar / macro / treasury ----
    # Date-mode earnings: what the deployed Meta model was trained on. A model from the unified
    # retrain (meta-ranker-retrain@2) needs earnings_mode="asof" here, with a decision timestamp.
    spine, _ = B._join_calendar_macro_features(spine)
    # Same regime panel the research builder joins. Research/live feature parity
    # is not optional (AGENTS.md): a model trained with these 24 columns must see
    # them at inference, and a live row missing them is not the row the model was
    # fitted on. Same function, same prior-day rule, no second implementation.
    spine, _regime_cols, _ = B._join_regime_panel(spine)

    # ---- forward guidance (as-of prior day) ----
    # The research builder nulls fg_* beyond FG_MAX_CARRY_DAYS and recomputes
    # fg_days_since_guidance from the source date; this path used to carry a
    # guidance reading forward indefinitely, so a live bar could be scored on a
    # year-old reading that the trained model never saw carried that far.
    if B.FORWARD_GUIDANCE_SIGNAL.exists():
        fg = pd.read_parquet(B.FORWARD_GUIDANCE_SIGNAL)
        fg["date"] = pd.to_datetime(fg["date"]).dt.normalize()
        fg["fg_event_date"] = fg["date"]
        fg_cols = [c for c in FG_FEATURE_COLS if c in fg.columns]
        spine = B._asof_prior_day_ticker(
            spine,
            fg[["ticker", "date", "fg_event_date"] + fg_cols].sort_values(["ticker", "date"]),
        )
        fg_days_since = (spine["date"] - spine["fg_event_date"]).dt.days
        fg_stale = fg_days_since.isna() | (fg_days_since > B.FG_MAX_CARRY_DAYS)
        spine.loc[fg_stale, fg_cols] = np.nan
        spine["fg_days_since_guidance"] = fg_days_since.where(~fg_stale, np.nan)
        spine = spine.drop(columns=["fg_event_date"])

    # ---- cross-sectional context (per bar) ----
    g = spine.groupby("timestamp")
    spine["mom_xs_rank"] = g["mom_score"].rank(pct=True)
    spine["htf_xs_rank"] = g["htf_score"].rank(pct=True)
    spine["signal_agreement"] = spine["mom_xs_rank"] * spine["htf_xs_rank"]
    gt = spine.groupby(["timestamp", "theme"])
    spine["within_theme_mom_rank"] = gt["mom_score"].rank(pct=True)
    spine["_hot"] = (spine["mom_xs_rank"] > 0.8).astype(float)
    spine["theme_crowding_frac"] = gt["_hot"].transform("mean")
    spine = spine.drop(columns=["_hot"])

    # ---- append + roll ----
    combined = pd.concat([existing, spine], ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    combined = combined.drop_duplicates(subset=["timestamp", "ticker"], keep="last")
    cutoff = combined["timestamp"].max() - pd.Timedelta(days=args.roll_days)
    combined = combined[combined["timestamp"] >= cutoff].sort_values(["timestamp", "ticker"])
    combined = combined.set_index(["timestamp", "ticker"])
    _atomic_to_parquet(combined, args.matrix)
    new_max_ts = combined.index.get_level_values("timestamp").max()
    print(f"\nwrote {len(combined):,} rows (rolling {args.roll_days}d) -> {args.matrix}")
    print(f"  new max ts: {new_max_ts}")

    # A zero exit used to be returned even when the rebuild incorporated
    # nothing, so a stale matrix looked like a healthy run and the 4H runner
    # scored it anyway. Report a no-op that left input bars unincorporated.
    stale = rebuild_staleness_reason(
        new_max_ts=new_max_ts,
        latest_reference_ts=latest_reference_ts,
        previous_max_ts=max_ts,
    )
    if stale is not None:
        print(f"  ! {stale}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
