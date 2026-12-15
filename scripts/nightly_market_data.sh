#!/bin/bash
#
# Nightly market-data refresh for the catalyst module.
#
# Pulls today's CBOE per-ticker options snapshot (appends to
# cboe_options_summary.parquet) and any missing recent FINRA short-volume CSVs
# (one per-day file under signals/news/data/processed/finra_daily/),
# runs ticker discovery, then collects + processes the day's catalyst news and
# rebuilds the per-(ticker, day) news_catalyst_signal the meta-ranker consumes.
#
# Canonical owner: the supervised combined server, after the live refresher and
# 4H loops finish. Safe to re-run manually; the shared heavy-job lock prevents
# overlap with readiness, another nightly run, or the weekly refresh.
# — the CBOE collector de-dupes by (ticker, snapshot_date), and the FINRA
# fetch is idempotent per (date, ticker).
#
# Usage (manual): bash scripts/nightly_market_data.sh
# Schedule:       scripts/run_live_server.sh -> combined server at 16:45 ET
#
# Logs go to signals/news/data/processed/nightly_cron.log
#
# STATUS / exit code: the wrapper's status is the FIRST failing stage that
# something downstream actually depends on. Three stages are deliberately excluded
# because a miss degrades rather than blocks — the CBOE snapshot (no live
# consumer), ticker discovery (the universe simply does not gain names this
# run) and the earnings calendar (non-critical to entry readiness). All still
# log their own exit and a WARNING, so a
# persistent failure stays greppable; they just do not turn an otherwise
# complete nightly into a failed one, the way discovery's timeout did on
# 2026-08-20.
#
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="$REPO_ROOT/.venv/bin/python"
LOG_DIR="$REPO_ROOT/signals/news/data/processed"
LOG_FILE="$LOG_DIR/nightly_cron.log"
LOCK_FILE="$REPO_ROOT/Data/runtime/live_data_jobs.lock"
mkdir -p "$LOG_DIR/finra_daily" "$REPO_ROOT/Data/runtime"

ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }

OWNS_LOCK=0
clear_owned_lock() {
  if [ "$OWNS_LOCK" = "1" ]; then
    : > "$LOCK_FILE"
  fi
}
trap clear_owned_lock EXIT

if command -v flock >/dev/null 2>&1; then
  exec 9>>"$LOCK_FILE"
  if ! flock -w "${NIGHTLY_LOCK_WAIT_SECONDS:-1200}" 9; then
    {
      echo ""
      echo "[$(ts)] nightly_market_data.sh skipped: heavy-job lock unavailable after ${NIGHTLY_LOCK_WAIT_SECONDS:-1200}s"
    } >> "$LOG_FILE" 2>&1
    exit 75
  fi
  OWNS_LOCK=1
  printf 'nightly_market_data pid=%s started=%s\n' "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK_FILE"
fi

{
  echo ""
  echo "================================================================"
  echo "[$(ts)] nightly_market_data.sh starting"
  echo "================================================================"
  STATUS=0

  # 1) CBOE per-ticker options snapshot (full universe, ~30 min)
  #    NON-FATAL (2026-11-22): no live consumer reads the CBOE outputs (the
  #    news CatalystScorer loads the summary but never uses it; the rest is
  #    research), and since 2026-11-19 Cloudflare blocks this client on every
  #    ticker. In STATUS it timed out at 2h and stamped otherwise complete
  #    nightlies "failed", so each server start re-ran the whole ~5h job. The
  #    fetcher now aborts after 25 consecutive HTTP 403s.
  echo "[$(ts)] CBOE snapshot — full universe"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_CBOE_TIMEOUT_SECONDS:-7200}s" \
    "$PYTHON" -u -m signals.news.main --stage cboe-snapshot
  cboe_exit=$?
  echo "[$(ts)] CBOE snapshot exit=$cboe_exit"
  if [ "$cboe_exit" -ne 0 ]; then
    echo "[$(ts)] WARNING: CBOE snapshot failed (exit=$cboe_exit); cboe_options_summary keeps its last snapshot (non-fatal — no live consumer)"
  fi

  # 1b) Dealer-positioning option snapshots (forward collection). This stores
  #     the Amethyst-ready floors/ceilings/magnets/vega walls plus strike rows.
  #     It is intentionally configurable because the Schwab chain API can rate
  #     limit on a very broad universe.
  if [ "${DEALER_SNAPSHOT_ENABLED:-1}" != "0" ]; then
    echo "[$(ts)] Dealer snapshots — floors/ceilings/magnets/strike ladders"
    dealer_args=(
      --sleep-seconds "${DEALER_SNAPSHOT_SLEEP_SECONDS:-0.25}"
      --strike-window-pct "${DEALER_SNAPSHOT_STRIKE_WINDOW_PCT:-0.50}"
      --min-total-oi "${DEALER_SNAPSHOT_MIN_TOTAL_OI:-5000}"
      --min-option-volume "${DEALER_SNAPSHOT_MIN_OPTION_VOLUME:-2000}"
      --min-adv "${DEALER_SNAPSHOT_MIN_ADV:-50000000}"
      --min-market-cap "${DEALER_SNAPSHOT_MIN_MARKET_CAP:-2000000000}"
    )
    if [ "${DEALER_SNAPSHOT_LIQUIDITY_PREFILTER:-1}" = "0" ]; then
      dealer_args+=(--no-liquidity-prefilter)
    fi
    if [ -n "${DEALER_SNAPSHOT_LIMIT:-}" ]; then
      dealer_args+=(--limit "$DEALER_SNAPSHOT_LIMIT")
    fi
    if [ -n "${DEALER_SNAPSHOT_SCOPES:-}" ]; then
      # shellcheck disable=SC2206
      dealer_scopes=(${DEALER_SNAPSHOT_SCOPES})
      dealer_args+=(--scopes "${dealer_scopes[@]}")
    fi
    timeout --signal=TERM --kill-after=60s "${NIGHTLY_DEALER_TIMEOUT_SECONDS:-14400}s" \
      "$PYTHON" -u -m strategies.dealer_positioning.scripts.capture_historical_snapshots "${dealer_args[@]}"
    dealer_snapshot_exit=$?
    echo "[$(ts)] Dealer snapshots exit=$dealer_snapshot_exit"
    if [ "$dealer_snapshot_exit" -eq 0 ]; then
      echo "[$(ts)] Dealer rankings — swing-potential research ranks"
      timeout --signal=TERM --kill-after=60s "${NIGHTLY_DEALER_RANK_TIMEOUT_SECONDS:-1800}s" \
        "$PYTHON" -u -m strategies.dealer_positioning.scripts.build_dealer_rankings
      dealer_ranking_exit=$?
      echo "[$(ts)] Dealer rankings exit=$dealer_ranking_exit"
    fi
  else
    echo "[$(ts)] Dealer snapshots disabled by DEALER_SNAPSHOT_ENABLED=0"
  fi

  # 1c) Implied-volatility surface (forward collection). The dealer snapshots
  #     collapse expirations per strike and CBOE keeps one iv30 level, so
  #     neither can produce the IV-shape signals that survived 2023-2026
  #     (call-put IV spread, risk-neutral skew, 30-60d term slope). Also keeps
  #     the raw per-contract bid/ask -- the only option-quote history we have.
  #     Schwab serves no history, so a skipped night can never be backfilled.
  #     NON-FATAL like discovery: nothing downstream reads it yet.
  if [ "${IV_SURFACE_ENABLED:-1}" != "0" ]; then
    echo "[$(ts)] IV surface — call/put IV spread, risk-neutral skew, term slope, quote archive"
    timeout --signal=TERM --kill-after=60s "${NIGHTLY_IV_SURFACE_TIMEOUT_SECONDS:-5400}s" \
      "$PYTHON" -u -m strategies.dealer_positioning.scripts.capture_iv_surface \
        --sleep-seconds "${IV_SURFACE_SLEEP_SECONDS:-0.25}"
    iv_surface_exit=$?
    echo "[$(ts)] IV surface exit=$iv_surface_exit"
    if [ "$iv_surface_exit" -ne 0 ]; then
      echo "[$(ts)] WARNING: IV surface capture failed (exit=$iv_surface_exit); continuing (non-fatal — nothing downstream reads it yet)"
    fi
  else
    echo "[$(ts)] IV surface disabled by IV_SURFACE_ENABLED=0"
  fi

  # 1d) Cash-dividend ex-dates (Alpaca corporate actions) for the Options Flow
  #     page's DIV PLAY / EX-DIV tags: in-the-money call volume on the last
  #     session before an ex-date is dividend trading, not a directional bet
  #     (research/options_flow_unusual_2026-12-08). Declared dividends are listed
  #     ahead of the ex-date, so a nightly refresh keeps tomorrow's covered.
  #     NON-FATAL: display context only; a stale cache just misses new tags.
  if [ "${CASH_DIVIDENDS_ENABLED:-1}" != "0" ]; then
    echo "[$(ts)] Cash dividends — ex-dates for option-flow dividend tags"
    timeout --signal=TERM --kill-after=30s "${NIGHTLY_CASH_DIVIDENDS_TIMEOUT_SECONDS:-600}s" \
      "$PYTHON" -u -m signals.options_flow.dividends
    cash_dividends_exit=$?
    echo "[$(ts)] Cash dividends exit=$cash_dividends_exit"
    if [ "$cash_dividends_exit" -ne 0 ]; then
      echo "[$(ts)] WARNING: cash dividend refresh failed (exit=$cash_dividends_exit); continuing (non-fatal — the page keeps the last cache)"
    fi
  fi

  # 2) FINRA short volume: one parquet per trading day. Fetches every session
  #    in the trailing window that has no file yet, not just "yesterday": the
  #    single-day version never revisited a day it missed, so each skipped or
  #    late run, and each swallowed network error, left a permanent hole (seven
  #    sessions between 2026-08-18 and 2026-10-08). The window still ENDS at the
  #    prior UTC day, so the usual one-day publication lag is unchanged.
  echo "[$(ts)] FINRA — pulling missing daily CSVs (trailing ${NIGHTLY_FINRA_LOOKBACK_SESSIONS:-10} sessions)"
  NIGHTLY_FINRA_LOOKBACK_SESSIONS="${NIGHTLY_FINRA_LOOKBACK_SESSIONS:-10}" \
    timeout --signal=TERM --kill-after=30s "${NIGHTLY_FINRA_TIMEOUT_SECONDS:-900}s" "$PYTHON" -u <<'PYEOF'
import os
import sys
import pandas as pd
sys.path.insert(0, ".")
from signals.news.sources import fill_missing_finra_daily_files

end = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=1)
daily_dir = "signals/news/data/processed/finra_daily"
result = fill_missing_finra_daily_files(
    daily_dir,
    end=end,
    lookback_sessions=int(os.environ["NIGHTLY_FINRA_LOOKBACK_SESSIONS"]),
)
for key in result["written"]:
    print(f"  wrote {daily_dir}/{key}.parquet")
for key in result["empty"]:
    print(f"  no rows for {key} (not published yet, or a fetch failure; retried next run)")
if not result["written"] and not result["empty"]:
    print(f"  no missing sessions through {end.date()}")
PYEOF
  finra_exit=$?
  echo "[$(ts)] FINRA fetch exit=$finra_exit"
  [ "$finra_exit" -ne 0 ] && STATUS="$finra_exit"

  # 3) Compact: merge any new finra_daily/*.parquet into the consolidated parquet
  echo "[$(ts)] FINRA — compacting daily files into consolidated parquet"
  timeout --signal=TERM --kill-after=30s "${NIGHTLY_COMPACT_TIMEOUT_SECONDS:-1800}s" "$PYTHON" -u <<'PYEOF'
from pathlib import Path
import pandas as pd

daily_dir = Path("signals/news/data/processed/finra_daily")
consolidated = Path("signals/news/data/processed/finra_short_volume.parquet")

dailies = sorted(daily_dir.glob("*.parquet"))
if not dailies:
    print("  no daily files to compact")
    raise SystemExit(0)

frames = []
if consolidated.exists():
    frames.append(pd.read_parquet(consolidated))
for d in dailies:
    frames.append(pd.read_parquet(d))
all_df = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "ticker"])
all_df.to_parquet(consolidated, index=False)
print(f"  consolidated: {len(all_df):,} rows -> {consolidated}")
PYEOF
  finra_compact_exit=$?
  echo "[$(ts)] FINRA compact exit=$finra_compact_exit"
  [ "$finra_compact_exit" -ne 0 ] && STATUS="$finra_compact_exit"

  # 4) Dynamic ticker discovery + promotion gate
  #    Broad Alpaca market screen + catalyst-ledger discovery -> pending queue;
  #    releases names meeting the price/ADV/market-cap/history minimums and
  #    folds promoted tickers into shared_universe.csv.
  #    NON-FATAL by design, like the market-regime stage in
  #    nightly_data_readiness.sh: a night without discovery leaves the universe
  #    exactly as it was, which every consumer already handles, whereas folding
  #    it into STATUS fails the whole run for a stage nothing downstream waited
  #    on. On 2026-08-20 it timed out at exit=124 and carried the wrapper to
  #    "complete status=124" even though CBOE, dealer, FINRA, news, themes and
  #    the earnings calendar had all since succeeded — which read as a failed
  #    nightly and prompted a full manual re-run.
  #
  #    The timeout was also too tight to be a timeout: 3600s against runs that
  #    took 49-62 minutes. 5400s leaves real headroom, and a stage that now
  #    exceeds even that is genuinely stuck rather than merely slow.
  echo "[$(ts)] ticker discovery — broad screen + catalyst, promotion gate"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_DISCOVERY_TIMEOUT_SECONDS:-5400}s" \
    "$PYTHON" -u -m scripts.nightly_ticker_discovery --rebuild-universe
  discovery_exit=$?
  echo "[$(ts)] ticker discovery exit=$discovery_exit"
  if [ "$discovery_exit" -ne 0 ]; then
    echo "[$(ts)] WARNING: ticker discovery failed (exit=$discovery_exit); continuing on the existing universe (non-fatal — no promotion this run)"
  fi

  # 5) Catalyst news — collect headlines for the PRIORITY scope only (the names
  #    the live system actually trades/ranks: swing universe ∪ top-300 momentum).
  #    The broad full-universe sweep is the weekly job's responsibility — that's
  #    the ~3h tail we moved off the nightly path. Breaking news on tradeable
  #    names still flows through the same incremental embed/cluster + signal below.
  #    NIGHTLY_NEWS_LOOKBACK_DAYS widens the default 3-day window after missed
  #    nights (overlap is de-duped on merge).
  echo "[$(ts)] news — collecting headlines (PRIORITY scope: swing ∪ top-300 momentum, lookback=${NIGHTLY_NEWS_LOOKBACK_DAYS:-3}d)"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_NEWS_COLLECT_TIMEOUT_SECONDS:-14400}s" \
    "$PYTHON" -u -m scripts.collect_news_scope --scope priority --lookback-days "${NIGHTLY_NEWS_LOOKBACK_DAYS:-3}"
  news_collect_exit=$?
  echo "[$(ts)] news collect exit=$news_collect_exit"
  [ "$news_collect_exit" -ne 0 ] && STATUS="$news_collect_exit"

  # 6) Catalyst news — incremental embed/cluster/refine/label of only-new records
  #    (~minutes; chains embed-new -> cluster-predict -> refine -> label-mature).
  echo "[$(ts)] news — incremental processing (new records only)"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_NEWS_PROCESS_TIMEOUT_SECONDS:-7200}s" \
    "$PYTHON" -u -m signals.news.main --stage incremental
  news_incr_exit=$?
  echo "[$(ts)] news incremental exit=$news_incr_exit"
  [ "$news_incr_exit" -ne 0 ] && STATUS="$news_incr_exit"

  # 7) Catalyst news — refresh per-record predictions only for new/stale records,
  #    then aggregate to the per-(ticker, day) signal the meta-ranker reads.
  echo "[$(ts)] news — rebuilding news_catalyst_signal.parquet"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_NEWS_SIGNAL_TIMEOUT_SECONDS:-3600}s" \
    "$PYTHON" -u -m signals.meta_context.build_news_signal --incremental-cache
  news_signal_exit=$?
  echo "[$(ts)] news signal rebuild exit=$news_signal_exit"
  [ "$news_signal_exit" -ne 0 ] && STATUS="$news_signal_exit"

  # 7b) Library search index — the compact, ticker-sorted projection the Library
  #     dashboard (port 8775) queries. It derives from the records + labels
  #     refreshed in step 6 and the per-(ticker, day) signal from step 7, so it
  #     must run AFTER both. Rebuilding here (~10s, ~650MB peak, isolated in its
  #     own process) means the dashboard is already current at the open instead
  #     of making the first visitor of the day pay for the rebuild.
  #
  #     Deliberately NOT run here: `news.main --stage score`. That rebuilds
  #     news_scores.parquet via build_news_similarity_scores(), whose inner loop
  #     re-stacks every eligible prior per record — measured O(n^2): 1.0s @ 1k
  #     records, 7.6s @ 2k, 36.3s @ 4k, extrapolating to ~69h for the 331k-record
  #     library, with no incremental mode. It is also superseded: the meta ranker
  #     reads news_catalyst_signal.parquet (step 7), not news_scores.parquet.
  echo "[$(ts)] library — rebuilding news search index"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_LIBRARY_INDEX_TIMEOUT_SECONDS:-900}s" \
    "$PYTHON" -u -m UI.news_library --force
  library_index_exit=$?
  echo "[$(ts)] library index rebuild exit=$library_index_exit"
  [ "$library_index_exit" -ne 0 ] && STATUS="$library_index_exit"

  # 8) Emerging themes + theme explorer moved to scripts/weekly_refresh.sh
  #    (2026-11-17): they build on the weekly theme taxonomy, so a nightly run
  #    only repeated last night's answer -- and now that provisional clusters
  #    are actually Claude-labeled, nightly would also pay for that 7x a week.

  # 9) Earnings enrichment is useful context, but it is deliberately outside
  #    the entry-readiness critical path.  Each Yahoo ticker request is isolated
  #    and hard-bounded; this outer deadline caps the whole sweep as well.
  echo "[$(ts)] earnings — bounded equity calendar enrichment (best effort; known ETFs excluded)"
  timeout --signal=TERM --kill-after=60s "${NIGHTLY_EARNINGS_TIMEOUT_SECONDS:-3600}s" \
    "$PYTHON" -u -m signals.news.main --stage earnings-calendar \
      --ticker-timeout "${EARNINGS_TICKER_TIMEOUT_SECONDS:-20}"
  earnings_exit=$?
  echo "[$(ts)] earnings calendar exit=$earnings_exit (non-critical to entry readiness)"

  # 9b) Yahoo bulk earnings snapshot (signals/events/yahoo_earnings.py): every US report for
  #     today-7..today+60 in ~70 day queries (~30 s), archived immutably under
  #     signals/news/data/raw/yahoo_earnings. That archive is the point-in-time record of each
  #     night's upcoming dates, report times and consensus. No live consumer yet; best effort.
  echo "[$(ts)] earnings — yahoo bulk snapshot (best effort; point-in-time archive)"
  timeout --signal=TERM --kill-after=30s "${NIGHTLY_YAHOO_EARNINGS_TIMEOUT_SECONDS:-600}s" \
    "$PYTHON" -u -m signals.events.yahoo_earnings --snapshot
  yahoo_earnings_exit=$?
  echo "[$(ts)] yahoo earnings snapshot exit=$yahoo_earnings_exit (non-critical to entry readiness)"

  # 9b2) Economic calendar (TradingView, US, today-30..today+30): the source of
  #     signals/market_regime/scheduled_events.py, which tells every module today's
  #     scheduled releases and their tier (FOMC = big; PCE/GDP/jobs/PPI = elevated;
  #     research/day_type_2026-12-08 X7). Merged into the existing file, so a failed
  #     night keeps the previous calendar; the FOMC fallback list never goes stale.
  echo "[$(ts)] economic calendar — TradingView refresh (best effort)"
  timeout --signal=TERM --kill-after=30s "${NIGHTLY_ECON_CALENDAR_TIMEOUT_SECONDS:-300}s" \
    "$PYTHON" -u -m signals.news.main --stage economic-calendar
  econ_calendar_exit=$?
  echo "[$(ts)] economic calendar exit=$econ_calendar_exit (non-critical to entry readiness)"

  # 9c) Schwab one-minute bars for the futures roots and market internals ($TICK $ADD $VIX ...)
  #     (scripts/stream_recorder/futures_bars.py). Schwab keeps only ~6 weeks of minute bars,
  #     so this nightly copy is the permanent history; it resumes after the newest archived day,
  #     so a missed night backfills itself. Never overwrites. No live consumer yet; best effort.
  echo "[$(ts)] futures + market-internals minute bars (best effort; immutable archive)"
  timeout --signal=TERM --kill-after=30s "${NIGHTLY_FUTURES_BARS_TIMEOUT_SECONDS:-900}s" \
    "$PYTHON" -u -m scripts.stream_recorder.futures_bars
  futures_bars_exit=$?
  echo "[$(ts)] futures bars exit=$futures_bars_exit (non-critical to entry readiness)"

  # 9d) Schwab-stream equity minute bars vs Alpaca SIP (scripts/stream_recorder/sip_check.py). The recorder builds
  #     SIP-equivalent 1-minute bars for ~2,900 names from Schwab level one; this re-measures them against SIP each
  #     night (volume, minute correlation, closes; verdict in Data/stream_recordings/schwab_equity_bars_1m/_checks)
  #     and stores SIP bars for any minute the stream missed (sip_fill.parquet). Tonight: the regular session;
  #     the full 04:00-20:00 window the next night (SIP is 15 min late on our plan). ~100 Alpaca requests a day.
  #     Exit 1 = a day needs a look (still best effort); no live consumer yet.
  echo "[$(ts)] stream minute bars vs SIP (best effort)"
  timeout --signal=TERM --kill-after=30s "${NIGHTLY_SIP_CHECK_TIMEOUT_SECONDS:-1200}s" \
    "$PYTHON" -u -m scripts.stream_recorder.sip_check
  sip_check_exit=$?
  echo "[$(ts)] stream bars SIP check exit=$sip_check_exit (non-critical to entry readiness)"

  echo "[$(ts)] nightly_market_data.sh complete status=$STATUS"

  # 10) Completion stamp. The startup catch-up needs to know when this last
  #     finished, and scraping the log for a phrase is not a contract. Written
  #     last so it can only exist for a run that reached the end.
  stamp_dir="$REPO_ROOT/Data/readiness"
  mkdir -p "$stamp_dir"
  printf '{\n  "completed_at_utc": "%s",\n  "job": "nightly_market_data",\n  "status": "%s",\n  "version": 1\n}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%S.%6NZ)" \
    "$([ "$STATUS" -eq 0 ] && echo success || echo failed)" \
    > "$stamp_dir/nightly_market_data_latest.json.tmp"
  mv "$stamp_dir/nightly_market_data_latest.json.tmp" \
     "$stamp_dir/nightly_market_data_latest.json"
} >> "$LOG_FILE" 2>&1

exit "$STATUS"
