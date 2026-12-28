"""Daily swing scan for the Swing Watchlist page: which liquid names show a setup at a session.

Read-only. Inputs, all local:
  Data/shared/bars/1d/{T}.parquet                      completed daily bars (nightly refresh)
  Data/stream_recordings/schwab_equity_bars_1m/{day}/  today's minute bars (Schwab stream, SIP volume),
                                                       aggregated into a forming daily bar during the session
  Data/shared/universe/shared_universe.csv             which names to hold, and their theme labels
  Data/research/bars_1d_sip_adj*/{T}.parquet            SIP daily volume before the feed switch (liquidity only)
  Data/research/pit_universe/symbols.parquet           which symbols are funds/ETFs (kept out of the liquid pool)
  signals/news/data/processed/yahoo_earnings_events.parquet, Data/research/decision_state/  context only
  signals/news/data/processed/live_catalyst_records.parquet  intraday headlines (watch-note alerts only)

The pool each session: the ``POOL_N`` most-traded stocks by SIP dollar volume over the prior 20 sessions
(funds/ETFs excluded), plus any names the user is watching. Percentiles (liquidity, relative strength) are
measured against the liquid stocks only, so adding a watch note never reorders the liquid names.

Known data limits, handled here rather than hidden:
  * The 1d cache volume is IEX before 2026-06-03 and SIP from then on (``FEED_SWITCH``) -- but not for every
    name: ~24% of files carry SIP volume all along, so a pre-switch cross-sectional rank on cache volume
    mixes feeds (AZN, PBR, W out-ranked AAPL in 2024). Liquidity therefore uses the SIP research cache before
    the switch, spliced per name only when both sources agree after it (``spliced_dollar_volume``).
    Relative volume (a name against its own history) stays on the cache; a 20-session baseline straddling
    the switch is marked unreliable.
  * The cache is mostly unadjusted. A non-organic share-count jump (``core.corporate_actions``) inside the
    last ``CA_LOOKBACK`` sessions corrupts EMA200/ATR, so the name is skipped and counted.
  * The names held come from TODAY's universe file, so a replay of an old session misses names that have
    since dropped out (survivor-shaped). Theme labels are today's too.

Ranking: ``rank_session`` gives each active setup a hand-set triage score (weights in ``setups.Rules``).
It is not fitted and is not evidence of an edge; research/swing_watchlist_2026-12-18 tests it.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from signals.news.subject import issuer_rows

from core.calendar import is_trading_day, next_trading_day, prev_trading_day, session_close_time
from core.corporate_actions import suspect_sessions
from core.swing_watchlist.setups import (RULES, STATES_ACTIVE, Rules, columns, compute_feature_arrays, rules_dict,
                                         trade_plan)

logger = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
REPO = Path(__file__).resolve().parents[2]
BARS_DIR = REPO / "Data" / "shared" / "bars" / "1d"
UNIVERSE_CSV = REPO / "Data" / "shared" / "universe" / "shared_universe.csv"
COLLECTOR_ROOT = REPO / "Data" / "stream_recordings" / "schwab_equity_bars_1m"
BENCHMARKS = ("SPY", "QQQ", "IWM")
FEED_SWITCH = date(2026, 6, 3)  # 1d cache volume: IEX before this session, SIP from it (SPY/AAPL/MU/META jump ~40x)
LOAD_N = 600          # stocks held in memory: today's most liquid eligible stocks (recovers 98-99% of each
                      # 2022-2026 session's top 100 by SIP dollar volume; 93% in 2021)
POOL_N = 100          # liquid pool per session: the most traded stocks by prior 20-session SIP dollar volume
ADV_SESSIONS = 20
SIP_DAILY_DIRS = tuple(REPO / "Data" / "research" / d
                       for d in ("bars_1d_sip_adj", "bars_1d_sip_adj_pit", "bars_1d_sip_adj_extra"))
FUND_TABLE = REPO / "Data" / "research" / "pit_universe" / "symbols.parquet"
SPLICE_MIN_OVERLAP = 20   # post-switch sessions both sources must share before pre-switch SIP is trusted
SPLICE_BAND = (0.8, 1.25)  # median SIP/cache dollar-volume ratio on that overlap (1.000 for 1,493 of 1,495)
MIN_PRICE = 5.0
TOP_N = 10
SETTING_UP_N = 15
CA_LOOKBACK = 250     # sessions; a share-count jump inside it corrupts EMA200/ATR
HORIZON_SESSIONS = 10  # earnings priced within this many sessions = a 1-day-to-2-week swing would hold through it
OPEN = time(9, 30)


# ------------------------------------------------------------------ bars
def read_daily(path: Path) -> pd.DataFrame | None:
    """One file of the 1d cache, indexed by ET session date (naive), float columns."""
    df = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        return None
    idx = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
    df = df.drop(columns="timestamp").set_axis(pd.DatetimeIndex(idx, name="session"), axis=0)
    df = df[~df.index.duplicated(keep="last")].sort_index().astype("float64")
    return df[(df["close"] > 0) & (df["high"] >= df["low"])]


def load_universe(path: Path = UNIVERSE_CSV) -> pd.DataFrame:
    cols = ["ticker", "asset_type", "theme_1", "theme_2", "theme_3", "is_eligible", "px", "avg_dollar_volume_20d"]
    u = pd.read_csv(path, usecols=lambda c: c in cols)
    u["ticker"] = u["ticker"].astype(str).str.strip().str.upper()
    if u["ticker"].duplicated().any():
        raise ValueError(f"duplicate tickers in {path}")
    return u.set_index("ticker")


def liquid_tickers(universe: pd.DataFrame, n: int = LOAD_N, min_price: float = MIN_PRICE,
                   exclude: frozenset[str] | set[str] = frozenset()) -> list[str]:
    u = universe[universe["is_eligible"].astype(bool) & (universe["px"] >= min_price) & ~universe.index.isin(exclude)]
    names = u.sort_values("avg_dollar_volume_20d", ascending=False).index[:n].tolist()
    return list(dict.fromkeys([*BENCHMARKS, *names]))


def fund_symbols(universe: pd.DataFrame | None = None, table: Path | None = FUND_TABLE) -> frozenset[str]:
    """ETFs and other funds (identity, not price-derived): the PIT symbol table's ``kind == "fund"`` (Tiingo /
    Alpaca names / curated lists) plus the universe's ``etf_benchmarks`` theme."""
    out: set[str] = set()
    if universe is not None and "theme_1" in universe.columns:
        out |= set(universe.index[universe["theme_1"].eq("etf_benchmarks")])
    if table is not None and Path(table).exists():
        t = pd.read_parquet(table, columns=["symbol", "kind"])
        out |= set(t.loc[t["kind"].eq("fund"), "symbol"].astype(str))
    elif table is not None:
        logger.warning("swing watchlist: %s missing; only the universe's ETF theme is excluded", table)
    return frozenset(out)


def read_sip_daily(ticker: str, dirs: tuple[Path, ...] = SIP_DAILY_DIRS) -> pd.DataFrame | None:
    """Close and volume from the SIP research daily cache (first directory holding the ticker), by ET session."""
    for d in dirs:
        path = Path(d) / f"{ticker}.parquet"
        if path.exists():
            r = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
            if r.empty:
                return None
            idx = pd.to_datetime(r["timestamp"], utc=True).dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
            out = pd.DataFrame({"close": r["close"].to_numpy(float), "volume": r["volume"].to_numpy(float)},
                               index=pd.DatetimeIndex(idx, name="session"))
            return out[~out.index.duplicated(keep="last")].sort_index()
    return None


def spliced_dollar_volume(cache: pd.DataFrame, sip: pd.DataFrame | None) -> tuple[pd.Series, str]:
    """Daily dollar volume (close x volume) on one feed, on the cache's sessions.

    From ``FEED_SWITCH`` on the cache is SIP and is used as is. Before it, the SIP research cache replaces the
    cache, but only when the two agree after the switch (median ratio inside ``SPLICE_BAND`` over at least
    ``SPLICE_MIN_OVERLAP`` shared sessions). Too little overlap (or no SIP file): pre-switch sessions are NaN.
    Disagreement: EVERY session is NaN -- 282 cache files (FICO, FIX, BYND, VOO...) still carry IEX-sized volume
    after the switch (SIP/cache 15-120x), so neither side can be trusted for a cross-sectional rank. Close x
    volume is split-invariant; the research cache's dividend adjustment understates older dollar volume by the
    cumulative yield, a few percent a year for high payers. Returns (series, status)."""
    dv = (cache["close"] * cache["volume"]).astype(float)
    switch = pd.Timestamp(FEED_SWITCH)
    pre = dv.index < switch
    if not pre.any():
        return dv, "post_switch_only"
    out = dv.copy()
    out[pre] = np.nan
    if sip is None or sip.empty:
        return out, "no_sip_history"
    sdv = (sip["close"] * sip["volume"]).astype(float)
    both = pd.concat([sdv[sdv.index >= switch], dv[~pre]], axis=1, keys=["sip", "cache"]).dropna()
    both = both[(both["sip"] > 0) & (both["cache"] > 0)]
    if len(both) < SPLICE_MIN_OVERLAP:
        return out, "overlap_short"
    ratio = float((both["sip"] / both["cache"]).median())
    if not SPLICE_BAND[0] <= ratio <= SPLICE_BAND[1]:
        return pd.Series(np.nan, index=dv.index), f"overlap_mismatch {ratio:.2f}"
    out[pre] = sdv.reindex(dv.index[pre]).to_numpy()
    return out, "spliced"


def themes_of(universe: pd.DataFrame, ticker: str) -> list[str]:
    if ticker not in universe.index:
        return []
    row = universe.loc[ticker]
    out = []
    for c in ("theme_1", "theme_2", "theme_3"):
        v = row.get(c)
        if isinstance(v, str) and v and v not in out:
            out.append(v)
    return [t.replace("_", " ") for t in out]


class BarPanel:
    """Completed daily bars in memory, with each name's non-organic share-count flags and one-feed liquidity."""

    def __init__(self, frames: dict[str, pd.DataFrame], sip_dirs: tuple[Path, ...] = SIP_DAILY_DIRS) -> None:
        self.frames: dict[str, pd.DataFrame] = dict(frames)
        self.sip_dirs = tuple(sip_dirs)
        self._flags: dict[str, np.ndarray] = {}
        self._liq: dict[str, np.ndarray] = {}
        self.splice_status: dict[str, str] = {}

    def add(self, ticker: str, df: pd.DataFrame) -> None:
        self.frames[ticker] = df
        self._flags.pop(ticker, None)
        self._liq.pop(ticker, None)

    def _dollar_volume(self, ticker: str) -> np.ndarray:
        """``spliced_dollar_volume`` on the cache's sessions, loaded on first use (only pre-switch windows need it)."""
        if ticker not in self._liq:
            sip = read_sip_daily(ticker, self.sip_dirs) if self.sip_dirs else None
            s, status = spliced_dollar_volume(self.frames[ticker], sip)
            self._liq[ticker] = s.to_numpy(float)
            self.splice_status[ticker] = status
        return self._liq[ticker]

    def adv(self, ticker: str, as_of: date, n: int = ADV_SESSIONS) -> float | None:
        """Mean SIP dollar volume over the ``n`` sessions before ``as_of`` (never including it); None when any is
        missing (no SIP history before the switch, or the two feeds disagree)."""
        df = self.frames.get(ticker)
        if df is None:
            return None
        end = int(df.index.searchsorted(pd.Timestamp(as_of), side="left"))
        if end < n:
            return None
        v = self._dollar_volume(ticker)[end - n:end]
        return float(v.mean()) if np.isfinite(v).all() else None

    def flags(self, ticker: str) -> np.ndarray:
        """Sessions with a non-organic share-count jump (split, reverse split, recapitalisation), computed once."""
        if ticker not in self._flags:
            df = self.frames[ticker]
            found = suspect_sessions(df.reset_index(drop=True))
            bad = found[~found["organic"].astype(bool)] if not found.empty else found
            self._flags[ticker] = (df.index.to_numpy()[bad["idx"].to_numpy(int)] if not bad.empty
                                   else np.array([], "datetime64[ns]"))
        return self._flags[ticker]

    @classmethod
    def load(cls, tickers: list[str], bars_dir: Path = BARS_DIR, workers: int = 8,
             sip_dirs: tuple[Path, ...] | None = None) -> "BarPanel":
        def one(t: str):
            path = bars_dir / f"{t}.parquet"
            try:
                return t, read_daily(path) if path.exists() else None
            except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the page
                logger.warning("swing watchlist: cannot read %s: %s", path, exc)
                return t, None

        with ThreadPoolExecutor(max_workers=workers) as ex:
            frames = {t: df for t, df in ex.map(one, tickers) if df is not None and len(df)}
        return cls(frames, **({} if sip_dirs is None else {"sip_dirs": sip_dirs}))

    @property
    def last_session(self) -> date | None:
        spy = self.frames.get("SPY")
        if spy is not None and len(spy):
            return spy.index[-1].date()
        lasts = [df.index[-1] for df in self.frames.values() if len(df)]
        return max(lasts).date() if lasts else None

    def corporate_action(self, ticker: str, as_of: date, lookback: int = CA_LOOKBACK) -> str | None:
        """Most recent non-organic share-count flag within ``lookback`` rows up to ``as_of``, as an ISO date."""
        df = self.frames.get(ticker)
        if df is None:
            return None
        flags = self.flags(ticker)
        if not len(flags):
            return None
        end = np.datetime64(pd.Timestamp(as_of))
        pos = int(np.searchsorted(df.index.to_numpy(), end, side="right"))
        start = df.index[max(0, pos - lookback)] if pos else None
        hit = [f for f in flags if start is not None and start.to_datetime64() <= f <= end]
        return str(pd.Timestamp(hit[-1]).date()) if hit else None


# ------------------------------------------------------------------ the forming bar
@dataclass
class Forming:
    day: date
    bars: pd.DataFrame          # index symbol; open high low close volume
    pace: float                 # expected share of a full day's volume traded by ``at``
    at: datetime                # ET start of the newest regular-hours minute used
    complete: bool              # the session has closed and the stream reached its last minute


def _rth(bars: pd.DataFrame, day: date) -> pd.DataFrame:
    m = pd.to_datetime(bars["minute"], utc=True)
    open_ts = pd.Timestamp(datetime.combine(day, OPEN), tz=ET)
    close_ts = pd.Timestamp(datetime.combine(day, session_close_time(day)), tz=ET)
    return bars[(m >= open_ts) & (m < close_ts)]


def volume_curve(root: Path, before: date, max_days: int = 5) -> np.ndarray | None:
    """Average cumulative share of a full session's volume by minute (390 values), over the last
    ``max_days`` complete full-length collector days before ``before``. Each name counts equally."""
    from scripts.stream_recorder.minute_bars import BARS_FILE

    days = sorted(p for p in Path(root).glob("????-??-??") if p.is_dir() and p.name < before.isoformat()
                  and (p / BARS_FILE).exists())
    curves = []
    for d in reversed(days):
        day = date.fromisoformat(d.name)
        if session_close_time(day) != time(16, 0) or not is_trading_day(day):
            continue
        bars = _rth(pd.read_parquet(d / BARS_FILE, columns=["symbol", "minute", "volume"]), day)
        if bars.empty:
            continue
        open_ts = pd.Timestamp(datetime.combine(day, OPEN), tz=ET)
        idx = ((pd.to_datetime(bars["minute"], utc=True) - open_ts) // pd.Timedelta(minutes=1)).to_numpy()
        vol = bars["volume"].to_numpy(float)
        total = bars.groupby("symbol")["volume"].transform("sum").to_numpy(float)
        count = bars.groupby("symbol")["minute"].transform("size").to_numpy()
        keep = (total > 0) & (count >= 300)
        if not keep.any():
            continue
        share = np.bincount(idx[keep], weights=vol[keep] / total[keep], minlength=390)[:390]
        n_sym = bars.loc[keep, "symbol"].nunique()
        curves.append(np.cumsum(share / n_sym))
        if len(curves) >= max_days:
            break
    if not curves:
        return None
    curve = np.mean(curves, axis=0)
    return curve / curve[-1]


def pace_fraction(elapsed_frac: float, curve: np.ndarray | None) -> float:
    elapsed_frac = min(max(elapsed_frac, 0.0), 1.0)
    if curve is None:
        return elapsed_frac
    i = int(round(elapsed_frac * len(curve))) - 1
    return float(curve[min(max(i, 0), len(curve) - 1)]) if elapsed_frac > 0 else 0.0


def build_forming(day: date, now: datetime, root: Path = COLLECTOR_ROOT,
                  curve: np.ndarray | None = None) -> Forming | None:
    """Today's regular-hours bar per symbol from the stream collector, or None when there is none."""
    from scripts.stream_recorder.minute_bars import read_bars

    d = Path(root) / day.isoformat()
    if not is_trading_day(day) or not d.is_dir():
        return None
    bars = _rth(read_bars(d), day)
    if bars.empty:
        return None
    bars = bars.sort_values(["symbol", "minute"], kind="stable")
    agg = bars.groupby("symbol").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                     close=("close", "last"), volume=("volume", "sum"))
    newest = pd.to_datetime(bars["minute"], utc=True).max().tz_convert(ET)
    open_ts = pd.Timestamp(datetime.combine(day, OPEN), tz=ET)
    close_ts = pd.Timestamp(datetime.combine(day, session_close_time(day)), tz=ET)
    session_min = (close_ts - open_ts) / pd.Timedelta(minutes=1)
    elapsed = ((newest - open_ts) / pd.Timedelta(minutes=1) + 1) / session_min
    now_et = pd.Timestamp(now).tz_convert(ET)
    complete = now_et >= close_ts and newest >= close_ts - pd.Timedelta(minutes=2)
    pace = 1.0 if complete else pace_fraction(elapsed, curve)
    return Forming(day=day, bars=agg.astype(float), pace=pace, at=newest.to_pydatetime(), complete=complete)


def history(panel: BarPanel, ticker: str, as_of: date, forming: Forming | None = None) -> pd.DataFrame | None:
    """Bars up to ``as_of``; today's forming bar appended when the cache does not have that session yet."""
    df = panel.frames.get(ticker)
    if df is None:
        return None
    end = pd.Timestamp(as_of)
    df = df.loc[:end]
    if forming is not None and forming.day == as_of and ticker in forming.bars.index and (not len(df) or df.index[-1] < end):
        row = forming.bars.loc[ticker]
        add = pd.DataFrame({k: [float(row[k])] for k in ("open", "high", "low", "close", "volume")},
                           index=pd.DatetimeIndex([end], name="session"))
        df = pd.concat([df.assign(vol_pace=1.0), add.assign(vol_pace=forming.pace)])
    if not len(df) or df.index[-1] != end:
        return None
    return df


# ------------------------------------------------------------------ one session's cross-section
ROW_COLS = ["close", "ret1", "atr_prev", "rvol", "clv", "ema20", "ema50", "ema200", "dollar_vol20", "ret63",
            "high252", "n_bars", "trend", "pivot_state", "pivot_age", "pivot_stop", "cont_state", "cont_age",
            "cont_stop", "cont_kind", "pivot_depth_atr", "pivot_stretch_atr", "high60_prev", "high20_prev", "low_n_prev"]


def extract_rows(f, positions: np.ndarray, rules: Rules = RULES, with_plans: bool = True) -> pd.DataFrame:
    """Selected rows of a feature frame (or ``compute_feature_arrays`` dict), with the live trigger bar's
    measurements and (for active setups) the trade plan. Shared by the page and the historical check, so
    both rank the same way."""
    return pd.DataFrame(extract_arrays(f, positions, rules, with_plans))


def extract_arrays(f, positions: np.ndarray, rules: Rules = RULES, with_plans: bool = True) -> dict[str, np.ndarray]:
    """``extract_rows`` as a dict of equal-length arrays (cheap to concatenate across tickers)."""
    A = columns(f)
    positions = np.asarray(positions, dtype=np.int64)
    cols = {c: A[c][positions] for c in ROW_COLS}
    idx = A.index.to_numpy()
    cols["session"] = idx[positions]
    for fam in ("pivot", "cont"):
        tp = A[f"{fam}_tpos"][positions]
        ok = tp >= 0
        k = np.maximum(tp, 0)
        for col in ("rvol", "clv", "high", "low", "close", "pivot_stretch_atr", "pivot_depth_atr"):
            cols[f"{fam}_trig_{col}"] = np.where(ok, A[col].astype(float)[k], np.nan)
        cols[f"{fam}_trig_session"] = np.where(ok, idx[k], np.datetime64("NaT"))
        if with_plans:
            plans = [trade_plan(A, int(pos), fam, rules) if state in STATES_ACTIVE else None
                     for pos, state in zip(positions, cols[f"{fam}_state"])]
            cols[f"{fam}_plan"] = np.array(plans + [None], dtype=object)[:-1]
            cols[f"{fam}_r1"] = np.array([p["targets"][0]["r"] if p and p["targets"] else np.nan for p in plans], float)
    return cols


def pct_within(x: pd.Series, ref: pd.Series) -> pd.Series:
    """Percentile of each value of ``x`` among ``ref`` (average rank / n, ties shared): equals
    ``x.rank(pct=True)`` when ``x`` is ``ref``; values outside the reference set are placed on its scale."""
    r = np.sort(ref.dropna().to_numpy(float))
    v = x.to_numpy(float)
    if not len(r):
        return pd.Series(np.nan, index=x.index)
    lt = np.searchsorted(r, v, side="left")
    le = np.searchsorted(r, v, side="right")
    out = np.clip((lt + (le - lt) / 2 + 0.5) / len(r), 0.0, 1.0)
    return pd.Series(np.where(np.isfinite(v), out, np.nan), index=x.index)


def pool_stats(xs: pd.DataFrame, spy_ret63: float, ref: np.ndarray | None = None) -> pd.DataFrame:
    """Liquidity and relative-strength percentiles against the reference (liquid) names; ``adv_rank`` is the
    liquidity rank among them (NaN for names outside)."""
    ref = np.ones(len(xs), bool) if ref is None else np.asarray(ref, bool)
    rs63 = xs["ret63"] - spy_ret63
    adv_rank = pd.Series(np.nan, index=xs.index)
    adv_rank[ref] = xs.loc[ref, "dollar_vol20"].rank(ascending=False, method="first")
    return xs.assign(spotlight=pct_within(xs["dollar_vol20"], xs.loc[ref, "dollar_vol20"]), adv_rank=adv_rank,
                     rs63=rs63, rs_pct=pct_within(rs63, rs63[ref]))


def rank_session(xs: pd.DataFrame, spy_ret63: float, rules: Rules = RULES, ref: np.ndarray | None = None) -> pd.DataFrame:
    """Active setups of one session's pool, scored. ``xs``: one row per ticker (index), from ``extract_rows``;
    ``ref``: which rows are the liquid pool that percentiles are measured against (default: all).

    score = w_quality*quality + w_spotlight*spotlight + w_reward*min(R1/3, 1) + w_fresh*fresh
      quality (trigger bar): mean of volume clip((rvol-1)/1.5), close location clip((clv-0.5)/0.5), and
               stretch below EMA20 clip((stretch-1.5)/3) for a pivot or leadership (rs_pct) for a trend
      spotlight: liquid-pool percentile of prior 20-session SIP dollar volume (1 = the most traded name)
      fresh: 1.0 trigger today, 0.7 confirmed follow-through
    """
    xs = pool_stats(xs, spy_ret63, ref)
    rows = []
    for fam in ("pivot", "cont"):
        act = xs[xs[f"{fam}_state"].isin(STATES_ACTIVE)]
        if fam == "cont":
            act = act[act["rs_pct"] >= rules.cont_min_rs_pct]
        if act.empty:
            continue
        rv = ((act[f"{fam}_trig_rvol"] - 1) / 1.5).clip(0, 1).fillna(0)
        cl = ((act[f"{fam}_trig_clv"] - 0.5) / 0.5).clip(0, 1).fillna(0)
        third = (((act["pivot_trig_pivot_stretch_atr"] - 1.5) / 3).clip(0, 1).fillna(0) if fam == "pivot"
                 else act["rs_pct"].fillna(0))
        quality = (rv + cl + third) / 3
        reward = (act[f"{fam}_r1"] / 3).clip(0, 1).fillna(0)
        fresh = np.where(act[f"{fam}_state"].eq("trigger"), 1.0, 0.7)
        score = (rules.w_quality * quality + rules.w_spotlight * act["spotlight"].fillna(0)
                 + rules.w_reward * reward + rules.w_fresh * fresh)
        part = pd.DataFrame({
            "family": fam, "state": act[f"{fam}_state"],
            "kind": "pivot" if fam == "pivot" else act["cont_kind"],
            "score": score, "quality": quality, "reward": reward, "fresh": fresh,
            "spotlight": act["spotlight"], "rs_pct": act["rs_pct"],
        }, index=act.index)
        rows.append(part)
    if not rows:
        return pd.DataFrame(columns=["family", "state", "kind", "score", "quality", "reward", "fresh", "spotlight", "rs_pct"])
    cand = pd.concat(rows)
    cand = cand.sort_values("score", ascending=False, kind="stable")
    return cand[~cand.index.duplicated(keep="first")]


# ------------------------------------------------------------------ the scan
def _f(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _rvol_reliable(f, t: int) -> bool:
    """False when the 20-session volume baseline behind row t straddles the IEX->SIP switch."""
    if t < 1:
        return False
    sessions = f.index[max(0, t - 21):t + 1]
    switch = pd.Timestamp(FEED_SWITCH)
    return not (sessions[0] < switch <= sessions[-1])


def _reasons(fam: str, kind: str, r: pd.Series, trig_date: str | None) -> list[str]:
    out = []
    if fam == "pivot":
        drop = 1 - r["pivot_trig_low"] / r["high60_prev"] if _f(r["high60_prev"]) else None
        out.append(f"Pulled back {r['pivot_trig_pivot_depth_atr']:.1f} ATR"
                   + (f" ({drop:.0%})" if drop is not None else "") + " from its 60-day high, "
                   f"{r['pivot_trig_pivot_stretch_atr']:.1f} ATR under EMA20")
        out.append(f"Reversal bar {trig_date}: new 10-day low {r['pivot_trig_low']:.2f}, closed "
                   f"{r['pivot_trig_clv']:.0%} up the day's range on {r['pivot_trig_rvol']:.1f}x volume")
        if r["pivot_state"] == "confirmed":
            out.append(f"Follow-through: closed above the reversal-day high {r['pivot_trig_high']:.2f}")
    else:
        out.append("Uptrend: EMA20 > EMA50 > EMA200, EMA50 rising; "
                   f"63-day return {r['ret63']:+.0%} ({r['rs63']:+.0%} vs SPY)")
        if kind == "breakout":
            out.append(f"Breakout {trig_date}: closed above the 20-day high on {r['cont_trig_rvol']:.1f}x volume, "
                       f"{r['cont_trig_clv']:.0%} up the day's range")
        else:
            out.append(f"Pullback {trig_date}: dipped into the EMA20/EMA50 band and bounced, closing "
                       f"{r['cont_trig_clv']:.0%} up the day's range")
        if r["cont_state"] == "confirmed":
            out.append(f"Follow-through: closed above the trigger-day high {r['cont_trig_high']:.2f}")
    return out


def _iso(x) -> str | None:
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    return pd.Timestamp(x).date().isoformat()


def _plan_json(plan: dict | None) -> dict | None:
    if not plan:
        return None
    return {"entry": plan["entry"], "stop": plan["stop"], "risk_pct": plan["risk_pct"], "risk_atr": plan["risk_atr"],
            "targets": [{"price": t["price"], "pct": t["pct"], "r": t["r"], "levels": t["levels"]}
                        for t in plan["targets"]]}


def scan_session(panel: BarPanel, as_of: date, *, forming: Forming | None = None, rules: Rules = RULES,
                 pool_n: int = POOL_N, top_n: int = TOP_N, min_price: float = MIN_PRICE,
                 include: list[str] | tuple[str, ...] = (), funds: frozenset[str] | set[str] = frozenset()) -> dict:
    """Rank one session. Pure: no context lookups (see ``attach_context``), no writes.

    Pool = the ``pool_n`` most traded stocks (prior 20-session SIP dollar volume, price >= ``min_price``, not in
    ``funds``) plus ``include`` (the user's watched names: no price, fund or liquidity requirement, but they need
    the history the rules use). Percentiles are measured against the liquid stocks only."""
    watch = [t for t in dict.fromkeys(include) if t not in BENCHMARKS]
    watch_set = set(watch)
    counts = {"held": 0, "no_bar": 0, "short_history": 0, "below_min_price": 0, "corporate_action": 0,
              "fund": 0, "no_liquidity": 0}
    skipped: dict[str, str] = {}
    pre = []
    for t in panel.frames:
        counts["held"] += 1
        bench, watched = t in BENCHMARKS, t in watch_set
        if t in funds and not (bench or watched):
            counts["fund"] += 1
            continue
        h = history(panel, t, as_of, forming)
        if h is None:
            counts["no_bar"] += 1
            if watched:
                skipped[t] = f"no daily bar for {as_of}"
            continue
        if len(h) < rules.min_history + 1:
            counts["short_history"] += 1
            if watched:
                skipped[t] = f"only {len(h)} sessions of history (the rules need {rules.min_history + 1})"
            continue
        if not bench and panel.corporate_action(t, as_of):
            counts["corporate_action"] += 1
            if watched:
                skipped[t] = f"split-like price jump on {panel.corporate_action(t, as_of)}: EMAs/ATR unreliable"
            continue
        adv = None if bench else panel.adv(t, as_of)
        liquid_ok = not bench and t not in funds and adv is not None and h["close"].iat[-1] >= min_price
        if not (liquid_ok or bench or watched):
            counts["below_min_price" if adv is not None else "no_liquidity"] += 1
            continue
        pre.append((t, adv, h, liquid_ok))
    for t in watch:
        if t not in panel.frames:
            skipped[t] = "no daily bars loaded"
    if not pre:
        raise LookupError(f"no bars for {as_of}")
    liquid = sorted((p for p in pre if p[3] and p[0] not in BENCHMARKS), key=lambda p: p[1], reverse=True)[:pool_n]
    liquid_names = [p[0] for p in liquid]
    liquid_set = set(liquid_names)
    counts["outside_top"] = sum(1 for p in pre if p[3] and p[0] not in BENCHMARKS) - len(liquid_names)
    extra = [p for p in pre if p[0] in watch_set and p[0] not in liquid_set]
    bench = [p for p in pre if p[0] in BENCHMARKS]
    feats: dict = {}
    rows = []
    for t, _, h, _ in liquid + extra + bench:
        A = columns(compute_feature_arrays(h, rules))
        feats[t] = A
        rows.append(extract_arrays(A, np.array([len(A) - 1]), rules))
    order = [p[0] for p in liquid + extra + bench]
    xs_all = pd.DataFrame({k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, index=order)
    # liquidity on one feed (the cache column mixes IEX and SIP before the switch)
    xs_all["dollar_vol20"] = [np.nan if p[1] is None else p[1] for p in liquid + extra + bench]
    pool_names = liquid_names + [p[0] for p in extra]
    xs = xs_all.loc[pool_names]
    ref = xs.index.isin(liquid_set)
    spy = xs_all.loc["SPY"] if "SPY" in xs_all.index else None
    spy_ret63 = float(spy["ret63"]) if spy is not None and _f(spy["ret63"]) is not None else 0.0
    cand = rank_session(xs, spy_ret63, rules, ref)
    xs = pool_stats(xs, spy_ret63, ref)

    def card(t: str, c: pd.Series | None) -> dict:
        r = xs.loc[t]
        f = feats[t]
        fam = c["family"] if c is not None else None
        kind = c["kind"] if c is not None else None
        trig = _iso(r[f"{fam}_trig_session"]) if fam else None
        out = {
            "ticker": t, "family": fam, "kind": kind, "state": c["state"] if c is not None else None,
            "trigger_date": trig, "close": _f(r["close"]), "change_pct": _f(r["ret1"]), "atr": _f(r["atr_prev"]),
            "rvol": _f(r["rvol"]), "clv": _f(r["clv"]), "ema20": _f(r["ema20"]), "ema50": _f(r["ema50"]),
            "ema200": _f(r["ema200"]), "ret63": _f(r["ret63"]), "rs63": _f(r["rs63"]), "rs_pct": _f(r["rs_pct"]),
            "dollar_vol20": _f(r["dollar_vol20"]), "adv_rank": int(r["adv_rank"]) if _f(r["adv_rank"]) else None,
            "pool": len(liquid_names), "watched": t in watch_set, "liquid": t in liquid_set,
            "spotlight": _f(r["spotlight"]), "rvol_reliable": _rvol_reliable(f, len(f) - 1),
            "above_ema200": bool(r["close"] > r["ema200"]) if _f(r["ema200"]) else None,
        }
        if c is not None:
            out.update(score=_f(c["score"]), parts={k: _f(c[k]) for k in ("quality", "spotlight", "reward", "fresh")},
                       plan=_plan_json(r[f"{fam}_plan"]), reasons=_reasons(fam, kind, r, trig))
        return out

    top = [card(t, c) for t, c in cand.head(top_n).iterrows()]
    by_fam = {fam: [card(t, c) for t, c in cand[cand["family"] == fam].head(top_n).iterrows()] for fam in ("pivot", "cont")}
    lead = xs["rs_pct"] >= rules.cont_min_rs_pct
    setup_mask = (xs["pivot_state"].isin(["setup", "pending"])
                  | (xs["cont_state"].isin(["setup", "pending"]) & lead)) & ~xs.index.isin(cand.index)
    setting = xs[setup_mask]
    mine = setting[setting.index.isin(watch_set)]
    rest = setting[~setting.index.isin(watch_set)].sort_values("dollar_vol20", ascending=False)
    setting = pd.concat([mine, rest.head(max(0, SETTING_UP_N - len(mine)))])
    setting_up = []
    for t, r in setting.iterrows():
        c = card(t, None)
        if r["pivot_state"] in ("setup", "pending"):
            c["family"], c["state"] = "pivot", r["pivot_state"]
            c["note"] = ("reversal bar printed, waiting for a close above its high" if r["pivot_state"] == "pending"
                         else f"stretched {r['pivot_stretch_atr']:.1f} ATR under EMA20 near its 10-day low: watch for a reversal bar")
        else:
            c["family"], c["state"], c["kind"] = "cont", r["cont_state"], r["cont_kind"] or None
            c["note"] = ("trigger printed, waiting for a close above its high" if r["cont_state"] == "pending"
                         else "uptrend leader pulling into EMA20 or coiling under its 20-day high")
        setting_up.append(c)

    notes = []
    if forming is not None and forming.day == as_of:
        notes.append("Today's bar is still forming: closes, ranges and volume can change before 16:00 ET."
                     if not forming.complete else "Today's bar comes from the live stream; the nightly cache has not caught up yet.")
    if pd.Timestamp(FEED_SWITCH) <= pd.Timestamp(as_of) <= pd.Timestamp(FEED_SWITCH) + pd.Timedelta(days=31):
        notes.append("Relative volume here compares SIP volume with an IEX baseline (feed switch 2026-06-03): it reads too high.")
    return {
        "rules": rules_dict(rules), "as_of": as_of.isoformat(),
        "basis": ("forming" if not forming.complete else "stream") if forming is not None and forming.day == as_of else "completed",
        "forming": ({"at": forming.at.strftime("%H:%M"), "pace": forming.pace, "complete": forming.complete}
                    if forming is not None and forming.day == as_of else None),
        "data_through": panel.last_session.isoformat() if panel.last_session else None,
        "market": market_state(feats, xs[ref]),
        "top": top, "pivot": by_fam["pivot"], "continuation": by_fam["cont"], "setting_up": setting_up,
        "counts": {**counts, "pool": len(xs), "liquid": len(liquid_names), "watched": int(xs.index.isin(watch_set).sum()),
                   "pivot_active": int((cand["family"] == "pivot").sum()),
                   "cont_active": int((cand["family"] == "cont").sum())},
        "pool_rule": {"liquid_n": pool_n, "funds_excluded": bool(funds), "min_price": min_price,
                      "liquidity": "SIP dollar volume, mean of the prior 20 sessions"},
        "watched_skipped": skipped,
        "notes": notes,
    }


def market_state(feats: dict, xs: pd.DataFrame) -> dict:
    out: dict = {}
    for b in BENCHMARKS:
        f = feats.get(b)
        if f is None or not len(f):
            continue
        r = {k: f[k][-1] for k in ("close", "ret1", "ema20", "ema50", "ema200")}
        e50_then = f["ema50"][-11] if len(f) > 11 else np.nan
        out[b] = {"close": _f(r["close"]), "change_pct": _f(r["ret1"]), "ema20": _f(r["ema20"]),
                  "ema50": _f(r["ema50"]), "ema200": _f(r["ema200"]),
                  "above20": bool(r["close"] > r["ema20"]), "above50": bool(r["close"] > r["ema50"]),
                  "above200": bool(r["close"] > r["ema200"]), "ema50_rising": bool(r["ema50"] > e50_then)}
    spy = out.get("SPY")
    if spy:
        if spy["above50"] and spy["ema50_rising"]:
            label = "Uptrend"
        elif not spy["above50"] and not spy["above200"]:
            label = "Below 50 & 200-day"
        else:
            label = "Mixed"
        out["label"] = label
    out["breadth50"] = _f((xs["close"] > xs["ema50"]).mean()) if len(xs) else None
    out["breadth200"] = _f((xs["close"] > xs["ema200"]).mean()) if len(xs) else None
    return out


# ------------------------------------------------------------------ context (display only)
MODULE_LABELS = {"multi_ticker_swing_htf": "HTF swing", "momentum_expansion": "Momentum", "meta_ranker": "Meta"}


def session_cutoff(as_of: date, now: datetime) -> datetime:
    """Latest instant whose information belongs to ``as_of``: now during that session, else 20:00 ET that day."""
    end = datetime.combine(as_of, time(20, 0), tzinfo=ET)
    return min(end, now.astimezone(ET))


def trading_days_between(a: date, b: date, limit: int = 90) -> int | None:
    """Sessions in (a, b]; None when b is more than ``limit`` sessions away."""
    n, d = 0, a
    while d < b:
        d = next_trading_day(d)
        n += 1
        if n > limit:
            return None
    return n


def earnings_context(events: pd.DataFrame | None, tickers: list[str], as_of: date, cutoff: datetime) -> dict[str, dict]:
    """Last report known by ``cutoff`` and the next one still ahead, per ticker. ``seen_later`` marks a next
    date read from a calendar snapshot taken after ``cutoff`` (replays only)."""
    if events is None or events.empty or not tickers:
        return {}
    from signals.events.yahoo_earnings import known_at

    ev = events[events["ticker"].isin(tickers)].copy()
    if ev.empty:
        return {}
    ev["known"] = known_at(ev)
    ev["available_date"] = pd.to_datetime(ev["available_date"]).dt.date
    ev["report_date"] = pd.to_datetime(ev["report_date"]).dt.date
    cut = pd.Timestamp(cutoff).tz_convert("UTC")
    observed = pd.to_datetime(ev["observed_at"], utc=True, errors="coerce")
    out = {}
    for t, g in ev.groupby("ticker"):
        rec: dict = {}
        past = g[g["known"] <= cut]
        if not past.empty:
            p = past.loc[past["known"].idxmax()]
            rec["last"] = {"date": p["report_date"].isoformat(), "timing": p["timing"],
                           "available": p["available_date"].isoformat(), "surprise_pct": _f(p.get("surprise_pct"))}
        ahead = g[(g["known"] > cut) & (g["available_date"] > as_of)]
        if not ahead.empty:
            n = ahead.loc[ahead["available_date"].idxmin()]
            rec["next"] = {"date": n["report_date"].isoformat(), "timing": n["timing"],
                           "available": n["available_date"].isoformat(),
                           "sessions": trading_days_between(as_of, n["available_date"]),
                           "seen_later": bool(observed.loc[n.name] > cut) if pd.notna(observed.loc[n.name]) else True}
        if rec:
            out[t] = rec
    return out


def module_context(tickers: list[str], as_of: date, cutoff: datetime, root: Path | None = None) -> dict[str, list[dict]]:
    """Each swing module's latest archived run at or before ``cutoff``: rank, pick, gate; plus its last pick of
    the name over the last two sessions. Context only: these modules have no proven live edge."""
    from core.decision_state_archive import load_decision_state

    if not tickers:
        return {}
    want = set(tickers)
    start = prev_trading_day(as_of)
    cut = pd.Timestamp(cutoff).tz_convert("UTC")
    out: dict[str, list[dict]] = {}
    for module, label in MODULE_LABELS.items():
        try:
            df = load_decision_state(root, module=module, start=start.isoformat(), end=as_of.isoformat(),
                                     columns=["decision_ts", "ticker", "score", "rank", "selected", "gate_reason"])
        except Exception as exc:  # noqa: BLE001 - context must not break the scan
            logger.warning("swing watchlist: module archive %s unreadable: %s", module, exc)
            continue
        if df.empty:
            continue
        df["decision_ts"] = pd.to_datetime(df["decision_ts"], utc=True)
        df = df[df["decision_ts"] <= cut]
        if df.empty:
            continue
        latest_ts = df["decision_ts"].max()
        latest = df[df["decision_ts"] == latest_ts].copy()
        latest["pct"] = latest["score"].rank(pct=True, ascending=True)
        latest = latest.drop_duplicates("ticker", keep="last").set_index("ticker")
        picks = df[df["selected"].fillna(False).astype(bool) & df["ticker"].isin(want)]
        last_pick = picks.groupby("ticker")["decision_ts"].max()
        for t in want:
            rec = {"module": module, "label": label, "run_at": latest_ts.tz_convert(ET).strftime("%b %d %H:%M")}
            if t in latest.index:
                r = latest.loc[t]
                rec.update(rank=_f(r["rank"]), selected=bool(r["selected"]) if pd.notna(r["selected"]) else False,
                           gate=None if pd.isna(r["gate_reason"]) else str(r["gate_reason"]), score_pct=_f(r["pct"]))
            else:
                rec.update(rank=None, selected=False, gate="not scored", score_pct=None)
            if t in last_pick.index:
                rec["picked_at"] = last_pick[t].tz_convert(ET).strftime("%b %d %H:%M")
            if rec.get("selected") or rec.get("picked_at") or (rec.get("rank") or 999) <= 20:
                out.setdefault(t, []).append(rec)
    return out


def earnings_reaction(panel: BarPanel, ticker: str, available: str, as_of: date) -> dict | None:
    """Gap and session move on the first session that priced a report, from the daily cache."""
    df = panel.frames.get(ticker)
    if df is None:
        return None
    d = pd.Timestamp(available)
    if d > pd.Timestamp(as_of) or d not in df.index:
        return None
    pos = df.index.get_loc(d)
    if pos < 1:
        return None
    prev = df["close"].iat[pos - 1]
    return {"gap_pct": _f(df["open"].iat[pos] / prev - 1), "day_pct": _f(df["close"].iat[pos] / prev - 1),
            "sessions_ago": int(len(df.loc[d:pd.Timestamp(as_of)]) - 1)}


def attach_context(payload: dict, panel: BarPanel, universe: pd.DataFrame, *, events: pd.DataFrame | None,
                   now: datetime, archive_root: Path | None = None, modules: bool = True) -> dict:
    """Themes, earnings and module picks for every card in the payload (mutates and returns it)."""
    as_of = date.fromisoformat(payload["as_of"])
    cutoff = session_cutoff(as_of, now)
    cards = [c for key in ("top", "pivot", "continuation", "setting_up") for c in payload[key]]
    tickers = sorted({c["ticker"] for c in cards})
    earn = earnings_context(events, tickers, as_of, cutoff)
    mods = module_context(tickers, as_of, cutoff, archive_root) if modules else {}
    for c in cards:
        t = c["ticker"]
        c["themes"] = themes_of(universe, t)
        e = dict(earn.get(t) or {})
        if e.get("last"):
            e["last"] = {**e["last"], **(earnings_reaction(panel, t, e["last"]["available"], as_of) or {})}
        c["earnings"] = e
        c["modules"] = mods.get(t, [])
        warnings = list(c.get("warnings") or [])
        nxt = e.get("next")
        if nxt and nxt.get("sessions") is not None and nxt["sessions"] <= HORIZON_SESSIONS:
            warnings.append(f"Earnings {nxt['date']} ({nxt['timing']}): priced in {nxt['sessions']} session(s)")
        if not c.get("rvol_reliable", True):
            warnings.append("Volume baseline spans the IEX->SIP switch: relative volume reads too high")
        c["warnings"] = warnings
    payload["context_cutoff"] = cutoff.isoformat()
    return payload


# ------------------------------------------------------------------ one ticker (watch notes, look-ups)
def evaluate_ticker(panel: BarPanel, ticker: str, as_of: date, forming: Forming | None = None,
                    rules: Rules = RULES) -> dict | None:
    """Setup states and plans for one name at ``as_of``, with no pool or leadership requirement."""
    h = history(panel, ticker, as_of, forming)
    if h is None or len(h) < 30:
        return None
    A = columns(compute_feature_arrays(h, rules))
    t = len(A) - 1
    close = A["close"]
    out = {
        "ticker": ticker, "session": as_of.isoformat(), "provisional": "vol_pace" in h.columns and h["vol_pace"].iat[-1] < 1,
        "live_bar": bool(forming is not None and forming.day == as_of and "vol_pace" in h.columns),
        "close": _f(close[t]), "low": _f(A["low"][t]), "high": _f(A["high"][t]), "open": _f(A["open"][t]),
        "prev_close": _f(close[t - 1]) if t >= 1 else None, "clv": _f(A["clv"][t]),
        "prior5_pct": _f(close[t - 1] / close[t - 6] - 1) if t >= 6 else None, "change_pct": _f(A["ret1"][t]),
        "atr": _f(A["atr_prev"][t]), "rvol": _f(A["rvol"][t]), "ema20": _f(A["ema20"][t]), "ema50": _f(A["ema50"][t]),
        "ema200": _f(A["ema200"][t]), "ret63": _f(A["ret63"][t]),
        "pivot_state": A["pivot_state"][t], "cont_state": A["cont_state"][t], "cont_kind": A["cont_kind"][t] or None,
        "history_ok": len(h) > rules.min_history, "corporate_action": panel.corporate_action(ticker, as_of),
    }
    for fam in ("pivot", "cont"):
        out[f"{fam}_plan"] = _plan_json(trade_plan(A, t, fam, rules)) if out[f"{fam}_state"] in STATES_ACTIVE else None
        k = int(A[f"{fam}_tpos"][t])
        out[f"{fam}_trigger_date"] = pd.Timestamp(A.index[k]).date().isoformat() if k >= 0 else None
    return out


# ------------------------------------------------------------------ intraday headlines (watch-note alerts)
NEWS_LIVE = REPO / "signals" / "news" / "data" / "processed" / "live_catalyst_records.parquet"
NEWS_COLS = ["ticker", "timestamp", "headline", "source", "catalyst_family", "catalyst_subtype", "catalyst_score",
             "information_direction", "received_at", "scored_at"]
# Headlines that count as a catalyst for the moving alert: the classifier's specific types. Its catch-all
# "general_company_news" mixes real releases with opinion pieces and passing mentions (2026-12-18: SOFI "could be
# building a more profitable business" scored 0.51, CCL's own Q4 release 0.30), so it is shown but never counted;
# earnings come from the calendar instead (``earnings_since``).
CATALYST_SUBTYPES = frozenset({"analyst_rating_target", "commercial_deal", "approval_trial_update", "offering_language"})
OPTION_QUOTE_PAGE = r"\([A-Z.]{1,6}\d{6}[CP]\d{8}\)"   # Yahoo option quote pages picked up by Google News


def load_live_news(path: Path = NEWS_LIVE) -> pd.DataFrame | None:
    """The intraday catalyst poller's ledger (Alpaca every 60 s, Google News / Yahoo slower), or None."""
    if not Path(path).exists():
        return None
    df = pd.read_parquet(path)
    df = df[NEWS_COLS + (["summary"] if "summary" in df else [])].copy()
    df["available"] = df["received_at"].fillna(df["scored_at"])
    return df


def news_window_start(as_of: date) -> datetime:
    """Headlines count from the previous session's close, so pre-market news is in."""
    prev = prev_trading_day(as_of)
    return datetime.combine(prev, session_close_time(prev), tzinfo=ET).astimezone(timezone.utc)


def news_since(news: pd.DataFrame | None, tickers, start: datetime, cutoff: datetime,
               limit: int = 5) -> dict[str, list[dict]]:
    """Fresh headlines per ticker: published after ``start`` AND in our ledger by ``cutoff`` (no peeking at
    later arrivals). Price recaps ("X stock hits all-time high") echo the move rather than explain it, and
    option quote pages ("MU Nov 2026 627.500 call (MU261125C00627500) Stock Price, News, Quote & History") are
    not news, so both are left out. Same headline twice (several sources, Google News' " - Outlet" suffix) counts once.
    Each item says whether it is a ``catalyst`` (``CATALYST_SUBTYPES``); catalysts are listed first."""
    if news is None or news.empty:
        return {}
    start_ts, cut_ts = pd.Timestamp(start), pd.Timestamp(cutoff)
    m = (news["ticker"].isin(list(tickers)) & (news["timestamp"] > start_ts) & (news["available"] <= cut_ts)
         & news["information_direction"].ne("price_recap")
         & ~news["headline"].astype(str).str.contains(OPTION_QUOTE_PAGE, regex=True, na=False))
    out: dict[str, list[dict]] = {}
    sub = issuer_rows(news[m]).assign(catalyst=lambda d: d["catalyst_subtype"].isin(CATALYST_SUBTYPES))
    for t, g in sub.sort_values(["catalyst", "timestamp"], ascending=False).groupby("ticker", sort=False):
        seen, items = set(), []
        for r in g.itertuples(index=False):
            text = str(r.headline)
            if r.source == "google_news_rss" and " - " in text:
                text = text.rsplit(" - ", 1)[0]
            key = " ".join(text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            items.append({"time": pd.Timestamp(r.timestamp).tz_convert(ET).strftime("%Y-%m-%d %H:%M"),
                          "headline": str(r.headline), "source": str(r.source), "family": r.catalyst_family,
                          "subtype": r.catalyst_subtype, "catalyst": bool(r.catalyst), "score": _f(r.catalyst_score)})
            if len(items) >= limit:
                break
        out[str(t)] = items
    return out


def earnings_since(events: pd.DataFrame | None, tickers, start: datetime, cutoff: datetime) -> dict[str, dict]:
    """An earnings report that became public after ``start`` and by ``cutoff`` (Yahoo calendar, ``known_at``)."""
    if events is None or events.empty:
        return {}
    from signals.events.yahoo_earnings import known_at

    ev = events[events["ticker"].isin(list(tickers))].copy()
    if ev.empty:
        return {}
    ev["known"] = known_at(ev)
    hit = ev[(ev["known"] > pd.Timestamp(start)) & (ev["known"] <= pd.Timestamp(cutoff))]
    out = {}
    for t, g in hit.groupby("ticker"):
        r = g.loc[g["known"].idxmax()]
        out[str(t)] = {"date": pd.Timestamp(r["report_date"]).date().isoformat(), "timing": r.get("timing"),
                       "known": pd.Timestamp(r["known"]).tz_convert(ET).strftime("%Y-%m-%d %H:%M"),
                       "surprise_pct": _f(r.get("surprise_pct"))}
    return out


# ------------------------------------------------------------------ forward record
SCAN_LOG_DIR = REPO / "Data" / "research" / "swing_watchlist" / "scans"
LOG_LISTS = ("top", "pivot", "continuation", "setting_up")


def scan_log_frame(payload: dict, generated_at: datetime) -> pd.DataFrame:
    """One row per listed card, so the lists can be scored against later prices."""
    rows = []
    for lst in LOG_LISTS:
        for rank, c in enumerate(payload[lst], 1):
            plan = c.get("plan") or {}
            tg = plan.get("targets") or []
            rows.append({
                "as_of": payload["as_of"], "basis": payload["basis"], "rules_version": payload["rules"]["version"],
                "data_through": payload["data_through"], "generated_at": generated_at.astimezone(timezone.utc).isoformat(),
                "list": lst, "rank": rank, "ticker": c["ticker"], "family": c.get("family"), "kind": c.get("kind"),
                "state": c.get("state"), "trigger_date": c.get("trigger_date"), "score": c.get("score"),
                "close": c.get("close"), "rvol": c.get("rvol"), "adv_rank": c.get("adv_rank"),
                "liquid": c.get("liquid"), "watched": c.get("watched"),
                "pool_n": (payload.get("pool_rule") or {}).get("liquid_n"),
                "entry": plan.get("entry"), "stop": plan.get("stop"),
                "t1": tg[0]["price"] if tg else None, "t2": tg[1]["price"] if len(tg) > 1 else None,
                "market_label": (payload.get("market") or {}).get("label"),
            })
    return pd.DataFrame(rows)


def write_scan_log(payload: dict, generated_at: datetime, root: Path = SCAN_LOG_DIR) -> Path | None:
    """Immutable per-session record of a COMPLETED-bar scan; None if it exists or the basis is not final."""
    from core.decision_state_archive import write_immutable

    if payload.get("basis") != "completed":
        return None
    path = Path(root) / f"{payload['as_of']}.parquet"
    if path.exists():
        return None
    try:
        return write_immutable(scan_log_frame(payload, generated_at), path)
    except FileExistsError:
        return None
