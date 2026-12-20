"""Ticker dossier for the Swing Watchlist page: one name, every source the bot has on it.

* what each module made of the name in its latest run (rank of N, score percentile, picked or the gate that
  stopped it, its picks over the last sessions), and what the bot did (orders, fills, open positions);
* the reigning options-dealer levels (daily snapshot; live intraday levels for the index ETFs);
* day-trading levels (prior day, premarket, opening range, VWAP) and swing levels (EMAs, 20/60-day and
  52-week extremes, recent swing points), merged into one ladder with distances in ATR;
* peer and market confirmation: are the name's theme peers and the indexes bouncing with it?

Everything is as of a cutoff (now during the session, else 20:00 ET of the viewed session), so a replayed
session shows only what was known then. Display only: none of these inputs is a tested edge
(research/swing_watchlist_2026-12-18/README.md; levels: research notes 2026-12-04 / 12-10).
"""
from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar import prev_trading_day
from core.swing_watchlist.scan import ET, REPO, _f

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ modules
# (archive module, label, one-line description). spy_day_trader scores SPY only.
MODULES = (
    ("meta_ranker", "Meta", "daily confluence ranker over the other modules (1-2 week holds)"),
    ("momentum_expansion", "Momentum", "momentum-expansion ranker on 4-hour bars"),
    ("multi_ticker_swing_htf", "HTF swing", "higher-timeframe swing ranker on 4-hour bars"),
    ("multi_ticker_swing_30m", "30m swing", "30-minute swing scanner (long or short)"),
    ("dealer_ranker", "Dealer Ranker", "ranks names by options-dealer positioning"),
    ("spy_day_trader", "SPY day trader", "SPY only, minute bars"),
)
MODULE_LABEL = {m: label for m, label, _ in MODULES} | {"intraday_structure": "Intraday structure"}
LOOKBACK_SESSIONS = {"multi_ticker_swing_30m": 2, "spy_day_trader": 2}   # many small runs a day: keep the window short
DEFAULT_LOOKBACK = 10
ARCHIVE_COLS = ["decision_ts", "ticker", "score", "rank", "selected", "gate_reason", "side"]
PARTIAL_RUN = 50   # fewer names than this: a partial scan (30m swing re-scans fresh bars every few minutes)

# The first gate a name failed, in plain words (codes from each runner's archive_decision_state call).
GATE_TEXT = {
    "combo_floor": "score below the module's cutoff",
    "liquidity_floor": ("the current 4-hour bar's dollar volume ranked below the floor vs the name's past 252 bars "
                        "(early in a bar, e.g. the 09:35 and 16:30 runs, the bar is only minutes old)"),
    "min_dollar_volume": "under the minimum dollar volume",
    "not_blacklisted": "on the module's blacklist",
    "top_k": "eligible, but ranked below the picks",
    "top_n": "eligible, but ranked below the picks",
    "quality_floor": "failed the entry-quality check",
    "in_universe": "outside the module's universe",
    "candidate_filter": "did not pass the candidate filter",
    "complete_features": "missing model inputs",
    "min_score": "score below the minimum",
    "has_score": "no score this run",
    "htf_rank_floor": "score below the rank floor",
    "entry_trigger": "ranked high enough, but its 1-hour entry trigger had not fired",
    "conviction": "the model's direction confidence was too low",
    "positive_ev": "expected value after costs was not positive",
    "scan_reached": "the options scan filled its slots before reaching it",
    "tradeable_screen": "no tradeable options found",
}


def _ts_of_partition(p: Path) -> pd.Timestamp | None:
    """ET decision time from ``<module>/<YYYY-MM-DD>/<HHMMSS>_<run>.parquet`` (``partition_path``)."""
    try:
        return pd.Timestamp(datetime.combine(date.fromisoformat(p.parent.name),
                                             datetime.strptime(p.name[:6], "%H%M%S").time()), tz=ET)
    except ValueError:
        return None


class ArchiveIndex:
    """Module decision records, read incrementally: each archive partition is opened once for its picks, and
    only the newest run before a cutoff is read whole (for rank of N and the score percentile)."""

    def __init__(self, root: Path | None = None, max_parts: int = 20_000) -> None:
        self.root, self.max_parts = root, max_parts
        self._picks: OrderedDict[Path, pd.DataFrame] = OrderedDict()
        self._full: OrderedDict[Path, pd.DataFrame] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _read(p: Path, picks_only: bool) -> pd.DataFrame:
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(p).schema_arrow.names)
        df = pd.read_parquet(p, columns=[c for c in ARCHIVE_COLS if c in have])
        for c in ARCHIVE_COLS:
            if c not in df.columns:
                df[c] = np.nan
        df["decision_ts"] = pd.to_datetime(df["decision_ts"], utc=True)
        df["ticker"] = df["ticker"].astype(str).str.upper()
        if picks_only:
            df = df[df["selected"].fillna(False).astype(bool)]
        return df

    def _cached(self, store: OrderedDict, p: Path, picks_only: bool, cap: int) -> pd.DataFrame:
        with self._lock:
            hit = store.get(p)
        if hit is not None:
            return hit
        df = self._read(p, picks_only)
        with self._lock:
            store[p] = df
            while len(store) > cap:
                store.popitem(last=False)
        return df

    def module(self, module: str, as_of: date, cutoff: datetime,
               ticker: str | None = None) -> tuple[pd.DataFrame | None, pd.DataFrame]:
        """(the newest run at or before ``cutoff`` that scored ``ticker`` (any run when None), read whole; every
        pick over the module's lookback window)."""
        from core.decision_state_archive import list_partitions

        start = as_of
        for _ in range(LOOKBACK_SESSIONS.get(module, DEFAULT_LOOKBACK) - 1):
            start = prev_trading_day(start)
        cut = pd.Timestamp(cutoff).tz_convert(ET)
        parts = [p for p in list_partitions(self.root, module, start.isoformat(), as_of.isoformat())
                 if (t := _ts_of_partition(p)) is not None and t <= cut]
        if not parts:
            return None, pd.DataFrame(columns=ARCHIVE_COLS)
        picks = [self._cached(self._picks, p, True, self.max_parts) for p in parts]
        picks = pd.concat([x for x in picks if len(x)], ignore_index=True) if any(len(x) for x in picks) else \
            pd.DataFrame(columns=ARCHIVE_COLS)
        latest = newest = None
        for p in reversed(parts):   # the filename time is to the second; the exact decision_ts decides
            df = self._cached(self._full, p, False, 512)
            if not len(df) or df["decision_ts"].max() > pd.Timestamp(cutoff):
                continue
            newest = df if newest is None else newest
            if ticker is None or (df["ticker"] == ticker).any():
                latest = df
                break
        latest = latest if latest is not None else newest   # ran, but never scored the name in the window
        if len(picks):
            picks = picks[picks["decision_ts"] <= pd.Timestamp(cutoff)]
        return latest, picks

    def frames(self, as_of: date, cutoff: datetime, ticker: str | None = None) -> dict[str, tuple]:
        out = {}
        for module, _, _ in MODULES:
            if module == "spy_day_trader" and ticker not in (None, "SPY"):
                continue
            try:
                out[module] = self.module(module, as_of, cutoff, ticker)
            except Exception as exc:  # noqa: BLE001 - one unreadable module must not hide the others
                logger.warning("dossier: module archive %s unreadable: %s", module, exc)
        return out


def module_board(frames: dict[str, tuple], ticker: str) -> list[dict]:
    """One row per module: its newest run's verdict on ``ticker`` and its picks of it over the lookback."""
    rows = []
    for module, label, about in MODULES:
        if module == "spy_day_trader" and ticker != "SPY":
            continue
        latest, picks = frames.get(module, (None, None))
        rec: dict = {"module": module, "label": label, "about": about,
                     "lookback_sessions": LOOKBACK_SESSIONS.get(module, DEFAULT_LOOKBACK)}
        if latest is None or not len(latest):
            rec.update(run_at=None, scored=False, status="no run on record")
            rows.append(rec)
            continue
        run = latest.drop_duplicates("ticker", keep="last").set_index("ticker")
        score = pd.to_numeric(run["score"], errors="coerce")
        partial = len(run) < PARTIAL_RUN
        rec.update(run_at=latest["decision_ts"].max().tz_convert(ET).isoformat(), n=int(len(run)), partial=partial,
                   n_picked=int(run["selected"].fillna(False).astype(bool).sum()))
        if ticker in run.index:
            r = run.loc[ticker]
            s = _f(score.loc[ticker])
            pct = (float((score.dropna() <= s).mean()) if s is not None and score.notna().any() and not partial
                   else None)
            selected = bool(r["selected"]) if pd.notna(r["selected"]) else False
            gate = None if selected or pd.isna(r["gate_reason"]) else str(r["gate_reason"])
            rec.update(scored=True, rank=_f(r["rank"]), score=s, score_pct=pct, selected=selected, gate=gate,
                       gate_text=GATE_TEXT.get(gate, gate) if gate else None,
                       side=None if pd.isna(r["side"]) else str(r["side"]))
        else:
            rec.update(scored=False, status=f"not scored in the last {rec['lookback_sessions']} sessions")
        mine = picks[picks["ticker"] == ticker] if picks is not None and len(picks) else picks
        if mine is not None and len(mine):
            rec.update(last_pick_at=mine["decision_ts"].max().tz_convert(ET).isoformat(),
                       picks_n=int(mine["decision_ts"].nunique()))
        rows.append(rec)
    return rows


# ------------------------------------------------------------------ what the bot did
def option_expiry(symbol: str) -> date | None:
    """Expiry of an OCC option symbol (``MU261218C00600000`` -> 2026-12-18); None for a stock."""
    s = str(symbol)
    if len(s) < 16 or s[-9] not in "CP" or not s[-8:].isdigit():
        return None
    try:
        return datetime.strptime(s[-15:-9], "%y%m%d").date()
    except ValueError:
        return None


def order_actions(orders: pd.DataFrame | None, ticker: str, cutoff: datetime, *, days: int = 30,
                  limit: int = 12) -> dict:
    """Recent orders on ``ticker`` (its options included) and long positions still open per the fill journal, as
    of ``cutoff``. ``orders``: ``core.decision_state_archive.decision_orders()``. A net sale (its buy predates
    the journal) and an option past its expiry are not positions."""
    if orders is None or orders.empty:
        return {"actions": [], "holdings": []}
    o = orders[orders["ticker"].astype(str).str.upper() == ticker].copy()
    if o.empty:
        return {"actions": [], "holdings": []}
    cut = pd.Timestamp(cutoff).tz_convert("UTC")
    o["at"] = pd.to_datetime(o["recorded_at"], utc=True, errors="coerce")
    o["fill_at"] = pd.to_datetime(o["first_fill_at"], utc=True, errors="coerce")
    o = o[o["at"] <= cut].sort_values("at")
    recent = o[o["at"] >= cut - pd.Timedelta(days=days)].iloc[::-1].head(limit)
    actions = [{"at": r.at.tz_convert(ET).isoformat(), "module": r.module,
                "label": MODULE_LABEL.get(r.module, r.module), "symbol": r.symbol, "side": r.side,
                "route": r.route, "reason": None if pd.isna(r.reason) else r.reason, "status": r.status,
                "qty": _f(r.ordered_qty), "filled_qty": _f(r.filled_qty), "fill_price": _f(r.avg_fill_price),
                "reject": None if pd.isna(r.reject_message) else str(r.reject_message)[:160]}
               for r in recent.itertuples()]
    filled = o[o["status"].isin(["filled", "partial"]) & (o["fill_at"] <= cut)].copy()
    holdings = []
    if len(filled):
        filled["signed"] = np.where(filled["side"].astype(str).str.lower() == "buy", 1.0, -1.0) * \
            pd.to_numeric(filled["filled_qty"], errors="coerce").fillna(0.0)
        for (module, symbol), g in filled.groupby(["module", "symbol"], sort=False):
            net = float(g["signed"].sum())
            exp = option_expiry(symbol)
            if net < 1e-9 or (exp is not None and exp < cut.tz_convert(ET).date()):
                continue
            buys = g[g["signed"] > 0]
            qty = pd.to_numeric(buys["filled_qty"], errors="coerce")
            price = pd.to_numeric(buys["avg_fill_price"], errors="coerce")
            avg = float((qty * price).sum() / qty.sum()) if len(buys) and qty.sum() > 0 else None
            holdings.append({"module": module, "label": MODULE_LABEL.get(module, module), "symbol": symbol,
                             "qty": net, "avg_entry": avg,
                             "since": buys["fill_at"].max().tz_convert(ET).isoformat() if len(buys) else None})
    return {"actions": actions, "holdings": holdings}


# ------------------------------------------------------------------ options-dealer levels
SNAPSHOT_ROOT = REPO / "Data" / "dealer_positioning" / "historical_snapshots"
DEALER_ROOT = REPO / "Data" / "dealer_positioning"
RANKINGS_DIR = DEALER_ROOT / "rankings"
LIVE_INDEX = ("SPY", "QQQ", "IWM", "SMH", "GLD", "SLV", "SPX")
SCOPE_LABEL = {"daily_week": "Weekly", "through_month": "Monthly", "two_months": "Two months"}
LEVEL_FIELDS = ("put_wall", "call_wall", "gamma_flip", "magnet", "next_magnet_above", "next_magnet_below",
                "vega_wall", "ceiling", "floor")
SNAP_COLS = ["captured_at", "fetched_at", "symbol", "scope", "scope_label", "spot", "expirations", "total_gex",
             "above_gamma_flip", *LEVEL_FIELDS]


def _snapshot_dirs(root: Path) -> list[tuple[date, Path]]:
    out = []
    for p in Path(root).glob("????????"):
        f = p / "dealer_level_summary.parquet"
        if f.exists():
            try:
                out.append((datetime.strptime(p.name, "%Y%m%d").date(), f))
            except ValueError:
                continue
    return sorted(out)


class SnapshotReader:
    """Per-name rows of the daily dealer snapshot files, cached per (file, mtime, ticker)."""

    def __init__(self, root: Path = SNAPSHOT_ROOT) -> None:
        self.root = Path(root)
        self._cache: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
        self._lock = threading.Lock()

    def rows(self, path: Path, ticker: str) -> pd.DataFrame:
        key = (path, path.stat().st_mtime, ticker)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(path).schema_arrow.names)
        df = pd.read_parquet(path, columns=[c for c in SNAP_COLS if c in have], filters=[("symbol", "==", ticker)])
        with self._lock:
            self._cache[key] = df
            while len(self._cache) > 256:
                self._cache.popitem(last=False)
        return df

    def latest(self, ticker: str, cutoff: datetime, before: datetime | None = None) -> pd.DataFrame | None:
        """The newest snapshot of ``ticker`` whose rows were all fetched by ``cutoff`` (and before ``before``)."""
        limit = pd.Timestamp(min(cutoff, before) if before else cutoff).tz_convert("UTC")
        for day, path in reversed(_snapshot_dirs(self.root)):
            if day > limit.tz_convert(ET).date():
                continue
            df = self.rows(path, ticker)
            if df.empty:
                continue
            avail = pd.concat([pd.to_datetime(df["captured_at"], utc=True, errors="coerce"),
                               pd.to_datetime(df.get("fetched_at"), utc=True, errors="coerce")]).max()
            if pd.notna(avail) and avail <= limit:
                return df.assign(_available=avail, _day=day)
            if day < limit.tz_convert(ET).date() - pd.Timedelta(days=10):
                break
        return None


def _scopes(df: pd.DataFrame, as_of: date) -> list[dict]:
    out = []
    for scope in ("daily_week", "through_month", "two_months"):
        r = df[df["scope"] == scope]
        if r.empty:
            continue
        r = r.iloc[0]
        try:
            exps = sorted(json.loads(r["expirations"])) if isinstance(r["expirations"], str) else []
        except ValueError:
            exps = []
        gex = _f(r.get("total_gex"))
        rec = {"scope": scope, "label": SCOPE_LABEL[scope], "spot": _f(r.get("spot")), "expirations": exps,
               "expired": bool(exps) and exps[-1] < as_of.isoformat(), "total_gex": gex,
               "gamma": None if gex is None else ("long" if gex > 0 else "short"),
               "above_flip": None if pd.isna(r.get("above_gamma_flip")) else bool(r.get("above_gamma_flip"))}
        rec.update({k: _f(r.get(k)) for k in LEVEL_FIELDS})
        out.append(rec)
    return out


def _snapshot_json(df: pd.DataFrame | None, as_of: date) -> dict | None:
    if df is None:
        return None
    return {"snapshot_date": df["_day"].iat[0].isoformat(),
            "available_at": pd.Timestamp(df["_available"].iat[0]).tz_convert(ET).isoformat(),
            "scopes": _scopes(df, as_of)}


def live_index_levels(ticker: str, as_of: date, cutoff: datetime, root: Path = DEALER_ROOT) -> dict | None:
    """Intraday gamma levels for the index ETFs (refreshed during the session), when stamped on ``as_of``."""
    if ticker not in LIVE_INDEX:
        return None
    path = Path(root) / ticker / "live_gamma_levels.json"
    if not path.exists():
        return None
    try:
        j = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    ts = pd.Timestamp(j.get("timestamp"))
    if pd.isna(ts) or ts > pd.Timestamp(cutoff) or ts.tz_convert(ET).date() != as_of:
        return None
    return {"at": ts.tz_convert(ET).isoformat(), "spot": _f(j.get("spot")), "total_gex": _f(j.get("total_gex")),
            **{k: _f(j.get(k)) for k in ("put_wall", "call_wall", "gamma_flip", "nearest_magnet", "next_magnet_above",
                                         "next_magnet_below", "vega_wall")}}


def dealer_ranker_view(ticker: str, cutoff: datetime, rankings_dir: Path = RANKINGS_DIR) -> dict | None:
    """Dealer Ranker's direction read for ``ticker`` from the newest dated rankings file known by ``cutoff``."""
    cut = pd.Timestamp(cutoff)
    files = sorted(Path(rankings_dir).glob("dealer_swing_rankings_2???????.parquet"), reverse=True)
    for f in files[:10]:
        try:
            day = datetime.strptime(f.stem.rsplit("_", 1)[-1], "%Y%m%d").date()
        except ValueError:
            continue
        if day > cut.tz_convert(ET).date():
            continue
        df = pd.read_parquet(f, columns=["symbol", "captured_at", "dealer_swing_rank", "dealer_direction",
                                         "dealer_change_direction"])
        cap = pd.to_datetime(df["captured_at"], utc=True, errors="coerce").max()
        if pd.isna(cap) or cap > cut:
            continue
        r = df[df["symbol"] == ticker]
        if r.empty:
            return {"date": day.isoformat(), "n": int(len(df)), "rank": None}
        r = r.iloc[0]
        return {"date": day.isoformat(), "n": int(len(df)), "rank": _f(r["dealer_swing_rank"]),
                "direction": r["dealer_direction"], "change_direction": r["dealer_change_direction"]}
    return None


def options_levels(reader: SnapshotReader, ticker: str, as_of: date, cutoff: datetime,
                   dealer_root: Path = DEALER_ROOT) -> dict:
    """The newest dealer snapshot known at ``cutoff``, and the one in force at that session's open when a later
    one (captured after the close) has replaced it."""
    open_ts = datetime.combine(as_of, time(9, 30), tzinfo=ET)
    latest = reader.latest(ticker, cutoff)
    session = reader.latest(ticker, cutoff, before=open_ts)
    out = {"latest": _snapshot_json(latest, as_of), "session": None,
           "live": live_index_levels(ticker, as_of, cutoff, dealer_root)}
    if session is not None and (latest is None or session["_day"].iat[0] != latest["_day"].iat[0]):
        out["session"] = _snapshot_json(session, as_of)
    try:
        out["ranker"] = dealer_ranker_view(ticker, cutoff, Path(dealer_root) / "rankings")
    except Exception as exc:  # noqa: BLE001 - context only
        logger.warning("dossier: dealer rankings unreadable: %s", exc)
        out["ranker"] = None
    return out


# ------------------------------------------------------------------ price levels
def minute_levels(bars: pd.DataFrame | None, day: date) -> dict | None:
    """Premarket range, 30-minute opening range and session VWAP from one name's 1-minute bars (ET clock).

    The premarket range uses bar bodies (open/close), not wicks: thin premarket prints far from the market are
    common (2026-12-16..18: ~0.3% of premarket minute bars had a wick over 2%; MU's 07:00 bar on 12-18 printed
    the prior close, 859.81, inside an 811-813.5 bar)."""
    if bars is None or bars.empty:
        return None
    m = pd.to_datetime(bars["minute"], utc=True).dt.tz_convert(ET)
    at = lambda h, mi: pd.Timestamp(datetime.combine(day, time(h, mi)), tz=ET)  # noqa: E731
    pre = bars[(m >= at(4, 0)) & (m < at(9, 30))]
    rth = bars[m >= at(9, 30)]
    orb = bars[(m >= at(9, 30)) & (m < at(10, 0))]
    out: dict = {"last_minute": m.max().isoformat()}
    if len(pre):
        body = pre[["open", "close"]]
        out.update(premarket_high=_f(body.max(axis=1).max()), premarket_low=_f(body.min(axis=1).min()))
    if len(orb):
        out.update(or_high=_f(orb["high"].max()), or_low=_f(orb["low"].min()), or_complete=bool(m.max() >= at(9, 59)))
    if len(rth) and rth["volume"].sum() > 0:
        typical = (rth["high"] + rth["low"] + rth["close"]) / 3
        out["vwap"] = _f((typical * rth["volume"]).sum() / rth["volume"].sum())
        lo, hi = rth["low"].idxmin(), rth["high"].idxmax()
        out.update(low_at=m.loc[lo].strftime("%H:%M"), high_at=m.loc[hi].strftime("%H:%M"))
    return out


def _swing_points(h: np.ndarray, l: np.ndarray, k: int = 2, window: int = 60) -> tuple[float | None, float | None]:
    """Most recent confirmed swing high / low: a bar whose high (low) is the extreme of the k bars each side."""
    n = len(h)
    hi = lo = None
    for i in range(n - 1 - k, max(k, n - window) - 1, -1):
        if hi is None and h[i] == h[i - k:i + k + 1].max():
            hi = float(h[i])
        if lo is None and l[i] == l[i - k:i + k + 1].min():
            lo = float(l[i])
        if hi is not None and lo is not None:
            break
    return hi, lo


def price_levels(hist: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Day and swing levels from daily bars (``hist``, today's forming bar last) and ``compute_features``."""
    t = len(hist) - 1
    h, l, c = (hist[k].to_numpy(float) for k in ("high", "low", "close"))
    prior_h, prior_l = h[:t], l[:t]
    day = {"open": _f(hist["open"].iat[t]), "high": _f(h[t]), "low": _f(l[t]), "close": _f(c[t])}
    if t >= 1:
        day.update(pdh=_f(h[t - 1]), pdl=_f(l[t - 1]), pdc=_f(c[t - 1]))
    f = feats.iloc[t]
    swing = {k: _f(f.get(k)) for k in ("ema20", "ema50", "ema200")}
    for n, name in ((20, "20d"), (60, "60d"), (252, "52w")):
        if t >= min(n, 20):
            swing[f"high_{name}"] = _f(prior_h[-n:].max())
            swing[f"low_{name}"] = _f(prior_l[-n:].min())
    swing["swing_high"], swing["swing_low"] = _swing_points(prior_h, prior_l)
    return {"day": day, "swing": swing, "atr": _f(f.get("atr_prev"))}


LADDER_NAMES = {
    "pdh": "Prior-day high", "pdl": "Prior-day low", "pdc": "Prior close", "premarket_high": "Premarket high",
    "premarket_low": "Premarket low", "or_high": "Opening-range high", "or_low": "Opening-range low", "vwap": "VWAP",
    "ema20": "EMA20", "ema50": "EMA50", "ema200": "EMA200", "high_20d": "20-day high", "low_20d": "20-day low",
    "high_60d": "60-day high", "low_60d": "60-day low", "high_52w": "52-week high", "low_52w": "52-week low",
    "swing_high": "Swing high", "swing_low": "Swing low", "put_wall": "Put wall", "call_wall": "Call wall",
    "gamma_flip": "Gamma flip", "magnet": "Magnet", "vega_wall": "Vega wall", "ceiling": "Ceiling", "floor": "Floor",
}
CONFLUENCE_ATR = 0.1   # another source's level within this many ATR of a level (anchored on it, never chained)
NEAR_ATR = 0.5


def level_ladder(levels: list[dict], price: float | None, atr: float | None) -> list[dict]:
    """Levels sorted high to low with distance from ``price`` in % and ATR. ``with``: levels from a different
    source within ``CONFLUENCE_ATR`` of this one. Each item: {key, name, price, source, view}."""
    raw = [dict(x) for x in levels if x.get("price") is not None and np.isfinite(x["price"]) and x["price"] > 0]
    raw.sort(key=lambda x: -x["price"])
    items: list[dict] = []
    for x in raw:   # the same price from two rules (20-day low = 60-day low): one row, both names
        x.setdefault("name", LADDER_NAMES.get(x["key"], x["key"]))
        if items and abs(items[-1]["price"] - x["price"]) < 1e-6 and items[-1]["source"] == x["source"]:
            items[-1]["name"] += " \u00b7 " + x["name"]
            items[-1]["keys"].append(x["key"])
            continue
        items.append({**x, "keys": [x["key"]]})
    for x in items:
        if price:
            x["dist_pct"] = x["price"] / price - 1
        if price and atr:
            x["dist_atr"] = (x["price"] - price) / atr
            x["near"] = abs(x["dist_atr"]) <= NEAR_ATR
            x["with"] = [y["name"] for y in items if y is not x and y["source"] != x["source"]
                         and abs(y["price"] - x["price"]) <= CONFLUENCE_ATR * atr]
    return items


def ladder_inputs(levels: dict, minute: dict | None, options: dict) -> list[dict]:
    """Ladder items for the day view (prior day, premarket, opening range, VWAP, weekly options levels) and the
    swing view (EMAs, extremes, swing points, monthly / two-month options levels)."""
    out = []
    for k in ("pdh", "pdl", "pdc"):
        out.append({"key": k, "price": levels["day"].get(k), "source": "daily", "view": "day"})
    for k in ("premarket_high", "premarket_low", "or_high", "or_low", "vwap"):
        out.append({"key": k, "price": (minute or {}).get(k), "source": "intraday", "view": "day"})
    for k, v in levels["swing"].items():
        out.append({"key": k, "price": v, "source": "daily", "view": "swing"})
    live = options.get("live")
    if live:
        for k in ("put_wall", "call_wall", "gamma_flip", "vega_wall"):
            out.append({"key": k, "price": live.get(k), "source": "options", "view": "day",
                        "name": f"{LADDER_NAMES[k]} (live)"})
    # day view: the weekly scope in force at the open; swing view: the monthly scopes of the newest snapshot
    for view, which in (("day", options.get("session") or options.get("latest")), ("swing", options.get("latest"))):
        for sc in (which or {}).get("scopes", []):
            if sc["expired"] or (view == "day") != (sc["scope"] == "daily_week"):
                continue
            for k in ("put_wall", "call_wall", "gamma_flip", "magnet"):
                out.append({"key": k, "price": sc.get(k), "source": "options", "view": view,
                            "name": f"{LADDER_NAMES[k]} ({sc['label'].lower()})"})
    seen, uniq = set(), []
    for x in out:   # the same options level in two scopes: keep the shorter scope's
        sig = (x["view"], x["source"], x["key"], x["price"])
        if x["price"] is None or sig in seen:
            continue
        seen.add(sig)
        uniq.append(x)
    return uniq


# ------------------------------------------------------------------ peers and market
def theme_peers(universe: pd.DataFrame, ticker: str, candidates: set[str], max_peers: int = 25) -> tuple[list[str], list[str]]:
    """(themes, peers): names whose primary theme is one of ``ticker``'s themes, among ``candidates``, most
    traded first."""
    if universe is None or ticker not in universe.index:
        return [], []
    row = universe.loc[ticker]
    themes = [v for c in ("theme_1", "theme_2", "theme_3") if isinstance(v := row.get(c), str) and v]
    themes = list(dict.fromkeys(themes))
    if not themes:
        return [], []
    pool = universe[universe["theme_1"].isin(themes) & universe.index.isin(candidates) & (universe.index != ticker)]
    if "avg_dollar_volume_20d" in pool.columns:
        pool = pool.sort_values("avg_dollar_volume_20d", ascending=False)
    return themes, list(pool.index[:max_peers])


def bar_state(o: float, h: float, l: float, c: float, prev: float | None) -> dict | None:
    if not all(np.isfinite(x) for x in (o, h, l, c)) or l <= 0:
        return None
    return {"change_pct": c / prev - 1 if prev else None, "clv": (c - l) / (h - l) if h > l else 0.5,
            "off_low_pct": c / l - 1, "from_open_pct": c / o - 1 if o else None}


def confirmation(states: dict[str, dict | None], peers: list[str], indexes: tuple[str, ...] = ("SPY", "QQQ", "IWM")) -> dict:
    """How many theme peers sit in the top half of today's range, their median move off the low, and the index
    states. Display only: not a tested signal."""
    rows = {t: states[t] for t in peers if states.get(t)}
    out: dict = {"n": len(rows), "peers": [{"ticker": t, **s} for t, s in rows.items()],
                 "index": {t: states[t] for t in indexes if states.get(t)}}
    if rows:
        clv = np.array([s["clv"] for s in rows.values()])
        chg = np.array([s["change_pct"] for s in rows.values() if s["change_pct"] is not None])
        out.update(upper_half=int((clv >= 0.5).sum()), median_off_low=float(np.median([s["off_low_pct"] for s in rows.values()])),
                   median_clv=float(np.median(clv)), up=int((chg > 0).sum()) if len(chg) else None,
                   median_change=float(np.median(chg)) if len(chg) else None)
    return out
