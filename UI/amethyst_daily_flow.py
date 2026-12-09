"""Daily open-interest-confirmed option flow for Amethyst's swing view (read-only).

Reads the table built by signals/options_flow/daily_flow.py and rebuilds it in the background when the
nightly per-contract archive has a newer night than the table. See that module for what each number
means; in short, volume is known the evening of the flow date, opened positions the next evening, and
neither carries a buyer/seller side.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from signals.options_flow import daily_flow as flow
from signals.options_flow import dividends as divs

logger = logging.getLogger(__name__)
SCANNER_MIN_VOLUME = 2_000  # contracts on the flow date; keeps the scanner to names with real activity
SCANNER_MIN_OPENED = 500  # opened positions; a P/C ratio on a handful of contracts is noise
MIN_NAMES_FOR_OPENING_DATE = 100
OVERVIEW_NIGHTS = 5  # nights of unusual contracts the Options Flow page can switch between
OVERVIEW_CONTRACTS_PER_NIGHT = 400  # largest by premium
REPEAT_NIGHTS = 10  # a contract's repeat count looks back this many archive nights
BIG_PREMIUM = 1_000_000.0
SORTS = {"vol_z": ("volume_z", False), "opened": ("total_oi_added", False), "calls": ("pcr_open", True),
         "puts": ("pcr_open", False), "symbol": ("symbol", True)}


def _clean(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    return [{k: _clean(v) for k, v in row.items()} for row in frame[columns].to_dict(orient="records")]


def _opening_dates(daily: pd.DataFrame) -> pd.Index:
    """Flow dates whose opened positions are known (the next night is in) for enough names to rank."""
    coverage = daily.groupby("flow_date")["pcr_open"].apply(lambda s: int(s.notna().sum()))
    return coverage[coverage >= MIN_NAMES_FOR_OPENING_DATE].index


class NextReports:
    """Next earnings report on or after a date, from the Yahoo bulk calendar (signals/events/yahoo_earnings.py).

    Display context only: it reads today's calendar, so for an old night a date that moved since is shown
    where it is now, not where it was then.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._mtime: float | None = None
        self._dates: dict[str, np.ndarray] = {}

    def _refresh(self) -> None:
        from signals.events import yahoo_earnings

        path = self.path or yahoo_earnings.EVENTS_PATH
        try:
            mtime = path.stat().st_mtime
        except OSError:
            self._mtime, self._dates = None, {}
            return
        if mtime == self._mtime:
            return
        events = yahoo_earnings.load_yahoo_earnings(path)[["ticker", "report_date"]].dropna()
        days = pd.to_datetime(events["report_date"]).to_numpy().astype("datetime64[D]")
        self._dates = {str(t): np.unique(days[idx]) for t, idx in events.groupby("ticker").indices.items()}
        self._mtime = mtime

    def lookup(self, symbols: pd.Series, days: pd.Series) -> pd.Series:
        """Next report date (ISO string) on or after each row's day; None where the calendar has none."""
        self._refresh()
        out = []
        for symbol, day in zip(symbols, days):
            dates = self._dates.get(str(symbol))
            if dates is None:
                dates = self._dates.get(str(symbol).replace(".", "-").replace("/", "-"))
            if dates is None:
                out.append(None)
                continue
            i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(day).date(), "D")))
            out.append(str(dates[i]) if i < len(dates) else None)
        return pd.Series(out, index=symbols.index, dtype=object)


class ExDividends:
    """Dividend with its ex-date on the next session after a date, from the Alpaca cash-dividend cache
    (signals/options_flow/dividends.py). Empty, not an error, when the cache is missing."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or divs.PATH
        self._mtime: float | None = None
        self._frame: pd.DataFrame | None = None

    def lookup(self, symbols: pd.Series, days: pd.Series) -> pd.Series:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._mtime, self._frame = None, None
        else:
            if mtime != self._mtime:
                self._frame, self._mtime = pd.read_parquet(self.path), mtime
        return divs.ex_dividend_next_session(self._frame, symbols, days.map(_clean))


def _days_until(report: pd.Series, day: date) -> pd.Series:
    when = pd.to_datetime(report, errors="coerce")
    return (when - pd.Timestamp(day)).dt.days


class DailyFlowView:
    def __init__(self, out_dir: Path = flow.OUT_DIR, source: Path = flow.SOURCE, auto_build: bool = True,
                 reports: NextReports | None = None, dividends: ExDividends | None = None) -> None:
        self.out_dir, self.source, self.auto_build = Path(out_dir), Path(source), auto_build
        self._lock = threading.Lock()
        self._cache: tuple[float, pd.DataFrame, pd.DataFrame] | None = None
        self._reports = reports or NextReports()
        self._dividends = dividends or ExDividends()
        self._building = False
        self._build_error: str | None = None

    def _maybe_rebuild(self, built_through: date | None) -> None:
        if not self.auto_build or self._building:
            return
        nights = flow.archive_nights(self.source)
        if not nights or (built_through is not None and nights[-1] <= built_through):
            return
        self._building = True

        def run() -> None:
            try:
                flow.build(self.source, self.out_dir)
                self._build_error = None
            except Exception as exc:  # keep serving the previous table
                self._build_error = f"{type(exc).__name__}: {exc}"
                logger.exception("daily option flow rebuild failed")
            finally:
                self._building = False

        threading.Thread(target=run, daemon=True, name="amethyst-daily-flow-build").start()

    def _load(self) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        path = self.out_dir / flow.DAILY_FILE
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        with self._lock:
            if self._cache is None or self._cache[0] != mtime:
                daily = pd.read_parquet(path)
                unusual = pd.read_parquet(self.out_dir / flow.UNUSUAL_FILE)
                daily["total_oi_added"] = daily["call_oi_added"] + daily["put_oi_added"]
                self._cache = (mtime, daily, unusual)
            return self._cache[1], self._cache[2]

    def query(self, *, symbol: str, scope: str = "symbol", sort: str = "vol_z") -> dict[str, Any]:
        loaded = self._load()
        built_through = max(loaded[0]["flow_date"]) if loaded else None
        self._maybe_rebuild(built_through)
        out: dict[str, Any] = {"source": "daily", "symbol": symbol, "scope": scope, "version": flow.FEATURE_VERSION,
                               "status": {"built_through": _clean(built_through), "rebuilding": self._building,
                                          "error": self._build_error},
                               "rows": [], "unusual": [], "markers": [], "scanner": [], "summary": None}
        if loaded is None:
            return out
        daily, unusual = loaded
        opening_dates = _opening_dates(daily)
        out["status"]["opening_through"] = _clean(max(opening_dates)) if len(opening_dates) else None
        if scope == "all":
            return {**out, **self._scanner(daily, unusual, opening_dates, sort)}

        rows = daily[daily["symbol"] == symbol].sort_values("flow_date", ascending=False)
        if rows.empty:
            return out
        cols = ["flow_date", "call_volume", "put_volume", "pcr_volume", "call_oi_added", "put_oi_added", "pcr_open",
                "opening_share", "volume_z", "pcr_open_z", "call_premium", "put_premium", "lottery_share",
                "available_at", "opening_available_at"]
        out["rows"] = _records(rows.head(40), cols)
        opened = rows[rows["pcr_open"].notna()]
        out["summary"] = {"latest": _records(rows.head(1), cols)[0],
                          "latest_opening": _records(opened.head(1), cols)[0] if len(opened) else None}
        recent = sorted(rows["flow_date"].unique())[-10:]
        u = unusual[(unusual["symbol"] == symbol) & unusual["flow_date"].isin(recent)]
        u = u.sort_values(["confirmed", "premium"], ascending=[False, False]).head(15)
        out["unusual"] = _records(u, ["flow_date", "expiration", "strike", "option_type", "dte", "volume",
                                      "open_interest", "d_oi", "confirmed", "premium", "moneyness"])
        spikes = rows[(rows["volume_z"] >= 2.0)]
        out["markers"] = _records(spikes, ["flow_date", "volume_z", "pcr_open", "call_oi_added", "put_oi_added",
                                           "pcr_volume"])
        return out

    @staticmethod
    def _scanner(daily: pd.DataFrame, unusual: pd.DataFrame, opening_dates, sort: str) -> dict[str, Any]:
        if not len(opening_dates):
            return {"scanner": []}
        day = max(opening_dates)
        rows = daily[(daily["flow_date"] == day) & (daily["total_volume"] >= SCANNER_MIN_VOLUME)
                     & daily["pcr_open"].notna() & (daily["total_oi_added"] >= SCANNER_MIN_OPENED)].copy()
        latest_day = max(daily["flow_date"])
        latest = daily[daily["flow_date"] == latest_day].set_index("symbol")["volume_z"]
        rows["latest_volume_z"] = rows["symbol"].map(latest)
        top = (unusual[(unusual["flow_date"] == day) & unusual["confirmed"]]
               .sort_values("premium", ascending=False).drop_duplicates("symbol").set_index("symbol"))
        rows["top_contract"] = rows["symbol"].map(
            lambda s: None if s not in top.index else
            f"{top.at[s, 'expiration'][5:]} {top.at[s, 'strike']:g}{top.at[s, 'option_type']} "
            f"+{int(top.at[s, 'd_oi']):,} OI (${top.at[s, 'premium'] / 1e6:.1f}M)")
        column, ascending = SORTS.get(sort, SORTS["vol_z"])
        rows = rows.sort_values(column, ascending=ascending, na_position="last").head(100)
        cols = ["symbol", "call_oi_added", "put_oi_added", "pcr_open", "opening_share", "total_volume", "volume_z",
                "latest_volume_z", "top_contract"]
        return {"scanner": _records(rows, cols), "scanner_date": day.isoformat(), "latest_date": latest_day.isoformat()}

    def overview(self) -> dict[str, Any]:
        """Every name for the Options Flow page: the latest night's activity, the latest opened positions and the
        unusual contracts of the last few nights, with earnings context. Read-only; same table as the swing view."""
        loaded = self._load()
        built_through = max(loaded[0]["flow_date"]) if loaded else None
        self._maybe_rebuild(built_through)
        out: dict[str, Any] = {
            "source": "daily", "version": flow.FEATURE_VERSION,
            "status": {"built_through": _clean(built_through), "opening_through": None, "rebuilding": self._building,
                       "error": self._build_error},
            "rules": {"min_volume": SCANNER_MIN_VOLUME, "unusual_min_volume": flow.UNUSUAL_MIN_VOLUME,
                      "unusual_volume_to_oi": flow.UNUSUAL_VOLUME_TO_OI, "confirm_share": flow.CONFIRM_SHARE,
                      "lottery_dte": flow.SHORT_DTE, "lottery_delta": flow.LOTTERY_DELTA, "big_premium": BIG_PREMIUM,
                      "repeat_nights": REPEAT_NIGHTS, "z_window": flow.Z_WINDOW},
            "names_date": None, "opened_date": None, "nights": [], "names": [], "opened": [], "contracts": [],
        }
        if loaded is None:
            return out
        daily, unusual = loaded
        nights = sorted(daily["flow_date"].unique())
        latest = nights[-1]
        opening_dates = _opening_dates(daily)
        opened_day = max(opening_dates) if len(opening_dates) else None
        out["status"]["opening_through"] = _clean(opened_day)
        out["status"]["names_on_night"] = int((daily["flow_date"] == latest).sum())
        out["status"]["names_in_archive"] = int(daily["symbol"].nunique())
        recent = unusual[unusual["flow_date"].isin(nights[-REPEAT_NIGHTS:])].sort_values("flow_date")
        recent = recent.assign(repeat=recent.groupby(flow.KEY).cumcount() + 1)

        def top_contract(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
            top = frame.sort_values("premium", ascending=False).drop_duplicates("symbol").set_index("symbol")
            labels = top["expiration"].str[5:] + " " + top["strike"].map(lambda k: f"{k:g}") + top["option_type"]
            return labels, top["premium"]

        names = daily[(daily["flow_date"] == latest) & (daily["total_volume"] >= SCANNER_MIN_VOLUME)].copy()
        night = recent[recent["flow_date"] == latest]
        names["total_premium"] = names["call_premium"] + names["put_premium"]
        names["call_share"] = names["call_premium"] / names["total_premium"].where(names["total_premium"] > 0)
        names["unusual"] = names["symbol"].map(night.groupby("symbol").size()).fillna(0).astype(int)
        names["unusual_premium"] = names["symbol"].map(night.groupby("symbol")["premium"].sum()).fillna(0.0)
        labels, premiums = top_contract(night)
        names["top_contract"], names["top_premium"] = names["symbol"].map(labels), names["symbol"].map(premiums)
        names["next_er"] = self._reports.lookup(names["symbol"], names["flow_date"])
        names["er_days"] = _days_until(names["next_er"], latest)
        names["ex_div_next"] = self._dividends.lookup(names["symbol"], names["flow_date"])
        out["names_date"] = _clean(latest)
        out["names"] = _records(names, [
            "symbol", "spot", "total_volume", "volume_z", "total_premium", "call_share", "pcr_volume", "pcr_volume_z",
            "delta_dollars", "delta_dollars_z", "lottery_share", "total_oi", "unusual", "unusual_premium",
            "top_contract", "top_premium", "next_er", "er_days", "ex_div_next", "available_at"])

        if opened_day is not None:
            opened = daily[(daily["flow_date"] == opened_day) & daily["pcr_open"].notna()
                           & (daily["total_volume"] >= SCANNER_MIN_VOLUME)].copy()
            opened["net_oi"] = opened["call_oi_net"] + opened["put_oi_net"]
            opened["oi_growth"] = opened["net_oi"] / opened["total_oi"].where(opened["total_oi"] > 0)
            confirmed = recent[(recent["flow_date"] == opened_day) & recent["confirmed"]]
            opened["confirmed_unusual"] = opened["symbol"].map(confirmed.groupby("symbol").size()).fillna(0).astype(int)
            labels, premiums = top_contract(confirmed)
            opened["top_contract"], opened["top_premium"] = opened["symbol"].map(labels), opened["symbol"].map(premiums)
            opened["next_er"] = self._reports.lookup(opened["symbol"], opened["flow_date"])
            opened["er_days"] = _days_until(opened["next_er"], opened_day)
            opened["ex_div_next"] = self._dividends.lookup(opened["symbol"], opened["flow_date"])
            out["opened_date"] = _clean(opened_day)
            out["opened"] = _records(opened, [
                "symbol", "spot", "call_oi_added", "put_oi_added", "call_oi_net", "put_oi_net", "net_oi", "oi_growth",
                "pcr_open", "pcr_open_z", "opening_share", "total_volume", "total_oi", "confirmed_unusual",
                "top_contract", "top_premium", "next_er", "er_days", "ex_div_next", "opening_available_at"])

        shown = nights[-OVERVIEW_NIGHTS:]
        contracts = recent[recent["flow_date"].isin(shown)].sort_values("premium", ascending=False)
        contracts = contracts.groupby("flow_date", sort=False).head(OVERVIEW_CONTRACTS_PER_NIGHT).copy()
        # Opened or not is known only once the next session's night is in, and never for a contract that
        # expired on its flow date (it is gone from the next night).
        contracts["confirmed"] = contracts["confirmed"].astype(object).where(contracts["d_oi"].notna(), None)
        contracts["delta_dollars"] = contracts["volume"] * contracts["delta"].abs() * 100.0 * contracts["spot"]
        contracts["vol_oi"] = contracts["volume"] / contracts["open_interest"].fillna(0.0).clip(lower=1.0)
        contracts["lottery"] = (contracts["dte"] <= flow.SHORT_DTE) & (contracts["delta"].abs() <= flow.LOTTERY_DELTA)
        contracts["next_er"] = self._reports.lookup(contracts["symbol"], contracts["flow_date"])
        contracts["er_before_expiry"] = contracts["next_er"].notna() & (
            contracts["next_er"].fillna("9999-12-31") <= contracts["expiration"])
        contracts["ex_div_next"] = self._dividends.lookup(contracts["symbol"], contracts["flow_date"])
        contracts["dividend_play"] = divs.dividend_play(contracts["option_type"], contracts["strike"], contracts["spot"],
                                                        contracts["mark"], contracts["ex_div_next"])
        out["nights"] = [_clean(n) for n in shown]
        out["contracts"] = _records(contracts, [
            "flow_date", "symbol", "expiration", "dte", "strike", "option_type", "delta", "mark", "volume",
            "open_interest", "vol_oi", "d_oi", "confirmed", "premium", "delta_dollars", "moneyness", "spot",
            "repeat", "lottery", "next_er", "er_before_expiry", "ex_div_next", "dividend_play"])
        return out
