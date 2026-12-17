"""context-block@3: causal rows (incl. a newly listed name), previous-session joins, sector-relative trend,
reused-ticker guard, identity sectors (every assigned name counts; the correlation table is refused)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals.group_state import feature_block as FB
from signals.group_state.mechanical import SECTOR_ETFS


def _bars(prices: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"open": prices, "high": prices * 1.01, "low": prices * 0.99, "close": prices,
                         "volume": 1e6}, index=dates)


def _world(n_names=40, n_days=420, seed=1, young_from=None):
    """``young_from``: the last name lists on that day index (a new listing), in XLK, priced to be liquid."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    mkt = rng.normal(0.0004, 0.01, n_days)
    etfs = {"SPY": _bars(100 * np.cumprod(1 + mkt), dates)}
    for e in SECTOR_ETFS:
        etfs[e] = _bars(50 * np.cumprod(1 + mkt + rng.normal(0, 0.004, n_days)), dates)
    bars = {f"S{i:02d}": _bars(20 * np.cumprod(1 + 1.2 * mkt + rng.normal(0, 0.015, n_days)), dates)
            for i in range(n_names)}
    young = f"S{n_names - 1:02d}" if young_from is not None else None
    if young:
        b = bars[young].iloc[young_from:].copy()
        b["volume"] = 1e8                      # the most liquid name once it may count
        bars[young] = b
    months = pd.date_range(dates[0], dates[-1], freq="MS")
    rows = []
    for m in months:
        for i in range(n_names):
            etf = "XLK" if (i < 25 or f"S{i:02d}" == young) else "XLF"
            if i == 30 and m >= months[len(months) // 2]:
                etf = "XLK"                      # one name switches sector mid-sample
            rows.append({"sec_id": f"S{i:02d}", "symbol": f"S{i:02d}", "snapshot_month": m, "sector_etf": etf,
                         "label_source": "sic"})
    return bars, etfs, pd.DataFrame(rows), dates


def test_rows_are_causal():
    bars, etfs, sectors, dates = _world()
    start, cut = dates[200], dates[330]
    full, mfull = FB.build_block(bars, etfs, sectors, None, start=str(start.date()))
    part, mpart = FB.build_block(bars, etfs, sectors, None, start=str(start.date()), end=str(cut.date()))
    key = ["sec_id", "session"]
    a = full[full["session"] <= cut].sort_values(key).reset_index(drop=True)
    b = part.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[key + FB.STOCK_FEATURES], b[key + FB.STOCK_FEATURES])
    # the sector scale is populated where the sector has >= 20 liquid members (XLK) and not otherwise
    xlk = a["ctx_sector_code"] == FB.SECTOR_CODE["XLK"]
    assert a.loc[xlk, "ctx_sec_breadth20"].notna().mean() > 0.95
    assert a.loc[~xlk, "ctx_sec_breadth20"].isna().all()


def test_a_new_listing_counts_only_from_its_60th_bar():
    """@1 kept a stock with 60 bars by the END of the data, so a cut build (fewer bars) and the full build
    disagreed on young names, inside their sector too. @2 counts bars as of each date."""
    listed = 300
    bars, etfs, sectors, dates = _world(young_from=listed)
    start, cut = dates[200], dates[330]                       # 30 bars at the cut: too young there
    full, mfull = FB.build_block(bars, etfs, sectors, None, start=str(start.date()))
    part, mpart = FB.build_block(bars, etfs, sectors, None, start=str(start.date()), end=str(cut.date()))
    key = ["sec_id", "session"]
    a = full[full["session"] <= cut].sort_values(key).reset_index(drop=True)
    b = part.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[key + FB.STOCK_FEATURES], b[key + FB.STOCK_FEATURES])
    pd.testing.assert_frame_equal(mfull[mfull["session"] <= cut].reset_index(drop=True)[FB.MARKET_FEATURES],
                                  mpart.reset_index(drop=True)[FB.MARKET_FEATURES])
    young = full[full["sec_id"] == "S39"]
    assert young["session"].min() == dates[listed + FB.MIN_BARS - 1]       # its 60th bar
    assert len(young) == len(dates) - listed - FB.MIN_BARS + 1


def test_vs_sector_trend_uses_the_month_assigned_etf():
    bars, etfs, sectors, dates = _world()
    block, _ = FB.build_block(bars, etfs, sectors, None, start=str(dates[200].date()))
    s30 = block[block["sec_id"] == "S30"].set_index("session")
    lvl = FB.build_panel(bars)["lvl"]["S30"]
    elvl = FB.build_panel(etfs)["lvl"]
    for etf in ("XLF", "XLK"):
        t = s30.index[s30["ctx_sector_code"] == FB.SECTOR_CODE[etf]][-1]
        rel = lvl / elvl[etf]
        expected = rel.loc[t] / rel.shift(20).loc[t] - 1.0
        assert np.isclose(s30.loc[t, "ctx_stk_vs_sec_slope20"], expected, rtol=1e-5)


def test_join_sees_previous_session_during_the_day():
    d1, d2 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-04")
    block = pd.DataFrame({"symbol": ["AAA", "AAA"], "session": [d1, d2]})
    for c in FB.STOCK_FEATURES:
        block[c] = np.float32([1.0, 2.0])
    block["available_at"] = FB.available_at(pd.DatetimeIndex(block["session"]))
    ny = "America/New_York"
    rows = pd.DataFrame({"ticker": ["aaa", "AAA", "AAA", "AAA"],
                         "timestamp": [pd.Timestamp("2025-03-04 10:00", tz=ny), pd.Timestamp("2025-03-04 19:59", tz=ny),
                                       pd.Timestamp("2025-03-04 20:30", tz=ny), pd.Timestamp("2025-03-14 10:00", tz=ny)]},
                        index=[7, 3, 5, 1])
    out = FB.join_stock_block(rows, block)
    assert list(out.index) == [7, 3, 5, 1]
    assert list(out["ctx_block_session"].iloc[:3]) == [d1, d1, d2]
    assert pd.isna(out["ctx_block_session"].iloc[3])          # stale beyond MAX_STALE_DAYS: not carried
    assert list(out["ctx_stk_rel_slope20"].iloc[:3]) == [1.0, 1.0, 2.0]


def test_attach_symbols_drops_a_reused_ticker_overlap():
    s = pd.Timestamp("2025-01-02")
    block = pd.DataFrame({"sec_id": ["ADT~1", "ADT", "ADT"], "session": [s, s, s + pd.Timedelta(days=1)]})
    sec = pd.DataFrame({"sec_id": ["ADT~1", "ADT"], "symbol": ["ADT", "ADT"]})
    out, n = FB.attach_symbols(block, sec)
    assert n == 2 and len(out) == 1 and out["session"].iloc[0] == s + pd.Timedelta(days=1)


def test_the_correlation_assignment_is_refused():
    """Checklist #51: @2's monthly correlation sectors emptied after the 2020 crash (margin rule). @3 takes
    identity sectors only; handing it the old table fails instead of quietly mixing the two."""
    import pytest

    bars, etfs, sectors, dates = _world()
    corr = sectors.assign(correlation=0.6, runner_up_corr=0.59)
    with pytest.raises(ValueError, match="identity sectors"):
        FB.build_block(bars, etfs, corr, None, start=str(dates[200].date()))
    with pytest.raises(ValueError, match="unknown sector"):
        FB.build_block(bars, etfs, sectors.assign(sector_etf="XYZ"), None, start=str(dates[200].date()))


def test_a_name_without_a_sector_has_no_sector_scale():
    """A shell (SIC with no sector) keeps NaN sector columns; it does not join another sector, and the
    stock scale does not depend on the sector table."""
    bars, etfs, sectors, dates = _world()
    shell = sectors.assign(sector_etf=sectors["sector_etf"].where(sectors["sec_id"] != "S05"))
    block, _ = FB.build_block(bars, etfs, shell, None, start=str(dates[200].date()))
    base, _ = FB.build_block(bars, etfs, sectors, None, start=str(dates[200].date()))
    s05 = block[block["sec_id"] == "S05"]
    sector_cols = list(FB.SECTOR_COLS.values()) + FB.VS_SECTOR_COLS + FB.ID_COLS
    assert len(s05) and s05[sector_cols].isna().all().all()
    key = ["sec_id", "session"]
    own = list(FB.STOCK_COLS.values())
    pd.testing.assert_frame_equal(block.sort_values(key).reset_index(drop=True)[key + own],
                                  base.sort_values(key).reset_index(drop=True)[key + own])
    assert "ctx_sector_margin" not in block.columns
