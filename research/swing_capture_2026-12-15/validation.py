"""Exploratory alert diagnostics on 2017-25 only. No model, broker or file writes."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH = Path(__file__).resolve().parents[1]


def load_study(name, path):
    spec = importlib.util.spec_from_file_location(name, RESEARCH / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load_study("history", "group_state_2026-11-30/03_historical_test.py")
stats = load_study("stats", "fundamentals_2026-12-01/fstats.py")
END = "2025-12-31"
HOLD = 10


def setups(close, high, volume, benchmark, peer):
    """Prices known after t's close. All rolling references below exclude t."""
    prior_high = high.shift().rolling(20).max()
    rebound = (close.shift() <= .90 * prior_high) & (close > high.shift())
    breakout = (close > prior_high) & (volume >= 2 * volume.shift().rolling(20).mean())
    ret = close.pct_change(10, fill_method=None)
    rotation = (ret >= .05) & (peer > 0) & (benchmark < 0)
    return {"rebound": rebound, "breakout": breakout, "rotation": rotation}


def compare(data, name):
    # The baseline holds other eligible stocks of similar realized volatility
    # on the identical dates. No matching on realized outcomes.
    cols = ["net", "hit", "loss", "pop20"]
    key = ["date", "vol_bin"]
    controls = data.loc[~data[name]].groupby(key)[cols].mean()
    events = data.loc[data[name]].join(controls, on=key, rsuffix="_ref")
    print(name, "alerts", len(events), "censored", events.net.isna().sum(),
          "missing control", events.net_ref.isna().sum())
    valid = events.dropna(subset=["net", "net_ref"]).set_index("date")
    print("unique names", valid.ticker.nunique(), "dates", valid.index.nunique())
    for col in cols:
        diff = valid[col] - valid[col + "_ref"]
        out = stats.block_stats(100 * diff, "10d")
        years = diff.groupby(diff.index.year).mean()
        print(col, "signal/control %", round(100 * valid[col].mean(), 3),
              round(100 * valid[col + "_ref"].mean(), 3), "positive years", int((years > 0).sum()),
              {k: round(out[k], 3) for k in ("mean", "lo", "hi", "mde")})
        if col == "net":
            print("annual spreads pp", (100 * years).round(2).to_dict())


def main():
    bars, spy = H.load_all()
    sessions = spy.loc[:END].index
    months = pd.date_range("2017-01-01", END, freq="MS")
    liquid = H.monthly_liquid(bars, sessions, months)
    stocks = {m: names[:250] for m, names in liquid.items()}
    assert len(stocks) == len(months) and all(len(x) == 250 for x in stocks.values())
    ids = sorted(set().union(*stocks.values()))
    bars = {t: bars[t].loc[:END] for t in ids}
    print("liquid panel", len(sessions), len(ids), flush=True)
    sector = pd.read_parquet(H.SECTORS).set_index(["snapshot_month", "sec_id"]).sector_etf
    assert sector.index.is_unique
    etfs = pd.DataFrame({t: H.S.load_bars(H.BARS / f"{t}.parquet").close
                         for t in sector.dropna().unique()}).reindex(sessions)
    sector_ret = etfs.pct_change(10, fill_method=None)
    market_ret = spy.close.reindex(sessions).pct_change(10, fill_method=None)
    frame = {col: pd.DataFrame({t: d[col] for t, d in bars.items()}).reindex(sessions)
             for col in ("close", "open", "high", "volume")}
    c = frame["close"]
    # Use the existing action guard and flag incomplete history. Censor any
    # missing future bar instead of silently treating a delisting as flat.
    safe = pd.DataFrame({t: H.S.guarded_returns(d) for t, d in bars.items()}).reindex(sessions)
    vol = safe.rolling(20).std()
    entry = frame["open"].shift(-1)
    path_ok = safe.rolling(HOLD).count().shift(-HOLD).eq(HOLD) & (entry > 0)
    net = (c.shift(-HOLD) / entry - 1 - .002).where(path_ok)
    peak = (c.rolling(HOLD).max().shift(-HOLD) / entry - 1).where(path_ok)
    first = pd.DataFrame(0, index=sessions, columns=ids, dtype="int8")
    for day in range(1, HOLD + 1):
        r = c.shift(-day) / entry - 1
        first = first.mask((first == 0) & (r >= .10), 1).mask((first == 0) & (r <= -.05), -1)
    panels = []
    for m, tickers in stocks.items():
        dates = sessions[:-HOLD]
        dates = dates[(dates >= m) & (dates < m + pd.offsets.MonthBegin())]
        groups = sector.loc[m].reindex(tickers)
        peer = sector_ret.reindex(index=dates, columns=groups.to_list())
        peer.columns = tickers
        # Keep enough pre-month history for each rolling feature.
        window = sessions[sessions < m][-21:].append(dates)
        alerts = setups(*(frame[k].loc[window, tickers] for k in ("close", "high", "volume")),
                        market_ret.reindex(window).to_numpy()[:, None], peer.reindex(window))
        valid = vol.loc[dates, tickers].notna() & peer.notna()
        fields = dict(alerts, net=net, hit=(first == 1).where(path_ok),
                      loss=(first == -1).where(path_ok), pop20=(peak >= .20).where(path_ok),
                      vol_bin=np.ceil(5 * vol.loc[dates, tickers].where(valid).rank(axis=1, pct=True)))
        panel = pd.DataFrame({k: v.loc[dates, tickers].to_numpy().ravel() for k, v in fields.items()})
        panel["ticker"] = np.tile(tickers, len(dates))
        panel["date"] = dates.repeat(len(tickers))
        panels.append(panel)
    data = pd.concat(panels, ignore_index=True)
    print("rows", len(data), "incomplete inputs", data.vol_bin.isna().sum())
    data = data.dropna(subset=["vol_bin"])
    print("dates", data.date.min(), data.date.max(), "censored paths", data.net.isna().sum())
    for name in alerts:
        compare(data, name)


if __name__ == "__main__":
    main()
