"""Shared prices, universe and intervals for the theme study."""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]
O = R / "Data/research/theme_radar"
BARS = R / "Data/research/bars_1d_sip_adj_pit"


def _read(s):
    try:
        d = pd.read_parquet(BARS / f"{s}.parquet", columns=["timestamp", "open", "close", "volume", "vwap"])
    except (FileNotFoundError, OSError):
        return None
    d["d"] = d.timestamp.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    d["sym"] = s
    return d.drop(columns="timestamp")


def universe():
    """Each month's 1000 most-traded US stocks by the month before; dead companies included."""
    sm = pd.read_parquet(R / "Data/research/pit_universe/symbol_months.parquet")
    y = pd.read_parquet(R / "Data/research/pit_universe/symbols.parquet")
    sm = sm.merge(y[["symbol", "kind"]], on="symbol")
    sm["mo"] = pd.to_datetime(sm.month, utc=True).dt.tz_localize(None).dt.to_period("M")
    sm["dv"] = sm.volume * sm.vwap
    sm = sm[(sm.kind == "stock") & (sm.close >= 5)]
    sm["rk"] = sm.groupby("mo").dv.rank(ascending=False, method="first")
    u = sm[sm.rk <= 1000][["mo", "symbol", "rk"]].copy()
    u["mo"] = u.mo + 1
    return u


def prices(extra=()):
    f = O / "px.parquet"
    if not f.exists():
        from multiprocessing import Pool
        sy = sorted(set(universe().symbol) | set(extra) | {"SPY"})
        with Pool(4) as p:
            x = pd.concat([d for d in p.map(_read, sy, chunksize=50) if d is not None])
        x.to_parquet(f)
    x = pd.read_parquet(f)
    return {k: x.pivot_table(index="d", columns="sym", values=k) for k in ("open", "close", "volume")}


def ci(v, m, n=4000, seed=1):
    g = pd.DataFrame(dict(v=np.asarray(v, float), m=np.asarray(m))).dropna().groupby("m").v.agg(["sum", "size"]).values
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5]).round(4).tolist()
