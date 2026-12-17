"""Exploratory weekly nominal cap and gate interaction checks. Run from repository root."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from experiment import (CONFIG, N, K, CUT, END, ROOT, load, membership, top, train, evaluate,
                        momentum_candidate_mask)
from strategies.momentum_expansion.config.momentum_config import UNIVERSE_CONFIG

RAW = Path("Data/research/bars_1m_ext_sip_adj/daily_raw")


def weekly(d, c, dates):
    meta = json.loads((RAW / "_manifest.json").read_text())
    assert meta["feed"] == "sip" and meta["adjustment"] == "raw"
    calendar = pd.to_datetime(c.index)
    ref = calendar[calendar.searchsorted(pd.to_datetime(dates).to_period("W").start_time) - 1]
    assert (ref < pd.to_datetime(dates)).all()
    raw = pd.read_parquet(RAW, columns=["symbol", "timestamp", "close"],
                          filters=[("timestamp", "in", list(ref.unique().tz_localize("America/New_York").tz_convert("UTC")))])
    raw["day"] = raw.timestamp.dt.tz_convert("America/New_York").dt.tz_localize(None)
    assert raw.timestamp.dt.tz_convert("America/New_York").dt.hour.eq(0).all()
    assert not raw.duplicated(["day", "symbol"]).any() and raw.close.gt(0).all()
    print("raw rows", len(raw), raw.day.nunique(), ref.nunique())
    assert raw.day.nunique() == ref.nunique()
    mapping = []
    for f in sorted(ROOT.glob("matrix_*.parquet")):
        a = pd.read_parquet(f, columns=["timestamp", "entity", "symbol"],
                            filters=[("timestamp", "in", list(d.timestamp.unique()))])
        mapping.append(a)
    keys = pd.concat(mapping).sort_values(["timestamp", "entity"], ignore_index=True)
    assert keys.timestamp.equals(d.timestamp) and keys.entity.equals(d.entity)
    q = pd.MultiIndex.from_arrays([ref.repeat(N), keys.symbol])
    prior = raw.set_index(["day", "symbol"]).close.reindex(q).to_numpy().reshape(-1, N)
    # Require the security life itself to have a mark on that earlier day.
    history = c.to_numpy()[c.index.get_indexer(ref.strftime("%Y-%m-%d"))[:, None],
                           c.columns.get_indexer(d.entity).reshape(-1, N)]
    prior[~np.isfinite(history)] = np.nan
    print("missing, above cap", np.isnan(prior).mean(), (prior > UNIVERSE_CONFIG["max_price"]).mean())
    return prior


if __name__ == "__main__":
    d, c = load()
    days = d.session.to_numpy()[::N]
    cal = c.index.get_indexer(days)
    ids = c.columns.get_indexer(d.entity).reshape(-1, N)
    prior = weekly(d, c, days)
    known = prior >= UNIVERSE_CONFIG["min_price"]
    cap = known & (prior <= UNIVERSE_CONFIG["max_price"])
    liq = membership(d.adv20_lag.to_numpy().reshape(-1, N), 250)
    scores = train(d, days, liq)
    gate = momentum_candidate_mask(d).to_numpy().reshape(-1, N)
    arms = {}
    for k in ["M", "P"]:
        for name, mask, control in [(k, True, k), (k+"250", liq, k), (k+"known", known, k),
                                    (k+"cap", cap, k+"known"), (k+"gate", gate, k),
                                    (k+"gate250", gate & liq, k+"gate"),
                                    (k+"knownGate", known & gate, k+"gate"),
                                    (k+"capGate", cap & gate, k+"knownGate")]:
            sc = np.where(mask, scores[k], -np.inf)
            pos = top(sc, K)
            arms[name] = (pos, np.isfinite(np.take_along_axis(sc, pos, axis=1)), control)
    for a, b in [(CONFIG["folds"]["starts"][0], CUT), (CUT, END)]:
        ix = (days >= a) & (cal + 20 < c.index.searchsorted(b))
        for k in ["M", "P"]:
            for g in ["", "Gate"]:
                pos, valid, _ = arms[k + "known" + g]
                lost = valid & np.take_along_axis(known & ~cap, pos, axis=1)
                print("cap displacements", a, k+g, lost[ix].sum(), "days", lost[ix].any(1).sum())
        evaluate(d, c, days, cal, ids, arms, d.ctx_mkt_regime_votes.to_numpy()[::N],
                 d.ctx_sector_code.to_numpy().reshape(-1, N), a, b)
