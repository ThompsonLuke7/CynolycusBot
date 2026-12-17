"""Read-only daily mechanism tests. Run from repo root with PYTHONPATH=. See PROTOCOL.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from strategies.model_training.retrain.common import shuffle_within, walk_forward_folds
from strategies.model_training.retrain.momentum_htf import CONFIG
from strategies.momentum_expansion.inference.candidate_filter import momentum_candidate_mask

ROOT = Path(CONFIG["source"])
END = CONFIG["folds"]["end"]
CUT = CONFIG["selection_end"]
N, K = 1500, 10
FEATURES = ("rs_spy_5 rs_spy_20 weekly_ret_4 daily_atr_pct range_pos_20 dist_to_52w_high_atr "
            "h_vol_tod h_range_pos h_ret_open_atr atr_expand_14_60 daily_rsi_14 beta_spy_60").split()
EXTRA = ("entity timestamp features_asof session entry_session entry_px exit_session_20 fret_20 "
         "spy_fret_20 fret_10 y_PIV y_L2_20 adv20_lag ctx_mkt_regime_votes ctx_sector_code "
         "ctx_stk_above_sma20 low_price_flag xsec_near_high_rank xsec_ret_20_rank dollar_vol_pctile_252").split()


def load():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["version"] == CONFIG["matrix_version"] and manifest["sealed_from"] == END
    parts = []
    for f in sorted(ROOT.glob("matrix_*.parquet")):
        x = pd.read_parquet(f, columns=FEATURES + EXTRA)
        et = x.timestamp.dt.tz_convert("America/New_York")
        x = x.loc[et.dt.hour.eq(16)].copy()
        assert (x.features_asof <= x.timestamp).all() and (x.session < END).all()
        assert (x.timestamp.dt.strftime("%Y-%m-%d") == x.session).all()
        assert x.entry_session.dropna().gt(x.loc[x.entry_session.notna(), "session"]).all()
        assert not x.duplicated(["session", "entity"]).any()
        assert x.groupby("timestamp").size().eq(N).all()
        parts.append(x.drop(columns=["features_asof", "entry_session"]))
    d = pd.concat(parts, ignore_index=True).sort_values(["timestamp", "entity"], ignore_index=True)
    c = pd.read_parquet(ROOT / "closes.parquet", filters=[("session", "<", END)])
    assert c.close.dropna().gt(0).all()
    c = c.pivot(index="session", columns="entity", values="close").sort_index()
    assert d.entity.isin(c.columns).all() and d.session.isin(c.index).all()
    print("coverage", len(d), d.entity.nunique(), d.session.min(), d.session.max(),
          manifest["created_utc"], flush=True)
    print("null fractions", d.isna().mean().round(5).to_dict(), flush=True)
    return d, c


def rank(a):
    """Midrank in [0,1], ties averaged, missing feature receives the neutral midpoint."""
    r = rankdata(a, axis=1, nan_policy="omit")
    return np.nan_to_num((r - .5) / np.maximum(1, np.isfinite(a).sum(1, keepdims=True)), nan=.5).astype('f')


def top(a, k):
    # Stable entity order breaks ties. Missing candidate scores can never take an idle slot.
    return np.argsort(-np.where(np.isfinite(a), a, -np.inf), axis=1, kind="stable")[:, :k]


def membership(a, k):
    m = np.zeros_like(a, dtype=bool)
    np.put_along_axis(m, top(a, k), True, axis=1)
    return m & np.isfinite(a)


def train(d, days, liquid):
    # All model inputs have already been observed at the decision close.
    X = np.column_stack([np.ones(len(d), dtype='f')] +
                        [(rank(d[f].to_numpy().reshape(-1, N)) - .5).ravel() for f in FEATURES])
    scores = {}
    for label, key in [("y_L2_20", "M"), ("y_PIV", "P")]:
        y = d[label].to_numpy(dtype=float)
        good = np.isfinite(y)
        assert set(y[good]) == {0., 1.}
        twin = y.copy()
        twin[good] = shuffle_within(y[good], np.repeat(days, N)[good], 42)
        for suffix in ["", "twin", "narrow"]:
            scores[key + suffix] = np.full(len(d), np.nan, dtype='f')
        for fold in walk_forward_folds(d.timestamp.iloc[::N], days, **CONFIG["folds"]):
            tr, te = np.repeat(fold.train, N) & good, np.repeat(fold.test, N)
            assert d.exit_session_20[tr].dropna().max() < days[fold.test][0]
            print(label, days[fold.test][0], "n/rate", tr.sum(), round(y[tr].mean(), 4),
                  "liquid", round(y[tr & liquid.ravel()].mean(), 4), flush=True)
            for suffix, mask, target in [("", tr, y), ("twin", tr, twin), ("narrow", tr & liquid.ravel(), y)]:
                A = X[mask].astype(float)
                beta = np.linalg.solve(A.T @ A, A.T @ target[mask])
                scores[key + suffix][te] = X[te] @ beta
    return {k: v.reshape(-1, N) for k, v in scores.items()}


def peer_move(sec, above, entity, calendar, lag):
    """Change in the share above SMA20 among peers observed on both dates, excluding self."""
    prev = pd.Index(calendar).get_indexer(calendar - lag)
    changes = np.full(sec.shape, np.nan)
    for i, j in enumerate(prev):
        if j < 0:
            continue
        idx = pd.Index(entity[j]).get_indexer(entity[i])
        delta = above[i] - above[j, idx]
        valid = (idx >= 0) & np.isfinite(delta) & np.isfinite(sec[i])
        s = sec[i, valid].astype(int)
        n = np.bincount(s)[s] - 1
        total = np.bincount(s, weights=delta[valid])[s] - delta[valid]
        changes[i, valid] = np.where(n >= 10, total / np.maximum(n, 1), np.nan)
    return changes


def signals(d, c, days, cal, ids):
    def col(k):
        return d[k].to_numpy().reshape(-1, N)

    adv, vol = col("adv20_lag"), col("h_vol_tod")
    liquid = membership(adv, 250)
    s = train(d, days, liquid)
    m, p = s["M"], s["P"]
    avg = (rank(m) + rank(p)) / 2
    market = col("ctx_mkt_regime_votes")
    sec = col("ctx_sector_code")
    assert np.nanmax(market) <= 7 and np.nanmin(market) >= 0
    changes = {h: peer_move(sec, col("ctx_stk_above_sma20"), ids, cal, h) for h in (1, 3, 5)}
    gate = momentum_candidate_mask(d).to_numpy().reshape(-1, N)
    rest = momentum_candidate_mask(d.drop(columns="dollar_vol_pctile_252")).to_numpy().reshape(-1, N)
    combo = rank(adv) + rank(vol) + rank(col("rs_spy_5"))
    paths = c.to_numpy()
    long = paths[cal[:, None]-21, ids] / paths[cal[:, None]-252, ids] - 1
    long[cal < 252] = np.nan
    random = np.random.default_rng(42).random(m.shape)
    arms = {}

    def put(key, score, mask, base="M"):
        sc = np.where(mask, score, -np.inf)
        pos = top(sc, K)
        arms[key] = (pos, np.isfinite(np.take_along_axis(sc, pos, axis=1)), base)

    for key in ("M", "P"):
        put(key, s[key], True, key + "twin")
        put(key + "twin", s[key + "twin"], True, key + "twin")
        put(key + "250", s[key], liquid, key)
        put(key + "train250", s[key + "narrow"], liquid, key + "250")
    for k in (100, 500):
        put("M" + str(k), m, membership(adv, k))
    for key, a in [("random250", random), ("vol250", vol), ("mix250", combo)]:
        put(key, m, membership(a, 250))
    put("trend", long, True)
    put("gate", m, gate)
    put("noVol", m, rest, "gate")
    put("tod", m, rest & (vol >= 1), "gate")
    put("serial", p, membership(m, 250))
    put("blend", avg, True, "serial")
    put("veto", m, market < 5)
    for h, ch in changes.items():
        put("local" + str(h), m, (market < 5) | ((market >= 5) & (ch > 0)), "veto")
    put("rotate", .8 * rank(m) + .2 * rank(changes[3]), True)
    return arms, market[:, 0], sec, s


def mark(paths, prices, live):
    """Empty slots remain cash. Flag incomplete filled paths separately, never refill."""
    entered = live & np.isfinite(prices) & (prices > 0)
    good = entered & np.isfinite(paths).all(axis=2)
    gross = np.where(good[:, :, None], paths / prices[:, :, None] - 1, 0.)
    net = gross - .002 * entered[:, :, None]
    down = np.where(gross <= -.05, np.arange(20), 21).min(2)
    up = np.where(gross >= .10, np.arange(20), 21).min(2)
    return net, entered, good, down < up, gross.max(2) >= .20


def slot_paths(x, cal, phase):
    # First eligible close on or after the next scheduled rebalance. Half-days can add idle cash.
    i, trades = np.searchsorted(cal, cal[0] + phase), []
    while i < len(cal):
        trades.append(i)
        i = np.searchsorted(cal, cal[i] + x.shape[1])
    path = x[trades]
    wealth = (1 + path[:, -1]).cumprod()
    equity = np.r_[1., ((1 + path) * np.r_[1., wealth[:-1]][:, None]).ravel()]
    return wealth[-1] - 1, (equity / np.maximum.accumulate(equity) - 1).min(), len(trades)


def paired(diff):
    n = len(diff)
    rng = np.random.default_rng(42)
    start = rng.integers(n, size=(2000, (n + 39) // 40))
    ii = (start[:, :, None] + np.arange(40)).reshape(2000, -1)[:, :n] % n
    boot = diff[ii].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [diff.mean(), lo, hi, 2.8 * boot.std()]


def evaluate(d, c, days, cal, ids, arms, votes, sec, start, end):
    ix = np.flatnonzero((days >= start) & (cal + 20 < c.index.searchsorted(end)))
    print("period", start, days[ix[-1]], c.index[cal[ix[-1]] + 20], len(ix),
          "risk-off", (votes[ix] >= 5).sum(), "missing votes", np.isnan(votes[ix]).sum())
    ent = d.entry_px.to_numpy().reshape(-1, N)
    spy = np.nanmedian(d.spy_fret_20.to_numpy().reshape(-1, N)[ix], axis=1)
    assert np.isfinite(spy).all()
    eod = c.to_numpy()
    results, metrics, controls = {}, [], {}
    years = np.searchsorted(CONFIG["folds"]["starts"], days[ix], side="right")
    for key, (pos, allowed, base) in arms.items():
        loc = (ix[:, None], pos[ix])
        symbols = ids[loc]
        px = ent[loc]
        paths = eod[cal[ix, None, None] + np.arange(1, 21), symbols[:, :, None]]
        net, filled, ok, failed, hit = mark(paths, px, allowed[ix])
        for h in (10, 20):
            actual = d["fret_" + str(h)].to_numpy().reshape(-1, N)[loc]
            valid = ok & np.isfinite(actual)
            np.testing.assert_allclose(net[:, :, h-1][valid] + .002, actual[valid], atol=2e-5)
        x = net.mean(1)
        groups = sec[loc]
        largest = np.max([(allowed[ix] & (groups == g)).mean(1) for g in range(11)], axis=0)
        offsets = np.array([slot_paths(x, cal[ix], j) for j in range(20)])
        metrics.append(dict(arm=key, days=len(ix), signals=allowed[ix].sum(), fills=filled.sum(),
                            incomplete=(filled & ~ok).sum(), names=len(np.unique(symbols[filled])),
                            r5=x[:, 4].mean(), r10=x[:, 9].mean(), r20=x[:, 19].mean(),
                            excess=x[:, 19].mean() - spy.mean(), win=(net[:, :, -1] > 0).mean(),
                            hit=hit.mean(), fail=failed.mean(), mae=np.minimum(net.min(2), 0).mean(),
                            crowd=largest.mean(), p10=np.percentile(offsets[:, 0], 10),
                            median=np.median(offsets[:, 0]), p90=np.percentile(offsets[:, 0], 90),
                            dd=np.median(offsets[:, 1]), cycles=np.median(offsets[:, 2])))
        # Endpoint sensitivity uses the export's own last close on stopped lives.
        exported = np.where(filled, np.nan_to_num(actual) - .002, 0).mean(1)
        results[key] = {"export": exported, "r20": x[:, -1], "r10": x[:, 9], "r5": x[:, 4], "hit": hit.mean(1),
                        "fail": failed.mean(1), "stress": x[:, -1] - (filled & ~ok).mean(1)}
        controls[key] = base
    print(pd.DataFrame(metrics).round(6).to_csv(index=False))
    differences = []
    for key, base in controls.items():
        if key == base:
            continue
        for metric in ("r20", "r10", "hit", "fail", "stress", "export"):
            diff = results[key][metric] - results[base][metric]
            annual = [round(float(diff[years == y].mean()), 6) for y in np.unique(years)]
            differences.append([key, base, metric, *paired(diff), annual])
    if "localRandom" in results:
        for key, ref in [("local3", "M"), ("local3", "localRandom"), ("M250", "matched"),
                         ("stack", "stackTwin"), ("split", "stack"), ("split", "serial")]:
            diff = results[key]["r20"] - results[ref]["r20"]
            differences.append([key, ref, "r20", *paired(diff), []])
            if key == "local3":
                risk = votes[ix] >= 5
                # Ratio bootstrap retains the full spacing between risk episodes.
                d0 = np.column_stack([diff * risk, risk])
                rng = np.random.default_rng(42)
                j = rng.integers(len(ix), size=(2000, (len(ix)+39)//40))
                ii = (j[:, :, None] + np.arange(40)).reshape(2000, -1)[:, :len(ix)] % len(ix)
                total = d0[ii].sum(1)
                draws = total[total[:, 1] > 0]
                boot = draws[:, 0] / draws[:, 1]
                differences.append([key, ref, "defensive", diff[risk].mean(), *np.percentile(boot, [2.5, 97.5]),
                                    2.8 * boot.std(), [int(risk.sum()), len(boot)]])
    for key in ("M", "P", "M250", "P250"):
        for a, b in [("r10", "r5"), ("r20", "r10")]:
            diff = results[key][a] - results[key][b]
            differences.append([key, key, a + "-" + b, *paired(diff), []])
    # Delayed decisions use the following regular close, never cross a short session.
    keep = np.diff(cal)[ix] == 1
    take = ix[keep]
    for key in ("M", "P"):
        pos = arms[key][0]
        for choice, cols in [("wait", pos[take]), ("refresh", pos[take + 1])]:
            chosen = ids[take[:, None] + 1, cols]
            if choice == "wait":
                chosen = ids[take[:, None], cols]
                cols = np.stack([pd.Index(ids[i + 1]).get_indexer(row) for i, row in zip(take, chosen)])
            prices = ent[take[:, None] + 1, cols]
            paths = eod[cal[take, None, None] + np.arange(1, 21), chosen[:, :, None]]
            paths[:, :, 0] = prices
            ret = mark(paths, prices, cols >= 0)[0][:, :, -1].mean(1)
            results[key][choice] = ret
            diff = ret - results[key]["r20"][keep]
            differences.append([key, key, choice, *paired(diff), [len(take), int((cols < 0).sum())]])
        diff = results[key]["refresh"] - results[key]["wait"]
        differences.append([key, key, "refresh-wait", *paired(diff), []])
    print(pd.DataFrame(differences, columns="arm reference metric delta lo hi mde folds".split()).round(6).to_csv(index=False))


if __name__ == "__main__":
    frame, closes = load()
    dates = frame.session.to_numpy()[::N]
    calendar = closes.index.get_indexer(dates)
    codes = closes.columns.get_indexer(frame.entity).reshape(-1, N)
    assert np.all(np.diff(calendar) > 0) and frame.groupby("session").ctx_mkt_regime_votes.nunique().max() <= 1
    decisions = signals(frame, closes, dates, calendar, codes)
    for a, b in [(CONFIG["folds"]["starts"][0], CUT), (CUT, END)]:
        evaluate(frame, closes, dates, calendar, codes, *decisions[:3], a, b)
