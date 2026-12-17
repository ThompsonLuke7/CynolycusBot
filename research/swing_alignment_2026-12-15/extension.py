"""Exploratory routing and matched controls. Run as documented in README."""
import numpy as np
import pandas as pd

from experiment import (CUT, END, K, N, Path, evaluate, load, membership, peer_move, rank,
                        shuffle_within, signals, top, walk_forward_folds)
from strategies.model_training.retrain.meta import CONFIG as META

KIT = Path("Data/retrain_kit/cynolycus_retrain/bundles/meta_ranker")


def matching(liquid, sector, beta, seed=42):
    # Match the number in each cell, then shuffle within it, retaining singleton cells.
    bucket = np.where(np.isfinite(sector), sector, 11) * 6 + np.where(
        np.isfinite(beta), np.floor(5 * rank(beta)), 5)
    rng = np.random.default_rng(seed)
    out = np.zeros_like(liquid)
    for i, group in enumerate(bucket):
        orig = np.argsort(group, kind="stable")
        draw = np.lexsort((rng.random(len(group)), group))
        out[i, draw] = liquid[i, orig]
    return out


def stack(d, days, s):
    first = META["first_session"]
    flags = ["is_earnings_today", "is_pre_earnings_3d", "is_post_earnings_3d"]
    fields = ["timestamp", "entity", *flags]
    events = pd.concat([pd.read_parquet(f, columns=fields) for f in sorted(KIT.glob("meta_*.parquet"))])
    ready = np.repeat(days >= first, N)
    base = d.loc[ready, ["timestamp", "entity"]]
    assert not events.duplicated(["timestamp", "entity"]).any() and len(events) == len(base)
    link = base.merge(events, how="left", on=fields[:2], indicator=True, validate="1:1")
    assert link._merge.eq("both").all()
    print("event rows and null rates", len(link), link[flags].isna().mean().to_dict())
    f = np.zeros((len(d), 3), dtype="f")
    f[ready] = link[flags].fillna(0)
    assert np.isfinite(s["M"].ravel()[ready]).all() and np.isfinite(s["P"].ravel()[ready]).all()
    m, p = rank(s["M"]).ravel(), rank(s["P"]).ravel()
    X = np.column_stack([np.ones(len(d), dtype="f"), m, p, m*p,
                         *[rank(d[k].to_numpy().reshape(-1, N)).ravel()
                           for k in ["adv20_lag", "daily_atr_pct", "beta_spy_60"]], f])
    y = d.y_L2_20.to_numpy(float)
    good = np.isfinite(y) & ready
    twin = y.copy()
    twin[good] = shuffle_within(y[good], np.repeat(days, N)[good], 44)
    targets = {"stack": (7, y), "event": (10, y), "stackTwin": (7, twin)}
    scores = {k: np.full(len(d), np.nan, dtype="f") for k in targets}
    for fold in walk_forward_folds(d.timestamp.iloc[::N], days, **META["folds"]):
        tr, te = np.repeat(fold.train, N) & good, np.repeat(fold.test, N)
        assert d.exit_session_20[tr].dropna().max() < days[fold.test][0]
        print("stack", days[fold.test][0], tr.sum(), round(float(y[tr].mean()), 5))
        for k, (n, label) in targets.items():
            A = X[tr, :n].astype(float)
            coef = np.linalg.solve(A.T @ A, A.T @ label[tr])
            scores[k][te] = X[te, :n] @ coef
    return {k: v.reshape(-1, N) for k, v in scores.items()}


def add_controls(d, days, calendar, codes, arms, votes, sec, scores):
    def include(name, pos, base):
        arms[name] = (pos, np.ones_like(pos, dtype=bool), base)

    m, p = scores["M"], scores["P"]
    chosen = membership(m, K//2)
    second = top(np.where(chosen, -np.inf, p), K//2)
    include("split", np.column_stack([top(m, K//2), second]), "M")
    for key, a in stack(d, days, scores).items():
        include(key, top(a, K), "stack" if key == "event" else "M")
    liq = membership(d.adv20_lag.to_numpy().reshape(-1, N), 250)
    matched = matching(liq, sec, d.beta_spy_60.to_numpy().reshape(-1, N))
    include("matched", top(np.where(matched, m, -np.inf), K), "M")
    rising = peer_move(sec, d.ctx_stk_above_sma20.to_numpy().reshape(-1, N), codes, calendar, 3) > 0
    shuffled = np.random.default_rng(42).permuted(rising, axis=1)
    mask = (votes[:, None] < 5) | ((votes[:, None] >= 5) & shuffled)
    pos = top(np.where(mask, m, -np.inf), K)
    arms["localRandom"] = (pos, np.take_along_axis(mask, pos, axis=1), "veto")
    arms["blend"] = (*arms["blend"][:2], "M")
    return {k: arms[k] for k in ("M", "Mtwin", "P", "Ptwin", "M250", "P250", "serial", "blend", "split",
                                  "stack", "event", "stackTwin", "matched", "veto", "local3", "localRandom")}


if __name__ == "__main__":
    frame, closes = load()
    days = frame.session.to_numpy()[::N]
    cal = closes.index.get_indexer(days)
    ids = closes.columns.get_indexer(frame.entity).reshape(-1, N)
    arms, votes, sec, scores = signals(frame, closes, days, cal, ids)
    extended = add_controls(frame, days, cal, ids, arms, votes, sec, scores)
    for a, b in [(META["folds"]["starts"][0], CUT), (CUT, END)]:
        evaluate(frame, closes, days, cal, ids, extended, votes, sec, a, b)
