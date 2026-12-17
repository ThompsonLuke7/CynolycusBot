"""Post-hoc test of rank extremity. Average over all random 250-name subsets analytically."""
import numpy as np
from scipy.stats import hypergeom
from experiment import (N, K, CONFIG, CUT, END, load, membership, top, paired, mark,
                        momentum_candidate_mask, rank, train)


def weights(n, k, size):
    # Inclusion probability times P(at most k-1 better ranks among the other draws), per slot.
    w = size / n * hypergeom.cdf(k-1, n-1, np.arange(n), size-1) / k
    np.testing.assert_allclose(w.sum(), 1.)
    return w


if __name__ == "__main__":
    d, c = load()
    days = d.session.to_numpy()[::N]
    cal = c.index.get_indexer(days)
    ids = c.columns.get_indexer(d.entity).reshape(-1, N)
    adv = d.adv20_lag.to_numpy().reshape(-1, N)
    l = membership(adv, 250)
    gate = momentum_candidate_mask(d).to_numpy().reshape(-1, N)
    mix = membership(rank(adv) + rank(d.h_vol_tod.to_numpy().reshape(-1, N)) +
                     rank(d.rs_spy_5.to_numpy().reshape(-1, N)), 250)
    scores = train(d, days, l)
    px = d.entry_px.to_numpy().reshape(-1, N)
    w = weights(N, K, 250)
    for a, b in [(CONFIG["folds"]["starts"][0], CUT), (CUT, END)]:
        ix = np.flatnonzero((days >= a) & (cal+20 < c.index.searchsorted(b)))
        values = []
        for sub in np.array_split(ix, 20):
            paths = c.to_numpy()[cal[sub, None, None] + np.arange(1, 21), ids[sub, :, None]]
            net, _, _, fail, hit = mark(paths, px[sub], np.ones_like(px[sub], bool))
            values.append(np.stack([net[:, :, -1], hit, fail], axis=2))
        values = np.concatenate(values)
        print("period", a, len(ix))
        for key in ["M", "P"]:
            sc = scores[key][ix]
            order = top(sc, N)
            sorted_x = values[np.arange(len(ix))[:, None], order]
            expected = (sorted_x * w[None, :, None]).sum(1)
            print(key, "expected", expected.mean(0).round(6))
            stats = {}
            for lo, hi in [(0, 10), (10, 60), (60, 250), (250, 1500)]:
                stats[f"{lo+1}-{hi}"] = sorted_x[:, lo:hi].mean(1)
            for name, elig in [("adv", l), ("gate", gate), ("mix", mix)]:
                mask = elig[ix]
                pos = top(np.where(mask, sc, -np.inf), K)
                valid = np.take_along_axis(mask, pos, axis=1)
                stats[name] = (values[np.arange(len(ix))[:, None], pos] * valid[:, :, None]).mean(1)
            for name, result in stats.items():
                for j, metric in enumerate(["net20", "hit", "fail"]):
                    print(key, name, metric, round(float(result[:, j].mean()), 6),
                          *np.round(paired(result[:, j]-expected[:, j]), 6))
