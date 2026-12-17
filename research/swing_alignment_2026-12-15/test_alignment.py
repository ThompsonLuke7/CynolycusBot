"""Invariants for the research scripts. No market access."""
import numpy as np
import pandas as pd

from experiment import mark, membership, paired, peer_move, rank, slot_paths, top, walk_forward_folds
from extension import matching


def test_prefix_and_missing():
    a = np.array([[.1, .1, .2, np.nan], [1, 0, 2, 4]])
    assert top(a, 2)[0].tolist() == [2, 0]
    assert membership(a, 4)[0].sum() == 3
    np.testing.assert_array_equal(rank(a)[0], rank(a[:1])[0])
    assert rank(a)[0, -1] == .5


def test_disappearing_pick_never_replaced():
    selected = membership(np.array([[3, 2, 1]]), 2)
    price = np.array([[np.nan, 100., 100.]])
    path = np.full((1, 3, 20), 100.)
    path[0, 1, :3] = [94., 111., 122.]
    net, entered, valid, fail, hit = mark(path, price, selected)
    assert entered.tolist() == valid.tolist() == fail.tolist() == hit.tolist() == [[False, True, False]]
    np.testing.assert_allclose(net[0, :, -1], [0, -.002, 0])
    path[0, 1, -1] = np.nan
    assert not mark(path, price, selected)[2].any()


def test_leave_one_out_and_no_short_session_bridge():
    ids = np.tile(np.arange(12), (3, 1))
    above = np.zeros_like(ids, dtype=float)
    above[1, 0] = 1
    sector = np.zeros_like(ids)
    x = peer_move(sector, above, ids, np.array([1, 2, 4]), 1)
    assert x[1, 0] == 0 and x[1, 1] == 1/11 and np.isnan(x[2]).all()
    assert np.isnan(peer_move(sector, above, ids, np.array([1, 2, 4]), 3)[1]).all()


def test_slots_compound_and_calendar():
    x = np.array([[.05, .10], [-.5, -.8], [-.1, 0], [.25, .4]])
    ret, dd, n = slot_paths(x, np.arange(4), 0)
    assert n == 2
    np.testing.assert_allclose([ret, dd], [.1, -.1])
    assert slot_paths(x, np.array([0, 2, 3, 4]), 0)[2] == 3
    np.testing.assert_allclose(paired(np.ones(100)), [1, 1, 1, 0])


def test_cell_counts_and_embargo():
    groups = np.array([[0] * 10 + [1] * 10])
    liq = np.arange(20)[None] % 3 == 0
    m = matching(liq, groups, np.ones_like(groups))
    for g in [0, 1]:
        assert m[groups == g].sum() == liq[groups == g].sum()
    dates = pd.Series(pd.bdate_range("2020-01-02", periods=100, tz="UTC"))
    days = dates.dt.strftime("%Y-%m-%d").to_numpy()
    fold = walk_forward_folds(dates, days, [days[65]], days[95], 21)[0]
    assert np.where(fold.train)[0].max() == 43
    assert np.where(fold.test)[0].min() == 65


def test_random_pool_matches_exhaustive():
    from itertools import combinations
    from tails import weights
    subsets = list(combinations(range(7), 4))
    avg = np.mean([np.bincount(row[:2], minlength=7)/2 for row in subsets], axis=0)
    np.testing.assert_allclose(weights(7, 2, 4), avg)
