import numpy as np
import pandas as pd
from fit import N, pools, read_scores
from judge import top, membership, mark, paired
from evidence import clean, fresh


def test_mask_timing_and_midpoint():
    d=pd.DataFrame(dict(adv20_lag=np.arange(2*N),rs_spy_5=np.arange(2*N),h_vol_tod=np.arange(2*N),
                        daily_atr_pct=np.arange(2*N)))
    before=pools(d)
    d.iloc[N:]=d.iloc[N:].values[::-1].copy()
    after=pools(d)
    for k in before:
        assert before[k].sum()==500
        np.testing.assert_array_equal(before[k][0],after[k][0])
    assert not before["mid"][0, -1] and before["liq"][0,-1]


def test_split_no_duplicate():
    x=np.arange(1500)[None,:]/1500
    pick=top(np.where(membership(x,5),2.,x),10)
    assert len(np.unique(pick))==10


def test_news_availability():
    d=pd.DataFrame({"ticker":["A"]*4,"record_id":range(4),"headline":["test","Test!","quote & news","future"],
                    "timestamp":["2026-11-25T14:00Z"]*4,"scored_at":["2026-11-25T14:15Z"]*3+["2026-11-25T16:00Z"],
                    "information_direction":["forward_looking"]*4})
    obs=clean(d)
    assert len(obs)==2
    assert len(fresh(obs,pd.Timestamp("2026-11-25T14:10Z")))==0
    assert list(fresh(obs,pd.Timestamp("2026-11-25T15:00Z")).headline)==["test"]
    assert len(fresh(obs,pd.Timestamp("2026-11-26T15:00Z")))==0


def test_path_and_cost():
    p=np.ones((1,2,20))*100
    p[0,0,0]=92
    p[0,0,5]=125
    ret,entered,ok,fail,hit=mark(p,np.array([[100,np.nan]]),np.ones((1,2),bool))
    assert fail.tolist()==hit.tolist()==entered.tolist()==ok.tolist()==[[True,False]]
    assert ret[0,0,-1]==-.002 and ret[0,1,-1]==0


def test_unique_episodes_and_recheck_use_identity():
    from episodes import disjoint, recheck
    ids=np.array([[0,1],[1,0],[0,1]])
    hits=np.ones_like(ids,bool)
    dates=np.array([10,11,30])
    assert list(disjoint(dates,ids,hits))==[(0,0),(0,1),(2,0),(2,1)]
    gate=np.array([[False,True],[False,True],[True,True]])
    expected=[[False,False],[False,True],[False,False]]
    assert recheck(ids,dates,np.ones_like(ids),gate).tolist()==expected


def test_random_subset_and_first_touch():
    import itertools
    from judge import weights
    from episodes import random_first
    choice=list(itertools.combinations(range(6),3))
    counts=np.bincount(np.array(choice)[:,:2].ravel(),minlength=6)
    np.testing.assert_allclose(counts/(2*len(choice)),weights(6,2,3))
    any_fill,early=random_first(np.tile(np.arange(N),(2,1)),np.array([1,2]),
                                np.tile([[100],[110]],(1,N)),np.array([0]),np.array([1]),
                                np.array([100]),np.array([3]))
    np.testing.assert_allclose([any_fill,early],[1-(5/6)**2,1/6])
