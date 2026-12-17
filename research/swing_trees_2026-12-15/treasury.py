"""Independently validate a first-year screen alert against strict prior-day data."""
import numpy as np
import pandas as pd
from fit import meta, manifest
from signals.meta_context.build_meta_ranker_matrix import TREASURY_RATE_CANDIDATES


def validate():
    p,_=manifest(meta.CONFIG)
    name="treasury_spread_3m10y"
    a=pd.concat([pd.read_parquet(f,columns=["session",name]).drop_duplicates()
                 for f in sorted(p.glob("meta_*.parquet"))])
    assert a.session.is_unique
    rates=pd.read_parquet(next(p for p in TREASURY_RATE_CANDIDATES if p.exists()))
    rates["date"]=pd.to_datetime(rates.date)
    assert rates.date.is_unique
    j=pd.merge_asof(a.assign(t=pd.to_datetime(a.session)).sort_values("t"), rates.sort_values("date"),
                  left_on="t",right_on="date",allow_exact_matches=False,direction="backward")
    assert (j.date<j.t).all()
    np.testing.assert_allclose(j[name], j.spread_3m10y,atol=1e-6)
    print("matched prior dated spreads",len(j),j.date.max(),flush=True)


if __name__=="__main__":
    validate()
