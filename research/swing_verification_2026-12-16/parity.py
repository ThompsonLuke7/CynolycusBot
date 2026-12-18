"""Check the two kit generations on the base features, keys and targets at every clock."""
import json
from itertools import zip_longest

import pyarrow.parquet as pq
from refit import ARCHIVE, fit
from strategies.model_training.retrain import meta, momentum_htf


def compare(old_cfg, new_cfg):
    unit = old_cfg["unit"]
    old = ARCHIVE/unit
    new = fit.ROOT/"Data/retrain_kit/cynolycus_retrain/bundles"/unit
    a,b = [json.loads((f/"bundle_manifest.json").read_text()) for f in (old,new)]
    assert a["config_hash"] == fit.common.config_hash(old_cfg)
    assert b["config_hash"] == fit.common.config_hash(new_cfg)
    for key in ("features","own_features"):
        assert a.get(key) == b.get(key)
    for key in ("model","seeds","early_stopping","folds","labels"):
        assert old_cfg[key] == new_cfg[key]
    cols = fit.KEY+["session","entry_px","fret_20"]+fit.LABELS[:2]
    cols += a["own_features"] if unit=="meta_ranker" else a["features"]+["y_PIV","fret_10","adv20_lag"]
    files = sorted(f.name for f in old.glob(old_cfg["bundle_glob"]))
    assert files and files == sorted(f.name for f in new.glob(new_cfg["bundle_glob"]))
    rows=0
    for name in files:
        x,y = [pq.ParquetFile(path/name).iter_batches(columns=cols,batch_size=65536) for path in (old,new)]
        for first,second in zip_longest(x,y):
            assert first is not None and second is not None
            assert len(first.schema)==len(set(cols)) and first.schema.equals(second.schema)
            for field in first.schema.names:
                left,right=first.column(field),second.column(field)
                if not left.equals(right):
                    import pandas as pd
                    pd.testing.assert_series_equal(left.to_pandas(),right.to_pandas(),check_exact=True)
            rows+=len(first)
    print(unit,a["config_hash"],b["config_hash"],"matching rows",rows,"columns",len(set(cols)),flush=True)


if __name__=="__main__":
    compare(fit.meta.CONFIG,meta.CONFIG)
    compare(fit.momentum_htf.CONFIG,momentum_htf.CONFIG)
