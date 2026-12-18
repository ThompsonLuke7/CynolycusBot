"""Per-fold provenance, prediction and replay comparison against the Dec 15 run."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from refit import HERE, ORIGINAL, RUN, fit
from signals.meta_context.meta_ranker.compatibility import quality_coverage


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trials():
    cols=fit.KEY+fit.LABELS+["session","adv20_lag","h_vol_tod","rs_spy_5","daily_atr_pct","exit_session_20"]
    base=pd.concat([pd.read_parquet(f,columns=cols) for f in sorted(fit.OUT.glob("matrix_*.parquet"))],
                   ignore_index=True)
    assert len(base)==3501000 and not base.duplicated(fit.KEY).any()
    for label_key, config, prefix in [("momentum_L2_20",fit.momentum_htf.CONFIG,"M"),
                                      ("htf_PIV",fit.momentum_htf.CONFIG,"P"),
                                      ("meta_L2_20",fit.meta.CONFIG,"Q"),("meta_L1_20",fit.meta.CONFIG,"U")]:
        meta=prefix in "QU"
        d=base[base.session>=config["first_session"]].reset_index(drop=True) if meta else base
        _,manifest=fit.manifest(config)
        day=d.session.to_numpy()[::fit.N]
        y=d[config["labels"][label_key]["column"]].to_numpy()
        masks={} if meta else fit.pools(d)
        for fold in fit.common.walk_forward_folds(d.timestamp.iloc[::fit.N],day,**config["folds"]):
            te=fold.test.repeat(fit.N)
            expected=d.loc[te,fit.KEY].reset_index(drop=True)
            for suffix in ["","null",*masks]:
                name=prefix+suffix
                tr=fold.train.repeat(fit.N) & np.isfinite(y)
                if suffix in masks:
                    tr &= masks[suffix].ravel()
                sessions=np.arange(len(day)).repeat(fit.N)
                a,b=fit.common.inner_split(tr,sessions,inner_share=config["early_stopping"]["inner_share"],
                                          embargo_sessions=config["folds"]["embargo_sessions"])
                path=fit.OUT/f"{name}_{fold.k}.parquet"
                frame=pd.read_parquet(path)
                assert expected.equals(frame[fit.KEY]) and frame.fold.eq(fold.k).all()
                assert frame.trees.nunique()==1 and np.isfinite(frame.score).all()
                original=ORIGINAL/path.name
                delta=None
                if original.exists():
                    old=pd.read_parquet(original)
                    assert frame.drop(columns="score").equals(old.drop(columns="score"))
                    delta=float((frame.score-old.score).abs().max())
                seed=config["seeds"][label_key]
                yield dict(model=name, fold=fold.k, config=manifest["config_hash"], label=label_key,
                           features=len(manifest["features"]), seed=seed,
                           shuffle_seed=seed+1000+fold.k if suffix=="null" else "",
                           training_pool=suffix if suffix in masks else "all", train_start=day[fold.train][0],
                           train_end=day[fold.train][-1], train_n=tr.sum(), positives=int(y[tr].sum()),
                           inner_train=len(a) if suffix!="null" else "", inner_val=len(b) if suffix!="null" else "",
                           val_first=day[sessions[b[0]]] if suffix!="null" else "",
                           trees=int(frame.trees.iloc[0]), test_first=day[fold.test][0], test_last=day[fold.test][-1],
                           scored=len(frame), score_min=frame.score.min(),score_max=frame.score.max(),
                           max_abs_change=delta, score_sha256=hashlib.sha256(frame.score.to_numpy().tobytes()).hexdigest())


def provenance(folder):
    paths=[Path(__file__),HERE/"refit.py",HERE/"replay.py",Path(fit.__file__),
           Path(fit.common.__file__),Path(fit.xsec.__file__),fit.KIT.parent/"retrain_all.ipynb"]
    paths.extend((HERE.parent/"swing_trees_2026-12-15").glob("*.py"))
    paths.extend((HERE.parent/"swing_trees_2026-12-15").glob("*.json"))
    paths.extend((HERE.parent/"swing_alignment_2026-12-15").glob("*.py"))
    for cfg in (fit.momentum_htf.CONFIG,fit.meta.CONFIG):
        p,m=fit.manifest(cfg)
        paths.extend(p.glob("*.parquet"))
        paths.append(p/"bundle_manifest.json")
        (folder/(cfg["unit"]+"_features.json")).write_text(json.dumps(m["features"],indent=2)+"\n")
    checks={}
    for study in ("verify","judge","combination","sensitivity","episodes","context","baseline"):
        actual=sha(fit.OUT/(study+".txt"))
        checks[study]=dict(sha256=actual,matched=actual==sha(HERE.parent/"swing_trees_2026-12-15"/"results"/(study+".txt")))
    meta=dict(python=platform.python_version(),
              packages={k:version(k) for k in ("xgboost","pandas","numpy","pyarrow","scipy","scikit-learn")},
              sha256={str(p.relative_to(fit.ROOT)):sha(p) for p in sorted(set(paths))},reports=checks)
    (folder/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    assert all(r["matched"] for r in checks.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=int,default=1)
    args=parser.parse_args()
    fit.OUT=RUN/str(args.run)
    dest=fit.OUT/"audit"
    dest.mkdir(exist_ok=False)
    data=pd.DataFrame(trials())
    assert len(data)==94
    data.to_csv(dest/"trials.csv",index=False)
    print(data.groupby("model").agg({"fold":"count","scored":"sum","max_abs_change":"max"}))
    print("total scores",data.scored.sum())
    pd.DataFrame(quality_coverage(fit.read_scores("Q"))).to_csv(dest/"quality.csv",index=False)
    provenance(dest)
    print("all seven text reports matched")
