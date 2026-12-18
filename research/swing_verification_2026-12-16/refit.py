"""Re-run the frozen closing experiment. Never open a broker or write in the original folder."""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"swing_trees_2026-12-15"))
import fit

# Keep the study on its actual kit after the Dec 16 context-block update.
ARCHIVE = fit.ROOT / "Data/retrain_kit/_archive/cynolycus_retrain_ctx2_20261215/bundles"
if ARCHIVE.is_dir():
    fit.KIT = ARCHIVE

ORIGINAL = fit.OUT
RUN = fit.ROOT/"Data/research/swing_verification_20261216"


def extract():
    # Stream the hourly export independently, avoiding a full year in RAM.
    path,m = fit.manifest(fit.momentum_htf.CONFIG)
    fields=list(dict.fromkeys(fit.KEY + fit.LABELS + fit.FIELDS + m["features"]))
    for f in sorted(path.glob("matrix_*.parquet")):
        dest=fit.OUT/f.name
        if dest.exists():
            continue
        parts=[]
        for batch in pq.ParquetFile(f).iter_batches(columns=fields,batch_size=65536):
            x=batch.to_pandas()
            clock=x.timestamp.dt.tz_convert(fit.TIME)
            parts.append(x.loc[clock.dt.strftime("%H:%M:%S")=="16:00:00"].copy())
        d=pd.concat(parts,ignore_index=True).sort_values(fit.KEY,ignore_index=True)
        assert not d.duplicated(fit.KEY).any() and d.groupby("timestamp").size().eq(fit.N).all()
        assert d.session.max()<"2026-05-15" and (d.features_asof<=d.timestamp).all()
        assert (d.entry_session.dropna()>d.session[d.entry_session.notna()]).all()
        if (ORIGINAL/f.name).exists():
            pd.testing.assert_frame_equal(d,pd.read_parquet(ORIGINAL/f.name),check_exact=True)
        fit.save(d,dest)
        print("extracted",f.name,len(d),flush=True)


def run(mode):
    if mode=="meta":
        fit.train(fit.stack(),fit.meta.CONFIG,[(k,label,True) for k,label in (
            ("Q","meta_L2_20"),("U","meta_L1_20"),("Qnull","meta_L2_20"),("Unull","meta_L1_20"))])
        return
    names={"base":[""],"null":["null"],"narrow":["liq","mid","mix"]}[mode]
    cfg=fit.momentum_htf.CONFIG
    _,m=fit.manifest(cfg)
    cols=list(dict.fromkeys(fit.KEY+fit.LABELS+["session","exit_session_20","fret_20",
        "daily_atr_pct","adv20_lag","h_vol_tod","rs_spy_5"]+m["features"]))
    files=sorted(fit.OUT.glob("matrix_*.parquet"))
    assert len(files)==10
    # Do not retain the string feature metadata or unused targets during fits.
    d=pq.read_table(files,columns=cols,use_threads=False).to_pandas(split_blocks=True,self_destruct=True)
    masks=fit.pools(d) if mode=="narrow" else {}
    tasks=[(k+x,label,masks[x].ravel() if x in masks else True) for x in names
           for k,label in (("M","momentum_L2_20"),("P","htf_PIV"))]
    fit.train(d,cfg,tasks)


def sample_memory(stop,path):
    with path.open("x") as out:
        print("unix_s,total_device_used_mib",file=out)
        while not stop.is_set():
            used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
            print(time.time(),int(used.splitlines()[0]),sep=",",file=out,flush=True)
            stop.wait(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["all","base","narrow","null","meta"])
    cli.add_argument("--run",type=int,default=1)
    args=cli.parse_args()
    fit.OUT=RUN/str(args.run)
    if args.mode=="all":
        fit.OUT.mkdir(parents=True,exist_ok=False)
        print("Independent extraction",fit.OUT,flush=True)
        extract()
        stop=threading.Event()
        sampler=threading.Thread(target=sample_memory,args=(stop,fit.OUT/"memory.csv"),daemon=True)
        sampler.start()
        try:
            for mode in ("base","meta","narrow","null"):
                subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),mode,"--run",str(args.run)],
                               env={**os.environ,"OPENBLAS_NUM_THREADS":"2","OMP_NUM_THREADS":"4"},check=True)
        finally:
            stop.set()
            sampler.join()
    else:
        run(args.mode)
