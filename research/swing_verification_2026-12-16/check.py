"""Check archived inputs or a completed reproduction against the published fingerprints."""
import argparse
import hashlib
import json

import pandas as pd
from audit import sha
from refit import HERE, RUN, fit


def check(run):
    saved = HERE/"results"
    manifest = json.loads((saved/"provenance.json").read_text())
    paths = manifest["sha256"]
    for name, digest in paths.items():
        if sha(fit.ROOT/name) != digest:
            raise ValueError(f"Input changed: {name}")
    print(len(paths),"input and code fingerprints matched")
    if run is None:
        return
    out = RUN/str(run)
    trials = pd.read_csv(out/"audit/trials.csv")
    # A different machine might not have the Dec 15 scores locally.
    pd.testing.assert_frame_equal(trials.drop(columns="max_abs_change"),
        pd.read_csv(saved/"trials.csv").drop(columns="max_abs_change"),check_exact=True)
    for row in trials.itertuples():
        score=pd.read_parquet(out/f"{row.model}_{row.fold}.parquet",columns=["score"])
        if hashlib.sha256(score.score.to_numpy().tobytes()).hexdigest()!=row.score_sha256:
            raise ValueError(f"prediction drift in {row.model} fold {row.fold}")
    for name, record in manifest["reports"].items():
        if sha(out/(name+".txt")) != record["sha256"]:
            raise ValueError(f"replay drift in {name}")
    for name in ["grid.csv","audit/quality.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(out/name),pd.read_csv(saved/name.split("/")[-1]),check_exact=True)
    print(len(trials),"fold outputs and",len(manifest["reports"]),"reports reproduced")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=int)
    check(parser.parse_args().run)
