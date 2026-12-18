"""Run the original trial evaluator in isolation on freshly fitted scores."""
import argparse
import runpy
import sys
from refit import HERE, RUN, fit

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=int,default=1)
    cli.add_argument("study",choices=["judge","verify","combination","sensitivity","episodes","context","baseline"])
    args=cli.parse_args()
    fit.OUT=RUN/str(args.run)
    assert len(list(fit.OUT.glob("*_[0-9].parquet")))==94
    sys.argv=[args.study]
    runpy.run_path(str(HERE.parent/"swing_trees_2026-12-15"/(args.study+".py")),run_name="__main__")
