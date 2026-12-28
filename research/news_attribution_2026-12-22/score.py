"""Score a policy against the blind labels, reweighted to the population.

Strata are source x eligible-under-@4 (the sampling design). Population
estimates weight each stratum's labeled share by its size. `policy` may be any
callable (ticker, headline, source, summary) -> bool, so rule revisions are
scored on the same labels.
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def labels(half):
    txt = (HERE / f"labels_{half}.txt").read_text()
    out = {int(n): v for n, v in re.findall(r"(\d+):([01?])", txt)}
    return pd.Series(out, name="label")


def frame(half):
    path = HERE / (f"{half}_key.parquet" if half in ("confirm", "final") else "sample_key.parquet")
    key = pd.read_parquet(path)
    key = key[key["half"].eq(half)].set_index("n")
    lab = labels(half)
    missing = set(key.index) - set(lab.index)
    assert not missing, f"unlabeled: {sorted(missing)[:10]}"
    return key.join(lab)


def evaluate(df, kept, name):
    """kept: boolean Series aligned to df. Returns population-weighted metrics."""
    d = df[df["label"].isin(["0", "1"])].copy()
    d["y"] = d["label"].eq("1")
    d["k"] = kept.reindex(d.index).astype(bool)
    # weight = stratum population / labeled count in stratum
    w = d.groupby(["source", "eligible"])["y"].transform("size")
    d["w"] = d["stratum_size"] / w
    rows = []
    for src, g in list(d.groupby("source")) + [("ALL", d)]:
        tp = (g.w * (g.k & g.y)).sum(); fp = (g.w * (g.k & ~g.y)).sum()
        fn = (g.w * (~g.k & g.y)).sum(); tn = (g.w * (~g.k & ~g.y)).sum()
        rows.append({"policy": name, "source": src, "n_labeled": len(g),
                     "related_share": (tp + fn) / (tp + fp + fn + tn),
                     "unrelated_kept_pct": 100 * fp / (tp + fp) if tp + fp else float("nan"),
                     "related_dropped_pct": 100 * fn / (tp + fn) if tp + fn else float("nan"),
                     "kept_share": (tp + fp) / (tp + fp + fn + tn)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    half = sys.argv[1] if len(sys.argv) > 1 else "dev"
    df = frame(half)
    print(df["label"].value_counts().to_dict())
    from signals.news.subject import ELIGIBLE, VERSION, subject_reason
    df["current"] = [subject_reason(t, h, s) for t, h, s in zip(df.ticker, df.headline, df.source)]
    res = pd.concat([evaluate(df, pd.Series(True, index=df.index), "no filter (library as seen)"),
                     evaluate(df, df["old_relevant"], "ticker_relevance (12-10)"),
                     *([] if half in ("confirm", "final") else [evaluate(df, df["eligible"], "issuer-subject@4 (Codex)")]),
                     evaluate(df, df["current"].isin(ELIGIBLE), f"{VERSION} (current code)")])
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    res.to_csv(HERE / f"results_{half}.csv", index=False)
    if "--errors" in sys.argv:
        kept = df["current"].isin(ELIGIBLE)
        for tag, m in (("UNRELATED KEPT", df.label.eq("0") & kept), ("RELATED DROPPED", df.label.eq("1") & ~kept)):
            print(tag)
            for n, r in df[m].iterrows():
                print(f"  {n} {r.ticker} {r.source[:3]} {r.current} | {r.headline[:130]}")
