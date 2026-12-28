"""Stratified bootstrap 90% intervals for the population-weighted metrics (current code)."""
import sys

import numpy as np
import pandas as pd

from score import HERE, evaluate, frame

sys.path.insert(0, str(HERE.parents[1]))
from signals.news.subject import ELIGIBLE, VERSION, subject_reason  # noqa: E402

rng = np.random.default_rng(20261222)
rows = []
for half in ("test", "confirm", "final"):
    df = frame(half)
    df = df[df["label"].isin(["0", "1"])]
    kept = pd.Series([subject_reason(t, h, s) in ELIGIBLE for t, h, s in zip(df.ticker, df.headline, df.source)],
                     index=df.index)
    point = evaluate(df, kept, VERSION).set_index("source").loc["ALL"]
    boots = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(g.index.to_numpy(), size=len(g), replace=True)
                              for _, g in df.groupby(["source", "eligible"])])
        b = df.loc[idx].reset_index(drop=True)
        k = kept.loc[idx].reset_index(drop=True)
        boots.append(evaluate(b, k, VERSION).set_index("source").loc["ALL", ["unrelated_kept_pct", "related_dropped_pct"]])
    boots = pd.DataFrame(boots)
    rows.append({"half": half, "policy": VERSION,
                 "unrelated_kept_pct": round(point.unrelated_kept_pct, 1),
                 "unrelated_kept_90ci": [round(x, 1) for x in boots.unrelated_kept_pct.quantile([.05, .95])],
                 "related_dropped_pct": round(point.related_dropped_pct, 1),
                 "related_dropped_90ci": [round(x, 1) for x in boots.related_dropped_pct.quantile([.05, .95])]})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(HERE / "bootstrap_ci.csv", index=False)
