"""Compare actual kit data by security and timestamp, including missing target patterns."""
from fit import KEY, LABELS, OUT, manifest, meta, momentum_htf
import pandas as pd
import numpy as np

p, m = manifest(meta.CONFIG)
print("hashes", manifest(momentum_htf.CONFIG)[1]["config_hash"], m["config_hash"])
cols = KEY + LABELS[:2] + ["entry_px", "fret_20"]
totals = []
for f in sorted(p.glob("meta_*.parquet")):
    a = pd.read_parquet(f,columns=cols).sort_values(KEY,ignore_index=True)
    b = pd.read_parquet(OUT / f.name.replace("meta", "matrix"),columns=cols + ["y_PIV"])
    b = b[b.timestamp >= pd.Timestamp(meta.CONFIG["first_session"],tz="UTC")].reset_index(drop=True)
    assert not a.duplicated(KEY).any()
    pd.testing.assert_frame_equal(a,b[cols],check_dtype=False, check_exact=True)
    valid = a.dropna(subset=LABELS[:2])
    totals.append([len(a), len(valid), valid.y_L2_20.sum(), valid.y_L1_20.sum(),
                   (valid.y_L1_20 != valid.y_L2_20).sum(), b.y_PIV.notna().sum()])
print("rows, both targets present, L2 positives, L1 positives, disagreements, pivot present", np.sum(totals,0))
