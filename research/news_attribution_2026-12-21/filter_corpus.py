"""Materialize the eligible processed records in a new file, preserving the source."""
import argparse
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from signals.news.subject import ELIGIBLE, subject_reasons


def project(source: Path, output: Path):
    corpus = pq.ParquetFile(source)
    counts = Counter()
    kept = 0
    with output.open("xb") as handle, pq.ParquetWriter(handle, corpus.schema_arrow, compression="snappy") as writer:
        for batch in corpus.iter_batches(batch_size=8192):
            fields = batch.select(["source", "headline", "ticker", "summary"]).to_pandas()
            reasons = subject_reasons(fields)
            counts.update(reasons)
            good = batch.filter(pa.array([r in ELIGIBLE for r in reasons]))
            if len(good):
                writer.write_batch(good)
                kept += len(good)
    assert pq.ParquetFile(output).metadata.num_rows == kept
    assert sum(counts.values()) == corpus.metadata.num_rows
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project(args.source, args.output)
