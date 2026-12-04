"""Export the fixed 100k train-only sample from the CFIR preprocessing cache."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare_queries import VIEWS


def sample(source, qrels, texts, output):
    if output.exists():
        raise FileExistsError(f"Choose a new sample directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "selected"
        write_sample(source, qrels, texts, stage)
        stage.rename(output)


def write_sample(source, qrels, texts, output):
    pairs = np.load(source / "pair_text_idx.npy", allow_pickle=False)
    unique, first = np.unique(pairs, return_index=True)
    if len(pairs) != 4_401_903 or not np.array_equal(unique, np.arange(3_002_458)) or not np.all(np.diff(first) > 0):
        raise ValueError("Unexpected train qrel count or first-occurrence text order.")
    chosen = np.sort(np.random.default_rng(42).choice(len(unique), size=100_000, replace=False))
    rows = iter(zip(first[chosen], chosen))
    next_row = next(rows, None)
    ids = {}
    with qrels.open(encoding="utf-8") as src:
        for line_no, line in enumerate(src):
            if next_row is None:
                break
            if line_no == next_row[0]:
                tid = json.loads(line)["text_id"]
                ids[tid] = int(next_row[1])
                next_row = next(rows, None)
    if len(ids) != len(chosen):
        raise ValueError("Training qrels do not contain the expected 100k distinct selected texts.")
    urls = {}
    with texts.open(encoding="utf-8") as src:
        for line in src:
            doc = json.loads(line)
            if doc["text_id"] in ids:
                urls[doc["text_id"]] = doc["page_url"]
    if set(urls) != set(ids):
        raise ValueError("Missing source attribution for sampled training rows.")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "training-sources.tsv").open("w", encoding="utf-8", newline="\n") as out:
        out.write("train_unique_row\ttext_id\tpage_url\n")
        for tid, idx in ids.items():
            out.write(f"{idx}\t{tid}\t{urls[tid]}\n")
    for name, width in VIEWS.items():
        fn = f"tok_{name}.npy"
        array = np.load(source / fn, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(unique), width) or array.dtype != np.int32 or not array.flags.c_contiguous:
            raise ValueError(f"Invalid training cache array {fn}.")
        # Read only the selected rows. Large sparse file mappings would otherwise pin
        # several GiB of unrelated training text across the three views.
        row_bytes = width * array.dtype.itemsize
        result = np.lib.format.open_memmap(output / fn, "w+", dtype=np.int32, shape=(len(chosen), width))
        with (source / fn).open("rb") as src:
            for i, index in enumerate(chosen):
                src.seek(array.offset + int(index) * row_bytes)
                result[i] = np.frombuffer(src.read(row_bytes), dtype=np.int32, count=width)
        result.flush()
        del result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-cache", required=True, type=Path)
    parser.add_argument("--training-qrels", required=True, type=Path, help="Training qrels in JSON Lines format")
    parser.add_argument("--training-texts", required=True, type=Path, help="AToMiC training documents as JSON Lines")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the fixed sample")
    args = parser.parse_args()
    sample(args.training_cache, args.training_qrels, args.training_texts, args.output)
