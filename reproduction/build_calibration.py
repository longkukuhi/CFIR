"""Rebuild the CFIR M3 gallery calibration from the frozen sample of training queries."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from prepare_gallery import MANIFEST, verify_file
from run_atomic_base import HASHES, VIEWS, check_hash


def gallery_blocks(data, manifest, block_size):
    """Cast in gallery order and retain the original block boundaries across files."""
    block = np.empty((block_size, manifest["dimension"]), dtype=np.float16)
    filled = 0
    for entry in manifest["shards"]:
        shard = data / "gallery" / entry["name"]
        verify_file(shard, entry)
        vectors = np.load(shard, mmap_mode="r", allow_pickle=False)
        if vectors.shape != (entry["rows"], manifest["dimension"]) or vectors.dtype != np.float32:
            raise ValueError(f"Invalid gallery shape or precision in {shard}.")
        start = 0
        while start < len(vectors):
            count = min(len(vectors) - start, block_size - filled)
            block[filled:filled + count] = vectors[start:start + count]
            filled += count
            start += count
            if filled == block_size:
                yield block
                filled = 0
    if filled:
        yield block[:filled]


def encode_training_sample(directory, checkpoint, device):
    import torch
    from atomic_text import encode_batches, load_m3

    manifest = json.loads(Path(__file__).with_name("query_manifest.json").read_text())
    weights = load_m3(checkpoint, device)
    queries = np.zeros((100_000, 1024), dtype=np.float32)
    for name, length, coefficient in VIEWS:
        filename = f"tok_{name}.npy"
        check_hash(directory / filename, manifest["training_files"][filename])
        tokens = np.load(directory / filename, mmap_mode="r", allow_pickle=False)
        if tokens.shape != (len(queries), length) or tokens.dtype != np.int32:
            raise ValueError(f"Expected 100,000 training sequences of length {length} for {name}.")
        queries += coefficient * encode_batches(weights, tokens, device, batch_size=512, bf16=True)
        print(f"Encoded {len(tokens):,} training queries for {name}.", flush=True)
    norms = np.linalg.norm(queries, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid training query embedding.")
    queries /= norms
    del weights
    return torch.from_numpy(queries).to(device=device, dtype=torch.float16)


def mean_top_10(images, query_bank):
    """Keep the ten highest training similarities per image, across query blocks."""
    import torch

    if len(query_bank) < 10:
        raise ValueError("At least ten training queries are required for top-10 calibration.")
    best = torch.full((len(images), 10), -torch.inf, device=images.device)
    for start in range(0, len(query_bank), 25_000):
        scores = (images @ query_bank[start:start + 25_000].T).float()
        local = scores.topk(min(10, scores.shape[1]), dim=1).values
        del scores
        best = torch.cat((best, local), dim=1).topk(10, dim=1).values
    return best.mean(dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing gallery/*.npy")
    parser.add_argument("--train-sample", type=Path, required=True, help="Directory containing the three training token arrays")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Released cfir-m3.safetensors")
    parser.add_argument("--output", required=True, type=Path, help="New .npy file for the computed calibration")
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Calibration requires CUDA with bfloat16 support.")
    if args.output.exists():
        parser.error("Choose a new output file.")
    check_hash(args.checkpoint, HASHES["checkpoint"])
    manifest = json.loads(MANIFEST.read_text())
    device = torch.device("cuda")
    result = np.empty(manifest["gallery_rows"], dtype=np.float32)
    with torch.inference_mode():
        bank = encode_training_sample(args.train_sample, args.checkpoint, device)
        offset = 0
        for block_number, block in enumerate(gallery_blocks(args.data, manifest, 16_384), 1):
            amount = len(block)
            result[offset:offset + amount] = mean_top_10(torch.from_numpy(block).to(device), bank).cpu().numpy()
            offset += amount
            if block_number % 32 == 0 or offset == len(result):
                print(f"Calibrated {offset:,}/{len(result):,} gallery images.", flush=True)
    if offset != len(result) or not np.isfinite(result).all():
        raise ValueError("Incomplete calibration.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "calibration.npy"
        np.save(staged, result, allow_pickle=False)
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # Keep alternate-device results for inspection; the evaluation checks the reference checksum.
        staged.rename(args.output)
    print(f"Computed SHA-256: {digest}\nReference SHA-256: {HASHES['calibration']}")
    if digest != HASHES["calibration"]:
        raise SystemExit("Computed values differ from the frozen calibration. Use the released file for the reference run.")


if __name__ == "__main__":
    main()
