"""Exact two-stage AToMiC Base retrieval with the released M3 weights."""

import json
import time

import numpy as np
import torch

from prepare_gallery import MANIFEST, verify_file


DIM = 1024
N_IMAGES = 3_410_919
BLOCK = 51_200
PER_ENTITY = 10_000
RETURNED = 1_000


def load_gallery(data, device):
    """Copy canonical FP32 input blocks into a CPU or CUDA gallery."""
    manifest = json.loads(MANIFEST.read_text())
    bank = torch.empty((N_IMAGES, DIM), device=device, dtype=torch.float32)
    row = 0
    for record in manifest["shards"]:
        shard = data / "gallery" / record["name"]
        verify_file(shard, record)
        array = np.load(shard, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (record["rows"], DIM):
            raise ValueError(f"Unexpected feature shape or type in {shard}.")
        batch = np.array(array, copy=True)
        bank[row:row + len(batch)].copy_(torch.from_numpy(batch))
        row += len(batch)
    if row != len(bank):
        raise ValueError(f"Expected {len(bank)} images, found {row}.")
    return bank


def topk(scores, k):
    """Resolve ties at the top-k boundary by increasing input column."""
    k = min(k, scores.shape[1])
    values, columns = scores.topk(min(k + 1, scores.shape[1]), dim=1, sorted=True)
    if k == scores.shape[1]:
        return values, columns
    boundary = values[:, k - 1]
    kept = columns[:, :k].contiguous()
    for row in (boundary == values[:, k]).nonzero().flatten().tolist():
        above = kept[row][values[row, :k] > boundary[row]]
        equal = (scores[row] == boundary[row]).nonzero().flatten()
        kept[row] = torch.cat((above, equal[:k - len(above)]))
    return scores.gather(1, kept), kept


def merge_topk(values, rows, block_values, block_rows, k):
    scores = torch.cat((values, block_values), dim=1)
    ids = torch.cat((rows, block_rows), dim=1)
    ids, by_row = ids.sort(dim=1)
    scores = scores.gather(1, by_row)
    scores, by_score = torch.sort(scores, dim=1, descending=True, stable=True)
    return scores[:, :k].contiguous(), ids.gather(1, by_score)[:, :k].contiguous()


@torch.inference_mode()
def entity_candidates(bank, embeddings, device, per_entity=PER_ENTITY, batch_size=512):
    """Score each distinct entity against every image, in exact FP32 blocks."""
    k = min(per_entity, len(bank))
    result = np.empty((len(embeddings), k), dtype=np.int32)
    start_time = time.monotonic()
    for start in range(0, len(embeddings), batch_size):
        batch = torch.from_numpy(embeddings[start:start + batch_size]).to(device)
        values = torch.full((len(batch), k), -torch.inf, device=device)
        rows = torch.full((len(batch), k), len(bank), dtype=torch.int32, device=device)
        for offset in range(0, len(bank), BLOCK):
            block = bank[offset:offset + BLOCK].to(device)
            block_values, indices = topk(batch @ block.T, k)
            values, rows = merge_topk(values, rows, block_values, (indices + offset).int(), k)
        result[start:start + len(batch)] = rows.cpu().numpy()
        if start % (10 * batch_size) == 0 or start + len(batch) == len(embeddings):
            print(f"Entity retrieval: {start + len(batch)}/{len(embeddings)} "
                  f"({time.monotonic() - start_time:.0f}s)", flush=True)
    return result


@torch.inference_mode()
def rerank(bank, entities, groups, queries, calibration, device, cutoff=RETURNED):
    """Rank the deduplicated candidate set for each query, independently of qrels."""
    rows = np.full((len(queries), cutoff), -1, dtype="<i4")
    scores = np.full((len(queries), cutoff), -np.inf, dtype="<f4")
    counts = np.zeros(len(queries), dtype="<i4")
    vectors = torch.from_numpy(queries).to(device)
    bias = torch.from_numpy(calibration).to(device)
    for i, group in enumerate(groups):
        if not group:
            continue
        candidates = np.unique(entities[group].ravel())
        counts[i] = len(candidates)
        positions = torch.from_numpy(candidates.astype(np.int64)).to(bank.device)
        similarity = torch.empty(len(candidates), dtype=torch.float32, device=device)
        for start in range(0, len(candidates), 32_768):
            part = slice(start, start + 32_768)
            images = bank.index_select(0, positions[part]).to(device)
            torch.mv(images, vectors[i], out=similarity[part])
        similarity = similarity - 0.9 * bias[positions.to(device)]
        values, indices = topk(similarity.unsqueeze(0), cutoff)
        selected = candidates[indices[0].cpu().numpy()]
        values_np = values[0].cpu().numpy()
        order = np.lexsort((selected, -values_np))
        rows[i, :len(selected)] = selected[order]
        scores[i, :len(selected)] = values_np[order]
        if (i + 1) % 1000 == 0:
            print(f"Re-ranking: {i + 1}/{len(queries)}", flush=True)
    return {"rows": rows, "scores": scores, "lengths": np.minimum(counts, cutoff),
            "candidate_counts": counts}
