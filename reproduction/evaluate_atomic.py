"""Evaluate a saved AToMiC run against official query/image IDs and judgments."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess

import numpy as np


def evaluate(data, rankings, output, trec_eval=None):
    gallery = json.loads((data / "gallery_ids.json").read_bytes())
    qrels = [json.loads(line) for line in (data / "qrels.jsonl").read_text().splitlines()]
    qids = [q["text_id"] for q in qrels]
    if len(gallery) != 3_410_919 or len(set(gallery)) != len(gallery):
        raise ValueError("Expected 3,410,919 distinct gallery IDs.")
    if len(qrels) != 9_873 or len(set(qids)) != len(qrels) or any(q["rel"] != 1 for q in qrels):
        raise ValueError("Expected one positive image for each of 9,873 distinct queries.")
    if qids != json.loads((rankings / "test_query_ids.json").read_bytes()):
        raise ValueError("Ranking queries differ from the test qrels in order or identity.")
    output.mkdir(parents=True, exist_ok=True)
    with np.load(rankings / "rankings.npz", allow_pickle=False) as saved:
        rows, scores = saved["rows"], saved["scores"]
        counts, lengths = saved["candidate_counts"], saved["lengths"]
    if (rows.shape != (len(qrels), 1000) or scores.shape != rows.shape
            or counts.shape != (len(qrels),) or lengths.shape != counts.shape
            or np.any((counts < 0) | (counts > len(gallery)))
            or not np.array_equal(lengths, np.minimum(1000, counts))):
        raise ValueError("Invalid dimensions or candidate counts in the saved ranking.")

    positive_ranks = []
    with ExitStack() as files:
        audit = files.enter_context((output / "positive_ranks.jsonl").open("w"))
        if trec_eval:
            qfile = files.enter_context((output / "qrels.trec").open("w"))
            runfile = files.enter_context((output / "rank_order.trec").open("w"))
        for i, q in enumerate(qrels):
            n = int(lengths[i])
            r, s = rows[i, :n], scores[i, :n]
            if (np.any(r < 0) or np.any(r >= len(gallery)) or len(np.unique(r)) != n
                    or not np.isfinite(s).all() or np.any(s[1:] > s[:-1])
                    or np.any((s[1:] == s[:-1]) & (r[1:] < r[:-1]))
                    or np.any(rows[i, n:] != -1) or not np.isneginf(scores[i, n:]).all()):
                raise ValueError(f"Invalid ranking, score order or padding for {qids[i]}.")
            images = [gallery[int(j)] for j in r]
            positive = q["image_id"]
            rank = images.index(positive) + 1 if positive in images else 0
            positive_ranks.append(rank)
            print(json.dumps(dict(text_id=qids[i], image_id=positive, rank=rank)), file=audit)
            if trec_eval:
                print(qids[i], 0, positive, 1, file=qfile)
                # Ordinal scores preserve the retrieval tie break in trec_eval.
                runfile.writelines(f"{qids[i]} Q0 {uid} {j} {1001-j} CFIR\n"
                                   for j, uid in enumerate(images, 1))
    head = [rank for rank in positive_ranks if 1 <= rank <= 10]
    hits = sum(rank > 0 for rank in positive_ranks)
    metrics = dict(queries=len(qrels), gallery_images=len(gallery), empty=int((lengths == 0).sum()),
                   hits10=len(head), hits1000=hits, MRR_at_10=math.fsum(1/r for r in head) / len(qrels),
                   recall_at_1000=hits / len(qrels))
    if trec_eval:
        binary = str(trec_eval.resolve()) if trec_eval.is_file() else str(trec_eval)
        nist = {}
        for cutoff, measure, name in [(10, "recip_rank", "MRR_at_10"), (1000, "recall.1000", "recall_at_1000")]:
            report = subprocess.check_output([binary, "-c", "-M", str(cutoff), "-m", measure,
                                              str(output / "qrels.trec"), str(output / "rank_order.trec")],
                                             text=True).split()
            if len(report) != 3 or report[1] != "all":
                raise ValueError(f"Unexpected trec_eval output: {report}")
            score = float(report[2])
            if not math.isclose(score, metrics[name], abs_tol=0.000051, rel_tol=0):
                raise ValueError(f"NIST trec_eval disagrees for {name}.")
            nist[name] = score
        metrics["NIST_trec_eval"] = nist
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def check_reference(metrics):
    expected = json.loads((Path(__file__).parent / "receipts/m3_rich3_k10k.json").read_text())
    for key in ("queries", "gallery_images", "empty", "hits10", "hits1000", "MRR_at_10", "recall_at_1000"):
        if not math.isclose(metrics[key], expected[key], abs_tol=1e-12, rel_tol=0):
            raise ValueError(f"{key}: measured {metrics[key]}, expected {expected[key]}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trec-eval", type=Path, help="Optional NIST trec_eval binary")
    args = parser.parse_args()
    metrics = evaluate(args.data, args.rankings, args.output, args.trec_eval)
    print(json.dumps(metrics, indent=2))
    check_reference(metrics)


if __name__ == "__main__":
    main()
