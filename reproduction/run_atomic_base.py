"""Search the complete AToMiC Base gallery and evaluate the released CFIR M3 text encoder."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

VIEWS = [("richdoc192", 192, 0.45), ("titledoc192", 192, 0.35), ("titlesum96", 96, 0.20)]
HASHES = {
    "checkpoint": "dd8638f00ea9f5b264cfcbc732e938673370e31b03256ac5127d1d74dcfaa722",
    "pretrained": "9d6c982b39c79d354a47fd4967747c804518b5f6f0d2e23c06140e235ef42697",
    "tokenizer": "6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4",
    "calibration": "a8436f6aa8bd29376514f55a02733ea0b0fe174e5d0f7a39c068d2c71b42e89a",
    "gallery_ids": "5e7e501e38a48bf9c56e97f00df1059eec77b2c55862e2786211745ccdb44092",
    "qrels": "f8bba1b8ad0e9d82ac72240872c9368d577e7894a98cc1f719f2f0fcfb63e2a4",
}


def check_hash(path, expected):
    with path.open("rb") as f:
        observed = hashlib.file_digest(f, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"Incorrect SHA-256 for {path.name}: {observed}")


def prepare_text(args, device):
    import numpy as np
    import sentencepiece as spm
    import torch
    from atomic_text import encode_batches, load_m3, load_pretrained, tokenize_entities

    queries = [json.loads(line) for line in (args.data / "queries.jsonl").read_text().splitlines()]
    qids = [q["text_id"] for q in queries]
    if len(qids) != 9873 or len(set(qids)) != len(qids):
        raise ValueError("Expected exactly 9,873 unique query IDs.")
    weights = load_m3(args.checkpoint, device)
    vectors = np.zeros((len(queries), 1024), dtype=np.float32)
    for view, length, weight in VIEWS:
        tokens = np.load(args.data / f"tok_{view}.npy", mmap_mode="r", allow_pickle=False)
        if tokens.shape != (len(queries), length) or tokens.dtype != np.int32:
            raise ValueError(f"Invalid token array for {view}.")
        vectors += weight * encode_batches(weights, tokens, device, 256)
        print(f"Encoded {view}: {len(tokens)} queries", flush=True)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    entity_ids = {}
    groups = []
    for q in queries:
        names = q["entities"]
        if not isinstance(names, list) or not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError(f"Invalid entity list for {q['text_id']}.")
        groups.append([entity_ids.setdefault(name, len(entity_ids)) for name in names])
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    entity_tokens = tokenize_entities(entity_ids, processor)
    trained = encode_batches(weights, entity_tokens, device, 512)
    keys = list(weights)
    del weights
    torch.cuda.empty_cache()
    initial = load_pretrained(args.pretrained, keys, device)
    entities = 0.5 * trained + 0.5 * encode_batches(initial, entity_tokens, device, 512)
    entities /= np.linalg.norm(entities, axis=1, keepdims=True)
    print(f"Encoded {len(entities)} distinct entities", flush=True)
    return qids, vectors, groups, entities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared AToMiC Base inputs")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Released cfir-m3.safetensors")
    parser.add_argument("--pretrained", type=Path, required=True, help="Official BEiT-3 large ITC .pth")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Official beit3.spm")
    parser.add_argument("--output", type=Path, required=True, help="New directory for rankings and metrics")
    parser.add_argument("--gallery-device", choices=("cuda", "cpu"), default="cuda",
                        help="Where to store image features. Both modes score in FP32 on CUDA.")
    parser.add_argument("--trec-eval", type=Path, help="Optionally cross-check with a NIST trec_eval binary")
    args = parser.parse_args()
    if args.trec_eval is not None:
        program = args.trec_eval.resolve() if args.trec_eval.is_file() else args.trec_eval
        executable = shutil.which(str(program))
        if executable is None:
            parser.error(f"Cannot execute NIST trec_eval: {args.trec_eval}")
        args.trec_eval = Path(executable)
    import numpy as np
    import torch
    from atomic_search import N_IMAGES, entity_candidates, load_gallery, rerank
    from evaluate_atomic import check_reference, evaluate
    if args.output.exists():
        parser.error("Choose a new --output directory.")
    if not torch.cuda.is_available():
        parser.error("Full-gallery scoring requires a CUDA-enabled PyTorch installation.")
    for key in ("checkpoint", "pretrained", "tokenizer"):
        check_hash(getattr(args, key), HASHES[key])
    for key, name in [("qrels", "qrels.jsonl"), ("gallery_ids", "gallery_ids.json"),
                      ("calibration", "calibration.npy")]:
        check_hash(args.data / name, HASHES[key])
    manifest = json.loads(Path(__file__).with_name("query_manifest.json").read_text())
    for name in ["queries.jsonl", *(f"tok_{view}.npy" for view, _, _ in VIEWS)]:
        check_hash(args.data / name, manifest["test_files"][name])
    bias = np.load(args.data / "calibration.npy", allow_pickle=False)
    if bias.shape != (N_IMAGES,) or bias.dtype != np.float32 or not np.isfinite(bias).all():
        raise ValueError("Invalid gallery calibration vector.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    qids, queries, groups, embeddings = prepare_text(args, device)
    torch.cuda.empty_cache()
    bank = load_gallery(args.data, args.gallery_device)
    candidates = entity_candidates(bank, embeddings, device)
    table = rerank(bank, candidates, groups, queries, bias, device)
    del bank, candidates
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        location = Path(temporary) / "run"
        location.mkdir()
        (location / "test_query_ids.json").write_text(json.dumps(qids) + "\n")
        np.savez(location / "rankings.npz", **table)
        location.rename(args.output)
    # Publish the complete rankings before invoking the independently rerunnable evaluator.
    metrics = evaluate(args.data, args.output, args.output, args.trec_eval)
    print(json.dumps(metrics, indent=2), flush=True)
    check_reference(metrics)


if __name__ == "__main__":
    if any(arg == "--project" or arg.startswith("--project=") for arg in sys.argv[1:]):
        # Earlier releases accepted a prepared original project instead of the public data layout.
        from legacy_project import main as run_prepared_project
        run_prepared_project()
    else:
        main()
