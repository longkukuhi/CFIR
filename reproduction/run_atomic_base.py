"""Run the recorded CFIR two-stage result with a prepared AToMiC Base project."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


BIAS_NPY_SHA256 = "a8436f6aa8bd29376514f55a02733ea0b0fe174e5d0f7a39c068d2c71b42e89a"
VIEWS = ["richdoc192", "titledoc192", "titlesum96"]
VIEW_WEIGHTS = ["0.45", "0.35", "0.20"]


def prepare_weights(checkpoint, weights):
    """Write the model parameters in the original evaluator's checkpoint format."""
    import torch
    from safetensors import safe_open

    with safe_open(str(checkpoint), framework="pt", device="cpu") as archive:
        keys = archive.keys()
        if "language_head.weight" not in keys:
            raise ValueError("The checkpoint is missing the M3 text projection.")
        if any(key.startswith("atomic_base.") for key in keys):
            raise ValueError("Expected a model-only checkpoint. Pass the gallery calibration separately.")
        model = {key: archive.get_tensor(key) for key in keys}
        torch.save({"model": model}, weights)


def verify_calibration(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BIAS_NPY_SHA256:
            raise ValueError(f"Calibration SHA-256 differs from the reference array: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="CFIR text encoder in safetensors format")
    calibration_source = parser.add_mutually_exclusive_group(required=True)
    calibration_source.add_argument("--calibration", type=Path, help="Path to the prepared csls_k10.npy")
    calibration_source.add_argument("--build-calibration", action="store_true",
                                    help="Build the reference array locally from the training cache")
    parser.add_argument("--project", type=Path, required=True, help="Prepared evaluation project")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve()
    evaluator = project / "run/eval_cfir_pipeline.py"
    verifier = project / "run/verify_full_ranking.py"
    cache = project / "work_cache/train_val_v1"
    base = project / "weights/beit3_large_itc_patch16_224.pth"
    trec_eval = project / "env/trec_eval-cfir/trec_eval"
    required = [checkpoint, evaluator, verifier, base, trec_eval, project / "source/beit3_long/beit3.spm",
                cache / "test/pair_text_idx.npy", project / "inputs/ATOMIC/Atomic_qrels_test.json"]
    if args.build_calibration:
        builder = project / "run/build_csls_bias.py"
        required.extend([builder, cache / "gallery_fp16.npy"])
        required.extend(cache / "train" / f"tok_{view}.npy" for view in VIEWS)
    else:
        calibration = args.calibration.resolve()
        required.append(calibration)
    for path in required:
        if not path.is_file():
            parser.error(f"Missing required input: {path}")
    if not os.access(trec_eval, os.X_OK):
        parser.error(f"The NIST evaluator must be executable: {trec_eval}")
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    if not args.build_calibration:
        verify_calibration(calibration)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        weights = Path(tmp) / "text.pt"
        prepare_weights(checkpoint, weights)
        output.mkdir()
        if args.build_calibration:
            calibration_dir = output / "calibration"
            subprocess.run([
                sys.executable, str(builder), "--project", str(project), "--cache-dir", str(cache),
                "--base-ckpt", str(base), "--trained-pt", str(weights), "--query-views", *VIEWS,
                "--view-weights", *VIEW_WEIGHTS, "--n-train-queries", "100000", "--seed", "42",
                "--output", str(calibration_dir),
            ], check=True)
            calibration = calibration_dir / "csls_k10.npy"
            verify_calibration(calibration)
        subprocess.run([
            sys.executable, str(evaluator), "--project", str(project), "--cache-dir", str(cache),
            "--out-root", str(output), "--output", str(output), "--base-ckpt", str(base),
            "--trained-pt", str(weights), "--entity-blend-init", "0.5", "--entity-max-len", "32",
            "--entity-mode", "precise_plus_title_disambig", "--query-views", *VIEWS,
            "--view-weights", *VIEW_WEIGHTS, "--csls-bias", str(calibration), "--csls-lam", "0.9", "--run-two-stage",
            "--skip-single-stage", "--k-ent", "10000", "--alpha-vote", "0", "--alpha-max", "0",
            "--gallery-device", "cuda",
        ], check=True)
    ranking = output / "two_stage"
    verification = ranking / "verify"
    subprocess.run([sys.executable, str(verifier), "--project", str(project), "--ranking",
                    str(ranking), "--out", str(verification)], check=True)
    result = json.loads((verification / "independent_metrics.json").read_text())
    expected = json.loads((Path(__file__).parent / "receipts/m3_rich3_k10k.json").read_text())
    for field in ("queries", "gallery_images", "empty", "hits10", "hits1000",
                  "MRR_at_10", "recall_at_1000"):
        if not math.isclose(result[field], expected[field], rel_tol=0, abs_tol=1e-12):
            raise SystemExit(f"Reference mismatch for {field}: {result[field]} vs {expected[field]}")
    print(f"MRR@10 {result['MRR_at_10']:.6f}    Recall@1000 {100 * result['recall_at_1000']:.3f}%")


if __name__ == "__main__":
    main()
