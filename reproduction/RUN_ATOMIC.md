# Evaluate the checkpoint on AToMiC Base

The reference run retrieves 10,000 images per entity, re-ranks their union, and evaluates all 9,873 test queries. Its expected results are **0.082022 MRR@10** and **56.639% Recall@1000** (5,592 hits). The published CFIR-L values for this candidate budget were 0.081 and 55.68%. [Evaluation record](receipts/m3_rich3_k10k.json)

## Run with the prepared evaluation project

The M3 checkpoint contains the text encoder parameters. The reported benchmark run also uses a separate gallery calibration array computed from training queries. The example for searching your own images uses the encoder alone. [Search your own gallery](../README.md#quick-start)

To evaluate against the original gallery, supply the prepared CFIR project and its local calibration file. The historical image features, query inputs and encoder source are separate from this repository.

```sh
python reproduction/run_atomic_base.py \
  --checkpoint cfir-m3.safetensors \
  --project /path/to/prepared-cfir \
  --calibration /path/to/csls_100k_rich3/csls_k10.npy \
  --output results/atomic-base
```

Use the Python 3.11 environment for the original evaluation with PyTorch, CUDA, SentencePiece, NumPy, the BEiT-3 project dependencies, and `safetensors` installed. The original run used an RTX 5090 with 32 GB of device memory. Choose a new output directory with room for temporary working files (about 1.5 GB), the rankings and the TREC evaluation files. The script runs the original two-stage evaluator, invokes NIST `trec_eval` through the independent verifier, and checks its metrics against the reference record. Results are written to `two_stage/verify/independent_metrics.json` inside the output directory.

### Generate the calibration locally

If you have the prepared training cache, replace `--calibration /path/to/csls_100k_rich3/csls_k10.npy` with `--build-calibration` in the command above. This invokes the original `run/build_csls_bias.py` with a sample of 100,000 training queries (seed 42). It requires `work_cache/train_val_v1/gallery_fp16.npy` and the original `train/tok_{richdoc192,titledoc192,titlesum96}.npy` files under the same cache. The evaluation uses `calibration/csls_k10.npy` in the new output directory. Either option checks the array's SHA-256 against the reference artifact before computing the test rankings.

### Prepared project files

The project path has the following layout.

| Directory inside the prepared project | Required files |
|---|---|
| `run/` | The M3 version of `eval_cfir_pipeline.py` with support for `--csls-bias`, plus `checkpoint_forward.py`, `train_decoupled_text.py` and `verify_full_ranking.py`. |
| `source/beit3_long/` and `weights/` | The matching BEiT-3 encoder source, `beit3.spm`, and the upstream `weights/beit3_large_itc_patch16_224.pth`. |
| `inputs/ATOMIC/` | `Atomic_text_test.json` and `Atomic_qrels_test.json`. |
| `inputs/beit3_long/` | The ordered IDs in `yang_datasets/retrieval_image_ids.json`, aligned entities and summaries in `datasets/atomic_test_{entities_precise,summaries}.json`, and 66 original `.npy` image shards in `embeddings/image/beit3_large_patch16_224_checkpoint-5.pth/`. |
| `inputs/` | `checkpoint5_image_cache_historical_hashes.json` and the reconstructed gallery suffix in `reconstructed-visual-tail/official-webp/{tail.npy,status.json}`. |
| `work_cache/train_val_v1/test/` | `pair_text_idx.npy` and `tok_{richdoc192,titledoc192,titlesum96}.npy` aligned with the test relevance judgments. |
| `env/trec_eval-cfir/` | The compiled `trec_eval` executable from NIST commit `5a3423cf19024371c2ca8c666ac70d83b4a36b71`. |

## Check the saved results

On any machine with Python 3, this command recomputes both metrics from the per-query ranks shipped with the repository. It uses the standard library. The reference run above is named `m3_rich3_k10k`.

```sh
python3 reproduction/score_ranks.py
```
