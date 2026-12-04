# Run CFIR on the full AToMiC Base gallery

This evaluation searches **3,410,919 images for 9,873 test queries**. The released CFIR M3 text encoder is used for both entity retrieval and candidate re-ranking. The reference run takes 10,000 images per entity and returns up to 1,000 distinct images per query.

## Install

Run these commands on the Linux machine that will perform retrieval. The reference environment uses Python 3.11, PyTorch 2.8.0 with CUDA 12.8, and an NVIDIA RTX 5090. Model files, evaluation inputs and saved rankings require about 17 GB of disk space, plus the Python environment. Optional TREC exports require additional space.

```sh
git clone https://github.com/longkukuhi/CFIR.git
cd CFIR
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.4.6 sentencepiece==0.2.1 safetensors==0.8.0
```

## Download the models and prepare the data

Run the following commands from the repository root. The first file is the CFIR model. The second provides Microsoft's pretrained BEiT-3 Large ITC encoder, which the reference run combines with the trained encoder for entity retrieval. Both use the same SentencePiece tokenizer. [CFIR model release](https://github.com/longkukuhi/CFIR/releases/tag/cfir-m3-v1.0) · [Upstream model and tokenizer](https://github.com/microsoft/unilm/tree/master/beit3#pretrained-models)

The preparation scripts download the benchmark files from a pinned public Hugging Face revision. The standard evaluation requires no dataset login. For a local copy, use the offline instructions below. For a mirror, set `CFIR_DATA_BASE_URL` to its download directory or pass `--base-url` to either preparation command. [Fixed dataset revision on Hugging Face](https://huggingface.co/datasets/longkuku/CFIR-AToMiC-Base/tree/63fb2a37a3b31cead78071b7f8d6f1e7c4cb3883)

```sh
curl -fL --retry 3 -o cfir-m3.safetensors https://github.com/longkukuhi/CFIR/releases/download/cfir-m3-v1.0/cfir-m3.safetensors
curl -fL --retry 3 -o beit3_large_itc_patch16_224.pth https://github.com/addf400/files/releases/download/beit3/beit3_large_itc_patch16_224.pth
curl -fL --retry 3 -o beit3.spm https://github.com/addf400/files/releases/download/beit3/beit3.spm

python reproduction/prepare_gallery.py --data data/atomic-base
python reproduction/prepare_queries.py --data data/atomic-base
```

The gallery download is 14.11 GB. It contains 67 FP32 feature shards in their original row order and the corresponding image UUIDs. Query preparation downloads the frozen test inputs, official relevance judgments and a separate per-image calibration array computed from 100,000 training queries. Both preparation commands verify SHA-256 checksums. Rerunning a preparation command reuses verified files. [Gallery construction and credits](GALLERY.md) · [Query inputs](QUERY_INPUTS.md) · [Query data credits](QUERY_DATA_LICENSE.txt)

### Prepare from local files

With a local mirror, point both preparation scripts at the directory containing the downloaded files. For the standard run this directory contains `gallery_ids.json`, `gallery-000.npy` through `gallery-066.npy`, `atomic-base-test-inputs.zip` and `atomic-base-csls-k10.npy`. For example, if you saved the files under `downloads/atomic-base/`, run the commands below. If you already have a prepared `data/atomic-base/` directory, replace each `--asset-dir downloads/atomic-base` with `--verify-only` to check it offline.

```sh
python reproduction/prepare_gallery.py --data data/atomic-base --asset-dir downloads/atomic-base
python reproduction/prepare_queries.py --data data/atomic-base --asset-dir downloads/atomic-base
```

## Run retrieval and evaluation

Choose a new output directory for each run. The command below computes entity and query embeddings from the checkpoints, searches the full gallery for every distinct entity, takes the union of candidates for each query, and re-ranks that union. It then joins the returned image UUIDs against the test judgments to compute the metrics.

```sh
python reproduction/run_atomic_base.py \
  --data data/atomic-base \
  --checkpoint cfir-m3.safetensors \
  --pretrained beit3_large_itc_patch16_224.pth \
  --tokenizer beit3.spm \
  --gallery-device cpu \
  --output results/atomic-base
```

The command above keeps the 14 GB FP32 gallery in host RAM and sends blocks to CUDA for scoring. If your GPU has room for the gallery and the scoring buffers, use `--gallery-device cuda` to keep the gallery on the GPU. Both modes require CUDA. For a second, independent calculation with the NIST evaluator, pass `--trec-eval /absolute/path/to/trec_eval` to the command above or use the saved rankings as shown below.

| Reference setting | Hits@10 | Hits@1000 | MRR@10 | Recall@1000 |
|:---|---:|---:|---:|---:|
| M3, 10,000 candidates per entity | 1,484 | 5,592 | 0.082022 | 56.639% |

With the inputs already on disk, the RTX 5090 run took 47 min 56 s from checksum verification through NIST evaluation with the gallery in host RAM. The search process reached 21.13 GiB of resident host memory. All 9,873,000 returned gallery row indices and their FP32 scores were byte-for-byte identical to the reference rankings. NIST `trec_eval` reported 0.0820 MRR@10 and 0.5664 Recall@1000 at its default four-decimal precision.

`results/atomic-base/` contains `rankings.npz` (gallery row indices, scores and candidate counts), `test_query_ids.json`, `positive_ranks.jsonl` and `metrics.json`. The evaluator includes all 9,873 queries in the denominator and resolves equal scores by ascending gallery row. It compares its output with the [recorded evaluation](receipts/m3_rich3_k10k.json).

### Re-evaluate saved rankings with NIST trec_eval

```sh
git clone https://github.com/usnistgov/trec_eval.git
git -C trec_eval checkout 5a3423cf19024371c2ca8c666ac70d83b4a36b71
make -C trec_eval
python reproduction/evaluate_atomic.py \
  --data data/atomic-base --rankings results/atomic-base \
  --output results/atomic-base-nist --trec-eval "$PWD/trec_eval/trec_eval"
```

For a quick metric check on any machine with Python 3, run `python3 reproduction/score_ranks.py`. This separate command recomputes the 14 recorded runs from their published per-query positive ranks, including `m3_rich3_k10k` above.

### Rebuild test inputs from the upstream collection

The release also contains the authors' historical entity lists and summaries, keyed by AToMiC text ID. To rebuild the three token arrays and entity groups, accept access on the official Hugging Face dataset pages, authenticate on your evaluation machine, and run the commands below. The script uses pinned revisions and verifies the rebuilt files against the same manifest as the packaged inputs. The upstream text collection download is about 6.4 GB. [AToMiC texts v0.2](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Texts-v0.2) · [AToMiC judgments v0.2](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Qrels-v0.2)

```sh
python -m pip install huggingface_hub pyarrow
hf auth login
python reproduction/prepare_queries.py --from-source --tokenizer beit3.spm --data data/atomic-base
```

### Recompute the training-only calibration

The default evaluation downloads the reference calibration directly. To compute it independently, download the frozen 100,000-query training sample, then run the following command on a CUDA device with BF16 support. Choose a new output filename. The script reports the computed and published SHA-256 values. The token arrays, sample order and provenance are documented in the [query preparation guide](QUERY_INPUTS.md#optional-training-inputs-for-calibration).

```sh
python reproduction/prepare_queries.py --data data/atomic-base --with-training-sample
python reproduction/build_calibration.py --data data/atomic-base \
  --train-sample data/atomic-base/calibration-train \
  --checkpoint cfir-m3.safetensors --output results/rebuilt-calibration.npy
```

On the reference RTX 5090, rebuilding the array from the released weights, training sample and gallery took 10 min 27 s. The output was byte-for-byte identical to the benchmark calibration (SHA-256 `a8436f6aa8bd29376514f55a02733ea0b0fe174e5d0f7a39c068d2c71b42e89a`).
