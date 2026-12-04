# AToMiC Base query inputs

Run the preparation script on the evaluation machine with Python 3.11. For an online download, set `CFIR_DATA_BASE_URL` to the Hugging Face **resolve directory** containing `atomic-base-test-inputs.zip` and `atomic-base-csls-k10.npy`. Copy the download URL for one of those files and remove the filename and any query string. A resolve URL can point to a specific dataset commit and subdirectory. Passing `--base-url` overrides the environment setting.

```sh
python3 reproduction/prepare_queries.py --data data/atomic-base --base-url "$CFIR_DATA_BASE_URL"
```

For offline preparation, place those two files in a local directory and run the commands below. The script extracts the inputs and checks each file against the [query manifest](query_manifest.json).

```sh
python3 reproduction/prepare_queries.py --data data/atomic-base --asset-dir /path/to/query-assets
python3 reproduction/prepare_queries.py --data data/atomic-base --verify-only
```

| File | Contents |
|---|---|
| `queries.jsonl` | 9,873 text IDs with their ordered lists of entity strings. The first stage combines page titles, page-qualified section titles and the archived named entities, then removes duplicate strings within each query. |
| `tok_richdoc192.npy`, `tok_titledoc192.npy`, `tok_titlesum96.npy` | Three input token arrays in the same query order. They encode document context (192 tokens), title and section text (192), and title and archived BART summary (96). |
| `qrels.jsonl` | Official test judgments in reference order. The independent evaluator uses these to score the retrieved image IDs. |
| `calibration.npy` | One float32 value per gallery row, computed using 100,000 training documents. The benchmark applies it during re-ranking. |
| `sources.tsv`, `DATA-LICENSE.txt` | Source Wikipedia articles, AToMiC and WIT attribution and CC BY-SA 4.0 license notice. |

## Rebuild the test inputs from the original collection

Install the optional dependencies on the same machine, accept the AToMiC text and qrels access conditions on Hugging Face and sign in there with a read token. Download the official BEiT-3 SentencePiece tokenizer. [AToMiC texts](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Texts-v0.2) · [AToMiC qrels](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Qrels-v0.2) · [Tokenizer](https://github.com/addf400/files/releases/download/beit3/beit3.spm)

```sh
python3 -m pip install numpy sentencepiece pyarrow huggingface_hub
hf auth login
python3 reproduction/prepare_queries.py --data data/atomic-base \
  --from-source --tokenizer beit3.spm
```

This path also downloads `atomic-base-query-annotations.jsonl.gz` from the configured CFIR data directory. You can instead supply the file under `--asset-dir`. The script reads the 29 official text shards (6.41 GB compressed) and test qrels at pinned revisions. It joins by text ID to the CFIR authors’ frozen annotations, which preserve the exact entity lists and summaries used for evaluation. It constructs and tokenizes the three text views, builds the per-query entity groups, and checks all outputs against the released checksums. If you already have the collection, pass `--texts /path/to/text/shard*.parquet --qrels /path/to/test-qrels.parquet`. JSON Lines exports with the same fields are also supported.

## Optional training inputs for calibration

```sh
python3 reproduction/prepare_queries.py --data data/atomic-base --with-training-sample
```

This option fetches `atomic-base-calibration-train.zip` from the configured download directory or reads it from `--asset-dir`. The `calibration-train/` directory contains the three token arrays for the 100,000 sampled training documents and `training-sources.tsv`. The source table records the text ID, original zero-based training row and corresponding Wikipedia article. The original preprocessing assigned unique text rows in first-occurrence order across 4,401,903 training judgments. Sampling takes 100,000 of the 3,002,458 unique training rows without replacement using `numpy.random.default_rng(42)` and sorts the selected row indices before encoding. To extract the same sample from a matching full training cache, run:

```sh
python3 reproduction/sample_calibration_train.py \
  --training-cache /path/to/train --training-qrels /path/to/train-qrels.jsonl \
  --training-texts /path/to/train-texts.jsonl --output selected-training-inputs
```

The full training cache must contain `pair_text_idx.npy` and all three token arrays in their original row order. The released sample can be used directly to rebuild the gallery calibration. [Benchmark commands](RUN_ATOMIC.md)
