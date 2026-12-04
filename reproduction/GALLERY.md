# AToMiC Base image gallery

The full gallery and its ordered image identifiers total 14.11 GB. Prepare the files on the machine that will run retrieval. Set `CFIR_DATA_BASE_URL` to the Hugging Face **resolve directory** containing `gallery_ids.json` and the 67 `gallery-*.npy` files. Copy a file's download URL and remove the filename and any query string. You can pin the directory to a dataset commit or use `--base-url` to override the environment setting.

```sh
python3 reproduction/prepare_gallery.py --data data/atomic-base --base-url "$CFIR_DATA_BASE_URL"
```

For a local copy of the assets, place the IDs and shards in a directory. The shards can also be in its `gallery/` subdirectory. To install them and check the prepared gallery entirely offline, run these commands.

```sh
python3 reproduction/prepare_gallery.py --data data/atomic-base --asset-dir /path/to/gallery-assets
python3 reproduction/prepare_gallery.py --data data/atomic-base --verify-only
```

| Output in `data/atomic-base/` | Contents |
|:---|:---|
| `gallery_ids.json` | 3,410,919 AToMiC image UUIDs in scoring order. Array position is the zero-based gallery row. |
| `gallery/gallery-000.npy` through `gallery/gallery-065.npy` | The archived CFIR image embeddings. Each file holds 51,200 rows of 1,024 little-endian FP32 values. |
| `gallery/gallery-066.npy` | The final 31,719 image embeddings, reconstructed from the official WebP images in the same UUID order. |

The script verifies the byte size and SHA-256 of each file. Re-running it reuses verified files and repairs missing or damaged shards using the selected source. The [manifest](gallery_manifest.json) records the checksum and row count of each shard.

The retrieval code uses these vectors at their stored FP32 precision. Concatenating the shards in filename order aligns them with `gallery_ids.json`. The test queries and ground-truth judgments are separate evaluation inputs. [Run retrieval and evaluation](RUN_ATOMIC.md)

## Feature provenance

CFIR uses the image branch of D-BEiT-3 with a 224 × 224 RGB input. For the final shard we decoded the official WebP images, applied bicubic resizing, scaled pixels to the range [−1, 1], and L2-normalized the projected class token. This reconstruction used CUDA FP16 autocast and FP32 output storage. All 488 visual state tensors in the archived encoder, including the image projection, match the public BEiT-3 Large ITC checkpoint after conversion to FP32. [Upstream model](https://github.com/microsoft/unilm/tree/master/beit3#pretrained-models) · [Official image revision](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Images-v0.2/tree/dac7bbcb9c7deeb898b12859a2ea9d5b0c1ecc91)

For the first 66 shards the benchmark uses the original archived vectors. A check on 660 archived rows found a median cosine similarity of 0.9999994 between the archived vectors and fresh encodings from the official WebP files. Even small numerical differences can change ties at a retrieval cutoff. Use the fixed feature files above to reproduce the reference run.

## Data credits

The gallery identifiers come from AToMiC, and the feature vectors are CFIR transformations of the collection. The released gallery files are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The AToMiC collection was built by Jheng-Hong Yang, Carlos Lassance, Rafael Sampaio de Rezende, Krishna Srinivasan, Miriam Redi, Stéphane Clinchant and Jimmy Lin, drawing on WIT and Wikimedia Commons. The original images and their attribution metadata are available through the official image dataset using its access procedure. [AToMiC](https://github.com/TREC-AToMiC/AToMiC) · [WIT](https://github.com/google-research-datasets/wit) · [AToMiC Images](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Images-v0.2)
