<h1 align="center">CFIR</h1>

<p align="center"><strong>Fast and Effective Long-Text To Image Retrieval for Large Corpora</strong></p>

<p align="center">Zijun Long · Xuri Ge · Richard McCreadie · Joemon M. Jose<br>
<em>ACM SIGIR 2024</em></p>

<p align="center">
  <a href="https://doi.org/10.1145/3626772.3657741">ACM</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2402.15276">arXiv</a> &nbsp;·&nbsp;
  <a href="#model-weights">Weights</a> &nbsp;·&nbsp;
  <a href="#training-code">Training code</a> &nbsp;·&nbsp;
  <a href="#quick-start">Usage</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-atomic-base-result">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a>
</p>

CFIR finds images for long passages. It uses the entities in a passage to gather candidate images, then ranks those candidates against a summary of the passage. Both stages share the same image index.

<p align="center">
  <a href="assets/cfir-retrieval-pipeline.svg">
    <picture>
      <source media="(max-width: 700px)" srcset="assets/cfir-retrieval-pipeline-compact.svg">
      <img src="assets/cfir-retrieval-pipeline.svg" width="860" alt="CFIR retrieval pipeline. Named entities select candidate images from cached top-K lists. A summary of the same document ranks the candidates by dot product using the shared image embedding cache.">
    </picture>
  </a>
  <br><sub><a href="https://arxiv.org/html/2402.15276v3#S2.F3">See the original CFIR architecture in Figure 3 of the paper.</a></sub>
</p>

<p align="center">
  <a href="assets/tribute-in-light-retrieval.png"><img src="assets/tribute-in-light-teaser.png" width="860" alt="A 398-token passage on New York’s Tribute in Light is summarized in 56 tokens. Of the three photographs shown after re-ranking, the target is ranked first."></a>
  <br><sub><a href="assets/tribute-in-light-retrieval.png">View the full retrieval example from Figure 7 of the paper.</a></sub>
</p>

## Model weights

**CFIR text encoder (1.48 GB)** · [Download from Hugging Face](https://huggingface.co/longkuku/CFIR/resolve/1608cee8a644a06056d85990d574fead76cf0b5d/cfir-m3.safetensors?download=true) · [Download from GitHub](https://github.com/longkukuhi/CFIR/releases/download/cfir-m3-v1.0/cfir-m3.safetensors) · [Release notes and SHA-256](https://github.com/longkukuhi/CFIR/releases/tag/cfir-m3-v1.0)

`cfir-m3.safetensors` contains the trained text encoder. Use it with BEiT-3 Large ITC image embeddings to search your own gallery, or follow the [AToMiC Base evaluation](reproduction/RUN_ATOMIC.md) to reproduce the results below.

## Training code

[Browse the training scripts for the CFIR text encoder](training/).

## Quick start

To search your own images on CPU, save the checkpoint and tokenizer in your working directory. Prepare `image_features.npy` with one normalized, 1,024-dimensional BEiT-3 Large ITC embedding per image. [Download the BEiT-3 tokenizer](https://github.com/addf400/files/releases/download/beit3/beit3.spm)

```sh
python -m pip install "torch>=2.1" numpy sentencepiece safetensors
python use_checkpoint.py \
  --weights cfir-m3.safetensors \
  --tokenizer beit3.spm \
  --gallery image_features.npy \
  --query "Two beams of light above the New York skyline" --top-k 5
```

The example prints the five closest images, identified by their zero-based gallery row and cosine similarity. Use the row numbers to look up the images in your collection.

## Results

AToMiC Base has 9,873 test queries and 3,410,919 images. Both runs below retrieve up to 10,000 candidates per entity before re-ranking.

| Two-stage retrieval | MRR@10 | Recall@1000 |
|:---|---:|---:|
| CFIR-L · SIGIR 2024, Table 1 | 0.081 | 55.68% |
| CFIR (released code) | **0.0820** | **56.64%** |

## Reproduce the AToMiC Base result

Run these commands on a CUDA-enabled machine. The preparation scripts download the ordered gallery (14.11 GB), test queries, relevance judgments and calibration from a fixed Hugging Face revision and verify their SHA-256 checksums. The final command ranks images for all 9,873 queries using the released weights and gallery calibration estimated from training queries. [Evaluation data on Hugging Face](https://huggingface.co/datasets/longkuku/CFIR-AToMiC-Base) · [Installation and hardware options](reproduction/RUN_ATOMIC.md#install) · [Offline preparation](reproduction/RUN_ATOMIC.md#prepare-from-local-files)

```sh
curl -fL --retry 3 -o cfir-m3.safetensors https://github.com/longkukuhi/CFIR/releases/download/cfir-m3-v1.0/cfir-m3.safetensors
curl -fL --retry 3 -o beit3_large_itc_patch16_224.pth https://github.com/addf400/files/releases/download/beit3/beit3_large_itc_patch16_224.pth
curl -fL --retry 3 -o beit3.spm https://github.com/addf400/files/releases/download/beit3/beit3.spm

python reproduction/prepare_gallery.py --data data/atomic-base
python reproduction/prepare_queries.py --data data/atomic-base
python reproduction/run_atomic_base.py --data data/atomic-base \
  --checkpoint cfir-m3.safetensors --pretrained beit3_large_itc_patch16_224.pth \
  --tokenizer beit3.spm --gallery-device cpu --output results/atomic-base
```

The reference output in `results/atomic-base/metrics.json` is **0.082022 MRR@10** and **56.639% Recall@1000** (5,592 hits). To check the scores from the published rankings alone, run `python3 reproduction/score_ranks.py`. [NIST cross-check](reproduction/RUN_ATOMIC.md#re-evaluate-saved-rankings-with-nist-trec_eval) · [Per-run results](reproduction/README.md)

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{long2024cfir,
  author    = {Long, Zijun and Ge, Xuri and McCreadie, Richard and Jose, Joemon M.},
  title     = {{CFIR}: Fast and Effective Long-Text To Image Retrieval for Large Corpora},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2024},
  pages     = {2188--2198},
  doi       = {10.1145/3626772.3657741}
}
```

</details>
