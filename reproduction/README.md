# AToMiC Base evaluation

The Base test set contains 9,873 queries, each with one judged positive, and 3,410,919 images. MRR@10 averages reciprocal rank across all queries, assigning zero to a positive outside the top ten. Recall@1000 is the fraction of queries whose positive appears in the first 1,000 results. Both metrics include queries with an empty candidate set.

## Results

Each run below has an independent evaluation record with the full-precision metrics, the four-decimal NIST `trec_eval` output and the SHA-256 hashes of the original ranking artifacts. The paper reports 0.081 MRR@10 and 55.68% Recall@1000 for two-stage CFIR-L (Table 1), and 0.069 and 53.91% for summary-only retrieval (Table 3). [Paper, Tables 1 and 3](https://arxiv.org/html/2402.15276v3)

| Encoder | Retrieval | Hits@10 | Hits@1000 | MRR@10 | Recall@1000 | Record |
|---|---|---:|---:|---:|---:|---|
| Pretrained | Summary, full gallery | 819 | 4,097 | 0.04564 | 41.497% | [JSON](receipts/init_summary.json) |
| Archived checkpoint | Summary, full gallery | 866 | 4,863 | 0.04506 | 49.256% | [JSON](receipts/archived_summary.json) |
| Archived checkpoint | Entity retrieval and summary re-ranking, K=10,000 | 722 | 3,725 | 0.03834 | 37.729% | [JSON](receipts/archived_two_stage.json) |
| M1 | Summary, full gallery | 1,096 | 5,278 | 0.05890 | 53.459% | [JSON](receipts/m1_summary.json) |
| M2 | Summary, full gallery | 1,103 | 5,353 | 0.05950 | 54.219% | [JSON](receipts/m2_summary.json) |
| M2 | Summary re-ranking, K=15,000, entity-score weight 0.2 | 1,147 | 5,210 | 0.06151 | 52.770% | [JSON](receipts/m2_summary_k15k.json) |
| M2 | Fused query, full gallery | 1,343 | 5,913 | 0.07345 | 59.891% | [JSON](receipts/m2_fused.json) |
| M2 | Fused query, K=10,000 | 1,326 | 5,522 | 0.07275 | 55.930% | [JSON](receipts/m2_fused_k10k.json) |
| M2 | Fused query, K=15,000, blended entity encoder and entity-score weight 0.2 | 1,354 | 5,539 | 0.07463 | 56.103% | [JSON](receipts/m2_fused_k15k.json) |
| M3 | Three views, K=10,000, query score only | 1,484 | 5,592 | 0.082022 | 56.639% | [JSON](receipts/m3_rich3_k10k.json) |
| M3 | Two views, K=10,000, entity-score weight 0.25 | 1,496 | 5,556 | 0.082827 | 56.275% | [JSON](receipts/m3_rich2_k10k.json) |
| M3 | Two views, K=15,000, entity-score weight 0.25 | 1,494 | 5,674 | 0.083000 | 57.470% | [JSON](receipts/m3_rich2_k15k.json) |
| M3 | Two views, full gallery | 1,460 | 5,949 | 0.081574 | 60.255% | [JSON](receipts/m3_rich2.json) |
| M3 | Three views, full gallery | 1,512 | 6,084 | 0.083409 | 61.623% | [JSON](receipts/m3_rich3.json) |

## Using the M3 checkpoint

All five M3 runs used the text encoder from step 4,300. We compared checkpoints on 17,801 validation queries and chose retrieval settings on 2,000 validation queries. To regenerate the `m3_rich3_k10k` row, download the published gallery and test inputs, then run two-stage retrieval with 10,000 candidates per entity. [Full benchmark commands](RUN_ATOMIC.md) · [Search a gallery of your own embeddings](../README.md#quick-start)

## Earlier checkpoints

The paper describes 30 epochs of training. For these runs, we kept the image features fixed and trained the text encoder against the gallery. M1 used summaries of up to 64 tokens. M2 started from the selected M1 checkpoint. For each training microbatch it sampled one of four inputs, using the summary, titles with the summary, titles with the section description, or titles alone. Each training phase ran for 4,300 steps. Summary-only Recall@1000 on 2,000 validation queries selected step 3,600 in both phases. Negatives for the training bank came from train-split image IDs. Earlier development diagnostics used relevance judgments from a 300-query test subset to compare retrieval settings. The final test scores include those queries.

The archived two-stage run used the recovered `checkpoint-5.pth` for summary re-ranking and restricted entities to the training vocabulary. The checkpoint's connection to the published table remains unconfirmed. The frozen gallery combines 66 historical feature shards with 31,719 image features reconstructed from the official WebP images. [AToMiC image dataset](https://huggingface.co/datasets/TREC-AToMiC/AToMiC-Images-v0.2)

In the M2 fused query, both inputs include the page and section titles and allow up to 96 tokens. We average the normalized title–summary and title–section-description embeddings with equal weights, then normalize the result. For entity retrieval we augment the extracted entities with the page title and a section name qualified by its page. The K=10,000 run uses the M2 encoder for entities. K counts images per entity, and each query can contain several entities. Their union retained the judged image for 7,910 of 9,873 queries (80.12%). Re-ranking this union placed 5,522 positives in the top 1,000.

For the fused K=15,000 variant, we average the trained and pretrained entity embeddings and add 0.2 times the maximum entity similarity to the query–image score. The summary K=15,000 variant uses the trained entity encoder and the same score weight. The evaluator computes dot products in FP32. These two variants store entity similarities in FP16 before converting them back to FP32 for score fusion.

## Recompute the metrics

From the repository root, run the command below. It uses the Python standard library and compares the result for every run with its saved evaluation record.

```sh
python3 reproduction/score_ranks.py
```

Each row of [positive_ranks.tsv](positive_ranks.tsv) corresponds to one query in the order of the test relevance judgments. The first column is its one-based row number. Other columns give the rank of the judged image in each run, with zero for images outside the saved top 1,000. The column names match the filenames in [receipts](receipts/). This check recomputes scores from saved ranks. Regenerating the rankings also requires the text encoder, image features and retrieval pipeline.

The original evaluation matched retrieved image IDs against the test judgments, breaking score ties by ascending gallery row. It exported the saved order to TREC format and checked both aggregate metrics against NIST `trec_eval` at commit `5a3423cf19024371c2ca8c666ac70d83b4a36b71`. [NIST evaluator](https://github.com/usnistgov/trec_eval/tree/5a3423cf19024371c2ca8c666ac70d83b4a36b71)

| Artifact | SHA-256 |
|---|---|
| M1 selected text checkpoint | `1375ac98741cbef0e1a99a60c7624ac36ef911efa7105bd1538f14c95c632f6f` |
| M2 selected text checkpoint | `fd9570cf45ff2fb53854071c0654c030d25a35754e7c2f65108be04d34643971` |
| [Released M3 text encoder (safetensors)](https://github.com/longkukuhi/CFIR/releases/download/cfir-m3-v1.0/cfir-m3.safetensors) | `dd8638f00ea9f5b264cfcbc732e938673370e31b03256ac5127d1d74dcfaa722` |
| M3 original step-4,300 checkpoint | `3e30e27a23aa1789ce0bc565868bb25bff4a67ddc02a57ef10e674c1df9f0236` |
| M3 gallery calibration array | `a8436f6aa8bd29376514f55a02733ea0b0fe174e5d0f7a39c068d2c71b42e89a` |
| Pretrained BEiT-3 Large ITC | `9d6c982b39c79d354a47fd4967747c804518b5f6f0d2e23c06140e235ef42697` |
| SentencePiece tokenizer | `6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4` |
| Test relevance judgments | `f8bba1b8ad0e9d82ac72240872c9368d577e7894a98cc1f719f2f0fcfb63e2a4` |
| Ordered gallery image IDs | `5e7e501e38a48bf9c56e97f00df1059eec77b2c55862e2786211745ccdb44092` |
| Reconstructed image features for the gallery tail | `8f3d9d03f51cbfb4b86588120cc14ee793cb9e5f58a41a729beccec5d2dce9c9` |
