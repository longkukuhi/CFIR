# CFIR

**CFIR: Fast and Effective Long-Text To Image Retrieval for Large Corpora**  
Zijun Long, Xuri Ge, Richard McCreadie and Joemon M. Jose · SIGIR 2024

CFIR retrieves images from a large collection when the query is a full passage. It first ranks candidates using the entities mentioned in the passage, then re-ranks that shortlist using a summary of the query. The two stages share an image index. The paper evaluates this design on AToMiC, where a long query can describe several plausible images.

[Read the paper on arXiv](https://arxiv.org/abs/2402.15276) · [ACM publication](https://doi.org/10.1145/3626772.3657741)

## AToMiC Base reproduction

For this post-publication study, we trained a new text encoder (M2) with the image features held fixed. We evaluated it on all 9,873 AToMiC Base test queries and 3,410,919 gallery images. The table includes the original SIGIR 2024 results for reference.

| Model and retrieval setting | MRR@10 | Recall@1000 |
|---|---:|---:|
| SIGIR 2024 · CFIR-L, two stages, 10,000 per entity (Table 1) | 0.081 | 55.68% |
| Archived checkpoint · two stages, 10,000 per entity | 0.03834 | 37.729% |
| M2 · two stages, 10,000 per entity, fused query | 0.07275 | 55.930% |
| M2 · two stages, 15,000 per entity, fused query with entity-embedding and score blending | 0.07463 | 56.103% |
| SIGIR 2024 · summary only, full gallery (Table 3) | 0.069 | 53.91% |
| M2 · summary only, full gallery | 0.05950 | 54.219% |
| M2 · fused query, full gallery | 0.07345 | 59.891% |

The published CFIR-L uses a frozen entity encoder to retrieve candidates and a summary to re-rank them. M2’s 10,000-candidate setting uses the retrained encoder for entity retrieval. To re-rank candidates, it averages two query embeddings. Both include the page and section titles. One adds the summary and the other adds the section description. With this fused query, entity filtering reduced the number of images scored per query from 3,410,919 to 171,749 on average. Recall@1000 fell from 59.891% to 55.930%.

We selected the M2 checkpoint on 2,000 validation queries. During development, we also examined 300 test queries to compare retrieval settings. We checked the reported test metrics against NIST `trec_eval` using all 9,873 queries.

## Model weights

Model weights will be released soon.

## Contact

I completed my PhD at the University of Glasgow and have since left the university. I no longer receive email at the Glasgow address listed for me in the paper. If you have questions about this work, please email me at <longkukuhi@gmail.com>.

— Zijun Long

## Citation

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
