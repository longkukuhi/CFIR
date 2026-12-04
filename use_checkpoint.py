"""Rank normalized CFIR image embeddings for a single text query on CPU."""

import argparse
import heapq

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from safetensors import safe_open


@torch.inference_mode()
def encode_text(weights, tokens):
    """Evaluate the BEiT-3 Large text branch using the exported M3 tensor names."""
    get = weights.get_tensor

    def norm(x, name):
        return F.layer_norm(x, (x.shape[-1],), get(name + ".weight"), get(name + ".bias"))

    def linear(x, name):
        return F.linear(x, get(name + ".weight"), get(name + ".bias"))

    x = F.embedding(tokens, get("beit3.text_embed.weight"))
    positions = torch.arange(2, tokens.shape[1] + 2)
    x = x + F.embedding(positions, get("beit3.encoder.embed_positions.B.weight"))
    for i in range(24):
        layer = f"beit3.encoder.layers.{i}."
        attention = layer + "self_attn."
        h = norm(x, layer + "self_attn_layer_norm.B")
        projections = [
            linear(h, attention + part + "_proj.B").reshape(1, h.shape[1], 16, -1).transpose(1, 2)
            for part in ("q", "k", "v")
        ]
        h = F.scaled_dot_product_attention(*projections).transpose(1, 2).reshape_as(x)
        h = norm(h, attention + "inner_attn_ln.B")
        x = x + linear(h, attention + "out_proj.B")
        h = norm(x, layer + "final_layer_norm.B")
        h = F.gelu(linear(h, layer + "ffn.B.fc1"))
        h = norm(h, layer + "ffn.B.ffn_layernorm")
        x = x + linear(h, layer + "ffn.B.fc2")
    cls = norm(x[:, 0], "beit3.encoder.layer_norm.B")
    return F.normalize(F.linear(cls, get("language_head.weight")), dim=-1)[0].numpy()


def tokenize(text, tokenizer):
    # Fairseq/XLM-R IDs used for the M3 checkpoint: BOS 0, EOS 2, UNK 3.
    if not text.strip():
        raise ValueError("Supply a non-empty query.")
    pieces = tokenizer.encode(text, out_type=int)[:190]
    ids = [3 if p == tokenizer.unk_id() else p + 1 for p in pieces]
    return torch.tensor([[0, *ids, 2]])


def search_gallery(path, query_embedding, top_k):
    gallery = np.load(path, mmap_mode="r", allow_pickle=False)
    if (gallery.ndim != 2 or gallery.shape[1] != len(query_embedding)
            or gallery.dtype.kind != "f" or len(gallery) == 0):
        raise ValueError("Expected a non-empty floating-point gallery with one 1024-D embedding per row.")
    if top_k < 1 or not np.isfinite(query_embedding).all():
        raise ValueError("Expected a positive top-k and a finite query embedding.")
    hits = []
    for start in range(0, len(gallery), 4096):
        block = np.asarray(gallery[start:start + 4096], dtype=np.float32)
        norms = np.linalg.norm(block, axis=1)
        if not np.allclose(norms, 1, atol=0.003, rtol=0):
            raise ValueError(f"Expected normalized image embeddings at gallery row {start} or later.")
        scores = np.einsum("ij,j->i", block, query_embedding)
        order = np.argsort(-scores, kind="stable")[:top_k]
        hits.extend((-float(scores[j]), start + int(j)) for j in order)
        hits = heapq.nsmallest(top_k, hits)
    return [(row, -negative_score) for negative_score, row in hits]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="M3 .safetensors checkpoint")
    parser.add_argument("--tokenizer", required=True, help="BEiT-3 SentencePiece model (beit3.spm)")
    parser.add_argument("--gallery", required=True, help="N x 1024 .npy file of normalized CFIR image features")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    processor = spm.SentencePieceProcessor(model_file=args.tokenizer)
    tokens = tokenize(args.query, processor)
    with safe_open(args.weights, framework="pt", device="cpu") as weights:
        query = encode_text(weights, tokens)
    print("gallery_row\tscore")
    for row, score in search_gallery(args.gallery, query, args.top_k):
        print(f"{row}\t{score:.7f}")


if __name__ == "__main__":
    main()
