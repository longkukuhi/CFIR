"""Batched Decoupling-BEiT-3 Large text inference for CFIR retrieval."""

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_m3(path, device):
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        return {name: checkpoint.get_tensor(name).to(device=device, dtype=torch.float32)
                for name in checkpoint.keys()}


def load_pretrained(path, required_names, device):
    # The official large ITC file stores the text and image branches together.
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("model", checkpoint)
    return {name: state[name].to(device=device, dtype=torch.float32)
            for name in required_names}


def tokenize_entities(entities, processor):
    rows = np.ones((len(entities), 32), dtype=np.int32)
    for i, entity in enumerate(entities):
        pieces = processor.encode(entity, out_type=int)[:30]
        ids = [3 if p == processor.unk_id() else p + 1 for p in pieces] or [3]
        sequence = [0, *ids, 2]
        rows[i, :len(sequence)] = sequence
    return rows


def forward(weights, tokens):
    """Forward for a padded batch, matching the text-only training implementation."""
    def linear(x, prefix):
        return F.linear(x, weights[prefix + ".weight"], weights[prefix + ".bias"])

    def norm(x, prefix):
        return F.layer_norm(x, (x.shape[-1],), weights[prefix + ".weight"], weights[prefix + ".bias"])

    batch, length = tokens.shape
    keep = tokens.ne(1)
    position = torch.arange(2, length + 2, device=tokens.device)
    x = F.embedding(tokens, weights["beit3.text_embed.weight"])
    x = x + F.embedding(position, weights["beit3.encoder.embed_positions.B.weight"])
    x = x * keep.unsqueeze(-1).to(dtype=x.dtype)
    mask = keep[:, None, None, :]
    for i in range(24):
        layer = f"beit3.encoder.layers.{i}."
        attention = layer + "self_attn."
        h = norm(x, layer + "self_attn_layer_norm.B")
        q, k, v = (
            linear(h, attention + part + "_proj.B").view(batch, length, 16, 64).transpose(1, 2)
            for part in ("q", "k", "v")
        )
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h.transpose(1, 2).reshape(batch, length, 1024)
        x = x + linear(norm(h, attention + "inner_attn_ln.B"), attention + "out_proj.B")
        h = norm(x, layer + "final_layer_norm.B")
        h = F.gelu(linear(h, layer + "ffn.B.fc1"))
        x = x + linear(norm(h, layer + "ffn.B.ffn_layernorm"), layer + "ffn.B.fc2")
    cls = norm(x, "beit3.encoder.layer_norm.B")[:, 0, :]
    return F.normalize(F.linear(cls, weights["language_head.weight"]).float(), dim=-1)


@torch.inference_mode()
def encode_batches(weights, tokens, device, batch_size, bf16=False):
    output = np.empty((len(tokens), 1024), dtype=np.float32)
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
    with precision:
        for start in range(0, len(tokens), batch_size):
            batch = np.array(tokens[start:start + batch_size], dtype=np.int64)
            embeddings = forward(weights, torch.from_numpy(batch).to(device))
            output[start:start + len(batch)] = embeddings.cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Non-finite text embeddings.")
    return output
