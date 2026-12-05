"""Trainable BEiT-3 Large language branch for the CFIR checkpoint."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torchscale.architecture.config import EncoderConfig
from torchscale.component.droppath import DropPath
from torchscale.model.BEiT3 import BEiT3


def load_encoder(checkpoint, device):
    config = EncoderConfig(
        img_size=224, patch_size=16, vocab_size=64010, multiway=True,
        layernorm_embedding=False, normalize_output=True, no_output_layer=True,
        encoder_embed_dim=1024, encoder_attention_heads=16,
        encoder_ffn_embed_dim=4096, encoder_layers=24, checkpoint_activations=False,
    )
    with torch.device("meta"):
        model = nn.Module()
        model.beit3 = BEiT3(config)
        model.language_head = nn.Linear(1024, 1024, bias=False)
        model.vision_head = nn.Linear(1024, 1024, bias=False)
        model.logit_scale = nn.Parameter(torch.empty(()))
    archive = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(archive.get("model", archive), assign=True, strict=True)
    prune_to_text_only(model)
    for layer, p in zip(model.beit3.encoder.layers, np.linspace(0, 0.1, 24)):
        layer.drop_path = DropPath(float(p))
    return model.to(device=device, dtype=torch.float32)


def prune_to_text_only(model):
    """Strip vision-only branches from BEiT3ForRetrieval so only text pathway remains."""
    model.vision_head = None
    model.beit3.vision_embed = None
    if hasattr(model.beit3.encoder, "embed_positions") and hasattr(model.beit3.encoder.embed_positions, "A"):
        model.beit3.encoder.embed_positions.A = None
    if hasattr(model.beit3.encoder, "layer_norm") and model.beit3.encoder.layer_norm is not None:
        if hasattr(model.beit3.encoder.layer_norm, "A"):
            model.beit3.encoder.layer_norm.A = None
    for layer in model.beit3.encoder.layers:
        for attr in ("ffn", "self_attn_layer_norm", "final_layer_norm"):
            mod = getattr(layer, attr, None)
            if mod is not None and hasattr(mod, "A"):
                mod.A = None
        if hasattr(layer, "self_attn"):
            for sub in ("q_proj", "k_proj", "v_proj", "out_proj", "inner_attn_ln"):
                mod = getattr(layer.self_attn, sub, None)
                if mod is not None and hasattr(mod, "A"):
                    mod.A = None
    return model


def _layer_sdpa_text(layer, x, sdpa_mask):
    residual = x
    if layer.normalize_before:
        x = layer.self_attn_layer_norm.B(x)
    sa = layer.self_attn
    bsz, seq_len, embed_dim = x.shape
    q = sa.q_proj.B(x).view(bsz, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
    k = sa.k_proj.B(x).view(bsz, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
    v = sa.v_proj.B(x).view(bsz, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
    dp = sa.dropout_module.p if layer.training else 0.0
    attn = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=dp)
    attn = attn.transpose(1, 2).reshape(bsz, seq_len, embed_dim)
    if sa.inner_attn_ln is not None:
        attn = sa.inner_attn_ln.B(attn)
    x = sa.out_proj.B(attn)
    x = layer.dropout_module(x)
    if layer.drop_path is not None:
        x = layer.drop_path(x)
    x = residual * layer.alpha + x
    if not layer.normalize_before:
        x = layer.self_attn_layer_norm.B(x)
    residual = x
    if layer.normalize_before:
        x = layer.final_layer_norm.B(x)
    ffn_b = layer.ffn.B
    h = ffn_b.fc1(x)
    h = F.gelu(h)
    h = ffn_b.activation_dropout_module(h)
    if ffn_b.ffn_layernorm is not None:
        h = ffn_b.ffn_layernorm(h)
    x = ffn_b.dropout_module(ffn_b.fc2(h))
    if layer.drop_path is not None:
        x = layer.drop_path(x)
    x = residual * layer.alpha + x
    if not layer.normalize_before:
        x = layer.final_layer_norm.B(x)
    return x


def forward_text_only(model, input_ids, padding_mask, use_grad_ckpt=False):
    """Fast exact SDPA BEiT-3 text pathway forward (visual_tokens=None, multiway_split_position=0)."""
    enc = model.beit3.encoder
    x = model.beit3.text_embed(input_ids)
    x = enc.embed_scale * x
    if enc.embed_positions is not None:
        pos_b = enc.embed_positions.B
        x = x + pos_b(x)
    if enc.layernorm_embedding is not None:
        x = enc.layernorm_embedding.B(x)
    x = enc.dropout_module(x)
    x = x * (1.0 - padding_mask.unsqueeze(-1).type_as(x))
    # PyTorch SDPA bool mask: True = keep/attend, False = mask out
    sdpa_mask = (~padding_mask)[:, None, None, :]
    for layer in enc.layers:
        if use_grad_ckpt and torch.is_grad_enabled():
            x = grad_ckpt(_layer_sdpa_text, layer, x, sdpa_mask, use_reentrant=False)
        else:
            x = _layer_sdpa_text(layer, x, sdpa_mask)
    if enc.layer_norm is not None:
        x = enc.layer_norm.B(x)
    feats = model.language_head(x[:, 0, :])
    return F.normalize(feats.float(), dim=-1)
