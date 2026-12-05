"""Train the CFIR text encoder on a frozen AToMiC gallery."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from model import forward_text_only, load_encoder


@dataclass(frozen=True)
class Stage:
    views: tuple
    probabilities: tuple
    validation_view: str
    batch: int
    accumulation: int
    negatives: int
    learning_rate: float
    seed: int


STAGES = {
    "m1": Stage(("sum64",), (1.0,), "sum64", 256, 4, 32768, 6e-5, 42),
    "m2": Stage(("sum64", "titlesum96", "titledoc96", "titlesec24"),
                (0.35, 0.25, 0.25, 0.15), "sum64", 256, 4, 32768, 3.5e-5, 102),
    "m3": Stage(("titledoc192", "richdoc192", "titlesum96", "titlesec24"),
                (0.40, 0.30, 0.20, 0.10), "titledoc192", 128, 8, 65536, 2.5e-5, 303),
}


def optimizer_for(model, lr):
    groups = {}
    for name, parameter in model.named_parameters():
        if "text_embed" in name or "embed_positions" in name:
            layer = 0
        elif "encoder.layers." in name:
            layer = int(name.split("encoder.layers.")[1].split(".")[0]) + 1
        else:
            layer = 25
        multiplier = 0.9 ** (25 - layer)
        no_decay = ("bias", "layer_norm", "layernorm", "embed_positions", "logit_scale", "text_embed")
        decay = 0.0 if any(word in name.lower() for word in no_decay) else 0.05
        key = (round(multiplier, 8), decay)
        if key not in groups:
            groups[key] = dict(params=[], lr_scale=multiplier, weight_decay=decay)
        groups[key]["params"].append(parameter)
    return torch.optim.AdamW(list(groups.values()), lr=lr, betas=(0.9, 0.98), eps=1e-6, fused=True)


def contrastive_loss(text, gallery, images, text_ids, negative_rows, log_scale):
    rows = torch.cat((images, negative_rows))
    positives = gallery[images].float()
    scale = log_scale.float().exp().clamp(5.0, 150.0)
    t2i = scale * (text.bfloat16() @ gallery[rows].bfloat16().T).float()
    i2t = scale * (positives @ text.T)
    labels = torch.arange(len(images), device=images.device)
    same_text = text_ids[:, None] == text_ids
    same_image = images[:, None] == rows
    same_image[:, :len(images)] |= same_text
    same_image[labels, labels] = False
    positives_mask = same_image[:, :len(images)]
    return (0.7 * F.cross_entropy(t2i.masked_fill(same_image, -1e4), labels)
            + 0.3 * F.cross_entropy(i2t.masked_fill(positives_mask, -1e4), labels))


@torch.inference_mode()
def validation_recall(model, tokens, image_rows, gallery):
    model.eval()
    device = gallery.device
    queries = []
    for start in range(0, len(tokens), 512):
        ids = torch.as_tensor(tokens[start:start + 512], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            queries.append(forward_text_only(model, ids, ids.eq(1)))
    queries = torch.cat(queries)
    positives = torch.as_tensor(image_rows, device=device, dtype=torch.long)
    positive_scores = (queries * gallery[positives].float()).sum(dim=1)
    ahead = torch.zeros(len(tokens), device=device, dtype=torch.long)
    for start in range(0, len(gallery), 131072):
        block = gallery[start:start + 131072]
        cols = torch.arange(start, start + len(block), device=device)
        for i in range(0, len(tokens), 512):
            part = slice(i, i + 512)
            scores = (queries[part].half() @ block.T).float()
            threshold = positive_scores[part, None]
            target = positives[part, None]
            ahead[part] += (((scores > threshold) & (cols != target))
                            | ((scores == threshold) & (cols < target))).sum(dim=1)
    model.train()
    hits = int((ahead < 1000).sum().item())
    return round(100.0 * hits / len(tokens), 2)


def load_array(directory, name):
    return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def batches(count, size, rng):
    if count < size:
        raise ValueError(f"Need at least {size} training pairs, found {count}")
    while True:
        permutation = rng.permutation(count)
        for start in range(0, count - size + 1, size):
            yield permutation[start:start + size]


def save_checkpoint(model, step, recall, directory, name):
    with TemporaryDirectory(dir=directory) as temp:
        path = Path(temp) / name
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save({"model": weights, "meta": {"step": step, "recall_at_1000": recall}}, path)
        path.replace(directory / name)


def train(args):
    stage = STAGES[args.stage]
    torch.manual_seed(stage.seed)
    rng = np.random.default_rng(stage.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_encoder(args.pretrained, "cuda")
    if args.start_from:
        previous = torch.load(args.start_from, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(previous["model"], strict=True)
        del previous

    gallery_np = load_array(args.cache, "gallery_fp16")
    if gallery_np.dtype != np.float16 or gallery_np.ndim != 2 or gallery_np.shape[1] != 1024:
        raise ValueError("Expected a gallery of FP16 image vectors with dimension 1024")
    gallery = torch.empty(gallery_np.shape, dtype=torch.float16, device="cuda")
    for start in range(0, len(gallery), 51200):
        part = slice(start, start + 51200)
        gallery[part].copy_(torch.from_numpy(np.array(gallery_np[part])))
    train_dir, val_dir = args.cache / "train", args.cache / "validation"
    texts, images = (load_array(train_dir, n) for n in ("pair_text_idx", "pair_img_row"))
    if len(texts) != len(images):
        raise ValueError("The training pairs must have one text row and one image row each")
    negative_pool = torch.tensor(load_array(train_dir, "unique_img_rows"), device="cuda", dtype=torch.long)
    views = [load_array(train_dir, "tok_" + name) for name in stage.views]
    val_text, val_image = (load_array(val_dir, n) for n in ("pair_text_idx", "pair_img_row"))
    if not len(val_text) or len(val_text) != len(val_image):
        raise ValueError("Validation requires aligned text and image pairs")
    selected = np.linspace(0, len(val_text) - 1, min(2000, len(val_text)), dtype=int)
    validation = (load_array(val_dir, "tok_" + stage.validation_view)[val_text[selected]],
                  val_image[selected], gallery)
    best = validation_recall(model, *validation)
    if args.stage != "m3":
        save_checkpoint(model, 0, best, args.output, "best.pt")
    optimizer = optimizer_for(model, stage.learning_rate)
    batch_size = args.micro_batch or stage.batch
    accumulation = args.grad_accum or stage.accumulation
    sampled = batches(len(images), batch_size, rng)
    cdf = np.cumsum(np.array(stage.probabilities) / sum(stage.probabilities))

    for step in range(1, args.steps + 1):
        if step <= 200:
            factor = step / 200
        else:
            progress = (step - 200) / (args.steps - 200)
            factor = 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = stage.learning_rate * group["lr_scale"] * factor
        optimizer.zero_grad(set_to_none=True)
        loss_total = torch.zeros((), device="cuda")
        for _ in range(accumulation):
            rows = next(sampled)
            view = int(np.searchsorted(cdf, rng.random())) if len(views) > 1 else 0
            tid = texts[rows]
            tokens = torch.as_tensor(views[view][tid], device="cuda", dtype=torch.long)
            images_t = torch.as_tensor(images[rows], device="cuda", dtype=torch.long)
            tids_t = torch.as_tensor(tid, device="cuda", dtype=torch.long)
            picks = torch.randint(len(negative_pool), (stage.negatives,), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = forward_text_only(model, tokens, tokens.eq(1), use_grad_ckpt=True)
            loss = contrastive_loss(features, gallery, images_t, tids_t, negative_pool[picks], model.logit_scale)
            (loss / accumulation).backward()
            loss_total += loss.detach() / accumulation
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            optimizer.step()
            with torch.no_grad():
                model.logit_scale.clamp_(math.log(5.0), math.log(150.0))
        if step == 1 or step % 50 == 0:
            print(f"step {step}/{args.steps} loss={loss_total.item():.4f}", flush=True)
        if step % 400 == 0 or step == args.steps:
            recall = validation_recall(model, *validation)
            print(json.dumps(dict(step=step, recall_at_1000=recall)), flush=True)
            save_checkpoint(model, step, recall, args.output, "last.pt")
            if recall > best:
                save_checkpoint(model, step, recall, args.output, "best.pt")
                best = recall
    if args.stage == "m3":
        from safetensors.torch import save_file
        with TemporaryDirectory(dir=args.output) as temp:
            path = Path(temp) / "cfir-m3.safetensors"
            save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(path))
            path.replace(args.output / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Gallery and train/validation arrays")
    parser.add_argument("--pretrained", type=Path, required=True, help="BEiT-3 Large ITC .pth")
    parser.add_argument("--start-from", type=Path, help="Previous stage's best.pt")
    parser.add_argument("--output", type=Path, required=True, help="New stage output directory")
    parser.add_argument("--steps", type=int, default=4300)
    parser.add_argument("--micro-batch", type=int, help="Override the stage microbatch size")
    parser.add_argument("--grad-accum", type=int, help="Override accumulation steps")
    args = parser.parse_args()
    if (args.stage != "m1") != bool(args.start_from):
        parser.error("M1 starts from --pretrained. M2 and M3 also require --start-from.")
    if any(v is not None and v < 1 for v in (args.steps, args.micro_batch, args.grad_accum)):
        parser.error("Step and batch sizes must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Training requires a CUDA GPU with BF16 support")
    args.output.mkdir(parents=True, exist_ok=False)
    train(args)


if __name__ == "__main__":
    main()
