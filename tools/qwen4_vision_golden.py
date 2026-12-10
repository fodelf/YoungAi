#!/usr/bin/env python3
"""Qwen4 ViT + PatchMerger reference golden generator for `./ds4 --image ... --vision-golden ...`."""
import argparse
import json
import math
import os
import struct
import sys

try:
    from PIL import Image
except ImportError:
    sys.path.append("/usr/lib/python3/dist-packages")
    from PIL import Image

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel


def smart_resize(h, w, factor, min_pixels, max_pixels):
    if max(h, w) / min(h, w) > 200:
        raise ValueError(f"aspect ratio > 200: {w}x{h}")
    h_bar = round(h / factor) * factor
    w_bar = round(w / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return int(h_bar), int(w_bar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="HF Qwen4 directory")
    ap.add_argument("--image", required=True, help="Input image path")
    ap.add_argument("--out", required=True, help="Output VGLD binary path")
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.hf, local_files_only=True, trust_remote_code=True)
    vc = cfg.vision_config
    vc._attn_implementation = "eager"
    pp_cfg = json.load(open(os.path.join(args.hf, "preprocessor_config.json")))
    sz = pp_cfg.get("size", {})
    min_px = int(sz.get("shortest_edge", pp_cfg.get("min_pixels", 65536)))
    max_px = int(sz.get("longest_edge", pp_cfg.get("max_pixels", 16777216)))
    patch = int(vc.patch_size)
    tpatch = int(vc.temporal_patch_size)
    merge = int(vc.spatial_merge_size)

    with Image.open(args.image) as src:
        img = src.convert("RGB")
    w0, h0 = img.size
    bh, bw = smart_resize(h0, w0, patch * merge, min_px, max_px)
    rgb = np.asarray(img.resize((bw, bh), Image.Resampling.BICUBIC), dtype=np.uint8)

    chw = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float()
    chw = chw * (2.0 / 255.0) - 1.0
    gh, gw = bh // patch, bw // patch
    patches = (
        chw.reshape(1, 3, gh // merge, merge, patch, gw // merge, merge, patch)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, tpatch, -1, -1)
        .reshape(gh * gw, 3 * tpatch * patch * patch)
        .to(torch.bfloat16)
    )

    idx = json.load(open(os.path.join(args.hf, "model.safetensors.index.json")))["weight_map"]
    need = {k: v for k, v in idx.items() if k.startswith("model.visual.")}
    sd = {}
    for shard in sorted(set(need.values())):
        with safe_open(os.path.join(args.hf, shard), framework="pt", device="cpu") as f:
            for k, v in need.items():
                if v == shard:
                    sd[k[len("model.visual."):]] = f.get_tensor(k).to(torch.bfloat16)

    vis = Qwen4MoeVisionModel(vc).to(dtype=torch.bfloat16, device="cpu")
    vis.load_state_dict(sd, strict=True)
    vis.eval()
    with torch.inference_mode():
        out = vis(patches, grid_thw=torch.tensor([[1, gh, gw]], dtype=torch.long))
    emb = out.pooler_output.float().cpu().numpy()
    pat = patches.float().cpu().numpy()
    lh, lw = gh // merge, gw // merge
    assert emb.shape == (lh * lw, int(vc.out_hidden_size)), emb.shape

    with open(args.out, "wb") as f:
        f.write(struct.pack("<4s12I", b"VGLD", 1, w0, h0, gh, gw, lh, lw, pat.shape[1], emb.shape[1], bw, bh, 0))
        f.write(rgb.tobytes())
        f.write(pat.astype("<f4").tobytes())
        f.write(emb.astype("<f4").tobytes())
    print(f"[qwen4-golden] {args.image} {w0}x{h0} -> {bw}x{bh} grid={gh}x{gw} tokens={lh}x{lw} ({emb.shape}) -> {args.out}")


if __name__ == "__main__":
    main()
