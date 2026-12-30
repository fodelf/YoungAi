#!/usr/bin/env python3
"""Compute exact KLD and same-top (Top-1 agreement) between BF16 reference logits and student logits."""
import json
import os
import sys
import numpy as np
import torch


def open_logits(path: str):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype=np.int32, count=2)
    n, v = int(hdr[0]), int(hdr[1])
    sz = os.path.getsize(path) - 8
    if sz == n * v * 4:
        return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, v)), "f32"
    if sz == n * v * 2:
        return np.memmap(path, dtype=np.uint16, mode="r", offset=8, shape=(n, v)), "bf16"
    raise ValueError(f"Unexpected logit size {sz} for ({n}, {v}) in {path}")


@torch.no_grad()
def compute(ref_path: str, stu_path: str, step: int = 256) -> dict:
    r_mm, r_dt = open_logits(ref_path)
    s_mm, s_dt = open_logits(stu_path)
    if r_mm.shape != s_mm.shape:
        raise ValueError(f"Shape mismatch: {r_mm.shape} vs {s_mm.shape}")
    n, _ = r_mm.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kls, t1s, hs, mgs = [], [], [], []
    for i in range(0, n, step):
        r_np = np.array(r_mm[i : i + step], copy=True)
        s_np = np.array(s_mm[i : i + step], copy=True)
        zr = (
            torch.from_numpy(r_np).view(torch.bfloat16).to(device, dtype=torch.float64)
            if r_dt == "bf16"
            else torch.from_numpy(r_np).to(device, dtype=torch.float64)
        )
        zs = (
            torch.from_numpy(s_np).view(torch.bfloat16).to(device, dtype=torch.float64)
            if s_dt == "bf16"
            else torch.from_numpy(s_np).to(device, dtype=torch.float64)
        )
        lpr = torch.log_softmax(zr, dim=1)
        lps = torch.log_softmax(zs, dim=1)
        pr = lpr.exp()
        kl = (pr * (lpr - lps)).sum(dim=1)
        ent = (-pr * lpr).sum(dim=1)
        t1 = (zr.argmax(dim=1) == zs.argmax(dim=1)).to(torch.float64)
        top2, _ = torch.topk(zr, 2, dim=1)
        mg = top2[:, 0] - top2[:, 1]
        kls.append(kl.cpu().numpy())
        t1s.append(t1.cpu().numpy())
        hs.append(ent.cpu().numpy())
        mgs.append(mg.cpu().numpy())
    kls = np.concatenate(kls)
    t1s = np.concatenate(t1s)
    hs = np.concatenate(hs)
    mgs = np.concatenate(mgs)
    return {
        "n_tokens": int(n),
        "kld": float(kls.mean()),
        "kld_p99": float(np.percentile(kls, 99)),
        "same_top": float(t1s.mean()),
        "teacher_H": float(hs.mean()),
        "teacher_margin_med": float(np.median(mgs)),
    }


if __name__ == "__main__":
    print(json.dumps(compute(sys.argv[1], sys.argv[2])))
