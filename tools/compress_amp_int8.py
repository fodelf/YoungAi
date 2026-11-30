#!/usr/bin/env python3
"""Compress Stage B amp_Lnn.bin (ty=1 f32) to ty=2 per-row symmetric INT8 (4x smaller).

Usage:
    python3 tools/compress_amp_int8.py <src_candidate_dir> <dst_candidate_dir>
"""
import glob
import os
import shutil
import struct
import sys
import numpy as np


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <src_dir> <dst_dir>", file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    n_conv = 0
    rmse_list = []
    for p in sorted(glob.glob(os.path.join(src, "*"))):
        bn = os.path.basename(p)
        if os.path.isdir(p):
            continue
        if bn.startswith("amp_L") and bn.endswith(".bin"):
            raw = open(p, "rb").read()
            D, K, ty = struct.unpack("<3i", raw[:12])
            if ty == 2:
                shutil.copy2(p, os.path.join(dst, bn))
                continue
            assert ty == 1, f"Unexpected amp ty={ty} in {p}"
            f32 = np.frombuffer(raw[12:], dtype=np.float32).reshape(2 * K, D)
            out = bytearray(struct.pack("<3i", D, K, 2))
            rec = np.empty_like(f32)
            for r in range(2 * K):
                row = f32[r]
                amax = float(np.max(np.abs(row)))
                sc = (amax / 127.0) if amax > 0.0 else 1.0
                q = np.clip(np.round(row / sc), -127, 127).astype(np.int8)
                rec[r] = q.astype(np.float32) * sc
                out += struct.pack("<f", sc)
                out += q.tobytes()
            denom = float(np.linalg.norm(f32))
            if denom > 0.0:
                rmse_list.append(float(np.linalg.norm(f32 - rec) / denom))
            with open(os.path.join(dst, bn), "wb") as f:
                f.write(out)
            n_conv += 1
        else:
            shutil.copy2(p, os.path.join(dst, bn))

    tot = sum(
        os.path.getsize(os.path.join(dst, f))
        for f in os.listdir(dst)
        if os.path.isfile(os.path.join(dst, f))
    )
    mean_rmse = (sum(rmse_list) / len(rmse_list)) if rmse_list else 0.0
    print(
        f"Packed {dst}: {tot} B ({tot/1e6:.2f} MB), converted {n_conv} amp files (mean rel_rmse={mean_rmse:.5f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
