#!/usr/bin/env python3
"""Exact QR+SVD low-rank projection for ④ over-refusal calibration sidecars.

Projects each layer's low-rank pair (A, B) of shape [K, D] onto its top-r
singular directions of B^T A while preserving base.fnv verbatim.
"""
import argparse
import os
import shutil
import struct
import numpy as np


def project_dir(src: str, dst: str, rank: int, n_layers: int = 40) -> float:
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    fnv = os.path.join(src, "base.fnv")
    if os.path.isfile(fnv):
        shutil.copyfile(fnv, os.path.join(dst, "base.fnv"))

    kept = []
    for il in range(n_layers):
        p = os.path.join(src, f"amp_L{il:02d}.bin")
        with open(p, "rb") as f:
            d, k, ty = struct.unpack("3i", f.read(12))
            if ty != 1 or k < rank:
                raise ValueError(f"{p}: expected f32 (ty=1) and K>={rank}, got ty={ty}, K={k}")
            arr = np.fromfile(f, dtype=np.float32, count=2 * d * k)
        a = arr[: k * d].reshape(k, d).astype(np.float64)
        b = arr[k * d :].reshape(k, d).astype(np.float64)

        qb, rb = np.linalg.qr(b.T, mode="reduced")
        qa, ra = np.linalg.qr(a.T, mode="reduced")
        u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
        kept.append(float(np.sum(s[:rank] ** 2)) / (float(np.sum(s**2)) + 1e-30))

        sq = np.sqrt(np.maximum(s[:rank], 0.0))
        br = ((qb @ u[:, :rank]) * sq[None, :]).T.astype(np.float32)
        ar = (sq[:, None] * (vt[:rank, :] @ qa.T)).astype(np.float32)
        with open(os.path.join(dst, f"amp_L{il:02d}.bin"), "wb") as fo:
            fo.write(struct.pack("3i", d, rank, 1))
            fo.write(ar.tobytes())
            fo.write(br.tobytes())
    return float(np.mean(kept))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source ④ checkpoint directory (f32 amp_L*.bin + base.fnv)")
    ap.add_argument("--dst", required=True, help="Output SVD-projected directory")
    ap.add_argument("--rank", type=int, default=2, help="Target rank r (default: 2 -> 1.25 MiB)")
    ap.add_argument("--layers", type=int, default=40)
    args = ap.parse_args()
    share = project_dir(args.src, args.dst, args.rank, args.layers)
    print(f"[make_svd_cal4] {args.dst}: rank={args.rank}, mean Frobenius energy kept = {100.0 * share:.1f}%")


if __name__ == "__main__":
    main()
