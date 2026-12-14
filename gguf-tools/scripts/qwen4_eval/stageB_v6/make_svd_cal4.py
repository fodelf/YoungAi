import os, shutil, struct, numpy as np

src = '/home/fodelf/qwen4_eval/stageB_v6/over-refusal-cal-1bit-v5/ckpt_e01'
base_root = '/home/fodelf/qwen4_eval/stageB_v6'
ranks = (1, 2, 4)
K_out = 4
sums = {r: 0.0 for r in ranks}

for r in ranks:
    os.makedirs(f'{base_root}/cal4_v5_svd{r}', exist_ok=True)
    shutil.copyfile(f'{src}/base.fnv', f'{base_root}/cal4_v5_svd{r}/base.fnv')

for il in range(40):
    p = f'{src}/amp_L{il:02d}.bin'
    with open(p, 'rb') as f:
        D, K, ty = struct.unpack('3i', f.read(12))
        assert D == 2048 and K == 16 and ty == 1, (il, D, K, ty)
        arr = np.fromfile(f, dtype=np.float32, count=2 * D * K)
    A = arr[:K * D].reshape(K, D).astype(np.float64)
    B = arr[K * D:].reshape(K, D).astype(np.float64)

    Q_b, R_b = np.linalg.qr(B.T, mode='reduced')
    Q_a, R_a = np.linalg.qr(A.T, mode='reduced')
    U, S, Vt = np.linalg.svd(R_b @ R_a.T, full_matrices=False)

    if il == 0:
        sq_full = np.sqrt(np.maximum(S, 0.0))
        B_full = ((Q_b @ U) * sq_full[None, :]).T
        A_full = sq_full[:, None] * (Vt @ Q_a.T)
        max_err = float(np.max(np.abs(B_full.T @ A_full - B.T @ A)))
        print(f'L00 full-rank reconstruction max_err = {max_err:.3e}')
        assert max_err < 1e-5, max_err

    for r in ranks:
        sq = np.sqrt(np.maximum(S[:r], 0.0))
        B_r = ((Q_b @ U[:, :r]) * sq[None, :]).T.astype(np.float32)
        A_r = (sq[:, None] * (Vt[:r, :] @ Q_a.T)).astype(np.float32)
        A_pad = np.zeros((K_out, D), dtype=np.float32)
        B_pad = np.zeros((K_out, D), dtype=np.float32)
        A_pad[:r, :] = A_r
        B_pad[:r, :] = B_r
        sums[r] += float(np.linalg.norm(B_pad.T.astype(np.float64) @ A_pad.astype(np.float64)))
        out_p = f'{base_root}/cal4_v5_svd{r}/amp_L{il:02d}.bin'
        with open(out_p, 'wb') as out_f:
            out_f.write(struct.pack('3i', D, K_out, 1))
            out_f.write(A_pad.tobytes())
            out_f.write(B_pad.tobytes())

for r in ranks:
    d = f'{base_root}/cal4_v5_svd{r}'
    fnv = open(f'{d}/base.fnv').read().strip()
    nfiles = len(os.listdir(d))
    print(f'cal4_v5_svd{r}: sum||B_r^T A_r||_F = {sums[r]:.4f}, files = {nfiles}, base.fnv = [{fnv}]')
