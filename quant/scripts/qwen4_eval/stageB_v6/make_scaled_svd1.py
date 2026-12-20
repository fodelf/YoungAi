import math, os, shutil, struct, numpy as np

src = '/home/fodelf/qwen4_eval/stageB_v6/cal4_v5_svd1'
base_root = '/home/fodelf/qwen4_eval/stageB_v6'

for tag, alpha in (('s05', 0.5), ('s07', 0.7)):
    dst = f'{base_root}/cal4_v5_svd1_{tag}'
    os.makedirs(dst, exist_ok=True)
    shutil.copyfile(f'{src}/base.fnv', f'{dst}/base.fnv')
    s = math.sqrt(alpha)
    tot = 0.0
    for il in range(40):
        with open(f'{src}/amp_L{il:02d}.bin', 'rb') as f:
            D, K, ty = struct.unpack('3i', f.read(12))
            assert D == 2048 and K == 4 and ty == 1, (il, D, K, ty)
            arr = np.fromfile(f, dtype=np.float32, count=2 * D * K)
        A = (arr[:K * D].reshape(K, D) * s).astype(np.float32)
        B = (arr[K * D:].reshape(K, D) * s).astype(np.float32)
        tot += float(np.linalg.norm(B.T.astype(np.float64) @ A.astype(np.float64)))
        with open(f'{dst}/amp_L{il:02d}.bin', 'wb') as out_f:
            out_f.write(struct.pack('3i', D, K, ty))
            out_f.write(A.tobytes())
            out_f.write(B.tobytes())
    fnv = open(f'{dst}/base.fnv').read().strip()
    print(f'cal4_v5_svd1_{tag}: sum||B_s^T A_s||_F = {tot:.4f}, files = {len(os.listdir(dst))}, base.fnv = [{fnv}]')
