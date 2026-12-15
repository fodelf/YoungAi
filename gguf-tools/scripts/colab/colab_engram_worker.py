#!/usr/bin/env python3
"""Colab GPU worker: stream official Engram FP8 weights -> IQ4_NL DSE4v2 pack -> HF upload."""

import argparse
import concurrent.futures
import ctypes
import glob
import hashlib
import json
import os
import queue
import struct
import subprocess
import threading
import time

# Lazy-imported after --help parsing (available on Colab runtime; not required locally for --help).
HfApi = None
get_token = None
hf_hub_url = None
HfHubHTTPError = Exception
requests = None

SUB_ROWS = 1_048_576  # 1M rows -> ~264 MB in, ~144 MB out per batch
DL_WORKERS = 12
SLICE_ROWS = 131_072  # 32 MiB weight slice per HTTP Range request

_tls = threading.local()


def get_session():
    sess = getattr(_tls, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _tls.sess = sess
    return sess


def http_range(url: str, start: int, length: int, token: str = None) -> bytes:
    if length == 0:
        return b""
    end = start + length - 1
    headers = {"Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_err = None
    for attempt in range(8):
        try:
            r = get_session().get(url, headers=headers, timeout=60)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code} for {url} [{start}-{end}]")
            data = r.content
            if len(data) != length:
                raise RuntimeError(f"short read {len(data)} != {length} for {url} [{start}-{end}]")
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(30.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"range fetch failed after retries: {last_err}")


def fetch_batch_arrays(url: str, w_off: int, s_off: int, row0: int, nr: int, hd: int, nsc: int, pool, token: str):
    slices = []
    for off in range(0, nr, SLICE_ROWS):
        cnt = min(SLICE_ROWS, nr - off)
        slices.append((off, cnt))
    w_futs = [pool.submit(http_range, url, w_off + (row0 + off) * hd, cnt * hd, token) for off, cnt in slices]
    s_futs = [pool.submit(http_range, url, s_off + (row0 + off) * nsc, cnt * nsc, token) for off, cnt in slices]
    w_buf = bytearray(nr * hd)
    s_buf = bytearray(nr * nsc)
    for (off, cnt), wf, sf in zip(slices, w_futs, s_futs):
        w_buf[off * hd : (off + cnt) * hd] = wf.result()
        s_buf[off * nsc : (off + cnt) * nsc] = sf.result()
    return w_buf, s_buf


def discover_shards(source_repo: str, shard_specs: str, token: str):
    shards = []
    for spec in shard_specs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        ei_s, layer_s, fname = spec.split(":", 2)
        ei, layer_id = int(ei_s), int(layer_s)
        url = hf_hub_url(source_repo, fname)
        raw0 = http_range(url, 0, 16384, token)
        hlen = struct.unpack("<Q", raw0[:8])[0]
        if 8 + hlen > len(raw0):
            raw0 = http_range(url, 0, 8 + hlen, token)
        hdr = json.loads(raw0[8 : 8 + hlen].decode("utf-8"))
        base = 8 + hlen
        ew = hdr[f"layers.{layer_id}.engram.embed.weight"]
        es = hdr[f"layers.{layer_id}.engram.embed.scale"]
        w0, w1 = ew["data_offsets"]
        s0, s1 = es["data_offsets"]
        n_rows, hd = int(ew["shape"][0]), int(ew["shape"][1])
        nsc = int(es["shape"][1])
        assert hd == 256 and nsc == 8, f"Expected HD=256 NSC=8 for engram_q2_cuda.cu, got HD={hd} NSC={nsc}"
        assert (w1 - w0) == n_rows * hd and (s1 - s0) == n_rows * nsc
        row_bytes = (hd // 32) * 18
        shards.append({
            "ei": ei,
            "layer": layer_id,
            "name": fname,
            "url": url,
            "w_off": base + w0,
            "s_off": base + s0,
            "n_rows": n_rows,
            "hd": hd,
            "nsc": nsc,
            "row_bytes": row_bytes,
        })
        print(
            f"[hdr ok] shard {ei} (L{layer_id} {fname}): w_off={base+w0} s_off={base+s0} n_rows={n_rows}",
            flush=True,
        )
    return shards


def compile_libs():
    cc_out = (
        subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True)
        .strip()
        .splitlines()[0]
        .strip()
    )
    sm = cc_out.replace(".", "")
    cu_so = "/tmp/libengram_q2.so"
    ref_so = "/tmp/libref_check.so"
    subprocess.check_call(
        ["nvcc", "-O3", f"-arch=sm_{sm}", "--shared", "-Xcompiler", "-fPIC", "/tmp/engram_q2_cuda.cu", "-o", cu_so]
    )
    subprocess.check_call(
        ["gcc", "-O2", "-std=c99", "-shared", "-fPIC", "-I/tmp/inc", "/tmp/ref_check.c", "-lm", "-o", ref_so]
    )
    lib_cu = ctypes.CDLL(cu_so)
    lib_cu.quantize_engram_v2_cuda.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    lib_cu.quantize_engram_v2_cuda.restype = ctypes.c_int

    lib_ref = ctypes.CDLL(ref_so)
    lib_ref.ref_pack_and_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib_ref.ref_pack_and_eval.restype = ctypes.c_int
    print(f"[compile ok] arch=sm_{sm} {cu_so} & {ref_so}", flush=True)
    return lib_cu, lib_ref


def run_gate0(s0: dict, lib_cu, lib_ref, token: str):
    nr = 4096
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        w_buf, s_buf = fetch_batch_arrays(
            s0["url"], s0["w_off"], s0["s_off"], 0, nr, s0["hd"], s0["nsc"], pool, token
        )
    out_buf = bytearray(nr * s0["row_bytes"])
    w_arr = (ctypes.c_uint8 * len(w_buf)).from_buffer(w_buf)
    s_arr = (ctypes.c_uint8 * len(s_buf)).from_buffer(s_buf)
    o_arr = (ctypes.c_uint8 * len(out_buf)).from_buffer(out_buf)

    t0 = time.perf_counter()
    rc = lib_cu.quantize_engram_v2_cuda(w_arr, s_arr, o_arr, nr)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"CUDA quantize failed rc={rc}"

    stats = (ctypes.c_double * 5)()
    rc2 = lib_ref.ref_pack_and_eval(w_arr, s_arr, o_arr, nr, s0["hd"], stats)
    assert rc2 == 0, f"ref eval failed rc={rc2}"

    rel_c, rel_cu, rel_e4, nan_cnt, exact_rate = [stats[i] for i in range(5)]
    print(
        f"[GATE 0] rows={nr} time={dt_ms:.2f}ms | rel_f32(C)={rel_c*100:.4f}% "
        f"rel_f32(CUDA)={rel_cu*100:.4f}% rel_e4m3(CUDA)={rel_e4*100:.4f}% "
        f"nan={int(nan_cnt)} exact_byte={exact_rate*100:.3f}%",
        flush=True,
    )
    assert nan_cnt == 0, f"NaN/Inf detected: {nan_cnt}"
    assert rel_cu < 0.082, f"CUDA rel_f32 too high: {rel_cu}"
    assert rel_e4 < 0.086, f"CUDA rel_e4 too high: {rel_e4}"
    assert abs(rel_cu - rel_c) < 0.0002, f"CUDA vs C mismatch: {rel_cu} vs {rel_c}"
    print("[GATE 0 PASS] bit/accuracy verified!", flush=True)


def part_layout(n_rows: int, n_parts: int):
    base = n_rows // n_parts
    rem = n_rows % n_parts
    out = []
    pos = 0
    for k in range(1, n_parts + 1):
        cnt = base + (1 if k <= rem else 0)
        out.append((k, pos, pos + cnt, cnt))
        pos += cnt
    assert pos == n_rows
    return out


def upload_one_file(api, dst_repo: str, local_path: str, repo_path: str, msg: str, allow_xet_fallback: bool = True):
    last_err = None
    for attempt in range(8):
        try:
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=dst_repo,
                repo_type="model",
                commit_message=msg,
            )
            return
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (401, 403, 413, 422):
                raise RuntimeError(f"fatal HF HTTP {status} uploading {repo_path}: {e}") from e
            last_err = e
            wait = min(120.0, 5.0 * (2**attempt))
            print(f"[upload retry {attempt+1}] {repo_path} HTTP {status}: {e} -> sleep {wait:.1f}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            err_s = repr(e)
            if any(code in err_s for code in ("401", "403", "413", "422")):
                raise RuntimeError(f"fatal HF error uploading {repo_path}: {e}") from e
            if allow_xet_fallback and os.environ.get("HF_HUB_DISABLE_XET") != "1" and (
                "xet" in err_s.lower() or "cas" in err_s.lower() or "bridge" in err_s.lower()
            ):
                print(f"[xet fallback] switching to LFS (HF_HUB_DISABLE_XET=1) for {repo_path} after: {e}", flush=True)
                os.environ["HF_HUB_DISABLE_XET"] = "1"
                allow_xet_fallback = False
                continue
            last_err = e
            wait = min(120.0, 5.0 * (2**attempt))
            print(f"[upload retry {attempt+1}] {repo_path}: {e} -> sleep {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"upload failed permanently for {repo_path}: {last_err}")


def generate_part_file(shard: dict, k: int, n_parts: int, r0: int, r1: int, lib_cu, pool, full_hasher, token: str):
    ei = shard["ei"]
    n_rows = shard["n_rows"]
    hd = shard["hd"]
    nsc = shard["nsc"]
    rb = shard["row_bytes"]
    pname = f"engram_{ei}.engram4.part{k:02d}-of-{n_parts:02d}"
    tmp_write = f"/tmp/{pname}.tmp"
    tmp_path = f"/tmp/{pname}"
    part_hasher = hashlib.sha256()
    exp_bytes = (32 if k == 1 else 0) + (r1 - r0) * rb
    t_gen0 = time.perf_counter()
    out_buf = bytearray(SUB_ROWS * rb)

    try:
        with open(tmp_write, "wb") as f:
            if k == 1:
                hdr = struct.pack("<IIQ4I", 0x34455344, 2, n_rows, hd, 0, 0, 0)
                assert len(hdr) == 32
                f.write(hdr)
                part_hasher.update(hdr)
                if full_hasher is not None:
                    full_hasher.update(hdr)

            for cur in range(r0, r1, SUB_ROWS):
                nr = min(SUB_ROWS, r1 - cur)
                w_buf, s_buf = fetch_batch_arrays(shard["url"], shard["w_off"], shard["s_off"], cur, nr, hd, nsc, pool, token)
                w_arr = (ctypes.c_uint8 * len(w_buf)).from_buffer(w_buf)
                s_arr = (ctypes.c_uint8 * len(s_buf)).from_buffer(s_buf)
                o_arr = (ctypes.c_uint8 * (nr * rb)).from_buffer(out_buf)
                rc = lib_cu.quantize_engram_v2_cuda(w_arr, s_arr, o_arr, nr)
                if rc != 0:
                    raise RuntimeError(f"CUDA quantize error rc={rc} at {pname} row={cur}")
                mv = memoryview(out_buf)[: nr * rb]
                f.write(mv)
                part_hasher.update(mv)
                if full_hasher is not None:
                    full_hasher.update(mv)

        got_sz = os.path.getsize(tmp_write)
        if got_sz != exp_bytes:
            raise RuntimeError(f"size mismatch {pname}: got {got_sz} != exp {exp_bytes}")
        os.replace(tmp_write, tmp_path)
    except Exception:
        if os.path.exists(tmp_write):
            os.remove(tmp_write)
        raise
    dt = time.perf_counter() - t_gen0
    print(
        f"[gen ok] {pname} | rows=[{r0},{r1}) bytes={got_sz} ({got_sz/1e9:.3f} GB) in {dt:.1f}s ({got_sz/1e6/dt:.1f} MB/s)",
        flush=True,
    )
    return pname, tmp_path, exp_bytes, part_hasher.hexdigest()


def parse_args():
    ap = argparse.ArgumentParser(description="Stream official HF Engram FP8 weights -> IQ4_NL DSE4v2 -> HF repo")
    ap.add_argument("--source-repo", required=True, help="Official HF repo ID, e.g. deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--target-repo", required=True, help="Target HF GGUF repo ID")
    ap.add_argument("--n-parts", type=int, default=20, help="Split parts per Engram shard (default: 20)")
    ap.add_argument("--mode", choices=["all", "gate0", "part1"], default="all", help="Execution mode (default: all)")
    ap.add_argument(
        "--shards",
        default="0:1:model-00047-of-00048.safetensors,1:14:model-00048-of-00048.safetensors",
        help="Comma-separated <ei>:<layer_id>:<shard_filename> specs",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    global HfApi, get_token, hf_hub_url, HfHubHTTPError, requests
    from huggingface_hub import HfApi as _HfApi, get_token as _get_token, hf_hub_url as _hf_hub_url
    from huggingface_hub.errors import HfHubHTTPError as _HfHubHTTPError
    import requests as _requests
    HfApi, get_token, hf_hub_url, HfHubHTTPError, requests = _HfApi, _get_token, _hf_hub_url, _HfHubHTTPError, _requests

    tok = os.environ.get("HF_TOKEN") or get_token()

    for stale in glob.glob("/tmp/engram_*.part*"):
        os.remove(stale)

    shards = discover_shards(args.source_repo, args.shards, tok)
    lib_cu, lib_ref = compile_libs()
    run_gate0(shards[0], lib_cu, lib_ref, tok)
    if args.mode == "gate0":
        return

    assert tok, "HF token not found in HF_TOKEN or ~/.cache/huggingface/token"
    api = HfApi(token=tok)
    me = api.whoami()
    print(f"[hf auth ok] user={me.get('name')}", flush=True)

    rem_tree = {
        f.path: (getattr(f, "size", None), f.lfs.sha256 if getattr(f, "lfs", None) else None)
        for f in api.list_repo_tree(args.target_repo, recursive=False, expand=True)
    }

    dl_pool = concurrent.futures.ThreadPoolExecutor(max_workers=DL_WORKERS)
    part_records = {}
    full_records = {}

    s0 = shards[0]
    p1_name = f"engram_{s0['ei']}.engram4.part01-of-{args.n_parts:02d}"
    k1, r0_1, r1_1, cnt_1 = part_layout(s0["n_rows"], args.n_parts)[0]
    exp1 = 32 + cnt_1 * s0["row_bytes"]

    if p1_name in rem_tree and rem_tree[p1_name][0] == exp1 and rem_tree[p1_name][1]:
        print(f"[resume skip] {p1_name} already on HF ({exp1} B, sha={rem_tree[p1_name][1][:12]}...)", flush=True)
        part_records[p1_name] = (exp1, rem_tree[p1_name][1])
        first_done_by_us = False
    else:
        fh0 = hashlib.sha256()
        pname, tmp_path, exp_b, p_sha = generate_part_file(s0, k1, args.n_parts, r0_1, r1_1, lib_cu, dl_pool, fh0, tok)
        t_up0 = time.perf_counter()
        upload_one_file(api, args.target_repo, tmp_path, pname, f"Add DSE4v2 (IQ4_NL) {pname}", allow_xet_fallback=True)
        dt_up = time.perf_counter() - t_up0
        os.remove(tmp_path)
        print(f"[PART 1 UPLOAD OK] {pname} in {dt_up:.1f}s ({exp_b/1e6/dt_up:.1f} MB/s) | sha={p_sha[:12]}...", flush=True)
        part_records[pname] = (exp_b, p_sha)
        full_records[f"engram_{s0['ei']}.engram4_hasher"] = fh0
        first_done_by_us = True

    if args.mode == "part1":
        dl_pool.shutdown()
        return

    upload_q = queue.Queue(maxsize=1)
    upload_errors = []

    def uploader_worker():
        while True:
            item = upload_q.get()
            if item is None:
                upload_q.task_done()
                break
            pname, tmp_path, exp_b, p_sha = item
            try:
                t_up0 = time.perf_counter()
                upload_one_file(api, args.target_repo, tmp_path, pname, f"Add DSE4v2 (IQ4_NL) {pname}")
                dt_up = time.perf_counter() - t_up0
                print(f"[upload ok] {pname} ({exp_b/1e9:.3f} GB) in {dt_up:.1f}s ({exp_b/1e6/dt_up:.1f} MB/s)", flush=True)
                part_records[pname] = (exp_b, p_sha)
            except Exception as e:
                upload_errors.append((pname, repr(e)))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                upload_q.task_done()

    up_th = threading.Thread(target=uploader_worker, daemon=True)
    up_th.start()

    try:
        for s in shards:
            ei = s["ei"]
            layout = part_layout(s["n_rows"], args.n_parts)
            if ei == s0["ei"]:
                fh = full_records.get(f"engram_{ei}.engram4_hasher")
                continuous = first_done_by_us and (fh is not None)
            else:
                fh = hashlib.sha256()
                continuous = True

            for k, r0, r1, cnt in layout:
                if ei == s0["ei"] and k == 1:
                    continue
                if upload_errors:
                    raise RuntimeError(f"uploader failed: {upload_errors}")
                pname = f"engram_{ei}.engram4.part{k:02d}-of-{args.n_parts:02d}"
                exp_b = (32 if k == 1 else 0) + cnt * s["row_bytes"]
                if pname in rem_tree and rem_tree[pname][0] == exp_b and rem_tree[pname][1]:
                    print(f"[resume skip] {pname} already on HF ({exp_b} B)", flush=True)
                    part_records[pname] = (exp_b, rem_tree[pname][1])
                    continuous = False
                    fh = None
                    continue
                pname, tmp_path, exp_b, p_sha = generate_part_file(
                    s, k, args.n_parts, r0, r1, lib_cu, dl_pool, fh if continuous else None, tok
                )
                upload_q.put((pname, tmp_path, exp_b, p_sha))

            if continuous and fh is not None:
                full_records[f"engram_{ei}.engram4"] = fh.hexdigest()
    finally:
        upload_q.put(None)
        up_th.join()
        dl_pool.shutdown()

    if upload_errors:
        raise RuntimeError(f"upload errors: {upload_errors}")

    final_tree = {
        f.path: (getattr(f, "size", None), f.lfs.sha256 if getattr(f, "lfs", None) else None)
        for f in api.list_repo_tree(args.target_repo, recursive=False, expand=True)
    }

    lines = []
    for s in shards:
        fname = f"engram_{s['ei']}.engram4"
        if fname in full_records:
            lines.append(f"{full_records[fname]}  {fname}")
    for s in shards:
        ei = s["ei"]
        total_b = 0
        for k, r0, r1, cnt in part_layout(s["n_rows"], args.n_parts):
            pname = f"engram_{ei}.engram4.part{k:02d}-of-{args.n_parts:02d}"
            exp_b = (32 if k == 1 else 0) + cnt * s["row_bytes"]
            assert pname in final_tree, f"missing on remote: {pname}"
            rsz, rsha = final_tree[pname]
            assert rsz == exp_b, f"remote size mismatch for {pname}: {rsz} != {exp_b}"
            rec_b, rec_sha = part_records[pname]
            assert rsha == rec_sha, f"remote sha mismatch for {pname}: {rsha} != {rec_sha}"
            total_b += exp_b
            lines.append(f"{rec_sha}  {pname}")
        exp_full = 32 + s["n_rows"] * s["row_bytes"]
        assert total_b == exp_full, f"total mismatch {ei}: {total_b} != {exp_full}"
        print(f"[verified shard {ei}] {args.n_parts}/{args.n_parts} parts present, {total_b} B, sha256 exact match!", flush=True)

    sums_path = "/tmp/SHA256SUMS.engram4"
    with open(sums_path, "w") as sf:
        sf.write("\n".join(lines) + "\n")
    upload_one_file(api, args.target_repo, sums_path, "SHA256SUMS.engram4", f"Add SHA256SUMS.engram4 for DSE4v2 {len(shards)*args.n_parts} parts")
    os.remove(sums_path)
    print(f"[ALL DONE] {len(shards)*args.n_parts}/{len(shards)*args.n_parts} parts + SHA256SUMS.engram4 uploaded & verified!", flush=True)


if __name__ == "__main__":
    main()
