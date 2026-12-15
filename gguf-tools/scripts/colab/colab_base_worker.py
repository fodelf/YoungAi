#!/usr/bin/env python3
"""Colab GPU 3-stage parallel worker: Download || Quantize || Streaming FIFO v41_to_gguf -> Split -> Verify -> HF Upload."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import queue
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request

# Lazy-imported after --help parsing (available on Colab runtime; not required locally for --help).
HfApi = None
get_token = None
hf_hub_download = None
hf_hub_url = None

QOUT_DIR = "/tmp/qout"
QSTREAM_DIR = "/tmp/qstream"
QREADY_DIR = "/tmp/qready"
QDONE_DIR = "/tmp/qdone"
HDR_DIR = "/tmp/hf_headers"
DL_CURR_DIR = "/tmp/dl_curr"
DL_PREFETCH_DIR = "/tmp/dl_prefetch"
PARTS_DIR = "/tmp/gguf_parts"
FIFO_PATH = "/tmp/gguf.fifo"

V41_QUANT = "/tmp/ds4-src/gguf-tools/quantize/v41_quantize"
V41_GGUF_STREAM = "/tmp/ds4-src-stream/gguf-tools/quantize/v41_to_gguf"
ENGRAM_CONSTS = "/tmp/consts/engram_consts.bin"
TOK_CONSTS = "/tmp/consts/tokenizer_consts.bin"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def disk_free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 1e9


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_st_header(path: str):
    with open(path, "rb") as f:
        hb = f.read(8)
        hl = struct.unpack("<Q", hb)[0]
        hj = f.read(hl)
    return 8 + hl, hb + hj, json.loads(hj)


def is_full_on_disk(path: str, expected_size: int) -> bool:
    if not os.path.exists(path):
        return False
    st = os.stat(path)
    return st.st_size == expected_size and st.st_blocks * 512 >= int(expected_size * 0.9)


def iter_proc_cmdlines():
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            yield pid, raw
        except OSError:
            continue


def handoff_previous(hf_dir: str) -> None:
    my_pid = os.getpid()
    killed = []
    for pid, cmd in iter_proc_cmdlines():
        if pid == my_pid:
            continue
        if "colab_base_worker.py" in cmd or V41_GGUF_STREAM in cmd:
            log(f"Stopping previous worker PID {pid}: {cmd}")
            try:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except OSError:
                pass
    if killed:
        time.sleep(2)
        for pid in killed:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    while True:
        active = [(pid, cmd) for pid, cmd in iter_proc_cmdlines() if V41_QUANT in cmd]
        if not active:
            break
        log(f"Waiting for in-flight v41_quantize PID {active[0][0]} to finish active layer...")
        time.sleep(5)

    for d in (DL_CURR_DIR, DL_PREFETCH_DIR, PARTS_DIR):
        shutil.rmtree(d, ignore_errors=True)
    for d in (QOUT_DIR, hf_dir, QSTREAM_DIR):
        if os.path.exists(d):
            for fn in os.listdir(d):
                if fn.startswith(".ready_") or fn.endswith(
                    (".part", ".dl_tmp", ".sparse_tmp", ".hdr_tmp", ".tail_tmp", ".vis_tmp", ".writing")
                ):
                    p = os.path.join(d, fn)
                    if os.path.isfile(p) or os.path.islink(p):
                        os.remove(p)


def restore_stub(hf_dir: str, fn: str) -> None:
    dst = os.path.join(hf_dir, fn)
    stub = os.path.join(HDR_DIR, fn)
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(stub):
        return
    tmp = dst + ".hdr_tmp"
    shutil.copy2(stub, tmp)
    os.replace(tmp, dst)


def download_shard_to(source_repo: str, fn: str, dest_path: str, work_dir: str, expected_size: int) -> None:
    os.makedirs(work_dir, exist_ok=True)
    for attempt in range(1, 6):
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
            os.makedirs(work_dir, exist_ok=True)
            t0 = time.time()
            dl_path = hf_hub_download(repo_id=source_repo, filename=fn, local_dir=work_dir)
            sz = os.path.getsize(dl_path)
            if sz != expected_size:
                raise RuntimeError(f"Size mismatch for {fn}: got {sz}, expected {expected_size}")
            tmp_dst = dest_path + ".dl_tmp"
            shutil.move(dl_path, tmp_dst)
            os.replace(tmp_dst, dest_path)
            shutil.rmtree(work_dir, ignore_errors=True)
            dt = time.time() - t0
            log(f"Downloaded {fn}: {sz} B in {dt:.1f}s ({sz/1e6/max(dt, 0.1):.1f} MB/s)")
            return
        except Exception as e:
            log(f"Download retry {attempt}/5 for {fn} failed: {e}")
            if attempt == 5:
                raise
            time.sleep(min(30, 3 * attempt))


def http_range_sparse(source_repo: str, hf_dir: str, fn: str, full_sz: int, ranges: list, min_real_bytes: int, max_real_bytes: int) -> None:
    p = os.path.join(hf_dir, fn)
    hdr_stub = os.path.join(HDR_DIR, fn)
    _, hdr_bytes, _ = parse_st_header(hdr_stub)
    token = os.environ.get("HF_TOKEN") or get_token()
    url = hf_hub_url(source_repo, fn)
    tmp = p + ".tail_tmp"
    for attempt in range(1, 6):
        try:
            with open(tmp, "wb") as dst:
                dst.truncate(full_sz)
                dst.seek(0)
                dst.write(hdr_bytes)
                for abs_start, abs_end in ranges:
                    exp_len = abs_end - abs_start
                    headers = {"Range": f"bytes={abs_start}-{abs_end - 1}"}
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        if resp.status != 206:
                            raise RuntimeError(f"Expected 206 for {fn}, got {resp.status}")
                        dst.seek(abs_start)
                        got = 0
                        while True:
                            buf = resp.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                            got += len(buf)
                        if got != exp_len:
                            raise RuntimeError(f"Short range for {fn}: got {got} != {exp_len}")
            tst = os.stat(tmp)
            real_b = tst.st_blocks * 512
            if tst.st_size != full_sz or real_b < min_real_bytes or real_b >= max_real_bytes:
                raise RuntimeError(f"Sparse check failed {fn}: size={tst.st_size}, real={real_b}")
            os.replace(tmp, p)
            return
        except Exception as e:
            log(f"Range retry {attempt}/5 for {fn} failed: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt == 5:
                raise
            time.sleep(min(30, 3 * attempt))


def ensure_vision_sparse_shard(source_repo: str, hf_dir: str, fn: str, shard_sizes: dict) -> None:
    p = os.path.join(hf_dir, fn)
    full_sz = shard_sizes[fn]
    if is_full_on_disk(p, full_sz):
        return
    if os.path.exists(p):
        st = os.stat(p)
        if st.st_size == full_sz and 1_000_000 <= st.st_blocks * 512 < 200_000_000:
            return
    data0, _, hdr = parse_st_header(os.path.join(HDR_DIR, fn))
    vis = sorted(
        [(v["data_offsets"][0], v["data_offsets"][1]) for k, v in hdr.items() if k != "__metadata__" and not k.startswith("layers.")]
    )
    assert vis, f"Expected non-layer tensors in {fn}"
    merged = []
    tot_bytes = 0
    for a, b in vis:
        tot_bytes += b - a
        sa, sb = data0 + a, data0 + b
        if merged and merged[-1][1] == sa:
            merged[-1] = (merged[-1][0], sb)
        else:
            merged.append((sa, sb))
    http_range_sparse(
        source_repo, hf_dir, fn, full_sz, merged, min_real_bytes=int(tot_bytes * 0.9), max_real_bytes=max(100_000_000, tot_bytes * 2)
    )


def ensure_engram_sparse_shard(source_repo: str, hf_dir: str, fn: str, full_sz: int) -> None:
    p = os.path.join(hf_dir, fn)
    data0, _, hdr = parse_st_header(os.path.join(HDR_DIR, fn))
    keep = sorted(
        [(v["data_offsets"][0], v["data_offsets"][1]) for k, v in hdr.items() if k != "__metadata__" and ".embed." not in k]
    )
    tail_start = data0 + keep[0][0]
    tail_end = data0 + keep[-1][1]
    assert tail_end == full_sz, f"{fn} tail_end {tail_end} != {full_sz}"
    expected_tail = tail_end - tail_start
    if os.path.exists(p):
        st = os.stat(p)
        if st.st_size == full_sz and int(expected_tail * 0.9) <= st.st_blocks * 512 < max(300_000_000, expected_tail * 2):
            return
    http_range_sparse(
        source_repo, hf_dir, fn, full_sz, [(tail_start, tail_end)], min_real_bytes=int(expected_tail * 0.9), max_real_bytes=max(300_000_000, expected_tail * 2)
    )
    log(f"Built sparse {fn} ({expected_tail/1e6:.2f} MB tail)")


def discover_shard_layout(hf_dir: str):
    idx_path = os.path.join(hf_dir, "model.safetensors.index.json")
    wm = json.load(open(idx_path, "r"))["weight_map"]
    by_shard = defaultdict(list)
    layer_to_shard = {}
    engram_shards = set()
    mtp_shards = set()

    for k, sh in wm.items():
        by_shard[sh].append(k)
        if k.startswith("layers.") and ".ffn.experts.0.w1.weight" in k:
            L = int(k.split(".")[1])
            layer_to_shard[L] = sh
        elif ".engram.embed." in k:
            engram_shards.add(sh)
        elif k.startswith("mtp."):
            mtp_shards.add(sh)

    n_layers = max(layer_to_shard.keys()) + 1
    assert len(layer_to_shard) == n_layers, f"Missing layer shards: {len(layer_to_shard)} != {n_layers}"
    layer_shards_set = set(layer_to_shard.values())
    vision_layer_shards = sorted(
        sh for sh in layer_shards_set if any(not t.startswith("layers.") for t in by_shard[sh])
    )
    common_only_shards = sorted(
        sh for sh in by_shard if sh not in layer_shards_set and sh not in engram_shards and sh not in mtp_shards
    )
    return {
        "n_layers": n_layers,
        "layer_to_shard": layer_to_shard,
        "vision_layer_shards": vision_layer_shards,
        "engram_shards": sorted(engram_shards),
        "mtp_shards": sorted(mtp_shards),
        "common_only_shards": common_only_shards,
    }


def run_v41_quantize(hf_dir: str, quant_extra_args: list, layers_arg: str, no_common: bool) -> None:
    cmd = [V41_QUANT, hf_dir, QOUT_DIR] + quant_extra_args + ["--layers", layers_arg]
    if no_common:
        cmd.append("--no-common")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(f"  [q] {line}", end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"v41_quantize --layers {layers_arg} failed with exit code {rc}")
    log(f"v41_quantize --layers {layers_arg} finished in {time.time() - t0:.1f}s")


def load_expected_sha(sha_path: str, base_name: str, n_parts: int) -> dict:
    hashes = {}
    with open(sha_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            digest, fname = line.split(None, 1)
            hashes[fname] = digest
    for i in range(1, n_parts + 1):
        pn = f"{base_name}.part{i:02d}-of-{n_parts:02d}"
        assert pn in hashes, f"Missing {pn} in {sha_path}"
    return hashes


def upload_one_part(api, target_repo: str, part_idx: int, n_parts: int, part_path: str, part_name: str, part_sz: int) -> None:
    use_plain_s3 = False
    for attempt in range(1, 7):
        t0 = time.time()
        try:
            if not use_plain_s3:
                api.upload_file(
                    path_or_fileobj=part_path,
                    path_in_repo=part_name,
                    repo_id=target_repo,
                    repo_type="model",
                    commit_message=f"Add base GGUF {part_name} ({part_idx}/{n_parts})",
                )
            else:
                code = (
                    "import os, sys; os.environ['HF_HUB_DISABLE_XET']='1'; "
                    "from huggingface_hub import HfApi; "
                    "HfApi().upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], "
                    "repo_id=sys.argv[3], repo_type='model', commit_message=sys.argv[4])"
                )
                subprocess.run(
                    [sys.executable, "-c", code, part_path, part_name, target_repo, f"Add base GGUF {part_name} ({part_idx}/{n_parts})"],
                    check=True,
                )
            dt = time.time() - t0
            log(f"[UPLOAD OK] {part_name} ({part_idx}/{n_parts}, {part_sz} B) in {dt:.1f}s ({part_sz/1e6/max(dt, 0.1):.1f} MB/s)")
            if os.path.exists(part_path):
                os.remove(part_path)
            return
        except Exception as e:
            log(f"Upload retry {attempt}/6 for {part_name} failed: {e}")
            if attempt >= 2:
                use_plain_s3 = True
            if attempt == 6:
                raise
            time.sleep(min(60, 5 * attempt))


def touch(path: str) -> None:
    with open(path, "wb"):
        pass


def parse_args():
    ap = argparse.ArgumentParser(description="Colab 3-stage parallel quantize -> FIFO GGUF split -> verify -> HF upload worker")
    ap.add_argument("--source-repo", required=True, help="Official HF repo ID")
    ap.add_argument("--target-repo", required=True, help="Destination HF GGUF repo ID")
    ap.add_argument("--base-name", required=True, help="Base GGUF filename, e.g. ...gguf")
    ap.add_argument("--hf-dir", required=True, help="Exact Spark HF dir path to recreate on Colab")
    ap.add_argument("--sha256sums", default="/tmp/SHA256SUMS", help="SHA256SUMS path on Colab")
    ap.add_argument("--sizes-json", default="/tmp/shard_sizes.json", help="shard_sizes.json path on Colab")
    ap.add_argument("--qout-headers-tar", default="/tmp/colab_qout_headers.tar.gz", help="Quantized header stubs tarball")
    ap.add_argument("--n-parts", type=int, default=40, help="Number of GGUF split parts (default: 40)")
    ap.add_argument("--total-bytes", type=int, required=True, help="Exact total byte size of full unsplit GGUF")
    ap.add_argument("--quant-args", default="--skel q4k --mtp-vq --vq-nc 4096 --vq-nc-layers 0:14=8192 --vq-shared-cb --vq-cb-fp8", help="v41_quantize recipe args")
    ap.add_argument("--exp-l00", default="", help="Optional expected SHA256 for model-layer00.safetensors")
    ap.add_argument("--exp-l14", default="", help="Optional expected SHA256 for model-layer14.safetensors")
    ap.add_argument("--exp-common", default="", help="Optional expected SHA256 for model-common.safetensors")
    ap.add_argument("--gate0-only", action="store_true", help="Quantize & verify L00 only, then exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    global HfApi, get_token, hf_hub_download, hf_hub_url
    from huggingface_hub import HfApi as _HfApi, get_token as _get_token, hf_hub_download as _hf_hub_download, hf_hub_url as _hf_hub_url
    HfApi, get_token, hf_hub_download, hf_hub_url = _HfApi, _get_token, _hf_hub_download, _hf_hub_url

    quant_extra_args = shlex.split(args.quant_args)
    hf_dir = args.hf_dir.rstrip("/")
    tok = os.environ.get("HF_TOKEN") or get_token()

    log("=== Colab Parallel 3-Stage Base Worker Start ===")
    handoff_previous(hf_dir)

    with open(args.sizes_json, "r") as f:
        shard_sizes = json.load(f)
    layout = discover_shard_layout(hf_dir)
    n_layers = layout["n_layers"]
    layer_to_shard = layout["layer_to_shard"]

    if args.gate0_only:
        l0_fn = layer_to_shard[0]
        dst = os.path.join(hf_dir, l0_fn)
        if not is_full_on_disk(dst, shard_sizes[l0_fn]):
            download_shard_to(args.source_repo, l0_fn, dst, DL_CURR_DIR, shard_sizes[l0_fn])
        run_v41_quantize(hf_dir, quant_extra_args, "0:1", no_common=True)
        p0 = os.path.join(QOUT_DIR, "model-layer00.safetensors")
        h0 = sha256_file(p0)
        log(f"Gate-0 L00 SHA256: {h0}")
        if args.exp_l00:
            assert h0 == args.exp_l00, f"Gate-0 L00 mismatch: {h0} != {args.exp_l00}"
            log("GATE0_L00_BIT_EXACT_PASS")
        return

    os.makedirs(QSTREAM_DIR, exist_ok=True)
    os.makedirs(QREADY_DIR, exist_ok=True)
    os.makedirs(QDONE_DIR, exist_ok=True)
    os.makedirs(PARTS_DIR, exist_ok=True)

    log("--- Phase A: Common quantization + sparse vision/engram prep ---")
    for fn in layout["engram_shards"]:
        ensure_engram_sparse_shard(args.source_repo, hf_dir, fn, shard_sizes[fn])
        for target_dir in (QOUT_DIR, QSTREAM_DIR):
            sym = os.path.join(target_dir, fn)
            if os.path.lexists(sym):
                os.remove(sym)
            os.symlink(os.path.join(hf_dir, fn), sym)

    for fn in layout["mtp_shards"]:
        dst = os.path.join(hf_dir, fn)
        if not is_full_on_disk(dst, shard_sizes[fn]):
            download_shard_to(args.source_repo, fn, dst, DL_CURR_DIR, shard_sizes[fn])

    common_ready_mark = os.path.join(QREADY_DIR, "model-common.safetensors")
    common_in_stream = os.path.join(QSTREAM_DIR, "model-common.safetensors")
    common_in_qout = os.path.join(QOUT_DIR, "model-common.safetensors")

    if not (os.path.exists(common_in_stream) and os.path.exists(common_ready_mark) and os.path.getsize(common_in_stream) > 100_000_000):
        if not os.path.exists(common_in_qout):
            for fn in layout["common_only_shards"]:
                dst = os.path.join(hf_dir, fn)
                if not is_full_on_disk(dst, shard_sizes[fn]):
                    download_shard_to(args.source_repo, fn, dst, DL_CURR_DIR, shard_sizes[fn])

            log(f"Fetching sparse vision slices for {len(layout['vision_layer_shards'])} shards...")
            with ThreadPoolExecutor(max_workers=4) as vpool:
                futs = [
                    vpool.submit(ensure_vision_sparse_shard, args.source_repo, hf_dir, fn, shard_sizes)
                    for fn in layout["vision_layer_shards"]
                ]
                for fut in futs:
                    fut.result()
            run_v41_quantize(hf_dir, quant_extra_args, "0:0", no_common=False)

    for fn in layout["common_only_shards"]:
        restore_stub(hf_dir, fn)

    log("--- Phase B: Launching Parallel GGUF Stream + Upload ---")
    tmp_hdr_extract = "/tmp/qstream_hdrs_tmp"
    shutil.rmtree(tmp_hdr_extract, ignore_errors=True)
    os.makedirs(tmp_hdr_extract, exist_ok=True)
    subprocess.run(["tar", "-xzf", args.qout_headers_tar, "-C", tmp_hdr_extract], check=True)
    for fn in os.listdir(tmp_hdr_extract):
        rdy = os.path.join(QREADY_DIR, fn)
        dst_s = os.path.join(QSTREAM_DIR, fn)
        if os.path.exists(rdy) or (os.path.exists(dst_s) and os.path.getsize(dst_s) > 100_000_000):
            continue
        shutil.move(os.path.join(tmp_hdr_extract, fn), dst_s)
    shutil.rmtree(tmp_hdr_extract, ignore_errors=True)

    for item in ["config.json", "inference", "tokenizer.json"] + layout["engram_shards"]:
        src_item = os.path.join(hf_dir, item)
        if not os.path.exists(src_item):
            continue
        sym = os.path.join(QSTREAM_DIR, item)
        if os.path.lexists(sym):
            os.remove(sym)
        os.symlink(src_item, sym)

    for fn in layout["engram_shards"]:
        assert os.path.realpath(os.path.join(QSTREAM_DIR, fn)) == os.path.join(hf_dir, fn)

    if not os.path.exists(common_ready_mark):
        hc = sha256_file(common_in_qout)
        if args.exp_common:
            assert hc == args.exp_common, f"model-common SHA-256 mismatch: {hc} != {args.exp_common}"
        log(f"model-common BIT-EXACT VERIFIED: {hc}")
        os.replace(common_in_qout, common_in_stream)
        touch(common_ready_mark)
        touch(os.path.join(QDONE_DIR, "common"))

    cached_layers = []
    for L in range(n_layers):
        fn = f"model-layer{L:02d}.safetensors"
        done_m = os.path.join(QDONE_DIR, f"L{L:02d}")
        qout_p = os.path.join(QOUT_DIR, fn)
        qstr_p = os.path.join(QSTREAM_DIR, fn)
        rdy_m = os.path.join(QREADY_DIR, fn)
        raw_fn = layer_to_shard[L]

        if os.path.exists(rdy_m) and os.path.exists(qstr_p) and os.path.getsize(qstr_p) > 100_000_000:
            restore_stub(hf_dir, raw_fn)
            touch(done_m)
            cached_layers.append(L)
        elif os.path.exists(qout_p) and os.path.getsize(qout_p) > 100_000_000:
            if L == 0 and args.exp_l00:
                h = sha256_file(qout_p)
                assert h == args.exp_l00, f"L00 SHA-256 mismatch: {h}"
            elif L == 14 and args.exp_l14:
                h = sha256_file(qout_p)
                assert h == args.exp_l14, f"L14 SHA-256 mismatch: {h}"
            os.replace(qout_p, qstr_p)
            touch(rdy_m)
            touch(done_m)
            restore_stub(hf_dir, raw_fn)
            cached_layers.append(L)
        else:
            if os.path.exists(rdy_m):
                os.remove(rdy_m)
            if os.path.exists(done_m):
                os.remove(done_m)
            if not is_full_on_disk(os.path.join(hf_dir, raw_fn), shard_sizes[raw_fn]):
                restore_stub(hf_dir, raw_fn)

    log(f"Pre-completed layers ready in /tmp/qstream: {len(cached_layers)} ({cached_layers})")

    hashes = load_expected_sha(args.sha256sums, args.base_name, args.n_parts)
    api = HfApi(token=tok)
    remote_sizes = {
        f.path: getattr(f, "size", None)
        for f in api.list_repo_tree(args.target_repo, recursive=False)
        if getattr(f, "size", None) is not None
    }

    if os.path.exists(FIFO_PATH):
        os.remove(FIFO_PATH)
    os.mkfifo(FIFO_PATH)

    upload_q: queue.Queue = queue.Queue(maxsize=12)
    stream_err = []
    upload_err = []

    def uploader_worker():
        try:
            while True:
                item = upload_q.get()
                if item is None:
                    upload_q.task_done()
                    break
                part_idx, part_path, part_name, part_sz = item
                try:
                    upload_one_part(api, args.target_repo, part_idx, args.n_parts, part_path, part_name, part_sz)
                finally:
                    upload_q.task_done()
        except Exception as e:
            upload_err.append(e)
            log(f"FATAL uploader error: {e}")

    log_f = open("/tmp/v41_to_gguf_stream.log", "w")
    stream_proc = subprocess.Popen(
        [V41_GGUF_STREAM, QSTREAM_DIR, ENGRAM_CONSTS, TOK_CONSTS, FIFO_PATH, hf_dir],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    fifo_opened = threading.Event()

    def fifo_unblocker():
        stream_proc.wait()
        if not fifo_opened.is_set() and os.path.exists(FIFO_PATH):
            try:
                fd = os.open(FIFO_PATH, os.O_WRONLY | os.O_NONBLOCK)
                os.close(fd)
            except OSError:
                pass

    threading.Thread(target=fifo_unblocker, daemon=True).start()

    base_part_sz = args.total_bytes // args.n_parts
    rem_bytes = args.total_bytes % args.n_parts

    def fifo_reader_worker():
        full_hasher = hashlib.sha256()
        total_read = 0
        try:
            with open(FIFO_PATH, "rb") as fifo:
                fifo_opened.set()
                for i in range(1, args.n_parts + 1):
                    if upload_err:
                        raise RuntimeError(f"Uploader aborted: {upload_err[0]}")
                    part_sz = base_part_sz + (1 if i <= rem_bytes else 0)
                    part_name = f"{args.base_name}.part{i:02d}-of-{args.n_parts:02d}"
                    skip_upload = remote_sizes.get(part_name) == part_sz
                    part_path = os.path.join(PARTS_DIR, part_name)
                    tmp_part_path = part_path + ".writing"
                    part_hasher = hashlib.sha256()

                    out_f = None if skip_upload else open(tmp_part_path, "wb")
                    try:
                        rem = part_sz
                        while rem > 0:
                            chunk = fifo.read(min(4 * 1024 * 1024, rem))
                            if not chunk:
                                raise RuntimeError(f"Unexpected FIFO EOF at part {i:02d} (rem={rem})")
                            part_hasher.update(chunk)
                            full_hasher.update(chunk)
                            if out_f is not None:
                                out_f.write(chunk)
                            rem -= len(chunk)
                            total_read += len(chunk)
                    finally:
                        if out_f is not None:
                            out_f.close()

                    got_sha = part_hasher.hexdigest()
                    exp_sha = hashes[part_name]
                    if got_sha != exp_sha:
                        raise RuntimeError(f"SHA-256 mismatch on {part_name}: got={got_sha} != {exp_sha}")

                    if skip_upload:
                        log(f"[STREAM VERIFY SKIP] {part_name} (already on HF, sha256 exact)")
                    else:
                        os.replace(tmp_part_path, part_path)
                        log(f"[STREAM PACKED] {part_name} ({part_sz} B) sha256 exact -> queuing upload | free={disk_free_gb():.1f} GB")
                        upload_q.put((i, part_path, part_name, part_sz))

                if fifo.read(1):
                    raise RuntimeError(f"Extra unexpected bytes after part {args.n_parts}!")

            rc = stream_proc.wait()
            if rc != 0:
                raise RuntimeError(f"v41_to_gguf_stream exited with code {rc}")
            if total_read != args.total_bytes:
                raise RuntimeError(f"Total read {total_read} != {args.total_bytes}")
            full_sha = full_hasher.hexdigest()
            if args.base_name in hashes and full_sha != hashes[args.base_name]:
                raise RuntimeError(f"Full GGUF SHA-256 mismatch: {full_sha} != {hashes[args.base_name]}")
            log(f"FULL GGUF STREAM VERIFIED BIT-EXACT: {total_read} B, sha256={full_sha}")
            upload_q.put(None)
        except Exception as e:
            stream_err.append(e)
            log(f"FATAL stream error: {e}")
            if stream_proc.poll() is None:
                stream_proc.terminate()
            upload_q.put(None)

    up_thread = threading.Thread(target=uploader_worker, daemon=True)
    fifo_thread = threading.Thread(target=fifo_reader_worker, daemon=True)
    up_thread.start()
    fifo_thread.start()

    log("--- Phase C: Remaining Layers (Download || Quantize || Stream+Upload+Delete) ---")
    todo_layers = [L for L in range(n_layers) if not os.path.exists(os.path.join(QDONE_DIR, f"L{L:02d}"))]
    try:
        shutil.rmtree(DL_PREFETCH_DIR, ignore_errors=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            prefetch_fut = None
            prefetch_target = None

            for idx, L in enumerate(todo_layers):
                if stream_err:
                    raise RuntimeError(f"Stream thread failed: {stream_err[0]}")
                if upload_err:
                    raise RuntimeError(f"Upload thread failed: {upload_err[0]}")

                fn = layer_to_shard[L]
                dst = os.path.join(hf_dir, fn)

                if prefetch_fut is not None and prefetch_target[0] == L:
                    prefetch_fut.result()
                    os.replace(prefetch_target[2], dst)
                    prefetch_fut = None
                    prefetch_target = None
                elif not is_full_on_disk(dst, shard_sizes[fn]):
                    download_shard_to(args.source_repo, fn, dst, DL_CURR_DIR, shard_sizes[fn])

                if idx + 1 < len(todo_layers):
                    L_next = todo_layers[idx + 1]
                    fn_next = layer_to_shard[L_next]
                    dst_next = os.path.join(hf_dir, fn_next)
                    if not is_full_on_disk(dst_next, shard_sizes[fn_next]):
                        stage_next = os.path.join(DL_PREFETCH_DIR, fn_next + ".ready")
                        prefetch_target = (L_next, fn_next, stage_next)
                        prefetch_fut = pool.submit(
                            download_shard_to,
                            args.source_repo,
                            fn_next,
                            stage_next,
                            os.path.join(DL_PREFETCH_DIR, "work"),
                            shard_sizes[fn_next],
                        )

                run_v41_quantize(hf_dir, quant_extra_args, f"{L}:{L + 1}", no_common=True)

                q_fn = f"model-layer{L:02d}.safetensors"
                qout_p = os.path.join(QOUT_DIR, q_fn)
                qstr_p = os.path.join(QSTREAM_DIR, q_fn)
                if L == 0 and args.exp_l00:
                    h0 = sha256_file(qout_p)
                    assert h0 == args.exp_l00, f"L00 SHA-256 mismatch: {h0} != {args.exp_l00}"
                    log(f"L00 BIT-EXACT VERIFIED: {h0}")
                elif L == 14 and args.exp_l14:
                    h14 = sha256_file(qout_p)
                    assert h14 == args.exp_l14, f"L14 SHA-256 mismatch: {h14} != {args.exp_l14}"
                    log(f"L14 BIT-EXACT VERIFIED: {h14}")

                os.replace(qout_p, qstr_p)
                touch(os.path.join(QREADY_DIR, q_fn))
                touch(os.path.join(QDONE_DIR, f"L{L:02d}"))
                restore_stub(hf_dir, fn)
                log(f"[QUANT DONE] L{L:02d} -> signaled stream & shrunk {fn} | free={disk_free_gb():.1f} GB")

            if prefetch_fut is not None:
                prefetch_fut.result()

        log("--- Phase D: Waiting for final stream + HF upload drain ---")
        fifo_thread.join()
        upload_q.join()
        up_thread.join()
        if stream_err:
            raise RuntimeError(f"Stream failed: {stream_err[0]}")
        if upload_err:
            raise RuntimeError(f"Upload failed: {upload_err[0]}")
    finally:
        if stream_proc.poll() is None:
            stream_proc.terminate()
            try:
                stream_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stream_proc.kill()
        log_f.close()
        if os.path.exists(FIFO_PATH):
            os.remove(FIFO_PATH)

    final_remote = {
        f.path: getattr(f, "size", None)
        for f in api.list_repo_tree(args.target_repo, recursive=False)
        if getattr(f, "size", None) is not None
    }
    bad = 0
    total_remote = 0
    for i in range(1, args.n_parts + 1):
        exp_sz = base_part_sz + (1 if i <= rem_bytes else 0)
        pn = f"{args.base_name}.part{i:02d}-of-{args.n_parts:02d}"
        rsz = final_remote.get(pn)
        if rsz != exp_sz:
            log(f"REMOTE MISMATCH {pn}: remote={rsz} expected={exp_sz}")
            bad += 1
        else:
            total_remote += rsz
    assert bad == 0 and total_remote == args.total_bytes, f"Verification failed: bad={bad}, total={total_remote}"
    log(f"REMOTE_BASE_PARTS_OK: {args.n_parts}/{args.n_parts} parts exact ({total_remote} B)")
    print("PIPELINE_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
