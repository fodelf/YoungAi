#!/usr/bin/env python3
"""Pre-training PTF1 audit/pruner & Gate 2 held-out decision-position evaluator."""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

EOS_ID = 248046
THINK_END_ID = 248069
PTF1_MAGIC = 0x31465450


def read_ptf1(path: str) -> list[dict]:
    records = []
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    while off + 12 <= len(data):
        magic, k, n = struct.unpack_from("<III", data, off)
        off += 12
        if magic != PTF1_MAGIC:
            raise ValueError(f"Bad PTF1 magic {hex(magic)} at {off - 12}")
        for _ in range(n):
            (L,) = struct.unpack_from("<I", data, off)
            off += 4
            ids = np.frombuffer(data, dtype=np.int32, count=L, offset=off).copy()
            off += L * 4
            m = L - 1
            tid = np.frombuffer(data, dtype=np.int32, count=m * k, offset=off).reshape(m, k).copy()
            off += m * k * 4
            tp = np.frombuffer(data, dtype=np.float32, count=m * k, offset=off).reshape(m, k).copy()
            off += m * k * 4
            rest = np.frombuffer(data, dtype=np.float32, count=m, offset=off).copy()
            off += m * 4
            records.append({"k": k, "L": L, "ids": ids, "tid": tid, "tp": tp, "rest": rest})
    return records


def ptf1_fnv(ids: np.ndarray) -> int:
    h = (1469598103934665603 ^ len(ids)) & 0xFFFFFFFFFFFFFFFF
    for v in ids:
        h ^= int(v) & 0xFFFFFFFF
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def tokenize_jsonl_row(row: dict, tok) -> tuple[np.ndarray, int]:
    pfx = row.get("prefix", "")
    txt = row["text"].rstrip(" \r\n")
    eos = row.get("eos", True)
    p_ids = tok.encode(pfx, add_special_tokens=False) if pfx else []
    t_ids = tok.encode(txt, add_special_tokens=False)
    all_ids = p_ids + t_ids + ([EOS_ID] if eos else [])
    return np.array(all_ids, dtype=np.int32), len(p_ids)


def cmd_audit(args) -> None:
    tok = load_qwen4_tokenizer(args.hf)
    ptf_recs = read_ptf1(args.ptf1)
    by_fnv = {ptf1_fnv(r["ids"]): r for r in ptf_recs}

    rows = [json.loads(ln) for ln in open(args.jsonl, "r", encoding="utf-8") if ln.strip()]
    te_stats = []
    eos_stats = []
    plain_n = 0
    bad_indices = set()

    for idx, row in enumerate(rows):
        ids, np_len = tokenize_jsonl_row(row, tok)
        if not row.get("prefix") and not row.get("eos", True):
            plain_n += 1
            assert EOS_ID not in ids and THINK_END_ID not in ids, f"Plain row {idx} contains special stop tokens!"
            continue
        rec = by_fnv.get(ptf1_fnv(ids))
        if rec is None or not np.array_equal(rec["ids"], ids):
            raise RuntimeError(f"Row {idx} missing or mismatched in {args.ptf1}!")

        for pos in range(max(1, np_len), len(ids)):
            y = int(ids[pos])
            if y not in (THINK_END_ID, EOS_ID):
                continue
            r_idx = pos - 1
            tids = rec["tid"][r_idx]
            tps = rec["tp"][r_idx]
            pmax = float(tps.max())
            hits = np.where(tids == y)[0]
            py = float(tps[hits[0]]) if len(hits) else 0.0
            is_argmax = bool(len(hits) and py >= pmax - 1e-6)
            high_conf = is_argmax and py >= 0.5
            info = (idx, py, pmax, is_argmax, high_conf)
            if y == THINK_END_ID:
                te_stats.append(info)
                if py < args.min_think_end_p:
                    bad_indices.add(idx)
            else:
                eos_stats.append(info)

    def summarize(name: str, stats: list[tuple]) -> dict:
        if not stats:
            return {"count": 0}
        ps = [x[1] for x in stats]
        ps_sorted = sorted(ps)
        hi = sum(1 for x in stats if x[4])
        argm = sum(1 for x in stats if x[3])
        res = {
            "count": len(stats),
            "mean_p_FP": round(sum(ps) / len(ps), 4),
            "median_p_FP": round(ps_sorted[len(ps_sorted) // 2], 4),
            "min_p_FP": round(min(ps), 4),
            "argmax_cnt": argm,
            "high_conf_cnt": hi,
            "high_conf_pct": round(100.0 * hi / len(stats), 2),
        }
        print(f"[audit] {name}: {res}")
        return res

    print(f"[audit] rows={len(rows)} plain_eos_false={plain_n} ptf_seqs={len(ptf_recs)}")
    te_sum = summarize("target </think> (248069)", te_stats)
    eos_sum = summarize("target <|im_end|> (248046)", eos_stats)

    if bad_indices:
        print(f"[audit] low-conf </think> (< {args.min_think_end_p}): {sorted(bad_indices)}")

    if args.prune_out:
        kept = [r for i, r in enumerate(rows) if i not in bad_indices]
        with open(args.prune_out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[prune] wrote {len(kept)}/{len(rows)} rows (dropped {len(bad_indices)}) -> {args.prune_out}")

    if args.strict:
        assert te_sum.get("high_conf_cnt", 0) >= args.req_think_end, f"Need >={args.req_think_end} high-conf </think>, got {te_sum}"
        assert eos_sum.get("high_conf_cnt", 0) >= args.req_eos, f"Need >={args.req_eos} high-conf <|im_end|>, got {eos_sum}"
        assert te_sum.get("mean_p_FP", 0) >= 0.70, f"Low mean_p_FP(</think>): {te_sum}"
        print("[audit] STRICT PRE-TRAIN GATE PASSED!")


def read_student_logits(path: str) -> tuple[int, int, np.ndarray]:
    with open(path, "rb") as f:
        s, v = struct.unpack("<ii", f.read(8))
        arr = np.fromfile(f, dtype=np.float32, count=s * v).reshape(s, v)
    return s, v, arr


def cmd_gate2(args) -> None:
    tok = load_qwen4_tokenizer(args.hf)
    ptf_recs = read_ptf1(args.ptf1)
    by_fnv = {ptf1_fnv(r["ids"]): r for r in ptf_recs}
    rows = [json.loads(ln) for ln in open(args.jsonl, "r", encoding="utf-8") if ln.strip()]

    te_ratios, eos_ratios = [], []
    te_pfp, te_pstu, te_kls, te_same = [], [], [], []
    eos_pfp, eos_pstu, eos_kls, eos_same = [], [], [], []
    all_kls, all_same = [], []

    with tempfile.TemporaryDirectory() as td:
        ids_p = os.path.join(td, "seq.ids")
        stu_p = os.path.join(td, "stu.bin")

        for idx, row in enumerate(rows):
            ids, np_len = tokenize_jsonl_row(row, tok)
            rec = by_fnv[ptf1_fnv(ids)]
            assert np.array_equal(rec["ids"], ids)
            with open(ids_p, "w", encoding="utf-8") as f:
                f.write(" ".join(str(int(x)) for x in ids) + "\n")

            cmd = [
                args.ds4_bin,
                "--cuda",
                "-m", args.model,
                "--zchain", args.zchain,
                "--posttrain-cal", args.cal,
                "--no-dspark",
                "--score-ids", ids_p,
                "--score-out", stu_p,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            s_n, v_n, logits = read_student_logits(stu_p)
            assert s_n == len(ids)

            r_start = max(1, np_len) - 1
            r_end = len(ids) - 1
            sub = logits[r_start:r_end].astype(np.float64)
            mx = sub.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(sub - mx).sum(axis=1))

            for offset, pos in enumerate(range(r_start + 1, len(ids))):
                r_idx = pos - 1
                row_l = sub[offset]
                row_lse = float(lse[offset])
                tids = rec["tid"][r_idx]
                tps = rec["tp"][r_idx].astype(np.float64)
                rt = max(0.0, float(rec["rest"][r_idx]))

                # Student prob on FP top-K
                valid_mask = (tids >= 0) & (tids < v_n)
                v_tids = tids[valid_mask]
                v_tps = tps[valid_mask]
                p_s_topk = np.exp(row_l[v_tids] - row_lse)
                rs = max(1e-30, 1.0 - float(p_s_topk.sum()))

                nz = v_tps > 0.0
                kl = float(np.sum(v_tps[nz] * (np.log(v_tps[nz]) - np.log(np.maximum(p_s_topk[nz], 1e-30)))))
                if rt > 1e-12:
                    kl += rt * (math.log(rt) - math.log(rs))
                fp_arg = int(v_tids[int(np.argmax(v_tps))])
                stu_arg = int(np.argmax(row_l))
                same = 1.0 if fp_arg == stu_arg else 0.0
                all_kls.append(kl)
                all_same.append(same)

                y = int(ids[pos])
                if y in (THINK_END_ID, EOS_ID):
                    p_stu_y = math.exp(float(row_l[y]) - row_lse)
                    hits = np.where(v_tids == y)[0]
                    p_fp_y = float(v_tps[hits[0]]) if len(hits) else 0.0
                    ratio = max(p_stu_y, 1e-8) / max(p_fp_y, 1e-8) if p_fp_y > 0 else 0.0
                    if y == THINK_END_ID:
                        te_pfp.append(p_fp_y)
                        te_pstu.append(p_stu_y)
                        te_kls.append(kl)
                        te_same.append(same)
                        if p_fp_y >= 0.05:
                            te_ratios.append(ratio)
                    else:
                        eos_pfp.append(p_fp_y)
                        eos_pstu.append(p_stu_y)
                        eos_kls.append(kl)
                        eos_same.append(same)
                        if p_fp_y >= 0.05:
                            eos_ratios.append(ratio)

            # Remove side dumps if ds4 created any .x_L*.bin
            for extra in os.listdir(td):
                if extra not in ("seq.ids",):
                    try:
                        os.remove(os.path.join(td, extra))
                    except OSError:
                        pass

    def gmean(vals: list[float]) -> float:
        return math.exp(sum(math.log(max(x, 1e-12)) for x in vals) / len(vals)) if vals else 0.0

    out = {
        "arm": args.arm_name,
        "seqs": len(rows),
        "all_tok": len(all_kls),
        "all_kl": round(sum(all_kls) / len(all_kls), 5),
        "all_same_pct": round(100.0 * sum(all_same) / len(all_same), 2),
        "think_end": {
            "n": len(te_kls),
            "n_pfp_ge05": len(te_ratios),
            "gm_ratio": round(gmean(te_ratios), 4),
            "mean_p_fp": round(sum(te_pfp) / len(te_pfp), 4) if te_pfp else 0.0,
            "mean_p_stu": round(sum(te_pstu) / len(te_pstu), 4) if te_pstu else 0.0,
            "mean_kl": round(sum(te_kls) / len(te_kls), 5) if te_kls else 0.0,
            "same_pct": round(100.0 * sum(te_same) / len(te_same), 2) if te_same else 0.0,
        },
        "eos": {
            "n": len(eos_kls),
            "n_pfp_ge05": len(eos_ratios),
            "gm_ratio": round(gmean(eos_ratios), 4),
            "mean_p_fp": round(sum(eos_pfp) / len(eos_pfp), 4) if eos_pfp else 0.0,
            "mean_p_stu": round(sum(eos_pstu) / len(eos_pstu), 4) if eos_pstu else 0.0,
            "mean_kl": round(sum(eos_kls) / len(eos_kls), 5) if eos_kls else 0.0,
            "same_pct": round(100.0 * sum(eos_same) / len(eos_same), 2) if eos_same else 0.0,
        },
    }
    print(json.dumps(out, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "gate2"], required=True)
    ap.add_argument("--hf", default="/home/fodelf/ds4-main/hf/Qwen4-35B-A3B")
    ap.add_argument("--ptf1", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--min-think-end-p", type=float, default=0.3)
    ap.add_argument("--prune-out", default="")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--req-think-end", type=int, default=120)
    ap.add_argument("--req-eos", type=int, default=140)
    ap.add_argument("--ds4-bin", default="/home/fodelf/qwen4_eval/bin/ds4")
    ap.add_argument("--model", default="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf")
    ap.add_argument("--zchain", default="off")
    ap.add_argument("--cal", default="off")
    ap.add_argument("--arm-name", default="arm")
    args = ap.parse_args()
    if args.mode == "audit":
        cmd_audit(args)
    else:
        cmd_gate2(args)


if __name__ == "__main__":
    main()
