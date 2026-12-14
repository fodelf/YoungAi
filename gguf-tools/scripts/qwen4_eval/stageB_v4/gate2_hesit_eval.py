#!/usr/bin/env python3
"""Gate 2 extended evaluator: dec_eval + hesit_eval (including hesitation token ratios vs BF16 FP)."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402
sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402

EOS_ID = 248046
THINK_END_ID = 248069
HESIT_WORDS = {"?", "wait", "hmm", "actually", "hold", "等等", "不过", "不对"}


def find_hesit_ids(tok) -> tuple[np.ndarray, np.ndarray]:
    h_ids = []
    q_ids = []
    for tid in range(len(tok)):
        s = tok.decode([tid], skip_special_tokens=False).strip().lower()
        if s in HESIT_WORDS:
            h_ids.append(tid)
        if s == "?":
            q_ids.append(tid)
    return np.array(sorted(set(h_ids)), dtype=np.int32), np.array(sorted(set(q_ids)), dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="/home/fodelf/ds4-main/hf/Qwen4-35B-A3B")
    ap.add_argument("--ptf1", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--ds4-bin", default="/home/fodelf/qwen4_eval/bin/ds4")
    ap.add_argument("--model", default="/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf")
    ap.add_argument("--zchain", default="off")
    ap.add_argument("--cal", default="off")
    ap.add_argument("--arm-name", default="arm")
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(args.hf)
    hesit_ids, qmark_ids = find_hesit_ids(tok)
    hesit_set = set(int(x) for x in hesit_ids)

    ptf_recs = ap1.read_ptf1(args.ptf1)
    by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in ptf_recs}
    rows = [json.loads(ln) for ln in open(args.jsonl, "r", encoding="utf-8") if ln.strip()]

    all_kls, all_same = [], []
    te_pfp, te_pstu, te_kls, te_same, te_ratios = [], [], [], [], []
    eos_pfp, eos_pstu, eos_kls, eos_same, eos_ratios = [], [], [], [], []

    sum_p_fp_h, sum_p_stu_h = 0.0, 0.0
    sum_p_fp_h_nonarg, sum_p_stu_h_nonarg = 0.0, 0.0
    sum_p_fp_q, sum_p_stu_q = 0.0, 0.0
    sum_p_fp_q_nonarg, sum_p_stu_q_nonarg = 0.0, 0.0
    sum_p_stu_h_alltok = 0.0
    fp_arg_h, stu_arg_h = 0, 0

    with tempfile.TemporaryDirectory(prefix="g2v4_") as td:
        seq_p = os.path.join(td, "seq.ids")
        out_p = os.path.join(td, "stu.bin")
        for row in rows:
            ids, np_len = ap1.tokenize_jsonl_row(row, tok)
            rec = by_fnv.get(ap1.ptf1_fnv(ids))
            if rec is None or not np.array_equal(rec["ids"], ids):
                raise RuntimeError("PTF1 record missing or mismatched for row in gate2!")
            with open(seq_p, "w") as sf:
                sf.write(" ".join(str(int(x)) for x in ids) + "\n")
            cmd = [
                args.ds4_bin, "--cuda", "-m", args.model,
                "--zchain", args.zchain, "--posttrain-cal", args.cal, "--no-dspark",
                "--score-ids", seq_p, "--score-out", out_p,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            s_n, v_n, logits = ap1.read_student_logits(out_p)
            assert s_n == len(ids), f"s_n={s_n} != {len(ids)}"
            r_start = max(1, np_len) - 1
            r_end = len(ids) - 1
            sub = logits[r_start:r_end].astype(np.float64)
            rmax = sub.max(axis=1, keepdims=True)
            lse = rmax[:, 0] + np.log(np.exp(sub - rmax).sum(axis=1))

            for offset, pos in enumerate(range(r_start + 1, len(ids))):
                r_idx = pos - 1
                row_l = sub[offset]
                row_lse = float(lse[offset])
                tids = rec["tid"][r_idx]
                tps = rec["tp"][r_idx].astype(np.float64)
                rt = max(0.0, float(rec["rest"][r_idx]))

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

                if fp_arg in hesit_set:
                    fp_arg_h += 1
                if stu_arg in hesit_set:
                    stu_arg_h += 1

                sum_p_stu_h_alltok += float(np.exp(row_l[hesit_ids] - row_lse).sum())
                h_mask = np.isin(v_tids, hesit_ids)
                if np.any(h_mask):
                    ph_fp = float(v_tps[h_mask].sum())
                    ph_stu = float(p_s_topk[h_mask].sum())
                    sum_p_fp_h += ph_fp
                    sum_p_stu_h += ph_stu
                    if fp_arg not in hesit_set:
                        sum_p_fp_h_nonarg += ph_fp
                        sum_p_stu_h_nonarg += ph_stu
                q_mask = np.isin(v_tids, qmark_ids)
                if np.any(q_mask):
                    pq_fp = float(v_tps[q_mask].sum())
                    pq_stu = float(p_s_topk[q_mask].sum())
                    sum_p_fp_q += pq_fp
                    sum_p_stu_q += pq_stu
                    if fp_arg not in hesit_set:
                        sum_p_fp_q_nonarg += pq_fp
                        sum_p_stu_q_nonarg += pq_stu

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
            "gm_ratio": round(gmean(te_ratios), 4),
            "mean_kl": round(sum(te_kls) / len(te_kls), 5) if te_kls else 0.0,
            "same_pct": round(100.0 * sum(te_same) / len(te_same), 2) if te_same else 0.0,
        },
        "eos": {
            "n": len(eos_kls),
            "gm_ratio": round(gmean(eos_ratios), 4),
            "mean_kl": round(sum(eos_kls) / len(eos_kls), 5) if eos_kls else 0.0,
            "same_pct": round(100.0 * sum(eos_same) / len(eos_same), 2) if eos_same else 0.0,
        },
        "hesitation": {
            "fp_argmax_cnt": fp_arg_h,
            "stu_argmax_cnt": stu_arg_h,
            "mean_p_stu_alltok": round(sum_p_stu_h_alltok / len(all_kls), 5),
            "topk_sum_p_fp": round(sum_p_fp_h, 4),
            "topk_sum_p_stu": round(sum_p_stu_h, 4),
            "hesit_ratio_vs_fp": round(sum_p_stu_h / max(sum_p_fp_h, 1e-12), 4),
            "nonarg_hesit_ratio_vs_fp": round(sum_p_stu_h_nonarg / max(sum_p_fp_h_nonarg, 1e-12), 4),
            "qmark_ratio_vs_fp": round(sum_p_stu_q / max(sum_p_fp_q, 1e-12), 4),
            "nonarg_qmark_ratio_vs_fp": round(sum_p_stu_q_nonarg / max(sum_p_fp_q_nonarg, 1e-12), 4),
        },
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
