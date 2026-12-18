#!/usr/bin/env python3
"""Phase 3: Three-tier filter for On-Policy FP branch rows, mix non-math anchors, audit 0 overlap."""
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

V3_DIR = "/home/fodelf/qwen4_eval/stageB_v3"
V4_DIR = "/home/fodelf/qwen4_eval/stageB_v4"
HF_DIR = "/home/fodelf/ds4-main/hf/Qwen4-35B-A3B"

FORBIDDEN_SPECIAL_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad)\|>")
HESIT_RE = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bHold on\b|\bLet me double\b|等等|不过|不对|再想想)",
    re.I,
)
EOS_ID = 248046
THINK_END_ID = 248069


def ngrams_16(ids: list[int]) -> set[tuple[int, ...]]:
    if len(ids) < 16:
        return set()
    return {tuple(ids[i : i + 16]) for i in range(len(ids) - 15)}


def read_int_file(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def extract_user(prefix: str) -> str:
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prefix, re.S)
    return m.group(1) if m else ""


def load_forbidden_ngrams(tok) -> set[tuple[int, ...]]:
    all_ng: set[tuple[int, ...]] = set()
    for p in (
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_wt2_512.ids",
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_code_2048.ids",
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_zh_2048.ids",
    ):
        all_ng.update(ngrams_16(read_int_file(p)))
    for p in (
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_eval.jsonl",
        f"{V3_DIR}/stageB_v3_dec_eval.jsonl",
    ):
        if os.path.exists(p):
            for ln in open(p, "r", encoding="utf-8"):
                if ln.strip():
                    obj = json.loads(ln)
                    # Check target text only (do not ban shared ChatML system/user framing in prefix)
                    all_ng.update(ngrams_16(tok.encode(obj.get("text", ""), add_special_tokens=False)))
    for p in (
        "/home/fodelf/qwen4_eval/data/math500_test.jsonl",
        "/home/fodelf/qwen4_eval/data/cruxeval_test.jsonl",
        "/home/fodelf/qwen4_eval/data/gsm8k_test.jsonl",
        "/home/fodelf/qwen4_eval/data/mmlu_pro_test.jsonl",
        "/home/fodelf/qwen4_eval/data/mmlu_pro_val.jsonl",
    ):
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            parts = []
            for v in obj.values():
                if isinstance(v, str):
                    parts.append(v)
                elif isinstance(v, list):
                    parts.extend(x for x in v if isinstance(x, str))
            if parts:
                all_ng.update(ngrams_16(tok.encode("\n".join(parts), add_special_tokens=False)))
    for p in glob.glob("/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_*.jsonl"):
        for ln in open(p, "r", encoding="utf-8"):
            if ln.strip():
                for m in json.loads(ln).get("messages", []):
                    if m.get("content"):
                        all_ng.update(ngrams_16(tok.encode(m["content"], add_special_tokens=False)))
    return all_ng


def dup_paras(txt: str) -> int:
    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 25]
    c = Counter(paras)
    return sum(v - 1 for v in c.values() if v > 1)


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid_ng = load_forbidden_ngrams(tok)
    print(f"[prep_v4] loaded {len(forbid_ng)} forbidden 16-grams", flush=True)

    todo = [json.loads(l) for l in open(f"{V3_DIR}/prompts_todo.jsonl", encoding="utf-8") if l.strip()]
    math_qs = {r["q"] for r in todo if r["id"].startswith("math_")}
    dec_ev = [json.loads(l) for l in open(f"{V3_DIR}/stageB_v3_dec_eval.jsonl", encoding="utf-8") if l.strip()]
    dec_qs = {extract_user(r.get("prefix", "")) for r in dec_ev}
    eval_v4_qs = {json.loads(l)["q"] for l in open(f"{V4_DIR}/eval_prompts_v4.jsonl", encoding="utf-8") if l.strip()}
    blocked_qs = math_qs | dec_qs | eval_v4_qs

    branches = [json.loads(l) for l in open(f"{V4_DIR}/fp_branches_v4.jsonl", encoding="utf-8") if l.strip()]
    eval_kept = []
    train_t1, train_t2, train_t3 = [], [], []
    drop_reasons: Counter = Counter()

    for rec in branches:
        fr = rec.get("finish_reason", "")
        txt = (rec.get("text") or "").rstrip(" \r\n")
        if FORBIDDEN_SPECIAL_RE.search(txt) or "<think>" in txt:
            drop_reasons["forbidden_special"] += 1
            continue
        if len(txt) < 150:
            drop_reasons["short_char"] += 1
            continue
        if dup_paras(txt) > 0:
            drop_reasons["dup_para"] += 1
            continue

        pfx = rec["prefix"]
        p_ids = tok.encode(pfx, add_special_tokens=False)
        t_ids = tok.encode(txt, add_special_tokens=False)
        if len(t_ids) < 60:
            drop_reasons["short_tok"] += 1
            continue

        fp_hesit = len(HESIT_RE.findall(txt))
        te_cnt = txt.count("</think>")
        if fr == "stop" and te_cnt == 1 and THINK_END_ID in t_ids:
            _, post = txt.split("</think>", 1)
            if not post.strip():
                drop_reasons["empty_post"] += 1
                continue
            tier = 1
            eos_flag = True
        elif fr == "length" and te_cnt == 1 and THINK_END_ID in t_ids:
            _, post = txt.split("</think>", 1)
            if len(post.strip()) < 80:
                drop_reasons["t2_short_post"] += 1
                continue
            tier = 2
            eos_flag = False
        elif fr == "length" and te_cnt == 0:
            if len(t_ids) < 200 or fp_hesit > 10:
                drop_reasons["t3_reject"] += 1
                continue
            tier = 3
            eos_flag = False
        else:
            drop_reasons[f"other_fr_{fr}_te{te_cnt}"] += 1
            continue

        if len(p_ids) + len(t_ids) + (1 if eos_flag else 0) > 1500:
            drop_reasons["over_1500"] += 1
            continue

        p_ng = ngrams_16(p_ids)
        t_ng = ngrams_16(t_ids)
        all_ng = ngrams_16(p_ids + t_ids)
        row = {"prefix": pfx, "text": txt, "eos": eos_flag}
        meta = {
            "branch_id": rec["branch_id"],
            "id": rec["id"],
            "cut_type": rec["cut_type"],
            "tier": tier,
            "fp_hesit": fp_hesit,
            "has_te": (THINK_END_ID in t_ids),
            "tot_tok": len(p_ids) + len(t_ids) + (1 if eos_flag else 0),
            "all_ng": all_ng,
            "t_ng": t_ng,
            "row": row,
        }

        if rec["split"] == "eval":
            if (p_ng & forbid_ng) or (t_ng & forbid_ng):
                drop_reasons["eval_leak"] += 1
                continue
            eval_kept.append(meta)
        else:
            if rec["q"] in blocked_qs or (all_ng & forbid_ng):
                drop_reasons["train_leak"] += 1
                continue
            if tier == 1:
                train_t1.append(meta)
            elif tier == 2:
                train_t2.append(meta)
            else:
                train_t3.append(meta)

    eval_kept.sort(key=lambda x: (x["tier"], x["fp_hesit"], 0 if x["cut_type"] == "cutB_mid_hesit" else 1, hashlib.sha256(x["branch_id"].encode()).hexdigest()))
    eval_final = list(eval_kept)
    eval_target_ng = set().union(*(it["t_ng"] for it in eval_final)) if eval_final else set()

    def filter_vs_eval(xs):
        return [it for it in xs if not (it["t_ng"] & eval_target_ng) and not (it["all_ng"] & eval_target_ng)]

    train_t1 = filter_vs_eval(train_t1)
    train_t2 = filter_vs_eval(train_t2)
    train_t3 = filter_vs_eval(train_t3)

    train_kept = train_t1 + train_t2
    train_t3.sort(key=lambda x: (x["fp_hesit"], 0 if x["cut_type"] == "cutB_mid_hesit" else 1, hashlib.sha256(x["branch_id"].encode()).hexdigest()))
    train_t3_used = train_t3[:55]
    train_kept.extend(train_t3_used)

    anc_rows = [json.loads(l) for l in open(f"{V3_DIR}/stageB_v3_chat_anchor.jsonl", encoding="utf-8") if l.strip()]
    anc_kept = []
    anc_dropped = Counter()
    for r in anc_rows:
        pfx = r.get("prefix", "")
        txt = r.get("text", "").rstrip(" \r\n")
        eos = bool(r.get("eos", True))
        uq = extract_user(pfx)
        if uq in blocked_qs:
            anc_dropped["blocked_q"] += 1
            continue
        if FORBIDDEN_SPECIAL_RE.search(txt) or len(txt) < 150:
            anc_dropped["fmt_or_short"] += 1
            continue
        p_ids = tok.encode(pfx, add_special_tokens=False)
        t_ids = tok.encode(txt, add_special_tokens=False)
        if len(p_ids) + len(t_ids) + (1 if eos else 0) > 1500:
            anc_dropped["over_1500"] += 1
            continue
        all_ng = ngrams_16(p_ids + t_ids)
        if (all_ng & forbid_ng) or (all_ng & eval_target_ng):
            anc_dropped["leak_ng"] += 1
            continue
        anc_kept.append({"row": {"prefix": pfx, "text": txt, "eos": eos}, "t_ng": ngrams_16(t_ids)})

    n_b = len(train_kept)
    n_a = len(anc_kept)
    mixed = []
    for i, it in enumerate(train_kept):
        mixed.append(((i + 0.5) / max(1, n_b), 0, it["row"], it["t_ng"]))
    for i, it in enumerate(anc_kept):
        mixed.append(((i + 0.5) / max(1, n_a), 1, it["row"], it["t_ng"]))
    mixed.sort(key=lambda x: (x[0], x[1]))

    train_target_ng = set().union(*(x[3] for x in mixed)) if mixed else set()
    assert not (train_target_ng & forbid_ng), "Train target overlapped forbidden n-grams!"
    assert not (train_target_ng & eval_target_ng), "Train target overlapped eval target n-grams!"

    tr_path = f"{V4_DIR}/stageB_v4_train.jsonl"
    ev_path = f"{V4_DIR}/stageB_v4_hesit_eval.jsonl"
    with open(tr_path, "w", encoding="utf-8") as f:
        for _, _, row, _ in mixed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(ev_path, "w", encoding="utf-8") as f:
        for it in eval_final:
            f.write(json.dumps(it["row"], ensure_ascii=False) + "\n")

    n_te_branch = sum(1 for it in train_kept if it["has_te"])
    summary = {
        "fp_branches_raw": len(branches),
        "drop_reasons": dict(drop_reasons),
        "train_tier1": len(train_t1),
        "train_tier2": len(train_t2),
        "train_tier3_avail": len(train_t3),
        "train_tier3_used": len(train_t3_used),
        "train_branches": len(train_kept),
        "train_branches_with_think_end": n_te_branch,
        "train_anc_nonmath": len(anc_kept),
        "anc_dropped": dict(anc_dropped),
        "train_total": len(mixed),
        "eval_hesit_total": len(eval_final),
        "eval_tiers": dict(Counter(it["tier"] for it in eval_final)),
        "leak_audit": "PASS (0 shared 16-grams)",
    }
    with open(f"{V4_DIR}/prep_v4_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
