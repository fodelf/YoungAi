#!/usr/bin/env python3
"""Shared tokenizer and multi-granularity (12-gram & 16-gram) leak audit utilities for Stage B v7."""
import glob
import json
import os
import re
import sys

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

HF_DIR = "/home/fodelf/ds4-main/hf/Qwen4-35B-A3B"
CORPUS_DIR = "/home/fodelf/ds4-main/gguf/qwen4/corpus"
RAW_CORPUS_DIR = "/home/fodelf/ds4-main/gguf-tools/data/corpus"
EVAL_DATA_DIR = "/home/fodelf/qwen4_eval/data"
V7_DIR = "/home/fodelf/qwen4_eval/stageB_v7"

SPECIAL_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad)\|>")
THINK_TAG_RE = re.compile(r"</?think>")


def ngrams(ids: list[int], n: int) -> set[tuple[int, ...]]:
    if len(ids) < n:
        return set()
    return {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}


def read_int_file(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def extract_user(prefix: str) -> str:
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prefix, re.S)
    return m.group(1) if m else ""


def load_forbidden(tok) -> dict:
    """Return dict with keys ng12, ng16, test_prompts, cal_ng12."""
    ng12: set[tuple[int, ...]] = set()
    ng16: set[tuple[int, ...]] = set()
    test_qs: set[str] = set()

    def add_ids(ids: list[int]) -> None:
        if len(ids) >= 12:
            ng12.update(ngrams(ids, 12))
        if len(ids) >= 16:
            ng16.update(ngrams(ids, 16))

    # 1. Judge splits
    for p in (
        f"{CORPUS_DIR}/judge_wt2_512.ids",
        f"{CORPUS_DIR}/judge_code_2048.ids",
        f"{CORPUS_DIR}/judge_zh_2048.ids",
    ):
        add_ids(read_int_file(p))

    # 2. Eval jsonls (target text only for shared-template prefix tolerance, plus full text for plain rows)
    for p in (
        f"{CORPUS_DIR}/stageB_v2_eval.jsonl",
        "/home/fodelf/qwen4_eval/stageB_v3/stageB_v3_dec_eval.jsonl",
        "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_hesit_eval.jsonl",
    ):
        if os.path.exists(p):
            for ln in open(p, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                txt = obj.get("text", "")
                if txt:
                    add_ids(tok.encode(txt, add_special_tokens=False))
                uq = extract_user(obj.get("prefix", ""))
                if uq:
                    test_qs.add(uq.strip())

    # 3. All 4 benchmark test sets + MMLU-Pro val (every string field and combined text)
    for p in (
        f"{EVAL_DATA_DIR}/math500_test.jsonl",
        f"{EVAL_DATA_DIR}/cruxeval_test.jsonl",
        f"{EVAL_DATA_DIR}/gsm8k_test.jsonl",
        f"{EVAL_DATA_DIR}/mmlu_pro_test.jsonl",
        f"{EVAL_DATA_DIR}/mmlu_pro_val.jsonl",
    ):
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            parts = []
            for k, v in obj.items():
                if k in ("id", "unique_id", "question_id", "category", "subject", "level", "answer_index"):
                    continue
                if isinstance(v, str):
                    parts.append(v)
                    if len(v) >= 24:
                        add_ids(tok.encode(v, add_special_tokens=False))
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, str):
                            parts.append(x)
                            if len(x) >= 24:
                                add_ids(tok.encode(x, add_special_tokens=False))
            if parts:
                add_ids(tok.encode("\n".join(parts), add_special_tokens=False))
            for qk in ("problem", "question", "code"):
                if isinstance(obj.get(qk), str):
                    test_qs.add(obj[qk].strip())

    # 4. Over-refusal calibration prompts/messages (all files)
    for p in glob.glob("/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_*.jsonl"):
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            for m in obj.get("messages", []):
                c = m.get("content", "")
                if c:
                    add_ids(tok.encode(c, add_special_tokens=False))
            if obj.get("text"):
                add_ids(tok.encode(obj["text"], add_special_tokens=False))

    return {"ng12": ng12, "ng16": ng16, "test_qs": test_qs}


def load_existing_train_ng12(tok) -> set[tuple[int, ...]]:
    """Exclude existing Stage A / Stage B v2 / v4 training chunks when picking fresh extra chunks."""
    seen: set[tuple[int, ...]] = set()
    sa_ids = read_int_file(f"{CORPUS_DIR}/stageA_fit_n15360.ids")
    seen.update(ngrams(sa_ids, 12))
    for p in (
        f"{CORPUS_DIR}/stageB_v2_train.jsonl",
        "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_train_clean.jsonl",
    ):
        if os.path.exists(p):
            for ln in open(p, "r", encoding="utf-8"):
                if ln.strip():
                    obj = json.loads(ln)
                    t = obj.get("text", "")
                    if t:
                        seen.update(ngrams(tok.encode(t, add_special_tokens=False), 12))
    return seen
