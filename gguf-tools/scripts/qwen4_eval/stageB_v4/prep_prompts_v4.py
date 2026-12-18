#!/usr/bin/env python3
"""Select non-math general-domain prompts for Stage B v4 with strict held-out separation."""
import hashlib
import json
import os
import re
from collections import Counter

V3_DIR = "/home/fodelf/qwen4_eval/stageB_v3"
OUT_DIR = "/home/fodelf/qwen4_eval/stageB_v4"

EVAL_QUOTA = {"gen": 4, "HumanEval": 4, "code": 3, "writing": 3, "data": 2}
TRAIN_QUOTA = {"gen": 40, "HumanEval": 28, "code": 22, "writing": 15, "data": 15}


def hkey(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def extract_user(prefix: str) -> str:
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prefix, re.S)
    return m.group(1) if m else ""


def main() -> None:
    todo = [json.loads(l) for l in open(f"{V3_DIR}/prompts_todo.jsonl", encoding="utf-8") if l.strip()]
    dec_ev = [json.loads(l) for l in open(f"{V3_DIR}/stageB_v3_dec_eval.jsonl", encoding="utf-8") if l.strip()]
    anc = [json.loads(l) for l in open(f"{V3_DIR}/stageB_v3_chat_anchor.jsonl", encoding="utf-8") if l.strip()]

    dec_qs = {extract_user(r.get("prefix", "")) for r in dec_ev}
    anc_qs = {extract_user(r.get("prefix", "")) for r in anc}

    # Exclude all math_* and any dec_eval overlap
    pool = [r for r in todo if not r["id"].startswith("math_") and r["q"] not in dec_qs]

    eval_rows = []
    used_qs = set()
    by_cat: dict[str, list[dict]] = {k: [] for k in EVAL_QUOTA}
    for r in pool:
        cat = r["id"].split("_")[0]
        if cat in by_cat:
            by_cat[cat].append(r)

    for cat, qn in EVAL_QUOTA.items():
        fresh = [r for r in by_cat[cat] if r["q"] not in anc_qs]
        fresh.sort(key=lambda r: hkey("eval_v4:" + r["id"]))
        assert len(fresh) >= qn, f"Not enough fresh prompts in {cat}: {len(fresh)} < {qn}"
        picked = fresh[:qn]
        eval_rows.extend(picked)
        for r in picked:
            used_qs.add(r["q"])

    train_rows = []
    for cat, qn in TRAIN_QUOTA.items():
        rem = [r for r in by_cat[cat] if r["q"] not in used_qs]
        # Prioritize prompts never seen in v3 chat_anchor first, then deterministic hash
        rem.sort(key=lambda r: (0 if r["q"] not in anc_qs else 1, hkey("train_v4:" + r["id"])))
        assert len(rem) >= qn, f"Not enough train prompts in {cat}: {len(rem)} < {qn}"
        train_rows.extend(rem[:qn])

    # Sort deterministically for clean logging
    train_rows.sort(key=lambda r: hkey("order:" + r["id"]))
    eval_rows.sort(key=lambda r: hkey("order:" + r["id"]))

    # Assert zero math, zero dec_eval overlap, zero train/eval overlap, zero anc collision with eval
    tr_qs = {r["q"] for r in train_rows}
    ev_qs = {r["q"] for r in eval_rows}
    assert not (tr_qs & ev_qs), "Train/Eval question overlap!"
    assert not (ev_qs & dec_qs), "Eval/dec_eval question overlap!"
    assert not (ev_qs & anc_qs), "Eval/chat_anchor question overlap!"
    assert not any(r["id"].startswith("math_") for r in train_rows + eval_rows)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/train_prompts_v4.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{OUT_DIR}/eval_prompts_v4.jsonl", "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("train:", len(train_rows), Counter(r["id"].split("_")[0] for r in train_rows))
    print("eval:", len(eval_rows), Counter(r["id"].split("_")[0] for r in eval_rows))


if __name__ == "__main__":
    main()
