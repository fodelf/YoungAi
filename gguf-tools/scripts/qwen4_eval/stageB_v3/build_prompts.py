#!/usr/bin/env python3
"""Build leak-free prompt set for Qwen4 Stage B v3 BF16 FP trajectory collection."""
import argparse
import glob
import json
import os
import re
import sys

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

SPECIAL_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad)\|>|</?think>")


def ngrams_10(ids: list[int]) -> set[tuple[int, ...]]:
    if len(ids) < 10:
        return set()
    return {tuple(ids[i : i + 10]) for i in range(len(ids) - 9)}


def read_int_file(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def build_forbidden_ngrams(tok) -> tuple[dict[str, set[tuple[int, ...]]], set[tuple[int, ...]]]:
    sets: dict[str, list[list[int]]] = {
        "judge_wt2_512": [read_int_file("/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_wt2_512.ids")],
        "judge_code_2048": [read_int_file("/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_code_2048.ids")],
        "judge_zh_2048": [read_int_file("/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_zh_2048.ids")],
        "stageB_v2_eval": [],
    }
    sb_ev_path = "/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_eval.jsonl"
    if os.path.exists(sb_ev_path):
        with open(sb_ev_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    sets["stageB_v2_eval"].append(tok.encode(obj.get("text", ""), add_special_tokens=False))

    eval_files = {
        "math500_test": "/home/fodelf/qwen4_eval/data/math500_test.jsonl",
        "cruxeval_test": "/home/fodelf/qwen4_eval/data/cruxeval_test.jsonl",
        "gsm8k_test": "/home/fodelf/qwen4_eval/data/gsm8k_test.jsonl",
        "mmlu_pro_test": "/home/fodelf/qwen4_eval/data/mmlu_pro_test.jsonl",
        "mmlu_pro_val": "/home/fodelf/qwen4_eval/data/mmlu_pro_val.jsonl",
    }
    for name, path in eval_files.items():
        seqs = []
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                parts = []
                for k, v in obj.items():
                    if isinstance(v, str):
                        parts.append(v)
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, str):
                                parts.append(item)
                if parts:
                    seqs.append(tok.encode("\n".join(parts), add_special_tokens=False))
        sets[name] = seqs

    cal_seqs = []
    for path in sorted(glob.glob("/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                for m in obj.get("messages", []):
                    c = m.get("content", "")
                    if c:
                        cal_seqs.append(tok.encode(c, add_special_tokens=False))
    sets["over_refusal_cal"] = cal_seqs

    ng_map: dict[str, set[tuple[int, ...]]] = {}
    all_ng: set[tuple[int, ...]] = set()
    for name, seqs in sets.items():
        s: set[tuple[int, ...]] = set()
        for seq in seqs:
            s.update(ngrams_10(seq))
        ng_map[name] = s
        all_ng.update(s)
        print(f"[forbid] {name}: {len(seqs)} seqs, {len(s)} unique 10-grams")
    return ng_map, all_ng


def load_txt_prompts(path: str, src: str) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            out.append({"id": f"{src}_{i:03d}", "src": src, "q": s})
    return out


def load_think_q(path: str) -> tuple[list[dict], list[dict]]:
    he, gen = [], []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            src = obj.get("src", "general")
            item = {"id": obj.get("id", f"{src}_{len(he)+len(gen)}"), "src": src, "q": obj["q"].strip()}
            if src == "humaneval":
                he.append(item)
            else:
                gen.append(item)
    return he, gen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="/home/fodelf/ds4-main/hf/Qwen4-35B-A3B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(args.hf)
    ng_map, all_forbid = build_forbidden_ngrams(tok)

    base = "/home/fodelf/ds4-main/gguf-tools/data/posttrain"
    pools = {
        "math": load_txt_prompts(f"{base}/mix_q_math.txt", "math"),
        "code": load_txt_prompts(f"{base}/mix_q_code.txt", "code"),
        "data": load_txt_prompts(f"{base}/mix_q_data.txt", "data"),
        "writing": load_txt_prompts(f"{base}/mix_q_writing.txt", "writing"),
        "agent": load_txt_prompts(f"{base}/mix_q_agent.txt", "agent"),
    }
    pools["humaneval"], pools["general"] = load_think_q(f"{base}/think_q.jsonl")

    he_header = "Complete the following Python function. Return the full implementation in one code block.\n\n```python\n"
    seen_q = set()
    seen_ng = set(all_forbid)
    clean_pools: dict[str, list[dict]] = {}
    for k, items in pools.items():
        kept = []
        dropped_leak = 0
        dropped_dup = 0
        for it in items:
            q = it["q"]
            if not q or SPECIAL_RE.search(q):
                continue
            key = re.sub(r"\s+", "", q)
            if key in seen_q:
                dropped_dup += 1
                continue
            ids = tok.encode(q, add_special_tokens=False)
            if len(ids) > 420:
                continue
            ng = ngrams_10(ids)
            if ng & all_forbid:
                dropped_leak += 1
                continue
            body = q[len(he_header) :] if k == "humaneval" and q.startswith(he_header) else q
            body_ids = tok.encode(body, add_special_tokens=False)
            body_ng = ngrams_10(body_ids)
            if body_ng & seen_ng:
                dropped_leak += 1
                continue
            seen_q.add(key)
            seen_ng.update(body_ng)
            kept.append(it)
        clean_pools[k] = kept
        print(f"[pool] {k}: raw={len(items)} kept={len(kept)} dup={dropped_dup} leak_or_overlap={dropped_leak}")

    # Deterministically assign balanced prompts (~230 total) for ~75-90 min BF16 collection:
    # - high (~55): math(35) + humaneval(12) + data(4) + general(4), max_tokens=3072
    # - low (~140): humaneval(35) + general(55) + code(24) + data(14) + writing(12), max_tokens=1536
    # - off (~35): general(15) + writing(10) + code(6) + data(4), max_tokens=512
    selected: list[dict] = []

    def take(pool_name: str, count: int, effort: str, max_tokens: int) -> None:
        avail = clean_pools[pool_name]
        n = min(count, len(avail))
        for it in avail[:n]:
            row = dict(it)
            row["effort"] = effort
            row["max_tokens"] = max_tokens
            selected.append(row)
        clean_pools[pool_name] = avail[n:]

    take("math", 35, "high", 3584)
    take("humaneval", 12, "high", 3584)
    take("data", 4, "high", 3584)
    take("general", 4, "high", 3584)

    take("humaneval", 35, "low", 2048)
    take("general", 55, "low", 2048)
    take("code", 24, "low", 2048)
    take("data", 14, "low", 2048)
    take("writing", 12, "low", 2048)

    take("general", 15, "off", 768)
    take("writing", 10, "off", 768)
    take("code", 6, "off", 768)
    take("data", 4, "off", 768)

    # Interleave so high/low/off and domains alternate smoothly (good for resumable prefix sampling)
    by_effort = {e: [r for r in selected if r["effort"] == e] for e in ("low", "high", "off")}
    interleaved: list[dict] = []
    idx = {"low": 0, "high": 0, "off": 0}
    while any(idx[e] < len(by_effort[e]) for e in ("low", "high", "off")):
        for e in ("low", "high", "low", "off"):
            if idx[e] < len(by_effort[e]):
                interleaved.append(by_effort[e][idx[e]])
                idx[e] += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in interleaved:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = {e: sum(1 for r in interleaved if r["effort"] == e) for e in ("low", "high", "off")}
    print(f"[build_prompts] wrote {len(interleaved)} prompts -> {args.out} | breakdown={counts}")


if __name__ == "__main__":
    main()
