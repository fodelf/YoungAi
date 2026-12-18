#!/usr/bin/env python3
"""Prepare Stage B v3 train & held-out decision-eval datasets with strict zero-leak audit."""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

FORBIDDEN_SPECIAL_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad)\|>")


def ngrams_10(ids: list[int]) -> set[tuple[int, ...]]:
    if len(ids) < 10:
        return set()
    return {tuple(ids[i : i + 10]) for i in range(len(ids) - 9)}


def read_int_file(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def load_forbidden_ngrams(tok) -> set[tuple[int, ...]]:
    all_ng: set[tuple[int, ...]] = set()
    for p in (
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_wt2_512.ids",
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_code_2048.ids",
        "/home/fodelf/ds4-main/gguf/qwen4/corpus/judge_zh_2048.ids",
    ):
        all_ng.update(ngrams_10(read_int_file(p)))
    sb_ev = "/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_eval.jsonl"
    if os.path.exists(sb_ev):
        for ln in open(sb_ev, "r", encoding="utf-8"):
            if ln.strip():
                all_ng.update(ngrams_10(tok.encode(json.loads(ln).get("text", ""), add_special_tokens=False)))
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
                all_ng.update(ngrams_10(tok.encode("\n".join(parts), add_special_tokens=False)))
    for p in glob.glob("/home/fodelf/ds4-main/gguf/qwen4/posttrain_cal/data/over_refusal_cal_*.jsonl"):
        for ln in open(p, "r", encoding="utf-8"):
            if ln.strip():
                for m in json.loads(ln).get("messages", []):
                    if m.get("content"):
                        all_ng.update(ngrams_10(tok.encode(m["content"], add_special_tokens=False)))
    return all_ng


def build_chat_record(rec: dict, tok, max_total_tok: int = 990) -> dict | None:
    prompt = rec["prompt"]
    comp = rec["completion"]
    if not comp or not comp.strip():
        return None
    if FORBIDDEN_SPECIAL_RE.search(comp):
        return None

    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(comp, add_special_tokens=False)
    if len(p_ids) + len(c_ids) + 1 <= max_total_tok:
        # Clean full sequence fits inside maxlen=1024 without splitting
        re_c = tok.encode(comp, add_special_tokens=False)
        if re_c != c_ids:
            return None
        return {
            "_meta": {"id": rec["id"], "effort": rec["effort"], "sliced": False, "eos": True, "len": len(p_ids) + len(c_ids) + 1},
            "row": {"prefix": prompt, "text": comp, "eos": True},
            "all_ids": p_ids + c_ids,
        }

    # Long trajectory: slice thinking-closure tail window (full answer if it fits, else eos=False closure window)
    if rec["effort"] == "off":
        return None
    te_id = tok.convert_tokens_to_ids("</think>")
    if te_id not in c_ids:
        return None
    te_pos = c_ids.index(te_id)
    ans_len = len(c_ids) - te_pos
    avail = max_total_tok - 1 - len(p_ids)
    if avail <= 420 or te_pos < 80:
        return None

    use_eos = ans_len + 350 <= avail
    if use_eos:
        tail_start = max(0, len(c_ids) - avail)
        end_pos = len(c_ids)
        ideal_cut = max(tail_start + 150, te_pos - 220)
    else:
        # Very long final answer: keep closing context around </think> + first ~250 tokens of answer, eos=False
        end_pos = min(len(c_ids), te_pos + 260)
        tail_start = max(0, end_pos - avail)
        ideal_cut = max(tail_start + 140, te_pos - 220)
    if ideal_cut >= te_pos - 60:
        return None

    chosen = None
    for delta in range(0, 40):
        for cut in (ideal_cut - delta, ideal_cut + delta):
            if cut < tail_start + 120 or cut >= te_pos - 40:
                continue
            pfx_mid = tok.decode(c_ids[tail_start:cut], skip_special_tokens=False)
            txt = tok.decode(c_ids[cut:end_pos], skip_special_tokens=False)
            if "</think>" not in txt or "<think>" in txt or FORBIDDEN_SPECIAL_RE.search(pfx_mid + txt):
                continue
            pfx = prompt + pfx_mid
            re_p = tok.encode(pfx, add_special_tokens=False)
            re_t = tok.encode(txt, add_special_tokens=False)
            if len(re_p) + len(re_t) + (1 if use_eos else 0) <= max_total_tok and te_id in re_t:
                if txt[:1] in ("\n", " ", "\t") or delta > 20:
                    chosen = {
                        "_meta": {"id": rec["id"], "effort": rec["effort"], "sliced": True, "eos": use_eos, "len": len(re_p) + len(re_t) + (1 if use_eos else 0)},
                        "row": {"prefix": pfx, "text": txt, "eos": use_eos},
                        "all_ids": re_p + re_t,
                    }
                    break
        if chosen is not None:
            break
    return chosen


def stable_hash_eval(rid: str) -> int:
    return int(hashlib.md5(rid.encode("utf-8")).hexdigest(), 16) % 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="/home/fodelf/ds4-main/hf/Qwen4-35B-A3B")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--v2-train", default="/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_train.jsonl")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(args.hf)
    forbid_ng = load_forbidden_ngrams(tok)
    print(f"[prep] loaded {len(forbid_ng)} forbidden 10-grams", flush=True)

    rollouts = [json.loads(ln) for ln in open(args.rollouts, "r", encoding="utf-8") if ln.strip()]
    valid_rollouts = [r for r in rollouts if r.get("valid")]
    print(f"[prep] rollouts total={len(rollouts)}, valid={len(valid_rollouts)}", flush=True)

    built_think: list[dict] = []
    built_off: list[dict] = []
    dropped_len = 0
    dropped_leak = 0
    seen_chat_ng: set[tuple[int, ...]] = set()

    for r in valid_rollouts:
        item = build_chat_record(r, tok, max_total_tok=990)
        if item is None:
            dropped_len += 1
            continue
        ng = ngrams_10(item["all_ids"])
        if ng & forbid_ng:
            dropped_leak += 1
            continue
        item["ng"] = ng
        if r["effort"] == "off":
            built_off.append(item)
        else:
            built_think.append(item)
        seen_chat_ng.update(ng)

    # Split thinking trajectories ~15% into held-out dec_eval (stratified by low vs high)
    eval_items: list[dict] = []
    train_think: list[dict] = []
    for eff in ("low", "high"):
        sub = [it for it in built_think if it["_meta"]["effort"] == eff]
        # Prefer eos=True trajectories for dec_eval so both </think> and <|im_end|> are evaluated; deterministic hash
        sub.sort(key=lambda x: (0 if x["_meta"].get("eos", True) else 1, stable_hash_eval(x["_meta"]["id"])))
        n_ev = max(6, round(len(sub) * 0.15)) if len(sub) >= 12 else min(2, len(sub) // 4)
        eval_items.extend(sub[:n_ev])
        train_think.extend(sub[n_ev:])

    # Ensure 0 10-gram overlap between eval_items and train_think/built_off (drop any duplicate-boilerplate collision from eval? No, strip prompt header check already kept bodies distinct; verify 0 overlap between train_think target text + eval_items target text)
    eval_ng = set().union(*(ngrams_10(tok.encode(it["row"]["text"], add_special_tokens=False)) for it in eval_items))
    eval_q_keys = {it["_meta"]["id"] for it in eval_items}
    train_think = [
        it for it in train_think
        if it["_meta"]["id"] not in eval_q_keys
        and not (ngrams_10(tok.encode(it["row"]["text"], add_special_tokens=False)) & eval_ng)
    ]

    # Load stageB_v2_train.jsonl (300 general rows) with eos=False, filtering any coincidental 10-gram collision
    v2_rows = []
    v2_dropped = 0
    v2_ng: set[tuple[int, ...]] = set()
    for ln in open(args.v2_train, "r", encoding="utf-8"):
        if not ln.strip():
            continue
        txt = json.loads(ln)["text"]
        ids = tok.encode(txt, add_special_tokens=False)
        row_ng = ngrams_10(ids)
        if row_ng & forbid_ng:
            v2_dropped += 1
            continue
        v2_ng.update(row_ng)
        v2_rows.append({"text": txt, "eos": False})
    print(f"[prep] v2 general kept={len(v2_rows)} dropped_collision={v2_dropped}", flush=True)

    # Verify post-generation 10-gram leaks across all train vs forbid + eval
    train_chat = train_think + built_off
    train_chat_target_ng = set().union(*(ngrams_10(tok.encode(it["row"]["text"], add_special_tokens=False)) for it in train_chat))
    assert not (train_chat_target_ng & forbid_ng), "Train chat target leaked into forbidden sets!"
    assert not (eval_ng & forbid_ng), "Dec eval leaked into forbidden sets!"
    assert not (train_chat_target_ng & eval_ng), "Train vs Dec eval target 10-gram overlap!"
    assert not (v2_ng & forbid_ng), "v2_train leaked into forbidden sets!"

    # Interleave general (300) and chat train evenly
    train_rows: list[dict] = []
    g_n = len(v2_rows)
    c_list = [it["row"] for it in train_chat]
    c_n = len(c_list)
    items_mix: list[tuple[float, int, dict]] = []
    for i, r in enumerate(v2_rows):
        items_mix.append(((i + 0.5) / max(1, g_n), 0, r))
    for i, r in enumerate(c_list):
        items_mix.append(((i + 0.5) / max(1, c_n), 1, r))
    items_mix.sort(key=lambda x: (x[0], x[1]))
    train_rows = [x[2] for x in items_mix]

    os.makedirs(args.out_dir, exist_ok=True)
    tr_path = os.path.join(args.out_dir, "stageB_v3_train.jsonl")
    ev_path = os.path.join(args.out_dir, "stageB_v3_dec_eval.jsonl")
    meta_path = os.path.join(args.out_dir, "prep_summary.json")

    with open(tr_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(ev_path, "w", encoding="utf-8") as f:
        for it in eval_items:
            f.write(json.dumps(it["row"], ensure_ascii=False) + "\n")

    summary = {
        "rollouts_valid": len(valid_rollouts),
        "dropped_len_or_format": dropped_len,
        "dropped_leak": dropped_leak,
        "general_eos_false": len(v2_rows),
        "general_dropped_collision": v2_dropped,
        "train_think": len(train_think),
        "train_think_sliced": sum(1 for x in train_think if x["_meta"]["sliced"]),
        "train_off": len(built_off),
        "train_total": len(train_rows),
        "dec_eval_total": len(eval_items),
        "dec_eval_low": sum(1 for x in eval_items if x["_meta"]["effort"] == "low"),
        "dec_eval_high": sum(1 for x in eval_items if x["_meta"]["effort"] == "high"),
        "leak_audit": "PASS (0 shared 10-grams across forbidden evals and train/dec_eval targets)",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
