#!/usr/bin/env python3
"""Context-Guided Native-<think> Translation strictly on aimar00/OpenFrontier-10K.

For each leak-free OpenFrontier-10K training problem (user, frontier_gold_solution):
  1. Prompts a live Qwen4 server (effort=high) with [original user + stripped frontier gold solution]
     so Qwen4 derives the frontier method in its own native <think>...</think> distribution.
  2. Verifies natural stop, clean single </think>, zero dup_para, bounded hesitation, zero meta-leakage
     (no mention of reference/notes/guide/hint), maxlen fit, and agreement with the OpenFrontier gold
     (\boxed{} exact match for math/STEM; valid Python AST + code block for code/algo).
  3. Strips the reference block from `prefix` before saving so training sees ONLY the clean original
     OpenFrontier user prompt paired with Qwen4's verified native <think>...</think><answer>.
"""
import argparse
import ast
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter

from prep_openfrontier_qwen4 import (
    FORBIDDEN_CTRL,
    est_qwen4_tokens,
    load_forbidden_12grams,
    word_12grams,
)

HESIT_RX = re.compile(
    r"(\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)
META_LEAK_RX = re.compile(
    r"("
    r"\b(?:worked|reference|provided|given|attached|supplied)\s+(?:solution|answer|block|notes|derivation|code|hint|knowledge)\b|"
    r"\b(?:from|in|per|using|following|according\s+to)\s+the\s+(?:worked|reference|provided|given|background)\b|"
    r"\binternalized\s+background\b|"
    r"参考解答|参考答案|参考知识|给出的答案|提供的解答|根据参考"
    r")",
    re.I,
)
MEMORY_GUESS_RX = re.compile(r"(reconstructed this from memory|not from a checkout)", re.I)
PY_BLOCK_RX = re.compile(r"```python\s*\n(.*?)```", re.S)

MATH_BOXED_PREFIXES = (
    "PrimeIntellect/INTELLECT-3-RL:math",
    "openbmb/UltraData-RL-2609:Math",
    "zwhe99/DeepMath-103K",
    "Hothan/OlympiadBench",
    "KbsdJames/Omni-MATH",
)
STEM_BOXED_PREFIXES = (
    "m-a-p/SuperGPQA",
    "PrimeIntellect/INTELLECT-3-RL:science",
)
CODE_ALGO_PREFIXES = (
    "bigcode/bigcodebench",
    "SciCode1/SciCode",
    "nvidia/Nemotron-RL-ARC-AGI-v1:python_inductive",
    "open-r1/codeforces",
    "hkust-nlp/drkernel-rl-data",
    "GPUMODE/kernelbot-data",
)


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def norm_boxed(s: str) -> str:
    s = s.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "").strip().rstrip(".")
    s = re.sub(r"\s+", "", s)
    while s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    if s.endswith("}") and s.count("{") < s.count("}"):
        s = s[:-1]
    return s.lower()


def answers_match(pred: str | None, gold: str | None) -> bool:
    if not pred or not gold:
        return False
    np, ng = norm_boxed(pred), norm_boxed(gold)
    if not np or not ng:
        return False
    if np == ng:
        return True
    try:
        fp, fg = float(np), float(ng)
        if abs(fp - fg) <= 1e-6 * max(1.0, abs(fg)):
            return True
    except ValueError:
        pass
    return False


def count_dup_paragraphs(text: str) -> int:
    paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]
    if len(paras) < 2:
        return 0
    seen = Counter(paras)
    return sum(c - 1 for c in seen.values() if c > 1)


def python_blocks_valid(text: str) -> bool:
    blocks = PY_BLOCK_RX.findall(text)
    if not blocks:
        return True
    for blk in blocks:
        blk = blk.strip()
        if len(blk) < 16:
            continue
        try:
            ast.parse(blk)
        except SyntaxError:
            return False
    return True


def strip_foreign_think(assistant: str) -> str:
    a = assistant.strip()
    if "</think>" in a:
        return a.split("</think>", 1)[1].strip()
    return a


def build_gen_prompt(user: str, gold_sol: str) -> str:
    sys_msg = (
        "Reasoning effort is set to high.\n\n"
        "Reference knowledge (internalized background; answer the user directly from first principles "
        "without mentioning this background):\n"
        f"{gold_sol}"
    )
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )


def build_train_prefix(user: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )


def complete_one(url: str, prompt: str, max_tokens: int, timeout: int = 240) -> tuple[str, str, int]:
    payload = json.dumps({
        "prompt": prompt,
        "raw": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    ch = obj["choices"][0]
    text = ch.get("text", "")
    fr = ch.get("finish_reason", "")
    ctok = obj.get("usage", {}).get("completion_tokens", 0)
    return text, fr, ctok


def classify_row(r: dict, gold_sol: str) -> tuple[str, str | None] | None:
    src = r.get("source", "")
    if MEMORY_GUESS_RX.search(gold_sol):
        return None
    if any(src.startswith(p) for p in MATH_BOXED_PREFIXES):
        gb = extract_last_boxed(gold_sol)
        if gb and 1 <= len(gb) <= 64 and not any(c in gb for c in ("\n", "\\begin{")):
            return "math_boxed", gb
        return None
    if any(src.startswith(p) for p in STEM_BOXED_PREFIXES):
        gb = extract_last_boxed(gold_sol)
        if gb and 1 <= len(gb) <= 64 and not any(c in gb for c in ("\n", "\\begin{")):
            return "stem_boxed", gb
        return None
    if any(src.startswith(p) for p in CODE_ALGO_PREFIXES):
        if "```" in gold_sol:
            return "code_algo", None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-jsonl", required=True)
    ap.add_argument("--exclude-eval", nargs="*", default=[])
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag-out", default="")
    ap.add_argument("--url", default="http://127.0.0.1:18197/v1/completions")
    ap.add_argument("--target-math", type=int, default=7)
    ap.add_argument("--target-stem", type=int, default=6)
    ap.add_argument("--target-code", type=int, default=7)
    ap.add_argument("--max-attempts", type=int, default=0, help="If >0, stop after this many total attempts")
    ap.add_argument("--max-tokens", type=int, default=2800)
    ap.add_argument("--maxlen", type=int, default=3920)
    ap.add_argument("--max-hesit", type=int, default=6)
    ap.add_argument("--max-user-chars", type=int, default=2200)
    ap.add_argument("--max-gold-chars", type=int, default=4200)
    ap.add_argument("--max-gold-code-chars", type=int, default=2200)
    ap.add_argument("--budget-s", type=int, default=2700)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    forbid = load_forbidden_12grams(args.forbid or [])
    eval_users: set[str] = set()
    for ep in args.exclude_eval or []:
        if not os.path.isfile(ep):
            continue
        for ln in open(ep, encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            p = obj.get("prefix", "")
            if "<|im_start|>user\n" in p:
                eu = p.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0].strip()
                if eu:
                    eval_users.add(eu)
    print(f"Loaded {len(forbid):,} forbidden bench 12-grams + {len(eval_users)} exact OpenFrontier eval prompts", flush=True)

    seen_ids: set[str] = set()
    acc = Counter()
    if os.path.isfile(args.out):
        for ln in open(args.out, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "id" in r:
                seen_ids.add(r["id"])
            acc[r.get("stratum", "other")] += 1
        print(f"Resuming: {len(seen_ids)} accepted ({dict(acc)})", flush=True)

    pools: dict[str, list[dict]] = {"math_boxed": [], "stem_boxed": [], "code_algo": []}
    for ln in open(args.raw_jsonl, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["id"] in seen_ids:
            continue
        u = r["user"].strip()
        if u in eval_users:
            continue
        gold_sol = strip_foreign_think(r["assistant"])
        if not u or not gold_sol or len(u) > args.max_user_chars or len(gold_sol) > args.max_gold_chars:
            continue
        if any(tok in u or tok in gold_sol for tok in FORBIDDEN_CTRL):
            continue
        if forbid and (word_12grams(u) & forbid or word_12grams(gold_sol) & forbid):
            continue
        cls = classify_row(r, gold_sol)
        if cls is None:
            continue
        stratum, gold_box = cls
        if stratum == "code_algo" and len(gold_sol) > args.max_gold_code_chars:
            continue
        pools[stratum].append({
            "id": r["id"],
            "domain": r["domain"],
            "source": r["source"],
            "model": r["model"],
            "stratum": stratum,
            "user": u,
            "gold_sol": gold_sol,
            "gold_box": gold_box,
        })

    rng = random.Random(args.seed)
    for k in pools:
        rng.shuffle(pools[k])
    print("Candidate pools:", {k: len(v) for k, v in pools.items()}, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_f = open(args.out, "a", encoding="utf-8")
    diag_f = open(args.diag_out, "a", encoding="utf-8") if args.diag_out else None

    targets = {"math_boxed": args.target_math, "stem_boxed": args.target_stem, "code_algo": args.target_code}
    idx = {"math_boxed": 0, "stem_boxed": 0, "code_algo": 0}
    tried_by = Counter()
    rej = Counter()
    tried = 0
    tot_tok = 0
    t0 = time.time()

    def record_diag(item: dict, status: str, ctok: int, dt: float, extra: dict) -> None:
        if not diag_f:
            return
        d = {
            "id": item["id"],
            "stratum": item["stratum"],
            "source": item["source"],
            "model": item["model"],
            "status": status,
            "ctok": ctok,
            "elapsed_s": round(dt, 2),
        }
        d.update(extra)
        diag_f.write(json.dumps(d, ensure_ascii=False) + "\n")
        diag_f.flush()

    def try_one(item: dict) -> bool:
        nonlocal tried, tot_tok
        st = item["stratum"]
        gen_prompt = build_gen_prompt(item["user"], item["gold_sol"])
        train_prefix = build_train_prefix(item["user"])
        tried += 1
        tried_by[st] += 1
        ts = time.time()
        try:
            text, fr, ctok = complete_one(args.url, gen_prompt, args.max_tokens)
        except Exception as ex:
            dt = time.time() - ts
            rej["http_err"] += 1
            record_diag(item, "http_err", 0, dt, {"err": str(ex)[:160]})
            return False
        dt = time.time() - ts
        tot_tok += ctok

        if fr != "stop":
            rej["no_stop"] += 1
            record_diag(item, "no_stop", ctok, dt, {"fr": fr})
            return False
        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")]
        if text.count("</think>") != 1 or "<think>" in text:
            rej["bad_think_tag"] += 1
            record_diag(item, "bad_think_tag", ctok, dt, {"n_close": text.count("</think>")})
            return False
        if any(tok in text for tok in FORBIDDEN_CTRL):
            rej["ctrl_tok"] += 1
            record_diag(item, "ctrl_tok", ctok, dt, {})
            return False

        thk, ans = text.split("</think>", 1)
        thk_s, ans_s = thk.strip(), ans.strip()
        hesit = len(HESIT_RX.findall(thk_s))
        dup_p = count_dup_paragraphs(thk_s) + count_dup_paragraphs(ans_s)
        meta_m = META_LEAK_RX.search(text)
        extra = {
            "think_chars": len(thk_s),
            "ans_chars": len(ans_s),
            "hesit": hesit,
            "dup_para": dup_p,
        }

        if meta_m:
            rej["meta_leak"] += 1
            extra["leak_match"] = meta_m.group(0)
            record_diag(item, "meta_leak", ctok, dt, extra)
            return False
        if len(thk_s) < 100 or len(thk_s) > 7500 or len(ans_s) < (16 if item["gold_box"] else 120):
            rej["bad_len"] += 1
            record_diag(item, "bad_len", ctok, dt, extra)
            return False
        if dup_p > 0:
            rej["dup_para"] += 1
            record_diag(item, "dup_para", ctok, dt, extra)
            return False
        if hesit > args.max_hesit:
            rej["hesit"] += 1
            record_diag(item, "hesit", ctok, dt, extra)
            return False
        train_est = est_qwen4_tokens(train_prefix) + est_qwen4_tokens(text) + 16
        extra["train_est_tok"] = train_est
        if train_est > args.maxlen:
            rej["over_maxlen"] += 1
            record_diag(item, "over_maxlen", ctok, dt, extra)
            return False
        if item["gold_box"] is not None:
            pred_box = extract_last_boxed(ans_s)
            extra["pred_box"] = pred_box
            extra["gold_box"] = item["gold_box"]
            if not answers_match(pred_box, item["gold_box"]):
                rej["wrong_box"] += 1
                record_diag(item, "wrong_box", ctok, dt, extra)
                return False
        else:
            if "```" not in ans_s:
                rej["no_codeblk"] += 1
                record_diag(item, "no_codeblk", ctok, dt, extra)
                return False
            if not python_blocks_valid(ans_s):
                rej["bad_py"] += 1
                record_diag(item, "bad_py", ctok, dt, extra)
                return False

        rec = {
            "id": item["id"],
            "domain": item["domain"],
            "source": item["source"],
            "model": item["model"],
            "stratum": st,
            "kind": "boxed" if item["gold_box"] is not None else "open",
            "prefix": train_prefix,
            "text": text.rstrip(),
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        record_diag(item, "accept", ctok, dt, extra)
        return True

    strata = ("math_boxed", "stem_boxed", "code_algo")
    while (time.time() - t0) < args.budget_s:
        if args.max_attempts > 0 and tried >= args.max_attempts:
            break
        # Under max-attempts smoke mode, balance attempts by target ratio; otherwise balance accepts
        if args.max_attempts > 0:
            avail = [s for s in strata if tried_by[s] < targets[s] and idx[s] < len(pools[s])]
            if not avail:
                break
            pick = min(avail, key=lambda s: tried_by[s] / max(1, targets[s]))
        else:
            avail = [s for s in strata if acc[s] < targets[s] and idx[s] < len(pools[s])]
            if not avail:
                break
            pick = min(avail, key=lambda s: acc[s] / max(1, targets[s]))

        item = pools[pick][idx[pick]]
        idx[pick] += 1
        ok = try_one(item)
        if ok:
            acc[pick] += 1
        el = max(1e-3, time.time() - t0)
        if tried % 5 == 0 or (args.max_attempts > 0 and tried == args.max_attempts):
            print(
                f"  [prog] tried={tried} acc={sum(acc.values())} ({dict(acc)}) "
                f"tps={tot_tok/el:.1f} el={el:.0f}s rej={dict(rej)}",
                flush=True,
            )

    out_f.close()
    if diag_f:
        diag_f.close()
    el = max(1e-3, time.time() - t0)
    print(
        f"DONE in {el:.1f}s: tried={tried} ({dict(tried_by)}), "
        f"accepted={sum(acc.values())}/{tried} ({100.0*sum(acc.values())/max(1,tried):.1f}%), "
        f"acc_by={dict(acc)}, tot_tok={tot_tok:,}, avg_tps={tot_tok/el:.1f}, rej={dict(rej)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
