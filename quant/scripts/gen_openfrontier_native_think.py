#!/usr/bin/env python3
"""Generate verified native Qwen4 <think> trajectories on leak-free OpenFrontier-10K training prompts.

Pure STaR / self-distillation against a live Qwen4 server:
  - Uses ONLY leak-free OpenFrontier-10K training rows (strict 12-gram filter against all eval benchmarks
    and exclusion of OpenFrontier held-out eval IDs).
  - Never injects hints or reference answers into the prompt.
  - Accepts only naturally stopped trajectories with cleanly closed <think>...</think>,
    zero paragraph repetition (dup_p == 0), low hesitation, and (for \\boxed{} math/STEM problems)
    exact normalized answer agreement with the OpenFrontier gold solution.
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
PY_BLOCK_RX = re.compile(r"```python\s*\n(.*?)```", re.S)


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
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("$", "").strip().rstrip(".")
    s = re.sub(r"\s+", "", s)
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return s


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


def complete_one(url: str, prompt: str, max_tokens: int, timeout: int = 180) -> tuple[str, str, int]:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-jsonl", required=True)
    ap.add_argument("--exclude-eval", required=True, help="OpenFrontier held-out eval JSONL to exclude")
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18197/v1/completions")
    ap.add_argument("--target-boxed", type=int, default=260)
    ap.add_argument("--target-open", type=int, default=140)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--maxlen", type=int, default=3900)
    ap.add_argument("--max-hesit", type=int, default=4)
    ap.add_argument("--budget-s", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    forbid = load_forbidden_12grams(args.forbid or [])
    eval_prompts: set[str] = set()
    for ln in open(args.exclude_eval, encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        p = obj.get("prefix", "")
        if p:
            forbid.update(word_12grams(p))
            eval_prompts.add(p)
    print(f"Loaded {len(forbid):,} forbidden 12-grams (incl. {len(eval_prompts)} eval prompts)", flush=True)

    seen_ids: set[str] = set()
    acc_boxed = 0
    acc_open = 0
    if os.path.isfile(args.out):
        for ln in open(args.out, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "id" in r:
                seen_ids.add(r["id"])
            if r.get("kind") == "boxed":
                acc_boxed += 1
            else:
                acc_open += 1
        print(f"Resuming: {len(seen_ids)} accepted (boxed={acc_boxed}, open={acc_open})", flush=True)

    boxed_pool: list[dict] = []
    open_pool: list[dict] = []
    for ln in open(args.raw_jsonl, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        u, a = r["user"].strip(), r["assistant"].strip()
        if not u or not a or len(u) > 1500:
            continue
        if any(tok in u for tok in FORBIDDEN_CTRL):
            continue
        if r["id"] in seen_ids:
            continue
        if forbid and word_12grams(u) & forbid:
            continue
        ans_body = a.split("</think>", 1)[1].strip() if "</think>" in a else a
        gold_box = extract_last_boxed(ans_body)
        if gold_box and 1 <= len(gold_box) <= 64 and not any(c in gold_box for c in ("\n", "\\begin{")):
            boxed_pool.append({"id": r["id"], "domain": r["domain"], "user": u, "gold_box": gold_box, "kind": "boxed"})
        elif r["domain"] in ("terminal_code", "kernel", "ai_research", "engineering_swe", "ai_ml_research", "cyber") and len(u) <= 1100:
            open_pool.append({"id": r["id"], "domain": r["domain"], "user": u, "gold_box": None, "kind": "open"})

    rng = random.Random(args.seed)
    rng.shuffle(boxed_pool)
    rng.shuffle(open_pool)
    print(f"Candidate pools: boxed={len(boxed_pool)}, open={len(open_pool)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_f = open(args.out, "a", encoding="utf-8")
    t0 = time.time()
    tried = 0
    tot_tok = 0
    rej = Counter()

    def try_one(item: dict) -> bool:
        nonlocal tried, tot_tok
        kind = item["kind"]
        prefix = (
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            f"<|im_start|>user\n{item['user']}<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
        tried += 1
        try:
            text, fr, ctok = complete_one(args.url, prefix, args.max_tokens)
        except Exception as ex:
            rej["http_err"] += 1
            print(f"  [err] {item['id']}: {ex}", flush=True)
            return False
        tot_tok += ctok
        if fr != "stop":
            rej["no_stop"] += 1
            return False
        if text.count("</think>") != 1 or "<think>" in text:
            rej["bad_think_tag"] += 1
            return False
        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")]
        if any(tok in text for tok in FORBIDDEN_CTRL):
            rej["ctrl_tok"] += 1
            return False
        thk, ans = text.split("</think>", 1)
        thk, ans = thk.strip(), ans.strip()
        if len(thk) < 80 or len(ans) < (16 if kind == "boxed" else 120):
            rej["too_short"] += 1
            return False
        if count_dup_paragraphs(thk) > 0 or count_dup_paragraphs(ans) > 0:
            rej["dup_para"] += 1
            return False
        if len(HESIT_RX.findall(thk)) > args.max_hesit:
            rej["hesit"] += 1
            return False
        if est_qwen4_tokens(prefix) + est_qwen4_tokens(text) + 16 > args.maxlen:
            rej["over_maxlen"] += 1
            return False
        if kind == "boxed":
            pred_box = extract_last_boxed(ans)
            if not answers_match(pred_box, item["gold_box"]):
                rej["wrong_box"] += 1
                return False
        else:
            if not python_blocks_valid(ans):
                rej["bad_py"] += 1
                return False
        rec = {
            "id": item["id"],
            "domain": item["domain"],
            "kind": kind,
            "prefix": prefix,
            "text": text.rstrip(),
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        return True

    bi = oi = 0
    while (time.time() - t0) < args.budget_s:
        need_b = acc_boxed < args.target_boxed and bi < len(boxed_pool)
        need_o = acc_open < args.target_open and oi < len(open_pool)
        if not need_b and not need_o:
            break
        # Interleave ~2 boxed : 1 open so both domains stay balanced under any time budget
        pick_b = need_b and (not need_o or (acc_boxed / max(1, args.target_boxed)) <= (acc_open / max(1, args.target_open)))
        if pick_b:
            if try_one(boxed_pool[bi]):
                acc_boxed += 1
            bi += 1
        else:
            if try_one(open_pool[oi]):
                acc_open += 1
            oi += 1
        if tried % 10 == 0:
            el = max(1e-3, time.time() - t0)
            print(
                f"  [prog] boxed={acc_boxed}/{args.target_boxed} open={acc_open}/{args.target_open} "
                f"tried={tried} avg_tps={tot_tok/el:.1f} el={el:.0f}s rej={dict(rej)}",
                flush=True,
            )
    out_f.close()
    el = time.time() - t0
    print(
        f"DONE in {el:.0f}s: boxed={acc_boxed}/{args.target_boxed}, open={acc_open}/{args.target_open}, "
        f"tried={tried}, tot_tok={tot_tok:,}, avg_tps={tot_tok/max(1e-3,el):.1f}, rej={dict(rej)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
