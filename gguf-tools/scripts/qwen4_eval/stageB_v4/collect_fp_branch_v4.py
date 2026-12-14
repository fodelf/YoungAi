#!/usr/bin/env python3
"""Phase 2: Extract 1-bit student hesitation prefixes & run BF16 FP decisive continuations."""
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

URL = "http://127.0.0.1:18196/v1/completions"
V4_DIR = "/home/fodelf/qwen4_eval/stageB_v4"
HF_DIR = "/home/fodelf/ds4-main/hf/Qwen4-35B-A3B"

HESIT_RE = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bHold on\b|\bLet me double\b|等等|不过|不对|再想想)",
    re.I,
)


def make_raw_prefix(q: str, reasoning_prefix: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{q}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{reasoning_prefix}"
    )


def snap_clean_boundary(rc: str, pos: int, lo: int = 0) -> str:
    """Trim cut backward to avoid slicing inside an ASCII word."""
    pos = max(lo, min(len(rc), pos))
    if pos < len(rc) and rc[pos].isalnum() and pos > 0 and rc[pos - 1].isalnum():
        while pos > lo and rc[pos - 1].isalnum():
            pos -= 1
    return rc[:pos].rstrip(" \t\r\n")


def extract_cuts(rec: dict, tok) -> list[dict]:
    rc = (rec.get("reasoning_content") or "").strip()
    if not rc:
        return []
    rc_ids = tok.encode(rc, add_special_tokens=False)
    if len(rc_ids) < 120:
        return []

    matches = list(HESIT_RE.finditer(rc))
    cuts: list[dict] = []
    used_chars: list[int] = []

    # Cut A: Pre-hesitation (right before first hesitation in [80..550] tok, else 35% fallback)
    cut_a = None
    for m in matches:
        cand = snap_clean_boundary(rc, m.start())
        if len(cand) < 80:
            continue
        k = len(tok.encode(cand, add_special_tokens=False))
        if 80 <= k <= 550:
            cut_a = ("cutA_pre_hesit", cand, k)
            break
    if cut_a is None:
        target_k = max(100, min(450, int(0.35 * len(rc_ids))))
        cand_raw = tok.decode(rc_ids[:target_k], skip_special_tokens=False)
        cand = snap_clean_boundary(rc, len(cand_raw))
        if len(cand) >= 80:
            k = len(tok.encode(cand, add_special_tokens=False))
            if 80 <= k <= 550:
                cut_a = ("cutA_fallback", cand, k)
    if cut_a is not None:
        cuts.append({"cut_type": cut_a[0], "reasoning_prefix": cut_a[1], "rc_pfx_tok": cut_a[2]})
        used_chars.append(len(cut_a[1]))

    # Cut B: Mid-hesitation breakout (just past a hesitation clause, total in [140..720] tok)
    for m in matches:
        tail = rc[m.end() : min(len(rc), m.end() + 160)]
        stop_m = re.search(r"([.?!。\n])", tail)
        end_pos = m.end() + (stop_m.end() if stop_m else min(len(tail), 90))
        cand = snap_clean_boundary(rc, end_pos, lo=m.end())
        if len(cand) <= (used_chars[0] + 40 if used_chars else 80):
            continue
        k = len(tok.encode(cand, add_special_tokens=False))
        if 140 <= k <= 720:
            cuts.append({"cut_type": "cutB_mid_hesit", "reasoning_prefix": cand, "rc_pfx_tok": k})
            break

    return cuts


def query_fp_raw(raw_prefix: str, max_tokens: int = 1024) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-fp",
        "prompt": raw_prefix,
        "raw": True,
        "think": True,
        "reasoning_effort": "high",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "max_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": False,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    rollouts = [json.loads(l) for l in open(f"{V4_DIR}/student_rollouts_v4.jsonl", encoding="utf-8") if l.strip()]

    eval_tasks = []
    train_tasks = []
    for rec in rollouts:
        cuts = extract_cuts(rec, tok)
        is_hesit = (rec.get("hesit_matches", 0) >= 1) or (rec.get("finish_reason") == "length")
        if rec["split"] == "train" and not is_hesit:
            cuts = [c for c in cuts if c["cut_type"].startswith("cutA")]
        for c in cuts:
            raw_pfx = make_raw_prefix(rec["q"], c["reasoning_prefix"])
            pfx_tok = len(tok.encode(raw_pfx, add_special_tokens=False))
            if pfx_tok > 900:
                continue
            bid = f"{rec['id']}::{c['cut_type']}"
            item = {
                "branch_id": bid,
                "id": rec["id"],
                "split": rec["split"],
                "cut_type": c["cut_type"],
                "is_hesit": is_hesit,
                "q": rec["q"],
                "raw_prefix": raw_pfx,
                "pfx_tok": pfx_tok,
                "rc_pfx_tok": c["rc_pfx_tok"],
            }
            if rec["split"] == "eval":
                eval_tasks.append(item)
            else:
                train_tasks.append(item)

    if len(train_tasks) > 145:
        train_tasks.sort(
            key=lambda x: (
                0 if x["is_hesit"] else 1,
                0 if x["cut_type"] == "cutB_mid_hesit" else 1,
                hashlib.sha256(x["branch_id"].encode("utf-8")).hexdigest(),
            )
        )
        train_tasks = train_tasks[:145]
        train_tasks.sort(key=lambda x: hashlib.sha256(("ord:" + x["branch_id"]).encode("utf-8")).hexdigest())

    tasks = eval_tasks + train_tasks
    with open(f"{V4_DIR}/branch_tasks_v4.jsonl", "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    out_path = f"{V4_DIR}/fp_branches_v4.jsonl"
    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            if ln.strip():
                done.add(json.loads(ln)["branch_id"])

    rem = [t for t in tasks if t["branch_id"] not in done]
    print(f"[phase2] eval_tasks={len(eval_tasks)} train_tasks={len(train_tasks)} done={len(done)} remaining={len(rem)}", flush=True)
    if not rem:
        return

    smoke = rem[0]
    sres = query_fp_raw(smoke["raw_prefix"], max_tokens=min(1024, 1500 - smoke["pfx_tok"]))
    stxt = sres["choices"][0].get("text", "")
    sfr = sres["choices"][0].get("finish_reason", "")
    print(f"[phase2-smoke] {smoke['branch_id']} fr={sfr} tok={sres.get('usage',{}).get('completion_tokens',0)} has_close={'</think>' in stxt} tail={stxt[-120:]!r}", flush=True)

    t0_all = time.monotonic()
    tot_tok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, t in enumerate(rem, 1):
            t0 = time.monotonic()
            if i == 1:
                res = sres
            else:
                try:
                    res = query_fp_raw(t["raw_prefix"], max_tokens=min(1024, 1500 - t["pfx_tok"]))
                except Exception as exc:
                    print(f"[phase2] ERROR {t['branch_id']}: {exc}", flush=True)
                    continue
            dt = time.monotonic() - t0
            ch = res["choices"][0]
            txt = ch.get("text", "")
            fr = ch.get("finish_reason", "")
            ctok = int(res.get("usage", {}).get("completion_tokens", 0))
            tot_tok += ctok
            has_close = txt.count("</think>") == 1
            rec = {
                "branch_id": t["branch_id"],
                "id": t["id"],
                "split": t["split"],
                "cut_type": t["cut_type"],
                "q": t["q"],
                "prefix": t["raw_prefix"],
                "text": txt,
                "finish_reason": fr,
                "pfx_tok": t["pfx_tok"],
                "completion_tokens": ctok,
                "has_close": has_close,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.monotonic() - t0_all
            print(
                f"[{i}/{len(rem)}] {t['split']:5s} {t['branch_id']:28s} fr={fr:6s} close={has_close} "
                f"ptok={t['pfx_tok']:3d} ctok={ctok:4d} {ctok/max(dt,0.01):5.1f} t/s (avg {tot_tok/max(el,0.01):5.1f} t/s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
