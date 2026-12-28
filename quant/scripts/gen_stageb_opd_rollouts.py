#!/usr/bin/env python3
"""Blind On-Policy Rollout Collector for Stage B OPD-4096 strictly using OpenFrontier-10K prompts.

Selects diverse, leak-free real user prompts from OpenFrontier-10K (zero gold answers or hints),
rolls out the current 1-bit student (①+② restore-engine) natively in thinking mode (effort=high),
and saves full prefix+text sequences <= maxlen for BF16 FP teacher top-64 logit scoring (--make-ptf1).
"""
import argparse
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

SYS_HIGH = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
MEM_RX = re.compile(r"(reconstructed this from memory|not from a checkout)", re.I)

DOMAIN_BUCKETS = {
    "math": ("ml_math",),
    "stem": ("ai_research", "omniscience_cal"),
    "code": ("terminal_code", "kernel"),
    "general": ("calibration_style", "low_refusal_aligned", "cyber", "engineering_swe"),
}


def bucket_of(domain: str) -> str | None:
    for b, doms in DOMAIN_BUCKETS.items():
        if domain in doms:
            return b
    return None


def build_prompt(user: str) -> str:
    return f"{SYS_HIGH}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>"


def complete_one(url: str, prompt: str, max_tokens: int, timeout: int = 300) -> tuple[str, str, int]:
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
    return ch.get("text", ""), ch.get("finish_reason", ""), int(obj.get("usage", {}).get("completion_tokens", 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-jsonl", required=True)
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag-out", default="")
    ap.add_argument("--url", default="http://127.0.0.1:18197/v1/completions")
    ap.add_argument("--target-math", type=int, default=80)
    ap.add_argument("--target-stem", type=int, default=65)
    ap.add_argument("--target-code", type=int, default=65)
    ap.add_argument("--target-general", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=3200)
    ap.add_argument("--maxlen", type=int, default=3960)
    ap.add_argument("--max-user-chars", type=int, default=1800)
    ap.add_argument("--budget-s", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    forbid = load_forbidden_12grams(args.forbid or [])
    print(f"Loaded {len(forbid):,} forbidden eval 12-grams", flush=True)

    seen_ids: set[str] = set()
    got = Counter()
    if os.path.isfile(args.out):
        for ln in open(args.out, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "id" in r:
                seen_ids.add(r["id"])
            got[r.get("bucket", "other")] += 1
        print(f"Resuming: {len(seen_ids)} rollouts ({dict(got)})", flush=True)

    pools: dict[str, list[dict]] = {k: [] for k in DOMAIN_BUCKETS}
    for ln in open(args.raw_jsonl, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["id"] in seen_ids:
            continue
        b = bucket_of(r.get("domain", ""))
        if not b:
            continue
        u = r.get("user", "").strip()
        if not u or len(u) < 24 or len(u) > args.max_user_chars:
            continue
        if any(tok in u for tok in FORBIDDEN_CTRL):
            continue
        if b == "general" and MEM_RX.search(r.get("assistant", "")):
            continue
        if forbid and (word_12grams(u) & forbid):
            continue
        pools[b].append({"id": r["id"], "domain": r["domain"], "source": r.get("source", ""), "bucket": b, "user": u})

    rng = random.Random(args.seed)
    for k in pools:
        rng.shuffle(pools[k])
    print("Clean blind prompt pools:", {k: len(v) for k, v in pools.items()}, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_f = open(args.out, "a", encoding="utf-8")
    diag_f = open(args.diag_out, "a", encoding="utf-8") if args.diag_out else None

    targets = {
        "math": args.target_math,
        "stem": args.target_stem,
        "code": args.target_code,
        "general": args.target_general,
    }
    idx = {k: 0 for k in targets}
    stats = Counter()
    tried = 0
    tot_tok = 0
    t0 = time.time()

    while (time.time() - t0) < args.budget_s:
        avail = [b for b in targets if got[b] < targets[b] and idx[b] < len(pools[b])]
        if not avail:
            break
        pick = min(avail, key=lambda b: got[b] / max(1, targets[b]))
        item = pools[pick][idx[pick]]
        idx[pick] += 1
        prompt = build_prompt(item["user"])
        p_est = est_qwen4_tokens(prompt)
        gen_cap = min(args.max_tokens, max(256, args.maxlen - p_est - 64))

        tried += 1
        ts = time.time()
        try:
            text, fr, ctok = complete_one(args.url, prompt, gen_cap)
        except Exception as ex:
            stats["http_err"] += 1
            if diag_f:
                diag_f.write(json.dumps({"id": item["id"], "status": "http_err", "err": str(ex)[:160]}) + "\n")
                diag_f.flush()
            continue
        dt = time.time() - ts
        tot_tok += ctok

        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")]
        if not text.strip() or ctok < 24 or any(tok in text for tok in FORBIDDEN_CTRL) or "<think>" in text:
            stats["skip_bad"] += 1
            continue

        # Trim safely if conservative token estimate exceeds maxlen
        while est_qwen4_tokens(prompt) + est_qwen4_tokens(text) + 24 > args.maxlen and len(text) > 256:
            text = text[: int(len(text) * 0.92)].rstrip()
            fr = "trimmed"

        closed = "</think>" in text
        rec = {
            "id": item["id"],
            "bucket": pick,
            "domain": item["domain"],
            "source": item["source"],
            "finish_reason": fr,
            "closed": closed,
            "ctok": ctok,
            "prefix": prompt,
            "text": text.rstrip(),
        }
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        got[pick] += 1
        stats[f"fr_{fr}"] += 1
        if closed:
            stats["closed"] += 1
        if diag_f:
            diag_f.write(json.dumps({
                "id": item["id"], "bucket": pick, "fr": fr, "closed": closed,
                "ctok": ctok, "elapsed_s": round(dt, 2),
            }) + "\n")
            diag_f.flush()

        if tried % 10 == 0:
            el = max(1e-3, time.time() - t0)
            print(
                f"  [opd] tried={tried} saved={sum(got.values())} ({dict(got)}) "
                f"closed={stats['closed']}/{tried} tps={tot_tok/el:.1f} el={el:.0f}s stats={dict(stats)}",
                flush=True,
            )

    out_f.close()
    if diag_f:
        diag_f.close()
    el = max(1e-3, time.time() - t0)
    print(
        f"DONE in {el:.1f}s: tried={tried}, saved={sum(got.values())} ({dict(got)}), "
        f"tot_tok={tot_tok:,}, avg_tps={tot_tok/el:.1f}, stats={dict(stats)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
