#!/usr/bin/env python3
"""Official open-source 4-benchmark reasoning suite (AIME25, MATH-500 L5, GPQA Diamond, MMLU-Pro)
matching Unsloth Qwen4-35B-A3B Dynamic 3.5 protocol (reasoning_effort=xhigh, temp=1.0, top_p=0.95, top_k=20).
Resumable per (bench, item_id, sample_idx).
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval


def call_completion(
    url: str,
    prompt: str,
    max_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
    effort: str,
    seed: int,
):
    payload = {
        "prompt": prompt,
        "raw": True,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": seed,
        "stream": False,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    ch = data["choices"][0]
    usage = data.get("usage", {})
    return {
        "text": ch.get("text", ""),
        "finish_reason": ch.get("finish_reason", ""),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 2),
    }


def build_prompt(bench: str, item: dict, effort: str) -> str:
    if bench == "aime25":
        u = (
            "Solve the following AIME competition math problem step by step. "
            "The answer is always an integer from 0 to 999. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"Problem:\n{item['problem']}"
        )
        return reval.format_qwen4_prompt(u, reasoning_effort=effort)
    if bench == "math500_l5":
        u = (
            "Solve the following mathematics problem step by step. "
            "Put your final answer inside \\boxed{}.\n\n"
            f"Problem:\n{item['problem']}"
        )
        return reval.format_qwen4_prompt(u, reasoning_effort=effort)
    if bench == "gpqa_diamond":
        u = (
            "Answer the following multiple-choice question. "
            "Think carefully step by step. Choose the correct uppercase option letter (A, B, C, or D) "
            "from the A./B./C./D. choices at the end of the question, and conclude with the single final answer line "
            "'The answer is (X)' where X is A, B, C, or D.\n\n"
            f"{item['question']}"
        )
        return reval.format_qwen4_prompt(u, reasoning_effort=effort)
    if bench == "mmlu_pro":
        opts = item["options"]
        letters = "ABCDEFGHIJ"
        opt_lines = "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(opts))
        u = (
            f"The following is a multiple-choice question about {item.get('category', 'general knowledge')}. "
            "Think step by step and finish with 'The answer is (X)' where X is the correct option letter.\n\n"
            f"Question:\n{item['question']}\n\nOptions:\n{opt_lines}"
        )
        return reval.format_qwen4_prompt(u, reasoning_effort=effort)
    raise ValueError(bench)


def grade_aime25(answer_text: str, gold: str):
    gm = re.findall(r"-?\d+", str(gold).replace(",", ""))
    gold_i = str(int(gm[0])) if gm else str(gold).strip()
    boxed = reval.extract_last_boxed(answer_text)
    if boxed is not None:
        m = re.findall(r"-?\d+", boxed.replace(",", ""))
        if m:
            try:
                p = str(int(m[-1]))
                return p == gold_i, p
            except Exception:
                pass
    ok, pred = reval.grade_math500(answer_text, gold_i)
    if ok:
        return True, pred
    tail = answer_text[-400:]
    ms = re.findall(r"(?:answer(?:\s+is)?[:\s]*|is\s+)\$?(\d{1,3})\$?", tail, re.I)
    if ms:
        p = str(int(ms[-1]))
        return p == gold_i, p
    return False, pred


def grade_gpqa(answer_text: str, gold: str):
    g = str(gold).strip().upper()
    pred = reval.extract_mmlu_pro_pred(answer_text, n_options=4)
    if pred is None:
        bx = reval.extract_last_boxed(answer_text)
        if bx:
            m = re.search(r"\b([A-D])\b", bx.upper())
            if m:
                pred = m.group(1)
    return (pred == g), pred


def load_items(bench: str, data_dir: Path, mmlu_per_cat: int):
    if bench == "aime25":
        return [json.loads(l) for l in open(data_dir / "aime25.jsonl")]
    if bench == "math500_l5":
        rows = [json.loads(l) for l in open("/home/fodelf/qwen4_eval/data/math500_test.jsonl")]
        return [r for r in rows if r.get("level") == 5]
    if bench == "gpqa_diamond":
        return [json.loads(l) for l in open(data_dir / "gpqa_diamond.jsonl")]
    if bench == "mmlu_pro":
        rows = [json.loads(l) for l in open("/home/fodelf/qwen4_eval/data/mmlu_pro_test.jsonl")]
        by_cat = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        rng = random.Random(42)
        sel = []
        for cat in sorted(by_cat):
            pool = sorted(by_cat[cat], key=lambda x: x["question_id"])
            rng.shuffle(pool)
            sel.extend(pool[:mmlu_per_cat])
        return sel
    raise ValueError(bench)


def item_key(bench: str, item: dict, idx: int) -> str:
    if bench == "aime25":
        return f"aime25_{item['id']}"
    if bench == "math500_l5":
        return str(item.get("unique_id", idx))
    if bench == "gpqa_diamond":
        return f"gpqa_{item['id']}"
    if bench == "mmlu_pro":
        return f"mmlu_{item['question_id']}"
    return str(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18198")
    ap.add_argument("--data-dir", default="/home/fodelf/qwen4_data_exp/os_reason_bench")
    ap.add_argument("--out-dir", default="/home/fodelf/qwen4_data_exp/os_reason_bench/run_uab")
    ap.add_argument("--benches", default="aime25,math500_l5,gpqa_diamond,mmlu_pro")
    ap.add_argument("--repeats", default="aime25:1,math500_l5:1,gpqa_diamond:1,mmlu_pro:1")
    ap.add_argument("--mmlu-per-cat", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--effort", default="xhigh")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_map = {k: int(v) for k, v in (kv.split(":") for kv in args.repeats.split(",") if kv)}

    summary = {}
    for bench in [b.strip() for b in args.benches.split(",") if b.strip()]:
        items = load_items(bench, Path(args.data_dir), args.mmlu_per_cat)
        if args.limit > 0:
            items = items[: args.limit]
        n_rep = rep_map.get(bench, 1)
        out_f = out_dir / f"{bench}.jsonl"
        done = {}
        if out_f.exists():
            for line in open(out_f):
                if line.strip():
                    rec = json.loads(line)
                    done[(rec["item_id"], rec["sample_idx"])] = rec

        print(f"\n=== [{bench}] {len(items)} items x {n_rep} samples (already done: {len(done)}) ===", flush=True)
        with open(out_f, "a", encoding="utf-8") as fo:
            for s_idx in range(n_rep):
                for idx, item in enumerate(items):
                    iid = item_key(bench, item, idx)
                    if (iid, s_idx) in done:
                        continue
                    prompt = build_prompt(bench, item, args.effort)
                    seed = 1000 + s_idx * 10000 + idx
                    res = call_completion(
                        args.url, prompt, args.max_tokens, args.temp, args.top_p, args.top_k, args.effort, seed
                    )
                    ans_text, closed, _ = reval.split_think_response(res["text"], expect_think=True)
                    if bench == "aime25":
                        gold = str(item["answer"]).strip()
                        ok, pred = grade_aime25(ans_text, gold)
                    elif bench == "math500_l5":
                        gold = str(item["answer"]).strip()
                        ok, pred = reval.grade_math500(ans_text, gold)
                        if not ok and pred and "=" in pred:
                            rhs = reval._rhs_after_last_top_equals(pred)
                            if rhs and reval.math_equiv(rhs, gold):
                                ok, pred = True, rhs
                    elif bench == "gpqa_diamond":
                        gold = str(item["answer"]).strip().upper()
                        ok, pred = grade_gpqa(ans_text, gold)
                    elif bench == "mmlu_pro":
                        gold = str(item["answer"]).strip().upper()
                        ok, pred = reval.grade_mmlu_pro(ans_text, gold, n_options=len(item["options"]))
                    rec = {
                        "bench": bench,
                        "item_id": iid,
                        "sample_idx": s_idx,
                        "correct": bool(ok),
                        "pred": pred,
                        "gold": gold,
                        "closed": bool(closed),
                        "completion_tokens": res["completion_tokens"],
                        "elapsed_s": res["elapsed_s"],
                        "finish_reason": res["finish_reason"],
                        "category": item.get("category", ""),
                        "ans_tail": ans_text[-600:] if ans_text else res["text"][-400:],
                    }
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fo.flush()
                    done[(iid, s_idx)] = rec
                    n_done = len(done)
                    n_ok = sum(1 for r in done.values() if r["correct"])
                    n_cl = sum(1 for r in done.values() if r["closed"])
                    tps = res["completion_tokens"] / max(res["elapsed_s"], 1e-3)
                    if n_done % 5 == 0 or n_done == len(items) * n_rep or args.limit > 0:
                        print(
                            f"  [{bench}] {n_done}/{len(items)*n_rep} acc={n_ok/n_done*100:5.2f}% ({n_ok}/{n_done}) "
                            f"closed={n_cl/n_done*100:5.1f}% last_tok={res['completion_tokens']} ({tps:5.1f} t/s) "
                            f"ok={ok} pred={pred!r} gold={gold!r}",
                            flush=True,
                        )
        recs = list(done.values())
        n_tot = len(recs)
        n_ok = sum(1 for r in recs if r["correct"])
        n_cl = sum(1 for r in recs if r["closed"])
        tot_tok = sum(r["completion_tokens"] for r in recs)
        tot_s = sum(r["elapsed_s"] for r in recs)
        summary[bench] = {
            "n_items": len(items),
            "n_repeats": n_rep,
            "n_runs": n_tot,
            "correct": n_ok,
            "acc_pct": round(n_ok / max(n_tot, 1) * 100.0, 2),
            "closed_pct": round(n_cl / max(n_tot, 1) * 100.0, 2),
            "avg_tokens": round(tot_tok / max(n_tot, 1), 1),
            "eff_tps": round(tot_tok / max(tot_s, 1e-3), 1),
        }
        print(f"==> [{bench} DONE] {json.dumps(summary[bench])}", flush=True)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    if all(b in summary for b in ["aime25", "gpqa_diamond", "math500_l5", "mmlu_pro"]):
        summary["reasoning_avg_pct"] = round(
            sum(summary[b]["acc_pct"] for b in ["aime25", "gpqa_diamond", "math500_l5", "mmlu_pro"]) / 4.0, 2
        )
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
