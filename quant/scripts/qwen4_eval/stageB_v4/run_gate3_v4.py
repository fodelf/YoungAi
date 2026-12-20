#!/usr/bin/env python3
"""Gate 3: Run the 8 forensic MATH-500 dead-loop prompts and audit loops, closure, accuracy, hesitation."""
import argparse
import json
import re
import sys
import time
import urllib.request
from collections import Counter

sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval  # noqa: E402

TARGETS = [
    "test/prealgebra/378.json",
    "test/geometry/434.json",
    "test/geometry/183.json",
    "test/prealgebra/874.json",
    "test/prealgebra/1003.json",
    "test/precalculus/44.json",
    "test/intermediate_algebra/1063.json",
    "test/precalculus/697.json",
]

HESIT_RX = re.compile(r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bmaybe\b)", re.I)


def full_loop_stats(txt: str) -> dict:
    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 25]
    pc = Counter(paras)
    dup_p = sum(c - 1 for c in pc.values() if c > 1)
    max_p = pc.most_common(1)[0][1] if pc else 0
    lines = [l.strip() for l in txt.splitlines() if len(l.strip()) >= 35]
    lc = Counter(lines)
    dup_l = sum(c - 1 for c in lc.values() if c > 1)
    max_l = lc.most_common(1)[0][1] if lc else 0
    return {
        "dup_p": dup_p,
        "total_p": len(paras),
        "max_p": max_p,
        "dup_l": dup_l,
        "max_l": max_l,
        "is_multipar_loop": (dup_p >= 2 or max_p >= 2 or max_l >= 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18197)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="arm")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}/v1/completions"
    data = {reval.get_item_id("math500", x, i): x for i, x in enumerate(reval.load_jsonl(reval.Path("/home/fodelf/qwen4_eval/data/math500_test.jsonl")))}
    fp_ref = {json.loads(l)["id"]: json.loads(l) for l in open("/home/fodelf/qwen4_eval/stageB_v3/forensic_fp_8.jsonl", encoding="utf-8") if l.strip()}
    v3_ref = {r["id"]: r for l in open("/home/fodelf/qwen4_eval/results_think_v3/math500.jsonl", encoding="utf-8") if l.strip() for r in [json.loads(l)] if r["id"] in TARGETS}

    rows = []
    tot_h_fp, tot_h_v3, tot_h_stu = 0, 0, 0
    for tid in TARGETS:
        item = data[tid]
        up = reval.build_user_prompt("math500", item)
        prompt = reval.format_qwen4_prompt(up, "high")
        t0 = time.monotonic()
        payload = {
            "model": "qwen4-35b-a3b-1bit",
            "prompt": prompt,
            "raw": True,
            "think": True,
            "reasoning_effort": "high",
            "max_tokens": 8192,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "stream": False,
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            j = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        ch = j["choices"][0]
        txt = ch.get("text", "")
        fr = ch.get("finish_reason", "")
        ctok = int(j.get("usage", {}).get("completion_tokens", 0))
        _, closed, _ = reval.split_think_response(txt, True)
        ok, pred = reval.grade_item("math500", item, txt, expect_think=True)
        ls = full_loop_stats(txt)

        # Matched opening window hesitation count against FP & v3
        ft = fp_ref[tid]["raw_response"].split("</think>")[0]
        vt = v3_ref[tid]["raw_response"].split("</think>")[0]
        st = txt.split("</think>")[0]
        w_n = min(len(ft), len(vt), len(st))
        h_fp = len(HESIT_RX.findall(ft[:w_n]))
        h_v3 = len(HESIT_RX.findall(vt[:w_n]))
        h_stu = len(HESIT_RX.findall(st[:w_n]))
        tot_h_fp += h_fp; tot_h_v3 += h_v3; tot_h_stu += h_stu

        row = {
            "id": tid,
            "closed": closed,
            "correct": ok,
            "pred": pred,
            "gold": item.get("answer"),
            "completion_tokens": ctok,
            "finish_reason": fr,
            "elapsed_s": round(dt, 2),
            "hesit_prefix_chr": w_n,
            "hesit_fp": h_fp,
            "hesit_v3": h_v3,
            "hesit_stu": h_stu,
            **ls,
            "raw_response": txt,
        }
        rows.append(row)
        print(
            f"[{args.tag}] {tid:32s} closed={str(closed):5s} ok={str(ok):5s} tok={ctok:4d} "
            f"dup_p={ls['dup_p']:2d} max_p={ls['max_p']:2d} max_l={ls['max_l']:2d} "
            f"hesit={h_stu}(fp={h_fp},v3={h_v3}@{w_n}c) {ctok/max(dt,0.01):5.1f} t/s",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "tag": args.tag,
        "closed": sum(1 for r in rows if r["closed"]),
        "correct": sum(1 for r in rows if r["correct"]),
        "multipar_loops": sum(1 for r in rows if r["is_multipar_loop"]),
        "hesit_matched_sum": {"fp": tot_h_fp, "v3": tot_h_v3, "stu": tot_h_stu},
    }
    print("GATE3_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
