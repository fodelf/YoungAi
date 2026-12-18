#!/usr/bin/env python3
"""Gate 3B: Evaluate 39 strictly held-out Beyond-FP Frontier Probe prompts via ds4-server."""
import argparse
import json
import re
import sys
import time
import urllib.request

sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval  # noqa: E402

HESIT_RX = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)


def grade_probe_item(row: dict, txt: str) -> tuple[bool, bool, str | None]:
    body, closed, _ = reval.split_think_response(txt, expect_think=True)
    if not closed:
        return False, False, None
    tr = row["track"]
    exp = row["expected"]
    if tr == "code":
        ok, pred = reval.grade_cruxeval(body, exp)
        return closed, ok, pred
    if tr == "math":
        ok, pred = reval.grade_math500(body, exp)
        return closed, ok, pred
    if tr == "mcq":
        ok, pred = reval.grade_mmlu_pro(body, exp, n_options=10)
        return closed, ok, pred
    raise ValueError(f"Unknown track: {tr}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18198)
    ap.add_argument("--probe", default="/home/fodelf/qwen4_eval/stageB_v7/v7b_frontier_probe.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="arm")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}/v1/completions"
    probes = [json.loads(l) for l in open(args.probe, encoding="utf-8") if l.strip()]

    results = []
    by_track = {"code": [0, 0], "math": [0, 0], "mcq": [0, 0]}
    closed_cnt = 0
    hesit_sum = 0
    tot_tok = 0
    tot_t = 0.0

    for item in probes:
        t0 = time.monotonic()
        payload = {
            "model": "qwen4-35b-a3b",
            "prompt": item["prompt"],
            "raw": True,
            "think": True,
            "reasoning_effort": "high",
            "max_tokens": 2048,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            j = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        ch = j["choices"][0]
        txt = ch.get("text", "")
        fr = ch.get("finish_reason", "")
        ctok = int(j.get("usage", {}).get("completion_tokens", 0))
        closed, ok, pred = grade_probe_item(item, txt)
        think_part = txt.split("</think>")[0]
        n_hes = len(HESIT_RX.findall(think_part))

        by_track[item["track"]][1] += 1
        if ok:
            by_track[item["track"]][0] += 1
        if closed:
            closed_cnt += 1
        hesit_sum += n_hes
        tot_tok += ctok
        tot_t += dt

        rec = {
            "id": item["id"],
            "track": item["track"],
            "domain": item["domain"],
            "closed": closed,
            "correct": ok,
            "expected": item["expected"],
            "pred": pred,
            "completion_tokens": ctok,
            "finish_reason": fr,
            "hesit": n_hes,
            "elapsed_s": round(dt, 2),
            "raw_response": txt,
        }
        results.append(rec)
        print(
            f"[{args.tag}] {item['id']:8s} ({item['track']:4s}) closed={str(closed):5s} ok={str(ok):5s} "
            f"exp={item['expected']!r} pred={pred!r} tok={ctok:4d} hes={n_hes:2d}",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_ok = sum(v[0] for v in by_track.values())
    tot_n = sum(v[1] for v in by_track.values())
    summary = {
        "tag": args.tag,
        "total_ok": tot_ok,
        "total_n": tot_n,
        "total_pct": round(100.0 * tot_ok / max(1, tot_n), 2),
        "code": f"{by_track['code'][0]}/{by_track['code'][1]}",
        "math": f"{by_track['math'][0]}/{by_track['math'][1]}",
        "mcq": f"{by_track['mcq'][0]}/{by_track['mcq'][1]}",
        "closed": f"{closed_cnt}/{tot_n}",
        "hesit_total": hesit_sum,
        "avg_tps": round(tot_tok / max(0.01, tot_t), 2),
    }
    print("GATE3B_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
