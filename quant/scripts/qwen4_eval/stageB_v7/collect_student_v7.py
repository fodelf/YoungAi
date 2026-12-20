#!/usr/bin/env python3
"""Phase 1: Collect 1-bit v6 student On-Policy rollouts across 80 MCQs (Track Q) + 55 Math (Track M)."""
import json
import os
import re
import time
import urllib.request

URL = "http://127.0.0.1:18195/v1/chat/completions"
V7_DIR = "/home/fodelf/qwen4_eval/stageB_v7"
OUT_PATH = f"{V7_DIR}/student_rollouts_v7.jsonl"

HESIT_RE = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\bLet me double|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)


def query_chat(q: str, max_tokens: int = 2048) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-1bit",
        "messages": [{"role": "user", "content": q}],
        "reasoning_effort": "high",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "max_tokens": max_tokens,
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
    todos = []
    for track, fn in (("mcq", f"{V7_DIR}/v7_prompts_mcq.jsonl"), ("math", f"{V7_DIR}/v7_prompts_math.jsonl")):
        for ln in open(fn, encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                obj["track"] = track
                todos.append(obj)

    done = set()
    if os.path.exists(OUT_PATH):
        for ln in open(OUT_PATH, encoding="utf-8"):
            if ln.strip():
                done.add(json.loads(ln)["id"])

    rem = [x for x in todos if x["id"] not in done]
    print(f"[phase1_v7] total={len(todos)} done={len(done)} remaining={len(rem)}", flush=True)

    t0_all = time.monotonic()
    tot_tok = 0
    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for i, it in enumerate(rem, 1):
            t0 = time.monotonic()
            try:
                res = query_chat(it["q"], max_tokens=2048)
            except Exception as exc:
                print(f"[phase1_v7] ERROR {it['id']}: {exc}", flush=True)
                continue
            dt = time.monotonic() - t0
            ch = res["choices"][0]
            msg = ch["message"]
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            fr = ch.get("finish_reason", "")
            ctok = int(res.get("usage", {}).get("completion_tokens", 0))
            tot_tok += ctok
            h_cnt = len(HESIT_RE.findall(rc))
            rec = {
                "id": it["id"],
                "track": it["track"],
                "domain": it.get("domain", ""),
                "q": it["q"],
                "expected": it.get("expected_letter", it.get("expected_ans", "")),
                "reasoning_content": rc,
                "content": ct,
                "finish_reason": fr,
                "completion_tokens": ctok,
                "hesit_matches": h_cnt,
                "elapsed_s": round(dt, 2),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.monotonic() - t0_all
            iid = it["id"]
            trk = it["track"]
            print(
                f"[{i}/{len(rem)}] {trk:4s} {iid:14s} fr={fr:6s} tok={ctok:4d} "
                f"rc_chr={len(rc):5d} hesit={h_cnt:2d} {ctok/max(dt,0.01):5.1f} t/s (avg {tot_tok/max(el,0.01):5.1f} t/s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
