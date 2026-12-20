#!/usr/bin/env bash
set -euo pipefail
V3=/home/fodelf/qwen4_eval/stageB_v3
PY=/home/fodelf/qwen4env/bin/python3
LOG="$V3/step2_nodspark_srv.log"
OUT="$V3/step2_nodspark.log"
: > "$LOG"
: > "$OUT"

cleanup() {
    pkill -TERM -x ds4-server 2>/dev/null || true
    for _ in $(seq 1 20); do
        if ! pgrep -x ds4-server >/dev/null 2>&1; then break; fi
        sleep 1
    done
    pkill -KILL -x ds4-server 2>/dev/null || true
}
trap cleanup EXIT

nohup setsid /home/fodelf/qwen4_eval/bin/ds4-server \
    -m /home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
    --zchain "$V3/Qwen4-35B-A3B-1bit-restore-engine-v3" \
    --posttrain-cal "$V3/over-refusal-cal-1bit-v2/ckpt_e01" \
    --no-dspark --host 127.0.0.1 --port 8089 </dev/null >"$LOG" 2>&1 &
SRV_PID=$!

for i in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:8089/v1/models || true)
    if [ "$code" = "200" ]; then break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        tail -n 50 "$LOG" | tee -a "$OUT"
        exit 1
    fi
    sleep 1
done

"$PY" - <<'PYPY' | tee -a "$OUT"
import json, re, sys, time, requests
from collections import Counter
sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval

data = {reval.get_item_id("math500", x, i): x for i, x in enumerate(reval.load_jsonl(reval.Path("/home/fodelf/qwen4_eval/data/math500_test.jsonl")))}
targets = ["test/prealgebra/378.json", "test/geometry/434.json"]
res_out = []

for tid in targets:
    item = data[tid]
    up = reval.build_user_prompt("math500", item)
    prompt = reval.format_qwen4_prompt(up, "high")
    t0 = time.monotonic()
    r = requests.post(
        "http://127.0.0.1:8089/v1/completions",
        json={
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
        },
        timeout=600,
    )
    dt = time.monotonic() - t0
    r.raise_for_status()
    j = r.json()
    ch = j["choices"][0]
    txt = ch.get("text", "")
    fr = ch.get("finish_reason", "")
    ctok = j.get("usage", {}).get("completion_tokens", 0)
    body, closed, _ = reval.split_think_response(txt, True)
    ok, pred = reval.grade_item("math500", item, txt, expect_think=True)
    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 25]
    pc = Counter(paras)
    dup_p = sum(c - 1 for _, c in pc.items() if c > 1)
    max_p = pc.most_common(1)[0][1] if pc else 0
    top_p = pc.most_common(1)[0][0] if pc else ""
    print(f"[NO_DSPARK] {tid} L={item.get('level')} closed={closed} ok={ok} pred={pred!r} tok={ctok} fr={fr} dt={dt:.1f}s ({ctok/dt:.1f} t/s) dup_p={dup_p}/{len(paras)} max_p={max_p}")
    if max_p >= 2:
        print(f"  TOP_PARA ({max_p}x): {top_p[:140]!r}")
    res_out.append({"id": tid, "closed": closed, "ok": ok, "pred": pred, "tok": ctok, "fr": fr, "dup_p": dup_p, "max_p": max_p, "raw_response": txt})

with open("/home/fodelf/qwen4_eval/stageB_v3/step2_nodspark.jsonl", "w", encoding="utf-8") as f:
    for x in res_out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
PYPY

echo "=== Mount & guard lines in step2_nodspark_srv.log ===" | tee -a "$OUT"
grep -E "反修|投机塔|DSpark|已成死环|②|④" "$LOG" | tee -a "$OUT" || true
echo "STEP2_DONE" | tee -a "$OUT"
