import json, re, sys, time, requests
from collections import Counter
sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval

data = {
    reval.get_item_id("math500", x, i): x
    for i, x in enumerate(reval.load_jsonl(reval.Path("/home/fodelf/qwen4_eval/data/math500_test.jsonl")))
}
targets = [
    "test/prealgebra/378.json",
    "test/geometry/434.json",
    "test/geometry/183.json",
    "test/prealgebra/874.json",
    "test/prealgebra/1003.json",
    "test/precalculus/44.json",
    "test/intermediate_algebra/1063.json",
    "test/precalculus/697.json",
]

out_path = "/home/fodelf/qwen4_eval/stageB_v3/forensic_fp_8.jsonl"
with open(out_path, "w", encoding="utf-8") as fout:
    for tid in targets:
        item = data[tid]
        up = reval.build_user_prompt("math500", item)
        prompt = reval.format_qwen4_prompt(up, "high")
        t0 = time.monotonic()
        r = requests.post(
            "http://127.0.0.1:8089/v1/completions",
            json={
                "model": "qwen4-35b-a3b-fp",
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
            timeout=900,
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
        row = {
            "id": tid,
            "level": item.get("level"),
            "gold": item.get("answer"),
            "think_closed": closed,
            "correct": ok,
            "pred": pred,
            "completion_tokens": ctok,
            "finish_reason": fr,
            "elapsed_sec": round(dt, 2),
            "dup_paras": dup_p,
            "total_paras": len(paras),
            "max_para_rep": max_p,
            "raw_response": txt,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(
            f"[BF16_FP] {tid} L={item.get('level')} closed={closed} ok={ok} "
            f"pred={pred!r} gold={item.get('answer')!r} tok={ctok} fr={fr} "
            f"dt={dt:.1f}s ({ctok/max(dt,0.01):.1f} t/s) dup_p={dup_p}/{len(paras)} max_p={max_p}",
            flush=True,
        )
