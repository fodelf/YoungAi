import json, sys, time, requests
sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import run_eval_cand as rec

URL = "http://127.0.0.1:8089/v1/chat/completions"
PRE_V3 = "/home/fodelf/qwen4_eval/results_think_pre_stageB_v3/math500.jsonl"
DATA_M500 = "/home/fodelf/qwen4_eval/data/math500_test.jsonl"
OUT = "/home/fodelf/qwen4_eval/stageB_v3/gate3_probe26.jsonl"

pre_rows = [json.loads(l) for l in open(PRE_V3, encoding="utf-8")]
unclosed_ids = [r["id"] for r in pre_rows if not r.get("think_closed", True)]
data_rows = {rec.get_item_id("math500", x, i): x for i, x in enumerate(rec.load_jsonl(rec.Path(DATA_M500)))}

print(f"Probing {len(unclosed_ids)} previously unclosed MATH-500 items...", flush=True)
closed_cnt = 0
correct_cnt = 0
results = []

with open(OUT, "w", encoding="utf-8") as fout:
    for idx, iid in enumerate(unclosed_ids):
        item = data_rows[iid]
        prompt = rec.build_user_prompt("math500", item)
        t0 = time.monotonic()
        resp = requests.post(
            URL,
            json={
                "model": "qwen4-35b-a3b-1bit",
                "reasoning_effort": "high",
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "max_tokens": 8192,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=600,
        )
        dt = time.monotonic() - t0
        resp.raise_for_status()
        j = resp.json()
        ch = j["choices"][0]
        msg = ch["message"]
        rc = msg.get("reasoning_content") or ""
        c = msg.get("content") or ""
        fr = ch.get("finish_reason", "")
        usage = j.get("usage", {})
        ctok = int(usage.get("completion_tokens", 0))
        # Chat completions returns separated reasoning_content & content when </think> closed.
        # If content is empty, </think> did not close inside max_tokens=8192.
        closed = len(c.strip()) > 0
        if closed:
            closed_cnt += 1
            ok, pred = rec.grade_math500(c, item["answer"])
        else:
            ok, pred = False, None
        if ok:
            correct_cnt += 1
        rec_out = {
            "id": iid,
            "level": item.get("level"),
            "answer": item.get("answer"),
            "pred": pred,
            "think_closed": closed,
            "correct": ok,
            "finish_reason": fr,
            "completion_tokens": ctok,
            "elapsed_sec": round(dt, 2),
            "rc_chars": len(rc),
            "content_chars": len(c),
        }
        fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        fout.flush()
        print(
            f"[{idx+1:02d}/{len(unclosed_ids)}] id={iid} L={item.get('level')} "
            f"closed={closed} ok={ok} pred={pred!r} gold={item.get('answer')!r} "
            f"tok={ctok} fr={fr} dt={dt:.1f}s ({ctok/max(dt,0.01):.1f} t/s)",
            flush=True,
        )

print(f"\nGATE3_DONE: closed={closed_cnt}/{len(unclosed_ids)} correct={correct_cnt}/{len(unclosed_ids)}", flush=True)
