#!/usr/bin/env python3
"""Collect BF16 FP teacher trajectories from ds4-server /v1/completions (raw=True)."""
import argparse
import json
import os
import sys
import time
import urllib.request

SCRIPT_DIR = "/home/fodelf/ds4-main/gguf-tools/scripts"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402


def render_qwen4_prompt(q: str, effort: str) -> str:
    tag = "<think>" if effort in ("low", "high", "xhigh") else "<think></think>"
    return (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{tag}"
    )


def post_completion(url: str, prompt: str, effort: str, max_tokens: int, timeout: int = 600) -> dict:
    api_effort = "none" if effort == "off" else effort
    payload = {
        "prompt": prompt,
        "raw": True,
        "thinking": effort != "off",
        "reasoning_effort": api_effort,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--hf", default="/home/fodelf/ds4-main/hf/Qwen4-35B-A3B")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(args.hf)
    todos = [json.loads(ln) for ln in open(args.prompts, "r", encoding="utf-8") if ln.strip()]

    if args.smoke > 0:
        # Pick 1 low, 1 high, 1 off
        picked = []
        for eff in ("low", "high", "off"):
            for it in todos:
                if it["effort"] == eff:
                    picked.append(it)
                    break
        todos = picked[: args.smoke]

    done_ids = set()
    if args.smoke == 0 and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    done_ids.add(json.loads(ln)["id"])

    if args.limit > 0:
        todos = [it for it in todos if it["id"] not in done_ids][: args.limit]
    else:
        todos = [it for it in todos if it["id"] not in done_ids]

    print(f"[collect] running {len(todos)} items (already_done={len(done_ids)}, smoke={args.smoke})", flush=True)
    mode = "w" if args.smoke > 0 else "a"
    t_start = time.time()
    n_ok = 0
    n_tot_tok = 0

    with open(args.out, mode, encoding="utf-8") as fout:
        for idx, it in enumerate(todos, 1):
            effort = it["effort"]
            prompt = render_qwen4_prompt(it["q"], effort)
            official = tok.apply_chat_template(
                [{"role": "user", "content": it["q"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=effort,
            )
            if official != prompt:
                raise RuntimeError(f"Template mismatch for {it['id']}:\n{prompt!r}\nvs\n{official!r}")

            t0 = time.time()
            try:
                res = post_completion(args.url, prompt, effort, it["max_tokens"])
            except Exception as exc:
                print(f"[collect] ERROR id={it['id']} ({effort}): {exc}", flush=True)
                continue
            dt = time.time() - t0
            ch = res["choices"][0]
            text = ch.get("text", "")
            fr = ch.get("finish_reason", "")
            comp_tok = int(res.get("usage", {}).get("completion_tokens", 0))
            prompt_tok = int(res.get("usage", {}).get("prompt_tokens", 0))
            n_tot_tok += comp_tok

            if effort != "off":
                has_close = "</think>" in text
                post = text.split("</think>", 1)[1] if has_close else ""
                think_part = text.split("</think>", 1)[0] if has_close else text
                valid = (fr == "stop") and has_close and bool(think_part.strip()) and bool(post.strip())
            else:
                valid = (fr == "stop") and ("</think>" not in text) and ("<think>" not in text) and bool(text.strip())

            if valid:
                n_ok += 1

            rec = {
                "id": it["id"],
                "src": it["src"],
                "q": it["q"],
                "effort": effort,
                "max_tokens": it["max_tokens"],
                "prompt": prompt,
                "completion": text,
                "finish_reason": fr,
                "prompt_tok": prompt_tok,
                "completion_tok": comp_tok,
                "elapsed_s": round(dt, 2),
                "tok_s": round(comp_tok / dt, 2) if dt > 0 else 0.0,
                "valid": valid,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            el = time.time() - t_start
            avg_speed = n_tot_tok / el if el > 0 else 0.0
            print(
                f"[{idx}/{len(todos)}] id={it['id']} eff={effort} fr={fr} valid={valid} "
                f"ptok={prompt_tok} ctok={comp_tok} {rec['tok_s']:.1f} t/s (avg {avg_speed:.1f} t/s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
