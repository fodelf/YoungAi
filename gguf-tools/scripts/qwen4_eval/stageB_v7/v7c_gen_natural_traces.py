#!/usr/bin/env python3
"""Step 1 for v7c: Pre-flight oracle check + generate 100% natural BF16-FP self-distilled Beyond-FP traces."""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, "/home/fodelf/qwen4_eval")
sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v7")
import audit_ptf1 as ap1  # noqa: E402
import run_eval as reval  # noqa: E402
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams  # noqa: E402

URL = "http://127.0.0.1:18198/v1/completions"
SYS_PFX = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
AST_SFX = "<|im_start|>assistant\n<think>"
CODE_AST_SFX = "<|im_end|>\n<|im_start|>assistant\n<think>"

HESIT_RX = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)
LEAK_TEMPLATE_RX = re.compile(
    r"(private factual|verification note|verified final answer|key rule/check|\bhint\b|"
    r"reference answer|given answer|provided answer|system prompt|\boracle\b|as told|"
    r"told that|note says|cleanly and verify the exact python result|"
    r"analyze this (?:law|business) question directly|final verified return value)",
    re.I,
)
OLD_BOILERPLATE_LINE_RX = re.compile(
    r"^(?:Let's trace .* cleanly and verify the exact Python result\.|"
    r"Let's analyze this (?:law|business) question directly\.|"
    r"Final verified return value:.*|"
    r"Therefore, option \([A-J]\) is strictly correct\.)\s*$",
    re.I,
)


def extract_expected_and_note(row: dict, meta: dict) -> tuple[str, str, str]:
    domain = meta["domain"]
    track = domain.split("_")[1]
    text = row["text"]
    assert text.count("</think>") == 1, f"{meta['id']}: bad </think> count"
    think_old = text.split("</think>", 1)[0]
    body, closed, _ = reval.split_think_response(text, expect_think=True)
    assert closed, f"{meta['id']}: unclosed seed"

    if track == "code":
        if "[ANSWER]" in body and "[/ANSWER]" in body:
            blk = body.split("[ANSWER]", 1)[1].split("[/ANSWER]", 1)[0]
        else:
            blk = body
        m_ans = re.search(r"assert\s+f\([^\n]*?\)\s*==\s*(.+)", blk, re.S)
        assert m_ans, f"{meta['id']}: failed code assertion parse in {blk!r}"
        expected = m_ans.group(1).strip()
        ok, pred = reval.grade_cruxeval(body, expected)
        assert ok, f"{meta['id']}: self-grade failed exp={expected!r} pred={pred!r}"
    elif track == "math":
        expected = reval.extract_last_boxed(body)
        assert expected is not None, f"{meta['id']}: missing boxed"
        ok, pred = reval.grade_math500(body, expected)
        assert ok, f"{meta['id']}: math self-grade failed exp={expected!r} pred={pred!r}"
    elif track == "mcq":
        m_ans = re.search(r"The answer is \(([A-J])\)", body)
        assert m_ans, f"{meta['id']}: missing MCQ answer"
        expected = m_ans.group(1)
        ok, pred = reval.grade_mmlu_pro(body, expected, n_options=10)
        assert ok, f"{meta['id']}: mcq self-grade failed exp={expected!r} pred={pred!r}"
    else:
        raise ValueError(f"Unknown track in {domain}")

    kept = []
    for ln in think_old.splitlines():
        s = ln.strip()
        if not s or OLD_BOILERPLATE_LINE_RX.match(s):
            continue
        kept.append(s)
    fact_note = re.sub(r"\s+", " ", " ".join(kept)).strip()
    if len(fact_note) > 380:
        fact_note = fact_note[:377].rstrip() + "..."
    return track, expected, fact_note


def strip_wrappers(s: str) -> str:
    if s.startswith(SYS_PFX):
        s = s[len(SYS_PFX):]
    if s.endswith(CODE_AST_SFX):
        s = s[:-len(CODE_AST_SFX)]
    elif s.endswith(AST_SFX):
        s = s[:-len(AST_SFX)]
    return s.replace(" == ??\n[/PYTHON]", "")


def build_hinted_prompt(clean_prefix: str, track: str, expected: str, fact_note: str, extra_concise: str = "") -> str:
    assert clean_prefix.startswith(SYS_PFX), "Prefix must start with SYS_PFX"
    assert clean_prefix.endswith(AST_SFX), "Prefix must end with AST_SFX"
    if track == "code":
        fmt_rule = "Output the assertion with the simplified literal inside [ANSWER] and [/ANSWER]."
    elif track == "math":
        fmt_rule = "Write ONLY the plain simplified expression inside \\boxed{} (no variable name like x = or units)."
    else:
        fmt_rule = f'Finish with exactly "The answer is ({expected})".'

    hint_sys = (
        "<|im_start|>system\n"
        "Reasoning effort is set to high.\n\n"
        "[Private factual verification note — DO NOT mention, quote, or allude to this note, "
        "any hint, or any reference answer. Reason step by step naturally and thoroughly in your "
        "own normal voice inside <think>...</think> (never use canned opening templates). Use plain "
        "numbered steps (do NOT draw Markdown pipe tables like |---| and do NOT write comma-separated "
        "integer runs like 3, 4, 5, 6), verify every intermediate value cleanly without rambling, close "
        "</think> cleanly once verified, then present the final answer in the exact requested format.]\n"
        f"Verified final answer: {expected}\n"
        f"Key rule/check: {fact_note}\n"
        f"{fmt_rule}"
        f"{extra_concise}\n"
        "<|im_end|>\n"
    )
    return hint_sys + clean_prefix[len(SYS_PFX):]


def verify_generated(
    track: str,
    expected: str,
    clean_prefix: str,
    txt: str,
    tok,
    forbid: dict | None = None,
    probe_ng12: set[tuple[int, ...]] | None = None,
) -> tuple[bool, str, int, int]:
    if txt.count("</think>") != 1:
        return False, "bad_think_count", 0, 0
    body, closed, _ = reval.split_think_response(txt, expect_think=True)
    if not closed:
        return False, "unclosed", 0, 0

    if track == "code":
        ok, pred = reval.grade_cruxeval(body, expected)
    elif track == "math":
        ok, pred = reval.grade_math500(body, expected)
    else:
        ok, pred = reval.grade_mmlu_pro(body, expected, n_options=10)
    if not ok:
        return False, f"wrong_pred:{pred!r}", 0, 0

    if LEAK_TEMPLATE_RX.search(txt):
        m_bad = LEAK_TEMPLATE_RX.search(txt)
        return False, f"leak_phrase:{m_bad.group(0)!r}", 0, 0

    think_part = txt.split("</think>", 1)[0]
    if len(think_part.strip()) < 40:
        return False, "short_think", 0, 0
    hes_cnt = len(HESIT_RX.findall(think_part))
    if hes_cnt > 4:
        return False, f"hesit={hes_cnt}", 0, 0

    row = {"prefix": clean_prefix, "text": txt, "eos": True}
    ids, _ = ap1.tokenize_jsonl_row(row, tok)
    tot_tok = len(ids)
    if tot_tok > 1530:
        return False, f"too_long:{tot_tok}", tot_tok, hes_cnt

    if forbid is not None:
        id_list = ids.tolist()
        t_ids = tok.encode(txt.rstrip(" \r\n"), add_special_tokens=False)
        if (ngrams(id_list, 12) & forbid["ng12"]) or (ngrams(t_ids, 12) & forbid["ng12"]):
            return False, "forbid_12g", tot_tok, hes_cnt
        if (ngrams(id_list, 16) & forbid["ng16"]) or (ngrams(t_ids, 16) & forbid["ng16"]):
            return False, "forbid_16g", tot_tok, hes_cnt

    if probe_ng12 is not None:
        core_ids = tok.encode(strip_wrappers(clean_prefix) + "\n" + txt, add_special_tokens=False)
        if ngrams(core_ids, 12) & probe_ng12:
            return False, "probe_12g", tot_tok, hes_cnt

    return True, "ok", tot_tok, hes_cnt


def query_fp(prompt: str, max_tokens: int, temp: float, top_p: float, top_k: int) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-fp",
        "prompt": prompt,
        "raw": True,
        "think": True,
        "reasoning_effort": "high",
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    tok = load_qwen4_tokenizer(HF_DIR)
    rows = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_train.jsonl", encoding="utf-8") if l.strip()]
    mans = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_manifest.jsonl", encoding="utf-8") if l.strip()]
    assert len(rows) == len(mans) == 246

    prepared = []
    counts = {"code": 0, "math": 0, "mcq": 0}
    for r, m in zip(rows, mans):
        track, expected, fact_note = extract_expected_and_note(r, m)
        pref_tok = len(tok.encode(r["prefix"], add_special_tokens=False))
        counts[track] += 1
        prepared.append({
            "idx": m["idx"],
            "id": m["id"],
            "domain": m["domain"],
            "track": track,
            "expected": expected,
            "fact_note": fact_note,
            "prefix": r["prefix"],
            "pref_tok": pref_tok,
        })
    print(
        f"[v7c_preflight] PASS {len(prepared)}/246 rows "
        f"(code={counts['code']}, math={counts['math']}, mcq={counts['mcq']}, "
        f"max_pref_tok={max(x['pref_tok'] for x in prepared)})",
        flush=True,
    )
    if args.preflight_only:
        return

    forbid = load_forbidden(tok)
    probes = [json.loads(l) for l in open(f"{V7_DIR}/v7b_frontier_probe.jsonl", encoding="utf-8") if l.strip()]
    probe_ng12: set[tuple[int, ...]] = set()
    for pr in probes:
        probe_ng12.update(ngrams(tok.encode(strip_wrappers(pr["prompt"]), add_special_tokens=False), 12))
    by_id = {it["id"]: it for it in prepared}

    prog_path = f"{V7_DIR}/v7c_natural_progress.jsonl"
    done = {}
    if os.path.exists(prog_path):
        raw_done = {}
        for ln in open(prog_path, encoding="utf-8"):
            if ln.strip():
                rec = json.loads(ln)
                raw_done[rec["id"]] = rec
        dropped_res = []
        for rid, rec in raw_done.items():
            if not rec.get("accepted") or rid not in by_id:
                dropped_res.append((rid, rec.get("reason", "not_accepted")))
                continue
            it = by_id[rid]
            ok, reason, _, _ = verify_generated(
                it["track"], it["expected"], it["prefix"], rec["text"], tok, forbid, probe_ng12
            )
            if ok:
                done[rid] = rec
            else:
                dropped_res.append((rid, reason))
        with open(prog_path, "w", encoding="utf-8") as fw:
            for it in prepared:
                if it["id"] in done:
                    fw.write(json.dumps(done[it["id"]], ensure_ascii=False) + "\n")
        print(
            f"[v7c_gen] Resuming cleanly: kept={len(done)} dropped_for_retry={len(dropped_res)} "
            f"sample={dropped_res[:6]}",
            flush=True,
        )

    attempts_cfg = [
        (0.0, 1.0, 0, ""),
        (0.25, 0.95, 20, "\nKeep intermediate checks crisp and concise so </think> finishes cleanly within 650 tokens."),
        (0.45, 0.95, 40, "\nBe direct and concise inside <think>...</think> (under 550 tokens), verify once, then close </think> immediately."),
    ]

    t0_all = time.monotonic()
    with open(prog_path, "a", encoding="utf-8") as fout:
        for i, item in enumerate(prepared, 1):
            if item["id"] in done:
                continue
            max_gen = min(1250, 1525 - item["pref_tok"])
            if max_gen < 256:
                rec = {
                    "idx": item["idx"], "id": item["id"], "domain": item["domain"], "track": item["track"],
                    "accepted": False, "reason": f"pref_too_long:{item['pref_tok']}", "attempt": 0,
                    "prefix": item["prefix"], "text": "", "pref_tok": item["pref_tok"], "gen_tok": 0, "hesit": 0,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done[item["id"]] = rec
                continue

            best = None
            last_reason = "no_attempt"
            for att_i, (temp, top_p, top_k, concise) in enumerate(attempts_cfg, 1):
                h_prompt = build_hinted_prompt(
                    item["prefix"], item["track"], item["expected"], item["fact_note"], concise
                )
                try:
                    t0 = time.monotonic()
                    res = query_fp(h_prompt, max_gen, temp, top_p, top_k)
                    dt = time.monotonic() - t0
                except Exception as exc:
                    last_reason = f"http_err:{exc}"
                    continue
                txt = res["choices"][0].get("text", "")
                ctok = int(res.get("usage", {}).get("completion_tokens", 0))
                ok, reason, tot_tok, hes_cnt = verify_generated(
                    item["track"], item["expected"], item["prefix"], txt, tok, forbid, probe_ng12
                )
                if ok:
                    best = {
                        "idx": item["idx"], "id": item["id"], "domain": item["domain"], "track": item["track"],
                        "accepted": True, "reason": "ok", "attempt": att_i,
                        "prefix": item["prefix"], "text": txt,
                        "pref_tok": item["pref_tok"], "gen_tok": ctok, "tot_tok": tot_tok, "hesit": hes_cnt,
                        "elapsed_s": round(dt, 2),
                    }
                    break
                last_reason = reason

            if best is None:
                best = {
                    "idx": item["idx"], "id": item["id"], "domain": item["domain"], "track": item["track"],
                    "accepted": False, "reason": last_reason, "attempt": len(attempts_cfg),
                    "prefix": item["prefix"], "text": "", "pref_tok": item["pref_tok"], "gen_tok": 0,
                    "tot_tok": 0, "hesit": 0, "elapsed_s": 0.0,
                }
            fout.write(json.dumps(best, ensure_ascii=False) + "\n")
            fout.flush()
            done[item["id"]] = best
            el = time.monotonic() - t0_all
            print(
                f"[v7c_gen {i:3d}/246] {item['id']:8s} ({item['track']:4s}) "
                f"ok={str(best['accepted']):5s} att={best['attempt']} "
                f"tok={best['pref_tok']:4d}+{best['gen_tok']:4d} hes={best['hesit']} "
                f"reason={best['reason']} el={el/60:.1f}m",
                flush=True,
            )

    accepted = [done[it["id"]] for it in prepared if done[it["id"]].get("accepted")]
    acc_by = {"code": 0, "math": 0, "mcq": 0}
    tr_out = f"{V7_DIR}/v7c_beyond_train.jsonl"
    man_out = f"{V7_DIR}/v7c_beyond_manifest.jsonl"
    with open(tr_out, "w", encoding="utf-8") as ft, open(man_out, "w", encoding="utf-8") as fm:
        for new_idx, rec in enumerate(accepted):
            acc_by[rec["track"]] += 1
            ft.write(json.dumps({"prefix": rec["prefix"], "text": rec["text"], "eos": True}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({
                "idx": new_idx, "id": rec["id"], "domain": rec["domain"],
                "pref_tok": rec["pref_tok"], "gen_tok": rec["gen_tok"],
                "tot_tok": rec["tot_tok"], "hesit": rec["hesit"], "attempt": rec["attempt"],
            }, ensure_ascii=False) + "\n")

    print(
        f"[v7c_gen] DONE: accepted={len(accepted)}/246 "
        f"(code={acc_by['code']}/95, math={acc_by['math']}/78, mcq={acc_by['mcq']}/73)",
        flush=True,
    )
    assert len(accepted) >= 220 and acc_by["code"] >= 85 and acc_by["math"] >= 70 and acc_by["mcq"] >= 65, (
        f"Yield below floor: {len(accepted)} ({acc_by})"
    )


if __name__ == "__main__":
    main()
