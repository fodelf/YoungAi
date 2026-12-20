#!/usr/bin/env python3
"""Phase 2: BF16 FP decisive breakout continuations (from v6 student rollouts) + full verified Track C/M/Q traces."""
import ast
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from fractions import Fraction
from v7_common import HF_DIR, V7_DIR, load_qwen4_tokenizer

URL = "http://127.0.0.1:18196/v1/completions"
HESIT_RE = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\bLet me double|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)


def make_raw_prefix(q: str, reasoning_prefix: str = "") -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{q}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{reasoning_prefix}"
    )


def snap_clean_boundary(rc: str, pos: int, lo: int = 0) -> str:
    pos = max(lo, min(len(rc), pos))
    if pos < len(rc) and rc[pos].isalnum() and pos > 0 and rc[pos - 1].isalnum():
        while pos > lo and rc[pos - 1].isalnum():
            pos -= 1
    return rc[:pos].rstrip(" \t\r\n")


def extract_cuts(rec: dict, tok) -> list[dict]:
    rc = (rec.get("reasoning_content") or "").strip()
    if not rc:
        return []
    rc_ids = tok.encode(rc, add_special_tokens=False)
    if len(rc_ids) < 60:
        return []
    matches = list(HESIT_RE.finditer(rc))
    cuts = []
    used_chars = []

    # Cut A: right before first hesitation in [45..550] tok, else 35% fallback
    cut_a = None
    for m in matches:
        cand = snap_clean_boundary(rc, m.start())
        if len(cand) < 50:
            continue
        k = len(tok.encode(cand, add_special_tokens=False))
        if 45 <= k <= 550:
            cut_a = ("cutA_pre_hesit", cand, k)
            break
    if cut_a is None:
        target_k = max(55, min(420, int(0.35 * len(rc_ids))))
        cand_raw = tok.decode(rc_ids[:target_k], skip_special_tokens=False)
        cand = snap_clean_boundary(rc, len(cand_raw))
        if len(cand) >= 50:
            k = len(tok.encode(cand, add_special_tokens=False))
            if 45 <= k <= 550:
                cut_a = ("cutA_fallback", cand, k)
    if cut_a is not None:
        cuts.append({"cut_type": cut_a[0], "reasoning_prefix": cut_a[1], "rc_pfx_tok": cut_a[2]})
        used_chars.append(len(cut_a[1]))

    # Cut B: right after a hesitation clause
    for m in matches:
        tail = rc[m.end() : min(len(rc), m.end() + 160)]
        stop_m = re.search(r"([.?!。\n])", tail)
        end_pos = m.end() + (stop_m.end() if stop_m else min(len(tail), 90))
        cand = snap_clean_boundary(rc, end_pos, lo=m.end())
        if len(cand) <= (used_chars[0] + 40 if used_chars else 50):
            continue
        k = len(tok.encode(cand, add_special_tokens=False))
        if 100 <= k <= 720:
            cuts.append({"cut_type": "cutB_mid_hesit", "reasoning_prefix": cand, "rc_pfx_tok": k})
            break
    return cuts


def query_fp_raw(raw_prefix: str, max_tokens: int) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-fp",
        "prompt": raw_prefix,
        "raw": True,
        "think": True,
        "reasoning_effort": "high",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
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


# ---- Verifiers ----
def after_think(full_txt: str) -> str:
    pos = full_txt.rfind("</think>")
    return full_txt[pos + len("</think>") :].strip() if pos >= 0 else full_txt


def _strict_py_equal(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_py_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return len(a) == len(b) and all(k in b and _strict_py_equal(a[k], b[k]) for k in a)
    if isinstance(a, (set, frozenset)):
        return len(a) == len(b) and all(any(_strict_py_equal(x, y) for y in b) for x in a)
    return a == b


def verify_code(ans_text: str, expected_repr: str) -> tuple[bool, str | None]:
    blocks = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", ans_text, re.S)
    cand = None
    if blocks:
        inner = re.sub(r"```[a-zA-Z]*\n?|```", "", blocks[-1]).strip()
        if "assert" in inner and "==" in inner:
            cand = inner.split("==", 1)[1].strip()
        else:
            cand = inner
    if cand is None:
        return False, None
    try:
        vp = ast.literal_eval(cand)
        vg = ast.literal_eval(expected_repr)
        return _strict_py_equal(vp, vg), cand
    except Exception:
        return cand.strip() == expected_repr.strip(), cand


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _norm_math(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"[\\$,\s{}]", lambda m: "" if m.group(0) in ",$ \t\n" else m.group(0), s)
    return s.strip()


def verify_math(ans_text: str, expected_ans: str) -> tuple[bool, str | None]:
    box = extract_last_boxed(ans_text)
    if box is None:
        return False, None
    nb = _norm_math(box)
    ng = _norm_math(expected_ans)
    if nb == ng:
        return True, box
    # Base notation normalization e.g. 421_{5} vs 421_5
    if nb.replace("{", "").replace("}", "") == ng.replace("{", "").replace("}", ""):
        return True, box
    # Fraction / float equivalence
    def to_frac(expr: str):
        expr = expr.replace("{", "").replace("}", "")
        m = re.match(r"^(-?)\\frac(\d+)(\d+)$", expr)
        # fallback regex for \frac{p}{q} before brace strip
        return None
    raw_b = box.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    raw_g = expected_ans.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    if raw_b == raw_g:
        return True, box
    def eval_num(t: str):
        t = t.replace("$", "").replace(",", "").strip()
        m = re.match(r"^(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}$", t)
        if m:
            f = Fraction(int(m.group(2)), int(m.group(3)))
            return -f if m.group(1) == "-" else f
        try:
            return Fraction(t)
        except Exception:
            return None
    fb, fg = eval_num(raw_b), eval_num(raw_g)
    if fb is not None and fg is not None:
        return fb == fg, box
    return False, box


def verify_mcq(ans_text: str, expected_letter: str) -> tuple[bool, str | None]:
    for pat in (
        r"(?:the\s+answer\s+is|answer\s*:)\s*\(?([A-J])\)?",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"(?:^|\n)\s*\(?([A-J])\)?\s*$",
    ):
        m = re.findall(pat, ans_text, re.I)
        if m:
            pred = m[-1].upper()
            return pred == expected_letter.upper(), pred
    return False, None


def verify_track(track: str, ans_text: str, expected: str) -> tuple[bool, str | None]:
    if track == "code":
        return verify_code(ans_text, expected)
    if track == "math":
        return verify_math(ans_text, expected)
    if track == "mcq":
        return verify_mcq(ans_text, expected)
    return False, None


def run_batch(jobs: list[dict], out_path: str, kind_label: str) -> None:
    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            if ln.strip():
                done.add(json.loads(ln)["job_id"])
    rem = [j for j in jobs if j["job_id"] not in done]
    print(f"[{kind_label}] total={len(jobs)} done={len(done)} remaining={len(rem)}", flush=True)
    if not rem:
        return
    t0_all = time.monotonic()
    tot_tok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, j in enumerate(rem, 1):
            t0 = time.monotonic()
            mtok = min(j["max_tok"], 1500 - j["pfx_tok"])
            if mtok < 128:
                continue
            try:
                res = query_fp_raw(j["prefix"], max_tokens=mtok)
            except Exception as exc:
                print(f"[{kind_label}] ERROR {j['job_id']}: {exc}", flush=True)
                continue
            dt = time.monotonic() - t0
            ch = res["choices"][0]
            txt = ch.get("text", "")
            fr = ch.get("finish_reason", "")
            ctok = int(res.get("usage", {}).get("completion_tokens", 0))
            tot_tok += ctok
            full_txt = (j.get("rc_prefix", "") + txt)
            has_close = txt.count("</think>") == 1
            ans_part = after_think(full_txt) if "</think>" in full_txt else ""
            ver_ok, pred = verify_track(j["track"], ans_part, j["expected"]) if ans_part else (False, None)
            rec = {
                "job_id": j["job_id"],
                "id": j["id"],
                "track": j["track"],
                "domain": j.get("domain", ""),
                "cut_type": j.get("cut_type", "full"),
                "q": j["q"],
                "prefix": j["prefix"],
                "text": txt,
                "finish_reason": fr,
                "pfx_tok": j["pfx_tok"],
                "completion_tokens": ctok,
                "has_close": has_close,
                "expected": j["expected"],
                "pred": pred,
                "verified_ok": bool(ver_ok),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.monotonic() - t0_all
            print(
                f"[{kind_label} {i}/{len(rem)}] {j['job_id']:28s} fr={fr:6s} close={int(has_close)} ok={int(ver_ok)} "
                f"tok={j['pfx_tok']:3d}+{ctok:4d} {ctok/max(dt,0.01):5.1f} t/s (avg {tot_tok/max(el,0.01):5.1f} t/s)",
                flush=True,
            )


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    rollouts = [json.loads(l) for l in open(f"{V7_DIR}/student_rollouts_v7.jsonl", encoding="utf-8") if l.strip()]

    # 1. Select up to 75 MCQ branches + 35 Math branches from hesitant/wrong/unclosed student traces
    mcq_branches, math_branches = [], []
    for rec in rollouts:
        stu_ok, _ = verify_track(rec["track"], rec.get("content", ""), rec.get("expected", "")) if rec.get("content") else (False, None)
        is_hard = (not stu_ok) or (rec.get("finish_reason") == "length") or (rec.get("hesit_matches", 0) >= 1)
        cuts = extract_cuts(rec, tok)
        if not is_hard:
            cuts = [c for c in cuts if c["cut_type"].startswith("cutA")]
        for c in cuts:
            pfx = make_raw_prefix(rec["q"], c["reasoning_prefix"])
            pfx_tok = len(tok.encode(pfx, add_special_tokens=False))
            if pfx_tok > 920:
                continue
            item = {
                "job_id": f"{rec['id']}::{c['cut_type']}",
                "id": rec["id"],
                "track": rec["track"],
                "domain": rec.get("domain", ""),
                "cut_type": c["cut_type"],
                "q": rec["q"],
                "rc_prefix": c["reasoning_prefix"],
                "prefix": pfx,
                "pfx_tok": pfx_tok,
                "max_tok": 1024,
                "expected": rec["expected"],
                "prio": (0 if not stu_ok else 1, 0 if rec.get("finish_reason") == "length" else 1, 0 if c["cut_type"] == "cutB_mid_hesit" else 1),
            }
            if rec["track"] == "mcq":
                mcq_branches.append(item)
            else:
                math_branches.append(item)

    mcq_branches.sort(key=lambda x: (x["prio"], hashlib.sha256(x["job_id"].encode()).hexdigest()))
    math_branches.sort(key=lambda x: (x["prio"], hashlib.sha256(x["job_id"].encode()).hexdigest()))
    branch_jobs = mcq_branches[:75] + math_branches[:35]
    run_batch(branch_jobs, f"{V7_DIR}/fp_branches_v7.jsonl", "fp_branch_v7")

    # 2. Full BF16 FP traces:
    # - All 80 Track C Python code traces
    # - All 55 Track M math traces
    # - 35 representative Track Q MCQs (prioritizing student failures/hesitations, 15 Law + 12 Business + 8 STEM)
    full_jobs = []
    for ln in open(f"{V7_DIR}/v7_prompts_code.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        it = json.loads(ln)
        pfx = make_raw_prefix(it["q"])
        full_jobs.append({
            "job_id": it["id"], "id": it["id"], "track": "code", "domain": it["domain"],
            "q": it["q"], "rc_prefix": "", "prefix": pfx,
            "pfx_tok": len(tok.encode(pfx, add_special_tokens=False)),
            "max_tok": 1280, "expected": it["expected_repr"],
        })
    for ln in open(f"{V7_DIR}/v7_prompts_math.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        it = json.loads(ln)
        pfx = make_raw_prefix(it["q"])
        full_jobs.append({
            "job_id": it["id"], "id": it["id"], "track": "math", "domain": it["domain"],
            "q": it["q"], "rc_prefix": "", "prefix": pfx,
            "pfx_tok": len(tok.encode(pfx, add_special_tokens=False)),
            "max_tok": 1320, "expected": it["expected_ans"],
        })
    # Representative Track Q MCQs: at least 50 (up to 80 if branch yield < 40), prioritizing failures/hesitations
    stu_by_id = {r["id"]: r for r in rollouts if r["track"] == "mcq"}
    def mcq_pick(prefix_tag: str, n_pick: int):
        cands = [r for r in stu_by_id.values() if r["id"].startswith(prefix_tag)]
        def keyf(r):
            ok, _ = verify_mcq(r.get("content", ""), r["expected"]) if r.get("content") else (False, None)
            return (0 if not ok else 1, 0 if r.get("finish_reason") == "length" else 1, -r.get("hesit_matches", 0), r["id"])
        cands.sort(key=keyf)
        return cands[:n_pick]

    if len(branch_jobs) < 40:
        picked_mcq = mcq_pick("law_", 35) + mcq_pick("biz_", 25) + mcq_pick("stem_", 20)
    else:
        picked_mcq = mcq_pick("law_", 22) + mcq_pick("biz_", 16) + mcq_pick("stem_", 12)
    print(f"[phase2_plan] branch_jobs={len(branch_jobs)} (mcq={len([x for x in branch_jobs if x['track']=='mcq'])}, math={len([x for x in branch_jobs if x['track']=='math'])}) | full_mcq={len(picked_mcq)}", flush=True)
    for it in picked_mcq:
        pfx = make_raw_prefix(it["q"])
        full_jobs.append({
            "job_id": it["id"], "id": it["id"], "track": "mcq", "domain": it["domain"],
            "q": it["q"], "rc_prefix": "", "prefix": pfx,
            "pfx_tok": len(tok.encode(pfx, add_special_tokens=False)),
            "max_tok": 1150, "expected": it["expected"],
        })

    run_batch(full_jobs, f"{V7_DIR}/fp_full_v7.jsonl", "fp_full_v7")


if __name__ == "__main__":
    main()
