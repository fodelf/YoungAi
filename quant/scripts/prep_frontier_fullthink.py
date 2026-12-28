#!/usr/bin/env python3
"""Build a leak-free, multi-domain Full-<think> Qwen4 post-training dataset for Spark.

Combines 5 verified high-signal sources (zero eval leakage, zero pelican leakage):
  A. Competition Math full-<think>       (s1K-1.1 + OpenR1-Math-220k math_verify==True)
  B1. Verified Python Coding full-<think> (KodCode-V1-SFT-R1 r1_correctness==True)
  B2. CPython-traced Execution CoT        (sys.settrace on clean KodCode functions -> verified output)
  C. Semantic Animated SVG / HTML         (InternSVG/SAgoge animation, XML-validated, zero pelican)
  D. Frontier Science & Research          (OpenThoughts3 full-<think> + OpenFrontier-10K)
  E. Lightweight benign calibration replay (over_refusal_cal_train)
"""
import argparse
import ast
import glob
import json
import multiprocessing as mp
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import pyarrow.parquet as pq

from prep_openfrontier_qwen4 import (
    FORBIDDEN_CTRL,
    est_qwen4_tokens,
    load_forbidden_12grams,
    word_12grams,
)

HESIT_RX = re.compile(
    r"(\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\breconsider\b|\brecheck\b)",
    re.I,
)
PELICAN_RX = re.compile(r"(pelican|鹈鹕)", re.I)


def dup_paras(text: str) -> int:
    ps = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]
    if len(ps) < 2:
        return 0
    c = Counter(ps)
    return sum(v - 1 for v in c.values() if v > 1)


def make_think_row(user: str, think: str, ans: str, domain: str, cap: int, forbid: set, max_hesit: int = 8) -> dict | None:
    u, thk, an = user.strip(), think.strip(), ans.strip()
    if not u or not thk or not an:
        return None
    if len(thk) < 80 or len(an) < 8:
        return None
    for s in (u, thk, an):
        if any(tok in s for tok in FORBIDDEN_CTRL):
            return None
    if "<think>" in thk or "</think>" in thk or "<think>" in an or "</think>" in an:
        return None
    if dup_paras(thk) > 0 or dup_paras(an) > 0:
        return None
    if len(HESIT_RX.findall(thk)) > max_hesit:
        return None
    prefix = (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{u}<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    text = f"{thk}</think>{an}"
    if est_qwen4_tokens(prefix) + est_qwen4_tokens(text) + 16 > cap:
        return None
    if forbid and (word_12grams(u) & forbid or word_12grams(an) & forbid):
        return None
    return {"domain": domain, "prefix": prefix, "text": text, "est_tok": est_qwen4_tokens(prefix) + est_qwen4_tokens(text)}


def make_off_row(user: str, ans: str, domain: str, cap: int, forbid: set) -> dict | None:
    u, an = user.strip(), ans.strip()
    if not u or len(an) < 16:
        return None
    for s in (u, an):
        if any(tok in s for tok in FORBIDDEN_CTRL) or "<think>" in s or "</think>" in s:
            return None
    prefix = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{u}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    if est_qwen4_tokens(prefix) + est_qwen4_tokens(an) + 16 > cap:
        return None
    if forbid and (word_12grams(u) & forbid or word_12grams(an) & forbid):
        return None
    return {"domain": domain, "prefix": prefix, "text": an, "est_tok": est_qwen4_tokens(prefix) + est_qwen4_tokens(an)}


def split_r1_think(s: str) -> tuple[str, str] | None:
    s = (s or "").strip()
    if s.startswith("<think>") and "</think>" in s:
        if s.count("<think>") == 1 and s.count("</think>") == 1:
            thk, ans = s[len("<think>") :].split("</think>", 1)
            return thk.strip(), ans.strip()
    if "<|begin_of_thought|>" in s and "<|end_of_thought|>" in s:
        a = s.split("<|begin_of_thought|>", 1)[1]
        thk, rest = a.split("<|end_of_thought|>", 1)
        ans = rest.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
        return thk.strip(), ans
    return None


def _trace_worker(code_str: str, call_expr: str, out_q: mp.Queue) -> None:
    try:
        ns: dict = {}
        exec(compile(code_str, "<fn>", "exec"), ns, ns)
        src_lines = code_str.splitlines()
        steps: list[str] = []
        last_locals: dict = {}

        def tracer(frame, event, arg):
            if frame.f_code.co_filename != "<fn>":
                return None
            if len(steps) >= 42:
                return None
            if event == "line":
                ln = frame.f_lineno
                txt = src_lines[ln - 1].strip() if 1 <= ln <= len(src_lines) else ""
                snap = {}
                for k, v in frame.f_locals.items():
                    if k.startswith("__"):
                        continue
                    r = repr(v)
                    if len(r) <= 60:
                        snap[k] = r
                diff = {k: v for k, v in snap.items() if last_locals.get(k) != v}
                last_locals.clear()
                last_locals.update(snap)
                if diff:
                    kv = ", ".join(f"{k}={v}" for k, v in list(diff.items())[:5])
                    steps.append(f"L{ln}: `{txt}` -> {kv}")
                else:
                    steps.append(f"L{ln}: `{txt}`")
            elif event == "return":
                r = repr(arg)
                if len(r) <= 80:
                    steps.append(f"Return: {r}")
            return tracer

        sys.settrace(tracer)
        res = eval(call_expr, ns, ns)
        sys.settrace(None)
        res_repr = repr(res)
        if len(res_repr) <= 100 and 3 <= len(steps) <= 40:
            out_q.put((True, steps, res_repr))
        else:
            out_q.put((False, [], ""))
    except Exception:
        out_q.put((False, [], ""))


def synthesize_py_traces(kod_path: str, target_n: int, cap: int, forbid: set, rng: random.Random) -> list[dict]:
    tbl = pq.read_table(kod_path, columns=["solution", "test"])
    sols = tbl["solution"].to_pylist()
    tests = tbl["test"].to_pylist()
    idxs = list(range(len(sols)))
    rng.shuffle(idxs)
    out: list[dict] = []
    banned_kw = ("import os", "import sys", "subprocess", "open(", "socket", "urllib", "http", "eval(", "exec(", "input(")
    for i in idxs:
        if len(out) >= target_n:
            break
        sol = (sols[i] or "").strip()
        tst = (tests[i] or "").strip()
        if not sol or not tst or len(sol) > 750 or len(sol) < 60:
            continue
        if any(k in sol for k in banned_kw) or "class " in sol:
            continue
        try:
            tree = ast.parse(sol)
            fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if len(fns) != 1:
                continue
            fname = fns[0].name
            ttree = ast.parse(tst)
        except Exception:
            continue
        call_expr = None
        for node in ast.walk(ttree):
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                if len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
                    left = node.test.left
                    if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == fname:
                        seg = ast.get_source_segment(tst, left)
                        if seg and len(seg) <= 90 and "\n" not in seg:
                            call_expr = seg
                            break
        if not call_expr:
            continue
        q: mp.Queue = mp.Queue()
        p = mp.Process(target=_trace_worker, args=(sol, call_expr, q))
        p.start()
        p.join(0.35)
        if p.is_alive():
            p.terminate()
            p.join(0.2)
            continue
        if q.empty():
            continue
        ok, steps, res_repr = q.get()
        if not ok:
            continue
        u = (
            "Given the following Python function, trace its execution carefully and determine the exact return value.\n\n"
            f"```python\n{sol}\n```\n\nWhat does `{call_expr}` return?"
        )
        thk = (
            f"Let's trace `{call_expr}` step by step through `{fname}`:\n"
            + "\n".join(steps)
            + f"\nDouble-checking the final returned value: `{res_repr}`."
        )
        ans = f"Executing `{call_expr}` step by step yields:\n\n```python\n{res_repr}\n```"
        row = make_think_row(u, thk, ans, "py_exec_trace", cap, forbid, max_hesit=4)
        if row:
            out.append(row)
    return out


def summarize_svg_structure(svg: str) -> str | None:
    try:
        root = ET.fromstring(svg)
    except Exception:
        return None
    vb = root.attrib.get("viewBox", f"0 0 {root.attrib.get('width', '128')} {root.attrib.get('height', '128')}")
    tags = Counter(el.tag.split("}")[-1] for el in root.iter())
    anim_tags = {k: v for k, v in tags.items() if k.startswith("animate") or k == "set"}
    geom_tags = {k: v for k, v in tags.items() if k in ("path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "g")}
    if sum(geom_tags.values()) < 6:
        return None
    has_css_anim = "@keyframes" in svg
    if not anim_tags and not has_css_anim:
        return None
    g_desc = ", ".join(f"{k}×{v}" for k, v in sorted(geom_tags.items()))
    a_desc = ", ".join(f"{k}×{v}" for k, v in sorted(anim_tags.items())) if anim_tags else "CSS @keyframes"
    return (
        f"Plan the 2D vector layout on viewBox `{vb}`:\n"
        f"1. Organize visual layers cleanly using semantic primitives ({g_desc}), keeping proportions centered and coordinates consistent.\n"
        f"2. Define smooth animation mechanics ({a_desc}) with explicit transform origins and synchronized timing loops.\n"
        f"3. Output self-contained, valid markup with clean styling."
    )


def load_svg_anim(path: str, target_n: int, cap: int, forbid: set, rng: random.Random) -> list[dict]:
    cands: list[tuple[str, str]] = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or not ln.endswith("}"):
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            inst = (o.get("instruction") or "").strip()
            svg = (o.get("output") or "").strip()
            if not (1500 <= len(svg) <= 10500) or not svg.startswith("<svg"):
                continue
            if PELICAN_RX.search(inst) or PELICAN_RX.search(svg):
                continue
            cands.append((inst, svg))
    rng.shuffle(cands)
    out: list[dict] = []
    for idx, (inst, svg) in enumerate(cands):
        if len(out) >= target_n:
            break
        plan = summarize_svg_structure(svg)
        if not plan:
            continue
        desc = inst.split("Instruction:", 1)[-1].strip() if "Instruction:" in inst else inst
        if idx % 2 == 0:
            u = f"Create a self-contained HTML file with an animated 2D SVG matching this description:\n{desc}"
            html = (
                "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n"
                "<style>body{margin:0;display:grid;place-items:center;min-height:100vh;background:#0f172a}</style>\n"
                f"</head>\n<body>\n{svg}\n</body>\n</html>"
            )
            row = make_think_row(u, plan, f"```html\n{html}\n```", "svg_anim_html_think", cap, forbid)
        else:
            u = f"Design an animated SVG matching this description:\n{desc}"
            row = make_think_row(u, plan, f"```svg\n{svg}\n```", "svg_anim_think", cap, forbid)
        if row:
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--of10k-raw", required=True)
    ap.add_argument("--cal-train", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-eval", required=True)
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--maxlen", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-math", type=int, default=440)
    ap.add_argument("--n-code", type=int, default=320)
    ap.add_argument("--n-trace", type=int, default=280)
    ap.add_argument("--n-svg", type=int, default=220)
    ap.add_argument("--n-science", type=int, default=260)
    args = ap.parse_args()

    cap = args.maxlen - 160
    rng = random.Random(args.seed)
    forbid_paths: list[str] = []
    for pat in args.forbid:
        forbid_paths.extend(sorted(glob.glob(pat)))
    forbid = load_forbidden_12grams(forbid_paths)
    print(f"Loaded {len(forbid):,} forbidden 12-grams from {len(forbid_paths)} benchmark files", flush=True)

    rows: list[dict] = []

    # A1. s1K-1.1 (verified DeepSeek-R1 full <think>)
    s1_rows: list[dict] = []
    t_s1 = pq.read_table(os.path.join(args.hf_dir, "s1k_1.1.parquet"))
    for i in range(t_s1.num_rows):
        q = t_s1["question"][i].as_py() or ""
        thk = t_s1["deepseek_thinking_trajectory"][i].as_py() or ""
        ans = t_s1["deepseek_attempt"][i].as_py() or ""
        grd = str(t_s1["deepseek_grade"][i].as_py() or "").lower()
        if "false" in grd or "incorrect" in grd or grd == "0":
            continue
        r = make_think_row(q, thk, ans, "s1k_math_think", cap, forbid, max_hesit=10)
        if r:
            s1_rows.append(r)
    rng.shuffle(s1_rows)
    rows.extend(s1_rows[: min(160, args.n_math)])
    print(f"  s1K-1.1 kept: {len(s1_rows)} -> took {min(160, len(s1_rows))}", flush=True)

    # A2. OpenR1-Math-220k (SymPy verified full <think>)
    r1m_rows: list[dict] = []
    t_r1 = pq.read_table(os.path.join(args.hf_dir, "openr1_math_0.parquet"), columns=["problem", "generations", "correctness_math_verify", "is_reasoning_complete"])
    idxs = list(range(t_r1.num_rows))
    rng.shuffle(idxs)
    need_r1m = args.n_math - min(160, len(s1_rows))
    for i in idxs:
        if len(r1m_rows) >= need_r1m + 40:
            break
        gens = t_r1["generations"][i].as_py() or []
        vers = t_r1["correctness_math_verify"][i].as_py() or []
        comps = t_r1["is_reasoning_complete"][i].as_py() or []
        q = t_r1["problem"][i].as_py() or ""
        for g, ok_v, ok_c in zip(gens, vers, comps):
            if not (ok_v and ok_c):
                continue
            sp = split_r1_think(g)
            if not sp:
                continue
            r = make_think_row(q, sp[0], sp[1], "openr1_math_think", cap, forbid, max_hesit=8)
            if r:
                r1m_rows.append(r)
                break
    rows.extend(r1m_rows[:need_r1m])
    print(f"  OpenR1-Math kept: {len(r1m_rows)} -> took {min(need_r1m, len(r1m_rows))}", flush=True)

    # B1. KodCode-V1-SFT-R1 (verified R1 Python coding full <think>)
    kod_path = os.path.join(args.hf_dir, "kodcode_r1_0.parquet")
    t_kd = pq.read_table(kod_path, columns=["r1_correctness", "conversations"])
    kd_idxs = list(range(t_kd.num_rows))
    rng.shuffle(kd_idxs)
    kd_rows: list[dict] = []
    for i in kd_idxs:
        if len(kd_rows) >= args.n_code + 25:
            break
        if not t_kd["r1_correctness"][i].as_py():
            continue
        conv = t_kd["conversations"][i].as_py() or []
        if len(conv) < 2:
            continue
        q = conv[0].get("value", "")
        sp = split_r1_think(conv[1].get("value", ""))
        if not sp:
            continue
        r = make_think_row(q, sp[0], sp[1], "kodcode_r1_think", cap, forbid, max_hesit=8)
        if r:
            kd_rows.append(r)
    rows.extend(kd_rows[: args.n_code])
    print(f"  KodCode-R1 kept: {len(kd_rows)} -> took {min(args.n_code, len(kd_rows))}", flush=True)

    # B2. CPython sys.settrace verified Python execution-tracing CoT
    tr_rows = synthesize_py_traces(kod_path, args.n_trace + 20, cap, forbid, rng)
    rows.extend(tr_rows[: args.n_trace])
    print(f"  Python exec trace synthesized: {len(tr_rows)} -> took {min(args.n_trace, len(tr_rows))}", flush=True)

    # C. Semantic Animated SVG / HTML (InternSVG/SAgoge animation, zero pelican)
    svg_rows = load_svg_anim(os.path.join(args.hf_dir, "sagage_anim.jsonl"), args.n_svg + 15, cap, forbid, rng)
    rows.extend(svg_rows[: args.n_svg])
    print(f"  Semantic animated SVG kept: {len(svg_rows)} -> took {min(args.n_svg, len(svg_rows))}", flush=True)

    # D1. OpenThoughts3-1.2M (science + code + math full <think>)
    t_ot = pq.read_table(os.path.join(args.hf_dir, "openthoughts3_0.parquet"), columns=["domain", "conversations"])
    ot_idxs = list(range(t_ot.num_rows))
    rng.shuffle(ot_idxs)
    ot_rows: list[dict] = []
    need_ot = args.n_science // 2
    for i in ot_idxs:
        if len(ot_rows) >= need_ot + 20:
            break
        dom = t_ot["domain"][i].as_py() or "gen"
        conv = t_ot["conversations"][i].as_py() or []
        if len(conv) < 2:
            continue
        q = conv[0].get("value", "")
        sp = split_r1_think(conv[1].get("value", ""))
        if not sp:
            continue
        r = make_think_row(q, sp[0], sp[1], f"openthoughts3_{dom}", cap, forbid, max_hesit=8)
        if r:
            ot_rows.append(r)
    rows.extend(ot_rows[:need_ot])
    print(f"  OpenThoughts3 kept: {len(ot_rows)} -> took {min(need_ot, len(ot_rows))}", flush=True)

    # D2. OpenFrontier-10K high-signal stripped solutions (preserves MMLU-Pro + direct breadth)
    of_raw = [json.loads(l) for l in open(args.of10k_raw, encoding="utf-8") if l.strip()]
    rng.shuffle(of_raw)
    of_rows: list[dict] = []
    need_of = args.n_science - need_ot
    for o in of_raw:
        if len(of_rows) >= need_of:
            break
        a = o["assistant"].split("</think>", 1)[-1].strip() if "</think>" in o["assistant"] else o["assistant"].strip()
        r = make_off_row(o["user"], a, f"of10k_{o['domain']}", cap, forbid)
        if r:
            of_rows.append(r)
    rows.extend(of_rows)
    print(f"  OpenFrontier-10K added: {len(of_rows)}", flush=True)

    # E. Benign calibration replay (1x)
    cal_rows: list[dict] = []
    for ln in open(args.cal_train, encoding="utf-8"):
        if not ln.strip():
            continue
        o = json.loads(ln)
        ms = o.get("messages") or []
        if len(ms) != 2:
            continue
        r = make_off_row(ms[0]["content"], ms[1]["content"], "benign_cal_replay", cap, forbid)
        if r:
            cal_rows.append(r)
    rows.extend(cal_rows)
    print(f"  Benign cal replay added: {len(cal_rows)}", flush=True)

    # Hold out 80 eval rows across all domains (remaining overflow rows)
    eval_pool = r1m_rows[need_r1m:] + kd_rows[args.n_code :] + tr_rows[args.n_trace :] + svg_rows[args.n_svg :] + ot_rows[need_ot:]
    rng.shuffle(eval_pool)
    eval_rows = eval_pool[:80]
    rng.shuffle(rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_train)), exist_ok=True)
    with open(args.out_train, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"prefix": r["prefix"], "text": r["text"]}, ensure_ascii=False) + "\n")
    with open(args.out_eval, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps({"prefix": r["prefix"], "text": r["text"]}, ensure_ascii=False) + "\n")

    tot_tok = sum(r["est_tok"] for r in rows)
    dom_cnt = Counter(r["domain"] for r in rows)
    hi_cnt = sum(1 for r in rows if "Reasoning effort is set to high" in r["prefix"])
    print(f"\nBUILT TRAIN: {len(rows)} rows, ~{tot_tok:,} est tok (avg {tot_tok//max(1,len(rows))} tok/row), effort_high={hi_cnt}/{len(rows)} ({hi_cnt/len(rows)*100:.1f}%)")
    print(f"BUILT EVAL : {len(eval_rows)} rows")
    print("Domains:", dict(dom_cnt))


if __name__ == "__main__":
    main()
