#!/usr/bin/env python3
"""
Benchmark harness for Qwen4-35B-A3B 1-bit full stack on DGX Spark:
  GSM8K (1319) + MATH-500 (500) + CRUXEval-O (800) + MMLU-Pro (12032)

Strict protocol:
  - Calls POST /v1/completions with raw=True and exact Qwen4 ChatML (reasoning_effort: off|low|high|xhigh)
  - Greedy temperature=0.0, presence_penalty=0.0, frequency_penalty=0.0 (keeps native MTP active)
  - Strips <think>...</think> before answer extraction when reasoning_effort != off
  - Per-item JSONL checkpointing & resume
  - Includes --self-test and --rescore modes
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import datetime as dt
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mpmath
import requests
import sympy as sp

BENCH_ORDER = ("math500", "cruxeval", "gsm8k", "mmlu_pro")

DATA_FILES = {
    "math500": "math500_test.jsonl",
    "cruxeval": "cruxeval_test.jsonl",
    "gsm8k": "gsm8k_test.jsonl",
    "mmlu_pro": "mmlu_pro_test.jsonl",
}

MAX_TOKENS_MAP = {
    "math500": 2048,
    "cruxeval": 1024,
    "gsm8k": 1024,
    "mmlu_pro": 1024,
}

MAX_TOKENS_MAP_THINK = {
    "math500": 8192,
    "cruxeval": 4096,
    "gsm8k": 4096,
    "mmlu_pro": 4096,
}


# ---------------------------------------------------------------------------
# Exact Qwen4 ChatML prompt formatting & think splitting
# ---------------------------------------------------------------------------
def format_qwen4_messages(messages: List[Dict[str, str]], reasoning_effort: str = "off") -> str:
    parts = [f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n"]
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n<think></think>{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think></think>" if reasoning_effort == "off" else "<|im_start|>assistant\n<think>")
    return "".join(parts)


def format_qwen4_prompt(user_prompt: str, reasoning_effort: str = "off") -> str:
    return format_qwen4_messages([{"role": "user", "content": user_prompt}], reasoning_effort=reasoning_effort)


def split_think_response(text: str, expect_think: bool) -> Tuple[str, bool, int]:
    if not expect_think:
        return text, True, 0
    pos = text.rfind("</think>")
    if pos < 0:
        return "", False, len(text)
    return text[pos + len("</think>") :].strip(), True, pos


def load_mmlu_pro_fewshot(data_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    val_path = data_dir / "mmlu_pro_val.jsonl"
    if not val_path.exists():
        raise FileNotFoundError(f"Missing MMLU-Pro validation 5-shot file: {val_path}")
    by_cat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in load_jsonl(val_path):
        if len(by_cat[r["category"]]) < 5:
            by_cat[r["category"]].append(r)
    return dict(by_cat)


def _format_mmlu_question(question: str, options: List[str]) -> str:
    letters = "ABCDEFGHIJ"
    opts_block = "\n".join(f"({letters[idx]}) {opt}" for idx, opt in enumerate(options))
    return f"Question: {question}\nOptions:\n{opts_block}"


def build_mmlu_pro_full_prompt(
    item: Dict[str, Any], fewshot_map: Dict[str, List[Dict[str, Any]]], reasoning_effort: str = "off"
) -> str:
    cat = item["category"]
    shots = fewshot_map.get(cat, [])
    if len(shots) != 5:
        raise ValueError(f"Expected 5 validation shots for category {cat!r}, got {len(shots)}")
    instr = (
        f"The following are multiple choice questions (with answers) about {cat}. "
        'Think step by step and then finish your answer with "The answer is (X)" where X is the correct option letter.'
    )
    messages: List[Dict[str, str]] = []
    for i, s in enumerate(shots):
        q_txt = _format_mmlu_question(s["question"], s["options"])
        u_txt = f"{instr}\n\n{q_txt}" if i == 0 else q_txt
        a_txt = re.sub(r"^A:\s*", "", s["cot_content"].strip())
        messages.append({"role": "user", "content": u_txt})
        messages.append({"role": "assistant", "content": a_txt})
    target_q = _format_mmlu_question(item["question"], item["options"])
    messages.append(
        {
            "role": "user",
            "content": (
                f"{target_q}\n\n"
                'Think step by step and finish your answer with "The answer is (X)" where X is the correct option letter.'
            ),
        }
    )
    return format_qwen4_messages(messages, reasoning_effort=reasoning_effort)


def build_user_prompt(bench: str, item: Dict[str, Any]) -> str:
    if bench == "math500":
        return (
            f"{item['problem']}\n\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        )
    if bench == "gsm8k":
        return (
            f"{item['question']}\n\n"
            "Please reason step by step, and put your final numerical answer within \\boxed{}."
        )
    if bench == "cruxeval":
        code = item["code"].rstrip()
        inp = item["input"]
        return (
            "You are given a Python function and an assertion containing an input to the function. "
            "Complete the assertion with a literal (no unsimplified expressions, no function calls) "
            "containing the output when executing the provided code on the given input, even if the "
            "function is incorrect or inaccurate. Do NOT output any extra information. Execute the "
            "program step by step before arriving at an answer, and provide the full assertion with "
            "the correct output in [ANSWER] and [/ANSWER] tags, following the examples.\n\n"
            "[PYTHON]\n"
            "def f(s):\n"
            "    s = s + s\n"
            "    return \"b\" + s + \"a\"\n"
            "assert f(\"hi\") == ??\n"
            "[/PYTHON]\n"
            "[THOUGHT]\n"
            "Let's execute the code step by step:\n\n"
            "1. The function f is defined, which takes a single argument s.\n"
            "2. The function is called with the argument \"hi\", so within the function, s is initially \"hi\".\n"
            "3. Inside the function, s is concatenated with itself, so s becomes \"hihi\".\n"
            "4. The function returns \"b\" + s + \"a\", which evaluates to \"bhihia\".\n\n"
            "Therefore, the function returns \"bhihia\".\n"
            "[/THOUGHT]\n"
            "[ANSWER]\n"
            "assert f(\"hi\") == \"bhihia\"\n"
            "[/ANSWER]\n\n"
            "[PYTHON]\n"
            f"{code}\n"
            f"assert f({inp}) == ??\n"
            "[/PYTHON]"
        )
    if bench == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts_lines = []
        for idx, opt in enumerate(item["options"]):
            opts_lines.append(f"({letters[idx]}) {opt}")
        opts_block = "\n".join(opts_lines)
        return (
            f"Question: {item['question']}\n"
            f"Options:\n{opts_block}\n\n"
            "Please reason step by step, and finish your response with "
            '"The answer is (X)" where X is the correct option letter.'
        )
    raise ValueError(f"Unknown benchmark: {bench}")


def get_item_id(bench: str, item: Dict[str, Any], idx: int) -> str:
    if bench == "math500":
        return str(item.get("unique_id", idx))
    if bench == "cruxeval":
        return str(item.get("id", idx))
    if bench == "gsm8k":
        return str(item.get("id", idx))
    if bench == "mmlu_pro":
        return str(item.get("question_id", idx))
    return str(idx)


def get_item_gold(bench: str, item: Dict[str, Any]) -> str:
    if bench == "math500":
        return str(item["answer"])
    if bench == "cruxeval":
        return str(item["output"])
    if bench == "gsm8k":
        return str(item["gold"])
    if bench == "mmlu_pro":
        return str(item["answer"]).strip().upper()
    return ""


# ---------------------------------------------------------------------------
# Balanced brace / boxed extraction
# ---------------------------------------------------------------------------
def extract_last_boxed(text: str) -> Optional[str]:
    if not text:
        return None
    idx = -1
    macro_len = 0
    for macro in ("\\boxed", "\\fbox"):
        pos = text.rfind(macro)
        if pos > idx:
            idx = pos
            macro_len = len(macro)
    if idx < 0:
        return None
    j = idx + macro_len
    while j < len(text) and text[j].isspace():
        j += 1
    if j >= len(text):
        return None
    if text[j] != "{":
        # Support unbraced single token like \boxed 5
        m = re.match(r"([^\s$,;.]+)", text[j:])
        return m.group(1) if m else None
    depth = 0
    start = j + 1
    k = j
    while k < len(text):
        ch = text[k]
        if ch == "\\" and k + 1 < len(text) and text[k + 1] in "{}":
            k += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:k].strip()
        k += 1
    return text[start:].strip()


# ---------------------------------------------------------------------------
# GSM8K extraction & grading
# ---------------------------------------------------------------------------
def _clean_num_str(s: str) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = t.replace("$", "").replace("€", "").replace("£", "").replace("\\$", "")
    t = t.replace("\\%", "").replace("%", "")
    # Remove trailing sentence punctuation or words like dollars
    t = re.sub(r"\s+", " ", t).strip()
    m_clock = re.fullmatch(r"(\d{1,2}):00\s*(?:a\.?m\.?|p\.?m\.?)?", t, re.I)
    if m_clock:
        return m_clock.group(1)
    # Handle LaTeX fraction \frac{a}{b}
    m_frac = re.fullmatch(r"([+-]?)\\(?:d|t|c)?frac\{([^{}]+)\}\{([^{}]+)\}", t)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        try:
            num = Fraction(m_frac.group(2).replace(",", "").strip())
            den = Fraction(m_frac.group(3).replace(",", "").strip())
            if den != 0:
                val = sign * (num / den)
                return f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)
        except Exception:
            pass
    # Keep last number-like token (handles "$1,200.00 dollars", "x = 42", etc.)
    t_nocomma = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    m_all = re.findall(r"[-+]?\d+(?:/\d+|\.\d+)?", t_nocomma)
    if not m_all:
        return None
    return m_all[-1]


def extract_gsm8k_pred(text: str) -> Optional[str]:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        cleaned = _clean_num_str(boxed)
        if cleaned is not None:
            return cleaned
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        cleaned = _clean_num_str(hashes[-1])
        if cleaned is not None:
            return cleaned
    # Unboxed fallback: ONLY inspect the very last sentence to guard against trailing noun/time context numbers
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        ln_clean = re.sub(r"\\text\{([^}]*)\}", r"\1", lines[-1]).replace("$", "").replace("\\$", "")
        ln_clean = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", ln_clean)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", ln_clean) if s.strip()]
        last_sent = sents[-1] if sents else ln_clean
        eq_matches = list(re.finditer(r"=\s*([-+]?\d+(?:/\d+|\.\d+)?)\b", last_sent))
        if eq_matches:
            m_eq = eq_matches[-1]
            tail = last_sent[m_eq.end() :]
            if not re.search(
                r"≈|which\s+is|\b(?:is|are|was|were|be|equals?|gives?|yields?|means?|rounds?\s+to|leaving|remaining|costs?|totals?|making|giving)\b",
                tail,
                re.I,
            ):
                return m_eq.group(1)
        m_age = re.search(
            r"(?i)\bwill\s+be\s+([-+]?\d+(?:\.\d+)?)\s+(?:years?|months?|weeks?|days?|hours?|minutes?)(?:\s+old)?\s+(?:in|after|before)\s+\d+\s+(?:years?|months?|weeks?|days?|hours?|minutes?)\b",
            last_sent,
        )
        if m_age:
            return m_age.group(1)
    return _clean_num_str(text)


def _to_float_or_frac(s: Optional[str]) -> Tuple[Optional[Fraction], Optional[float]]:
    if not s:
        return None, None
    s = s.strip().lstrip("+")
    try:
        if "/" in s:
            f = Fraction(s)
            return f, float(f)
        d = Decimal(s)
        return Fraction(d), float(d)
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None, None


def grade_gsm8k(pred_raw: str, gold_str: str) -> Tuple[bool, Optional[str]]:
    pred = extract_gsm8k_pred(pred_raw)
    if pred is None:
        return False, None
    pf, pflt = _to_float_or_frac(pred)
    gf, gflt = _to_float_or_frac(_clean_num_str(gold_str) or gold_str)
    if pf is not None and gf is not None and pf == gf:
        return True, pred
    if pflt is not None and gflt is not None and math.isclose(pflt, gflt, rel_tol=1e-6, abs_tol=1e-6):
        return True, pred
    return pred == gold_str.strip(), pred


# ---------------------------------------------------------------------------
# MATH-500 extraction, normalization, LaTeX->SymPy parser, and grading
# ---------------------------------------------------------------------------
def _rhs_after_last_top_equals(s: str) -> str:
    parts = _split_top_level(s, "=")
    if len(parts) >= 2 and parts[-1].strip():
        return parts[-1].strip()
    return s.strip()


def _strip_trailing_period_and_dollars(s: str) -> str:
    s = s.strip()
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].strip()
    return s


def _clean_currency_line(ln: str) -> str:
    n_unescaped = len(re.findall(r"(?<!\\)\$", ln))
    has_currency_arith = bool(
        re.search(r"(?<!\\)\$\d[\d,]*(?:\.\d+)?\s*[+\-×÷*/=]\s*(?<!\\)\$\d", ln)
    )
    if n_unescaped % 2 == 1 or has_currency_arith:
        return re.sub(r"(?<!\\)\$(?=\d)", "", ln)
    return ln


def extract_math500_pred(text: str) -> Optional[str]:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        return hashes[-1].strip()
    # Priority 3 fallback when \boxed is omitted: inspect last meaningful lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    math_re = re.compile(r"\$\$(.+?)\$\$|\$((?:\\\$|[^$\n])+?)\$(?!-[a-zA-Z])|\\\((.+?)\\\)|\\\[(.+?)\\\]")
    num_txt = r"(?:[^\n,;!?]|,(?=\d{3}(?!\d)))"
    for raw_ln in reversed(lines[-2:] if len(lines) >= 2 else lines):
        # Skip meta-commentary / side-condition sentences with no answer
        if re.fullmatch(r"The calculation is (?:perfectly )?correct\.?", raw_ln, re.I) or re.match(
            r"Equality holds (?:when|if)\b", raw_ln, re.I
        ):
            continue
        ln_full = _clean_currency_line(raw_ln)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z($])", ln_full) if s.strip()]
        cands = [sents[-1], ln_full] if len(sents) >= 2 else [ln_full]
        for ln in cands:
            m_opt = re.search(r"(?i:(?:the\s+)?(?:correct\s+|final\s+)?(?:option|choice)\s+is\s+)(\(?[A-E]\)?)\.?\s*$", ln)
            if m_opt:
                return m_opt.group(1)

            # Count statements like "There are $4$ different possible rational roots" / "has 2 $y$-intercepts."
            m_cnt = re.search(
                r"(?:there\s+(?:are|is)\s+(?:exactly\s+)?\$?(\d+)\$?|(?:which\s+)?contains\s+\$?(\d+)\$?|(?:has|should\s+have|have)\s+\$?(\d+)\$?)\s+"
                r"(?:positive\s+(?:whole-number\s+)?)?(?:different\s+possible\s+)?(?:distinct\s+)?(?:common\s+)?(?:rational\s+)?"
                r"(?:values|digits|elements|ways|solutions|roots|divisors|trailing\s+zeroes|zeros|representatives?|\$?[xy]\$?-intercepts)\b",
                ln,
                re.I,
            )
            if m_cnt:
                return next(g for g in m_cnt.groups() if g is not None).strip()

            spans = list(math_re.finditer(ln))
            if spans:
                last_m = spans[-1]
                raw_span = next(g for g in last_m.groups() if g is not None)
                tail = ln[last_m.end() :].strip()
                m_tail = re.match(
                    rf"^(?:,?\s*which\s+)?(?:is|are|equals|gives|yields)\s+(?:an?\s+)?({num_txt}+?)\s*$",
                    tail,
                    re.I,
                )
                if m_tail:
                    cand = _rhs_after_last_top_equals(m_tail.group(1))
                    cand = _strip_trailing_period_and_dollars(cand)
                    if cand:
                        return cand
                cand = _rhs_after_last_top_equals(raw_span)
                cand = _strip_trailing_period_and_dollars(cand)
                if cand:
                    return cand

            # Explicit conclusion phrase on text-only lines
            m_concl = re.search(
                rf"(?:^(?:(?:this|that|it)|the\s+(?:only\s+)?(?:integer|number|height|width|length|area|volume|radius|perimeter|slope|probability|remainder|angle|sum|total|result|value|answer)\b[^.!?=]*)\s+|(?:,?\s*which\s+|the\s+(?:final\s+)?(?:answer|sum|result|value|total)\s+))(?:is|are|equals|gives|yields)\s+(?:an?\s+)?({num_txt}+?)\s*$",
                ln,
                re.I,
            )
            if m_concl and "=" not in m_concl.group(1):
                cand = _strip_trailing_period_and_dollars(m_concl.group(1))
                if cand:
                    return cand

            # Explicit label=style fallback
            m_lbl = re.search(
                rf"(?:the\s+)?(?:final\s+)?(?:answer|sum|result|value|total)\s*(?:is|:|=)\s*({num_txt}+)",
                ln,
                re.I,
            )
            if m_lbl:
                cand = _rhs_after_last_top_equals(m_lbl.group(1))
                cand = _strip_trailing_period_and_dollars(cand)
                if cand:
                    return cand

            # Trailing equation "=" on line (only on full line or if last sentence itself has "=")
            if "=" in ln:
                cand = _rhs_after_last_top_equals(ln)
                cand = _strip_trailing_period_and_dollars(cand)
                if cand:
                    return cand
    return None


def _strip_thousands_commas(s: str) -> str:
    # Repeat to handle 1,000,000
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return s


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok:
            s = s[1:-1].strip()
        else:
            break
    return s


def _normalize_latex_str(s: str) -> str:
    s = str(s).strip()
    # Strip math delimiters
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    elif s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.replace("\\$", "")
    s = s.replace("$", "")
    s = s.replace("\n", " ")
    # Normalize Unicode math symbols
    s = (
        s.replace("√", "\\sqrt")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace("π", "\\pi")
        .replace("±", "\\pm")
        .replace("≤", "\\le")
        .replace("≥", "\\ge")
        .replace("≈", "=")
    )
    # Remove sizing / spacing commands
    for tok in (
        "\\left",
        "\\right",
        "\\bigl",
        "\\bigr",
        "\\Bigl",
        "\\Bigr",
        "\\biggl",
        "\\biggr",
        "\\Biggl",
        "\\Biggr",
        "\\big",
        "\\Big",
        "\\displaystyle",
        "\\textstyle",
        "\\scriptstyle",
        "\\quad",
        "\\qquad",
        "\\thinspace",
    ):
        s = s.replace(tok, " ")
    s = re.sub(r"(?<!\\)\\[,;:!]\s*(?=\d)", "", s)
    s = re.sub(r"(?<!\\)\\[,;:!]", "", s)
    s = re.sub(r"(?<!\\)\\ ", " ", s)
    s = re.sub(r"\\hspace\{[^}]*\}", " ", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\degree", "").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "")
    s = s.replace("°", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\infty", "oo").replace("∞", "oo")
    # Shorthand \frac 59 -> \frac{5}{9}, \sqrt 2 -> \sqrt{2}, \sqrt242 -> \sqrt{242}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9]+|[a-zA-Z])(?![a-zA-Z{])", r"\\sqrt{\1}", s)
    # Strip ordinal suffixes like 12^{\mathrm{th}}, 12^{th}, 12th BEFORE unit-wrapper cleanup
    s = re.sub(
        r"(?<=\d)(?:\^\s*\{?\s*(?:\\(?:text|mathrm|textbf|mbox)\{)?\s*(?:st|nd|rd|th)\s*\}?\s*\}?|(?:st|nd|rd|th)\b)",
        "",
        s,
        flags=re.I,
    )
    # Strip trailing units after numeric/math expression if enclosed in \text/\mathrm/\mbox
    # Wait: preserve when the entire string is \text{...} (e.g. \text{Evelyn})
    m_only_text = re.fullmatch(r"\\(?:text|mathrm|textbf|mbox|operatorname)\{([^{}]+)\}", s.strip())
    if m_only_text:
        return m_only_text.group(1).strip()
    # Strip trailing unit wrappers like "15\mbox{ cm}^2" or "12 \text{ cm}"
    s_no_unit = re.sub(
        r"\s*\\(?:text|mathrm|textbf|mbox)\{[^{}]*\}(?:\^\s*(?:\{[^{}]*\}|[0-9a-zA-Z]))?\s*$",
        "",
        s,
    ).strip()
    if s_no_unit:
        s = s_no_unit
    # Replace inner \text{word} cleanly
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox|operatorname)\{([^{}]*)\}", r"\1", s)
    # Normalize braced base subscripts like 4210_{5} -> 4210_5
    s = re.sub(r"_\{([0-9a-zA-Z]+)\}", r"_\1", s)
    # Strip common trailing English unit / count words when expression is not purely English words
    if not re.fullmatch(r"[A-Za-z\s]+", s.strip()):
        s_unit = re.sub(
            r"(?<=[\d\}\)\s])\s*\b(?:square\s+units?|cubic\s+units?|centimeters?|kilometers?|representatives?|customers?|elements?|divisors?|calories|dollars?|minutes?|seconds?|degrees?|inches?|values?|digits?|zeroes|zeros|coins|hours?|miles?|meters?|pounds?|euros?|units?|ways?|feet|foot|inch|cm|mm|km|ft|in|m)\b\.?\s*$",
            "",
            s,
            flags=re.I,
        ).strip()
        if s_unit:
            s = s_unit
    s = _strip_thousands_commas(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_top_level(s: str, sep: str = ",") -> List[str]:
    parts = []
    cur = []
    dp = db = ds = 0
    i = 0
    while i < len(s):
        if (
            dp == 0
            and db == 0
            and ds == 0
            and s.startswith(sep, i)
            and (not sep.startswith("\\") or i + len(sep) == len(s) or not s[i + len(sep)].isalpha())
        ):
            parts.append("".join(cur).strip())
            cur = []
            i += len(sep)
            continue
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            cur.append(s[i : i + 2])
            i += 2
            continue
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "{":
            db += 1
        elif ch == "}":
            db = max(0, db - 1)
        elif ch == "[":
            ds += 1
        elif ch == "]":
            ds = max(0, ds - 1)
        cur.append(ch)
        i += 1
    parts.append("".join(cur).strip())
    return parts


class LatexMathParser:
    """Self-contained recursive-descent parser translating LaTeX math into SymPy Expr."""

    FUNCS = {
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "sec": sp.sec,
        "csc": sp.csc,
        "cot": sp.cot,
        "arcsin": sp.asin,
        "arccos": sp.acos,
        "arctan": sp.atan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "ln": sp.log,
        "log": lambda x: sp.log(x, 10),
        "exp": sp.exp,
        "abs": sp.Abs,
    }

    def __init__(self, src: str):
        self.s = src
        self.n = len(src)
        self.i = 0

    def skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def peek(self) -> str:
        self.skip_ws()
        return self.s[self.i] if self.i < self.n else ""

    def parse(self) -> sp.Expr:
        expr = self.parse_expr()
        self.skip_ws()
        if self.i != self.n:
            raise ValueError(f"Unparsed suffix at {self.i}: {self.s[self.i:]!r}")
        return expr

    def parse_expr(self) -> sp.Expr:
        left = self.parse_term()
        while True:
            ch = self.peek()
            if ch == "+":
                self.i += 1
                left = left + self.parse_term()
            elif ch == "-":
                self.i += 1
                left = left - self.parse_term()
            else:
                break
        return left

    def _starts_factor(self) -> bool:
        self.skip_ws()
        if self.i >= self.n:
            return False
        ch = self.s[self.i]
        if ch in "({|":
            return True
        if ch.isdigit() or ch == "." or ch.isalpha():
            return True
        if ch == "\\":
            # Look ahead to make sure it's not \pm or \right
            return True
        return False

    def parse_term(self) -> sp.Expr:
        left = self.parse_power()
        while True:
            ch = self.peek()
            if ch == "*":
                self.i += 1
                left = left * self.parse_power()
            elif ch == "/":
                self.i += 1
                left = left / self.parse_power()
            elif self._starts_factor():
                save_i = self.i
                left = left * self.parse_power()
                if self.i == save_i:
                    break
            else:
                break
        return left

    def parse_power(self) -> sp.Expr:
        ch = self.peek()
        if ch == "+":
            self.i += 1
            return self.parse_power()
        if ch == "-":
            self.i += 1
            return -self.parse_power()
        base = self.parse_postfix()
        if (
            isinstance(base, sp.Integer)
            and base > 0
            and self.s[self.i :].lstrip().startswith("\\frac")
        ):
            save_i = self.i
            self.skip_ws()
            right = self.parse_postfix()
            if (
                isinstance(right, sp.Rational)
                and not isinstance(right, sp.Integer)
                and 0 < right < 1
            ):
                base = base + right
            else:
                self.i = save_i
        while True:
            ch = self.peek()
            if ch == "^":
                self.i += 1
                exp = self.parse_brace_or_atom()
                base = base**exp
            else:
                break
        return base

    def parse_postfix(self) -> sp.Expr:
        node = self.parse_atom()
        while True:
            ch = self.peek()
            if ch == "!":
                self.i += 1
                node = sp.factorial(node)
            else:
                break
        return node

    def parse_brace_or_atom(self) -> sp.Expr:
        ch = self.peek()
        if ch == "{":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != "}":
                raise ValueError("Missing '}'")
            self.i += 1
            return expr
        return self.parse_power()

    def parse_group_arg(self) -> sp.Expr:
        ch = self.peek()
        if ch == "{":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != "}":
                raise ValueError("Missing '}'")
            self.i += 1
            return expr
        if ch == "(":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != ")":
                raise ValueError("Missing ')'")
            self.i += 1
            return expr
        return self.parse_atom()

    def parse_atom(self) -> sp.Expr:
        self.skip_ws()
        if self.i >= self.n:
            raise ValueError("Unexpected end of expression")
        ch = self.s[self.i]
        if ch == "(":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != ")":
                raise ValueError("Missing ')'")
            self.i += 1
            return expr
        if ch == "{":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != "}":
                raise ValueError("Missing '}'")
            self.i += 1
            return expr
        if ch == "|":
            self.i += 1
            expr = self.parse_expr()
            if self.peek() != "|":
                raise ValueError("Missing closing '|'")
            self.i += 1
            return sp.Abs(expr)
        if ch.isdigit() or ch == ".":
            start = self.i
            seen_dot = False
            while self.i < self.n:
                c = self.s[self.i]
                if c.isdigit():
                    self.i += 1
                elif c == "." and not seen_dot:
                    seen_dot = True
                    self.i += 1
                else:
                    break
            num_str = self.s[start : self.i]
            if num_str == ".":
                raise ValueError("Bare '.'")
            if "." in num_str:
                return sp.Rational(Fraction(Decimal(num_str)))
            return sp.Integer(int(num_str))
        if ch == "\\":
            self.i += 1
            start = self.i
            while self.i < self.n and self.s[self.i].isalpha():
                self.i += 1
            cmd = self.s[start : self.i]
            if cmd == "frac":
                num = self.parse_brace_or_atom()
                den = self.parse_brace_or_atom()
                return num / den
            if cmd == "binom":
                n_val = self.parse_brace_or_atom()
                k_val = self.parse_brace_or_atom()
                return sp.binomial(n_val, k_val)
            if cmd == "sqrt":
                if self.peek() == "[":
                    self.i += 1
                    root = self.parse_expr()
                    if self.peek() != "]":
                        raise ValueError("Missing ']'")
                    self.i += 1
                    inner = self.parse_group_arg()
                    return inner ** (sp.Integer(1) / root)
                inner = self.parse_group_arg()
                return sp.sqrt(inner)
            if cmd == "pi":
                return sp.pi
            if cmd == "log":
                if self.peek() == "_":
                    self.i += 1
                    base = self.parse_brace_or_atom()
                    arg = self.parse_group_arg()
                    return sp.log(arg, base)
                arg = self.parse_group_arg()
                return sp.log(arg, 10)
            if cmd in self.FUNCS:
                # Special case like \sin^2(x)
                if self.peek() == "^":
                    self.i += 1
                    pow_e = self.parse_brace_or_atom()
                    arg = self.parse_group_arg()
                    return self.FUNCS[cmd](arg) ** pow_e
                arg = self.parse_group_arg()
                return self.FUNCS[cmd](arg)
            raise ValueError(f"Unknown LaTeX command \\{cmd}")
        if ch.isalpha():
            # Multi-char identifiers check: 'oo', known function names (sqrt, sin, ...), else single symbol
            for fname in ("sqrt", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "sin", "cos", "tan", "sec", "csc", "cot", "log", "ln", "exp", "abs"):
                if self.s.startswith(fname, self.i) and (
                    self.i + len(fname) == self.n or not self.s[self.i + len(fname)].isalpha()
                ):
                    self.i += len(fname)
                    if fname == "sqrt":
                        arg = self.parse_group_arg()
                        return sp.sqrt(arg)
                    arg = self.parse_group_arg()
                    return self.FUNCS[fname](arg)
            if self.s.startswith("oo", self.i) and (
                self.i + 2 == self.n or not self.s[self.i + 2].isalpha()
            ):
                self.i += 2
                return sp.oo
            if self.s.startswith("pi", self.i) and (
                self.i + 2 == self.n or not self.s[self.i + 2].isalpha()
            ):
                self.i += 2
                return sp.pi
            self.i += 1
            if ch == "i":
                return sp.I
            if ch == "e":
                return sp.E
            # Check optional numeric subscript like x_1
            if self.peek() == "_":
                self.i += 1
                sub_txt = []
                if self.peek() == "{":
                    self.i += 1
                    while self.i < self.n and self.s[self.i] != "}":
                        sub_txt.append(self.s[self.i])
                        self.i += 1
                    if self.i < self.n and self.s[self.i] == "}":
                        self.i += 1
                elif self.i < self.n:
                    sub_txt.append(self.s[self.i])
                    self.i += 1
                return sp.Symbol(f"{ch}_{''.join(sub_txt)}")
            return sp.Symbol(ch)
        raise ValueError(f"Unexpected character {ch!r}")


def _parse_latex_sympy(s: str) -> Optional[sp.Expr]:
    try:
        return LatexMathParser(s).parse()
    except Exception:
        return None


def _sympy_equal(a: sp.Expr, b: sp.Expr) -> bool:
    if a == b:
        return True
    try:
        if a is sp.oo or b is sp.oo or a is -sp.oo or b is -sp.oo:
            return a == b
        diff = a - b
        # Quick numeric evaluation check when constant
        if not diff.free_symbols:
            try:
                val = complex(mpmath.mpf(0) if diff == 0 else sp.N(diff, 30))
                if abs(val) < 1e-7:
                    return True
                # If noticeably non-zero numerically, don't bother slow simplify
                if abs(val) > 1e-4:
                    return False
            except Exception:
                pass
        if sp.simplify(diff) == 0:
            return True
        if a.equals(b):
            return True
    except Exception:
        pass
    # Randomized numerical verification for multivariate algebraic expressions
    syms = sorted(a.free_symbols | b.free_symbols, key=lambda x: x.name)
    if syms:
        pts = [
            {s: sp.Rational(13 + 7 * k + 3 * j, 11 + j) for j, s in enumerate(syms)}
            for k in range(4)
        ]
        try:
            for sub in pts:
                va = complex(a.subs(sub).evalf(25))
                vb = complex(b.subs(sub).evalf(25))
                if abs(va - vb) > 1e-7 * max(1.0, abs(va), abs(vb)):
                    return False
            return True
        except Exception:
            return False
    return False


def _parse_matrix(s: str) -> Optional[List[List[str]]]:
    m = re.fullmatch(r"\\begin\{[a-zA-Z]*matrix\}(.*)\\end\{[a-zA-Z]*matrix\}", s.strip(), re.S)
    if not m:
        return None
    rows = [r.strip() for r in m.group(1).split("\\\\")]
    return [[c.strip() for c in r.split("&")] for r in rows if r]


def _expand_pm(s: str) -> Optional[List[str]]:
    if "\\pm" not in s and "\\mp" not in s:
        return None
    if "\\mp" in s:
        return None
    if s.count("\\pm") != 1:
        return None
    return [s.replace("\\pm", "+"), s.replace("\\pm", "-")]


def _math_equiv_atom(p: str, g: str) -> bool:
    pn = _normalize_latex_str(p)
    gn = _normalize_latex_str(g)
    if pn == gn:
        return True
    if pn.lower() == gn.lower() and not any(c.isdigit() for c in pn + gn):
        return True

    # Percentage equivalence (e.g., "20%" vs "20" or "0.2")
    if pn.endswith("%") and gn.endswith("%"):
        return _math_equiv_atom(pn[:-1], gn[:-1])
    if gn.endswith("%") and not pn.endswith("%"):
        return _math_equiv_atom(pn, gn[:-1])
    if pn.endswith("%") and not gn.endswith("%"):
        return _math_equiv_atom(pn[:-1], gn)

    # Modular congruence e.g. "17^{-1} \equiv 44 \pmod{83}" vs "44"
    m_peq = re.search(r"\\equiv\s*(.+?)\s*(?:\\pmod|\\bmod|\(\s*mod\b)", pn)
    m_geq = re.search(r"\\equiv\s*(.+?)\s*(?:\\pmod|\\bmod|\(\s*mod\b)", gn)
    if m_peq and "\\equiv" not in gn:
        return math_equiv(m_peq.group(1), gn)
    if m_geq and "\\equiv" not in pn:
        return math_equiv(pn, m_geq.group(1))

    # Equations lhs = rhs (single equals at top level)
    var_lhs_re = re.compile(r"(?:\\(?:mathbf|vec|boldsymbol|hat|bar|tilde|mathrm)\{\s*[a-zA-Z]\s*\}|[a-zA-Z])(?:_[a-zA-Z0-9{}]+)?")
    peq = _split_top_level(pn, "=")
    geq = _split_top_level(gn, "=")
    if len(peq) == 2 and len(geq) == 1:
        # e.g., "x = 5" vs "5", or "\mathbf{v} = \begin{pmatrix}..." vs "\begin{pmatrix}..."
        if var_lhs_re.fullmatch(peq[0].strip()):
            return math_equiv(peq[1], geq[0])
    if len(geq) == 2 and len(peq) == 1:
        if var_lhs_re.fullmatch(geq[0].strip()):
            return math_equiv(peq[0], geq[1])
    if len(peq) == 2 and len(geq) == 2:
        pdiff = _parse_latex_sympy(f"({peq[0]})-({peq[1]})")
        gdiff = _parse_latex_sympy(f"({geq[0]})-({geq[1]})")
        if pdiff is not None and gdiff is not None:
            if _sympy_equal(pdiff, gdiff) or _sympy_equal(pdiff, -gdiff):
                return True
            try:
                if gdiff != 0:
                    ratio = sp.simplify(pdiff / gdiff)
                    if ratio != 0 and not ratio.free_symbols:
                        return True
            except Exception:
                pass

    # Matrix comparison
    pm = _parse_matrix(pn)
    gm = _parse_matrix(gn)
    if pm is not None or gm is not None:
        if pm is None or gm is None or len(pm) != len(gm):
            return False
        return all(
            len(pr) == len(gr) and all(_math_equiv_atom(pc, gc) for pc, gc in zip(pr, gr))
            for pr, gr in zip(pm, gm)
        )

    # SymPy equivalence
    ep = _parse_latex_sympy(pn)
    eg = _parse_latex_sympy(gn)
    if ep is not None and eg is not None:
        return _sympy_equal(ep, eg)
    return False


def math_equiv(pred: str, gold: str) -> bool:
    for sep in ("\\approx", "≈"):
        if sep in pred and sep not in gold:
            parts = _split_top_level(pred, sep)
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                if math_equiv(parts[0].strip(), gold) or math_equiv(parts[1].strip(), gold):
                    return True

    pn = _normalize_latex_str(pred)
    gn = _normalize_latex_str(gold)
    if pn == gn:
        return True

    # Membership prefix like "x \in [-2,7]" vs "[-2, 7]"
    m_pin = re.fullmatch(r"[a-zA-Z](?:_[a-zA-Z0-9]+)?\s*\\in\s*(.+)", pn)
    m_gin = re.fullmatch(r"[a-zA-Z](?:_[a-zA-Z0-9]+)?\s*\\in\s*(.+)", gn)
    if m_pin or m_gin:
        return math_equiv(m_pin.group(1) if m_pin else pn, m_gin.group(1) if m_gin else gn)

    # Set union splitting (top-level \cup)
    pu = _split_top_level(pn, "\\cup")
    gu = _split_top_level(gn, "\\cup")
    if len(pu) > 1 or len(gu) > 1:
        return _math_equiv_multi(pu, gu, ordered=False)

    # \pm expansion (vs comma list like "1+\sqrt{19}, 1-\sqrt{19}")
    p_pm = _expand_pm(pn)
    g_pm = _expand_pm(gn)
    if p_pm and g_pm:
        return _math_equiv_multi(p_pm, g_pm, ordered=False)
    if g_pm:
        p_parts = _split_top_level(_strip_outer_parens(pn), ",")
        if len(p_parts) == 2:
            return _math_equiv_multi(p_parts, g_pm, ordered=False)
    if p_pm:
        g_parts = _split_top_level(_strip_outer_parens(gn), ",")
        if len(g_parts) == 2:
            return _math_equiv_multi(p_pm, g_parts, ordered=False)

    # Intervals vs tuples vs comma lists
    p_is_interval = len(pn) >= 3 and pn[0] in "([" and pn[-1] in ")]"
    g_is_interval = len(gn) >= 3 and gn[0] in "([" and gn[-1] in ")]"
    if (p_is_interval and (pn[0] == "[" or pn[-1] == "]")) or (g_is_interval and (gn[0] == "[" or gn[-1] == "]")):
        # True interval notation with at least one square bracket
        if not (p_is_interval and g_is_interval):
            return False
        if pn[0] != gn[0] or pn[-1] != gn[-1]:
            return False
        p_items = _split_top_level(pn[1:-1], ",")
        g_items = _split_top_level(gn[1:-1], ",")
        return _math_equiv_multi(p_items, g_items, ordered=True)

    # Tuples / bare comma lists
    p_inner = _strip_outer_parens(pn)
    g_inner = _strip_outer_parens(gn)
    p_parts = _split_top_level(p_inner, ",")
    g_parts = _split_top_level(g_inner, ",")
    if len(p_parts) > 1 or len(g_parts) > 1:
        if len(p_parts) != len(g_parts):
            return False
        # Ordered if wrapped in parentheses (coordinates), else unordered set ok too
        ordered = (pn.startswith("(") and pn.endswith(")")) or (gn.startswith("(") and gn.endswith(")"))
        return _math_equiv_multi(p_parts, g_parts, ordered=ordered)

    return _math_equiv_atom(pn, gn)


def _math_equiv_multi(p_list: List[str], g_list: List[str], ordered: bool) -> bool:
    if len(p_list) != len(g_list):
        return False
    if ordered:
        return all(math_equiv(p, g) for p, g in zip(p_list, g_list))
    used = [False] * len(g_list)
    for p in p_list:
        hit = False
        for j, g in enumerate(g_list):
            if not used[j] and math_equiv(p, g):
                used[j] = True
                hit = True
                break
        if not hit:
            return False
    return True


def grade_math500(pred_raw: str, gold_str: str) -> Tuple[bool, Optional[str]]:
    pred = extract_math500_pred(pred_raw)
    if pred is None:
        return False, None
    if math_equiv(pred, gold_str):
        return True, pred
    gn = _normalize_latex_str(gold_str)
    pn = _normalize_latex_str(pred)
    m_u = re.fullmatch(r"(.+?)\s+([A-Za-z]{2,})", pn)
    if m_u and not re.search(r"[A-Za-z]", gn):
        lhs, unit = m_u.group(1).strip(), m_u.group(2).lower()
        if any(c.isdigit() for c in lhs) and unit not in {"pi", "oo", "mod", "and", "or", "to", "i", "e"}:
            if math_equiv(lhs, gold_str):
                return True, pred
    return False, pred


# ---------------------------------------------------------------------------
# CRUXEval-O extraction & type-strict literal grading
# ---------------------------------------------------------------------------
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    m = re.match(r"^```[a-zA-Z]*\n?(.*?)\n?```$", s, re.S)
    if m:
        return m.group(1).strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _rhs_from_assert(stmt_text: str) -> Optional[str]:
    stmt_text = stmt_text.strip()
    if not stmt_text:
        return None
    # AST-first extraction handles string literals containing "==" cleanly
    for candidate in (stmt_text, *(line.strip() for line in reversed(stmt_text.splitlines()) if "==" in line)):
        try:
            tree = ast.parse(candidate)
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
                test = tree.body[0].test
                if isinstance(test, ast.Compare) and len(test.comparators) >= 1:
                    seg = ast.get_source_segment(candidate, test.comparators[-1])
                    if seg is not None:
                        return seg.strip()
        except SyntaxError:
            pass
    # Regex fallback if truncated/syntax issue on LHS
    for line in reversed(stmt_text.splitlines()):
        line = line.strip()
        m = re.search(r"assert\s+f\s*\(.*\)\s*==\s*(.+)$", line)
        if m:
            return m.group(1).strip()
    return None


def extract_cruxeval_pred(text: str) -> Optional[str]:
    if not text:
        return None
    blocks = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, re.S)
    if blocks:
        inner = _strip_code_fences(blocks[-1])
        rhs = _rhs_from_assert(inner)
        if rhs is not None:
            return rhs
        # Bare literal inside [ANSWER]...[/ANSWER]
        if inner and not inner.startswith("assert") and "??" not in inner:
            return inner.strip()
    # Unclosed [ANSWER] tag at end
    pos = text.rfind("[ANSWER]")
    if pos >= 0:
        inner = _strip_code_fences(text[pos + len("[ANSWER]") :])
        rhs = _rhs_from_assert(inner)
        if rhs is not None:
            return rhs
    # Fallback: last assert f(...) == ... anywhere
    rhs = _rhs_from_assert(text)
    if rhs is not None and rhs != "??":
        return rhs
    return None


_ALLOWED_LITERAL_CALLS = {"set", "frozenset", "tuple", "list", "dict", "complex", "float", "bool"}


def _safe_eval_literal(expr_str: str) -> Tuple[bool, Any]:
    s = expr_str.strip()
    if not s or s == "??":
        return False, None
    try:
        return True, ast.literal_eval(s)
    except Exception:
        pass
    # Parse AST and verify strictly safe constant expression (e.g., set(), float('inf'), -1+2j)
    try:
        node = ast.parse(s, mode="eval")
    except SyntaxError:
        return False, None

    def _is_safe(n: ast.AST) -> bool:
        if isinstance(n, (ast.Expression, ast.Constant)):
            return True
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return all(_is_safe(e) for e in n.elts)
        if isinstance(n, ast.Dict):
            return all(_is_safe(k) for k in n.keys if k is not None) and all(_is_safe(v) for v in n.values)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub, ast.Not)):
            return _is_safe(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, complex):
            return _is_safe(n.left)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _ALLOWED_LITERAL_CALLS and not n.keywords:
            return all(_is_safe(a) for a in n.args)
        return False

    if not _is_safe(node):
        return False, None
    # Execute in isolated 2s subprocess so adversarial payloads can never touch main process
    code = (
        "import pickle, sys\n"
        "s = sys.stdin.read()\n"
        "g = {'__builtins__': {}, 'set': set, 'frozenset': frozenset, 'tuple': tuple, 'list': list, 'dict': dict, 'complex': complex, 'float': float, 'bool': bool}\n"
        "val = eval(s, g, {})\n"
        "sys.stdout.buffer.write(pickle.dumps(val))\n"
    )
    try:
        import pickle

        proc = subprocess.run(
            [sys.executable, "-c", code],
            input=s.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        if proc.returncode == 0:
            return True, pickle.loads(proc.stdout)
    except Exception:
        pass
    return False, None


def _strict_py_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, complex):
        return _strict_py_equal(a.real, b.real) and _strict_py_equal(a.imag, b.imag)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_strict_py_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for k, va in a.items():
            # Ensure dict key type-strict match (True vs 1)
            matched = False
            for kb, vb in b.items():
                if _strict_py_equal(k, kb) and _strict_py_equal(va, vb):
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        for xa in a:
            if not any(_strict_py_equal(xa, xb) for xb in b):
                return False
        return True
    return a == b


def grade_cruxeval(pred_raw: str, gold_str: str) -> Tuple[bool, Optional[str]]:
    pred = extract_cruxeval_pred(pred_raw)
    if pred is None:
        return False, None
    ok_p, vp = _safe_eval_literal(pred)
    ok_g, vg = _safe_eval_literal(gold_str)
    if ok_p and ok_g:
        return _strict_py_equal(vp, vg), pred
    return pred.strip() == gold_str.strip(), pred


# ---------------------------------------------------------------------------
# MMLU-Pro extraction & grading
# ---------------------------------------------------------------------------
def extract_mmlu_pro_pred(text: str, n_options: int = 10) -> Optional[str]:
    if not text:
        return None
    valid = "ABCDEFGHIJ"[: max(1, min(10, n_options))]
    cls = f"[{valid}]"
    patterns = [
        rf"(?i:(?:the\s+)?(?:correct\s+|final\s+)?answer\s+is\s*(?:option\s*)?)(?:\*\*)?\s*(?:\(({cls})\)|({cls})(?![A-Za-z0-9]))(?:\*\*)?",
        rf"\\boxed\{{\s*(?:\(?({cls})\)?|\\text\{{\s*\(?({cls})\)?\s*\}})\s*\}}",
        rf"(?i:(?:final\s+|correct\s+)?answer\s*:\s*(?:option\s*)?)(?:\*\*)?\s*(?:\(({cls})\)|({cls})(?![A-Za-z0-9]))(?:\*\*)?",
        rf"(?i:(?:therefore|thus|so|hence|choose|select)[,:]?\s+(?:the\s+correct\s+option\s+is\s+|option\s+)?)(?:\*\*)?\(({cls})\)(?:\*\*)?",
    ]
    for pat in patterns:
        found = [
            next(g for g in m.groups() if g is not None)
            for m in re.finditer(pat, text)
        ]
        if found:
            return found[-1].upper()
    # Safe fallback: explicit uppercase parenthesized "(X)" near end, or standalone letter line
    tail = text[-250:]
    paren_hits = re.findall(rf"(?<![A-Za-z0-9])\(({cls})\)(?![A-Za-z0-9])", tail)
    if paren_hits:
        return paren_hits[-1].upper()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        m_line = re.fullmatch(rf"(?:\*\*)?\(?({cls})\)?(?:\*\*)?\.?", lines[-1])
        if m_line:
            return m_line.group(1).upper()
    return None


def grade_mmlu_pro(pred_raw: str, gold_letter: str, n_options: int = 10) -> Tuple[bool, Optional[str]]:
    pred = extract_mmlu_pro_pred(pred_raw, n_options=n_options)
    if pred is None:
        return False, None
    return pred.upper() == gold_letter.strip().upper(), pred


def grade_item(
    bench: str, item: Dict[str, Any], pred_raw: str, expect_think: bool = False
) -> Tuple[bool, Optional[str]]:
    body, closed, _ = split_think_response(pred_raw, expect_think)
    if expect_think and not closed:
        return False, None
    gold = get_item_gold(bench, item)
    if bench == "math500":
        return grade_math500(body, gold)
    if bench == "cruxeval":
        return grade_cruxeval(body, gold)
    if bench == "gsm8k":
        return grade_gsm8k(body, gold)
    if bench == "mmlu_pro":
        return grade_mmlu_pro(body, gold, n_options=len(item["options"]))
    raise ValueError(bench)


# ---------------------------------------------------------------------------
# Summary & checkpoint helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_summary(data_dir: Path, res_dir: Path, reasoning_effort: str = "off") -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reasoning_effort": reasoning_effort,
        "benchmarks": {},
    }
    total_done = 0
    total_items = 0
    for bench in BENCH_ORDER:
        data_path = data_dir / DATA_FILES[bench]
        items = load_jsonl(data_path) if data_path.exists() else []
        res_path = res_dir / f"{bench}.jsonl"
        recs: List[Dict[str, Any]] = []
        if res_path.exists():
            seen = set()
            for r in load_jsonl(res_path):
                rid = str(r["id"])
                if rid not in seen:
                    seen.add(rid)
                    recs.append(r)
        n_total = len(items)
        n_done = len(recs)
        n_correct = sum(1 for r in recs if r.get("correct"))
        n_think_closed = sum(1 for r in recs if r.get("think_closed")) if any("think_closed" in r for r in recs) else None
        acc = (100.0 * n_correct / n_done) if n_done else 0.0
        comp_toks = sum(int(r.get("completion_tokens", 0)) for r in recs)
        prompt_toks = sum(int(r.get("prompt_tokens", 0)) for r in recs)
        elapsed = sum(float(r.get("elapsed_sec", 0.0)) for r in recs)
        tps = (comp_toks / elapsed) if elapsed > 0 else 0.0
        avg_comp = (comp_toks / n_done) if n_done else 0.0
        avg_elapsed = (elapsed / n_done) if n_done else 0.0
        eta_sec = avg_elapsed * (n_total - n_done) if n_done else 0.0

        info: Dict[str, Any] = {
            "total": n_total,
            "done": n_done,
            "correct": n_correct,
            "accuracy_pct": round(acc, 2),
            "avg_completion_tokens": round(avg_comp, 1),
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": comp_toks,
            "total_elapsed_sec": round(elapsed, 2),
            "effective_tok_s": round(tps, 2),
            "eta_min": round(eta_sec / 60.0, 1),
        }
        if n_think_closed is not None and n_done:
            info["think_closed"] = n_think_closed
            info["think_closed_pct"] = round(100.0 * n_think_closed / n_done, 2)
        if bench == "mmlu_pro" and recs:
            cat_stats = collections.defaultdict(lambda: [0, 0])
            for r in recs:
                cat = r.get("category", "unknown")
                cat_stats[cat][1] += 1
                if r.get("correct"):
                    cat_stats[cat][0] += 1
            info["by_category"] = {
                k: {
                    "correct": v[0],
                    "done": v[1],
                    "accuracy_pct": round(100.0 * v[0] / v[1], 2),
                }
                for k, v in sorted(cat_stats.items())
            }
        summary["benchmarks"][bench] = info
        total_done += n_done
        total_items += n_total

    summary["overall_done"] = total_done
    summary["overall_total"] = total_items
    return summary


def write_summary(data_dir: Path, res_dir: Path, reasoning_effort: str = "off") -> Dict[str, Any]:
    s = compute_summary(data_dir, res_dir, reasoning_effort=reasoning_effort)
    (res_dir / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Qwen4-35B-A3B-1bit Full Evaluation Summary",
        "",
        f"Updated: `{s['updated_at']}` · Overall: **{s['overall_done']} / {s['overall_total']}**",
        "",
        f"Config: Base (`①`) + Stage A+B (`②`) + Over-Refusal Cal (`④`) + Native MTP · `reasoning_effort={reasoning_effort}`, `temp=0.0`, `presence_penalty=0.0`",
        "",
        "| Benchmark | Done / Total | Correct | Accuracy (%) | Think Closed | Avg Out Tok | Eff. Speed | ETA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in BENCH_ORDER:
        i = s["benchmarks"][b]
        tc_str = f"{i['think_closed']}/{i['done']} ({i['think_closed_pct']:.1f}%)" if "think_closed" in i else "n/a"
        lines.append(
            f"| `{b}` | {i['done']} / {i['total']} | {i['correct']} | **{i['accuracy_pct']:.2f}%** "
            f"| {tc_str} | {i['avg_completion_tokens']:.1f} | {i['effective_tok_s']:.1f} t/s | {i['eta_min']:.1f} m |"
        )
    mmlu_cats = s["benchmarks"].get("mmlu_pro", {}).get("by_category")
    if mmlu_cats:
        lines += ["", "## MMLU-Pro Per-Category Breakdown", "", "| Category | Correct / Done | Accuracy (%) |", "|---|---:|---:|"]
        for cat, cs in mmlu_cats.items():
            lines.append(f"| {cat} | {cs['correct']} / {cs['done']} | {cs['accuracy_pct']:.2f}% |")
    (res_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return s


# ---------------------------------------------------------------------------
# Server client + self-healing
# ---------------------------------------------------------------------------
def get_server_rss_gb(pid_file: Path) -> Optional[float]:
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except Exception:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / (1024.0 * 1024.0)
    return None


def query_completion(
    session: requests.Session,
    base_url: str,
    prompt_text: str,
    max_tokens: int,
    restart_cmd: Optional[str],
    log_fn,
    reasoning_effort: str = "off",
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload: Dict[str, Any] = {
        "model": "qwen4-35b-a3b-1bit",
        "prompt": prompt_text,
        "raw": True,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": False,
    }
    if reasoning_effort != "off":
        payload["think"] = True
        payload["reasoning_effort"] = reasoning_effort
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            t0 = time.monotonic()
            resp = session.post(url, json=payload, timeout=600)
            elapsed = time.monotonic() - t0
            if resp.status_code == 200:
                data = resp.json()
                choice = data["choices"][0]
                usage = data.get("usage", {})
                return {
                    "text": choice.get("text", ""),
                    "finish_reason": choice.get("finish_reason", "unknown"),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "elapsed_sec": elapsed,
                }
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as e:
            last_err = e
        log_fn(f"[WARN] attempt {attempt}/3 failed: {last_err}")
        time.sleep(min(5 * attempt, 15))
        # Check health and optionally invoke restart hook
        try:
            h = session.get(f"{base_url.rstrip('/')}/v1/models", timeout=5)
            healthy = h.status_code == 200
        except Exception:
            healthy = False
        if not healthy and restart_cmd and attempt == 2:
            log_fn(f"[WARN] server unhealthy, running restart-cmd: {restart_cmd}")
            subprocess.run(restart_cmd, shell=True, check=False)
    raise RuntimeError(f"Exhausted retries calling {url}: {last_err}")


# ---------------------------------------------------------------------------
# Rescore and Self-test
# ---------------------------------------------------------------------------
def run_rescore(data_dir: Path, res_dir: Path, reasoning_effort: str = "off") -> None:
    for bench in BENCH_ORDER:
        dpath = data_dir / DATA_FILES[bench]
        rpath = res_dir / f"{bench}.jsonl"
        if not dpath.exists() or not rpath.exists():
            continue
        items = {get_item_id(bench, it, idx): it for idx, it in enumerate(load_jsonl(dpath))}
        recs = load_jsonl(rpath)
        tmp = res_dir / f".{bench}.jsonl.rescore"
        with tmp.open("w", encoding="utf-8") as f:
            for r in recs:
                it = items.get(str(r["id"]))
                if it is not None:
                    eff = r.get("reasoning_effort", reasoning_effort)
                    expect_think = eff != "off"
                    raw = r.get("raw_response", "")
                    _, closed, tchars = split_think_response(raw, expect_think)
                    ok, pred = grade_item(bench, it, raw, expect_think=expect_think)
                    r["correct"] = ok
                    r["pred"] = pred
                    if expect_think:
                        r["think_closed"] = closed
                        r["think_chars"] = tchars
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(rpath)
    s = write_summary(data_dir, res_dir, reasoning_effort=reasoning_effort)
    print(json.dumps(s, indent=2, ensure_ascii=False))


def run_self_test() -> None:
    # 1. MATH-500 cases
    assert grade_math500("Step...\n\\boxed{\\frac{1}{2}}", "0.5") == (True, "\\frac{1}{2}")
    assert grade_math500("Ans: \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left(3, \\frac{\\pi}{2}\\right)")[0]
    assert grade_math500("\\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)")[0]
    assert grade_math500("\\boxed{11\\sqrt{2}}", "11\\sqrt2")[0]
    assert grade_math500("\\boxed{\\frac{4}{3}}", "\\frac43")[0]
    assert grade_math500("\\boxed{1 - \\sqrt{19}, 1 + \\sqrt{19}}", "1 \\pm \\sqrt{19}")[0]
    assert grade_math500("\\boxed{x = 5}", "5")[0]
    assert grade_math500("\\boxed{-5x + 7y - 11z - 4 = 0}", "5x - 7y + 11z + 4 = 0")[0]
    assert grade_math500("\\boxed{\\begin{pmatrix}-1/3\\\\2/3\\\\5/3\\end{pmatrix}}", "\\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}")[0]
    assert grade_math500("\\boxed{(3, 4]}", "(3,4]")[0]
    assert not grade_math500("\\boxed{[3, 4]}", "(3,4]")[0]
    assert grade_math500("\\boxed{90^\\circ}", "90^\\circ")[0]
    assert grade_math500("\\boxed{90}", "90^\\circ")[0]
    assert grade_math500("\\boxed{-q + p}", "p - q")[0]
    assert grade_math500("\\boxed{6-5i}", "6 - 5i")[0]
    assert grade_math500("\\boxed{\\text{Evelyn}}", "\\text{Evelyn}")[0]
    assert grade_math500("\\boxed{-3\\frac{1}{2}}", "-\\frac{7}{2}")[0]
    assert grade_math500("\\boxed{3\\frac{1}{2}}", "3.5")[0]
    assert grade_math500("Thus, the sum is $p - q$.", "p - q")[0]
    assert grade_math500("Therefore, √242 = √(11² × 2) = 11√2.", "11\\sqrt2")[0]
    assert grade_math500("Total: $120 \\times 6 = 720$.", "720")[0]
    assert grade_math500("= \\frac{2187}{5625}.", "\\frac{243}{625}")[0]
    assert grade_math500("each of its 8 sides is 96 ÷ 8 = 12 cm.", "12")[0]
    assert grade_math500("Thus $c = \\pi$.", "\\pi")[0]
    assert grade_math500("= \\frac{5}{4} = 1.25 miles.", "1.25")[0]
    assert grade_math500("\\boxed{\\frac{5}{9}}", "\\frac 59")[0]
    assert grade_math500("\\boxed{32348}", "\\$32,\\!348")[0]
    assert grade_math500("\\boxed{18.90}", "\\$18.90")[0]
    assert grade_math500("gives $4210_5$.", "4210_{5}")[0]
    assert grade_math500("\\boxed{12^{\\mathrm{th}}}", "12")[0]
    assert grade_math500("\\boxed{[-2, 7]}", "x \\in [-2,7]")[0]
    assert grade_math500("\\boxed{15}", "15\\mbox{ cm}^2")[0]
    assert grade_math500("\\boxed{(2,12)\\cup(12,102)}", "(2,12) \\cup (12,102)")[0]
    assert grade_math500("find the profit: $93 - $15 = $78.", "78")[0]
    assert grade_math500("a television that costs $\\$2500$.", "2500")[0]
    assert grade_math500("Therefore, the only possible value of $x$ is 3.", "3")[0]
    assert grade_math500("So $17^{-1} \\equiv 44 \\pmod{83}$.", "44")[0]
    assert grade_math500("This is an ellipse.", "\\text{ellipse}")[0]
    assert grade_math500("There are exactly 3 distinct values.", "3")[0]
    assert grade_math500("which contains 9 elements.", "9")[0]
    assert grade_math500("So 8th grade has 10 representatives.", "10")[0]
    assert not grade_math500("since it is on the positive $y$-axis.", "\\left( 3, \\frac{\\pi}{2} \\right)")[0]
    assert not grade_math500("So $17^{-1} \\equiv 43 \\pmod{83}$.", "44")[0]
    assert grade_item("math500", {"answer": "\\sqrt{51}"}, "<think>ok</think>\\boxed{\\sqrt{51} \\approx 7.07}", expect_think=True)[0]
    assert grade_item("math500", {"answer": "12\\pi"}, "<think>ok</think>\\boxed{12\\pi \\approx 37.7 \\text{ inches per second}}", expect_think=True)[0]
    assert grade_item("math500", {"answer": "\\begin{pmatrix}-1/3\\\\2/3\\\\5/3\\end{pmatrix}"}, "<think>ok</think>\\boxed{\\mathbf{v} = \\begin{pmatrix}-\\tfrac{1}{3}\\\\\\tfrac{2}{3}\\\\\\tfrac{5}{3}\\end{pmatrix}}", expect_think=True)[0]
    assert not grade_math500("\\boxed{\\frac{1}{3}}", "\\frac{1}{2}")[0]
    # Regressed extractor fixes: thousands comma, custom unit, option letter, counts, Equality holds, multi-sentence
    assert grade_math500("So the answer is 11,111,111,100.", "11,\\! 111,\\! 111,\\! 100") == (True, "11,111,111,100")
    assert grade_math500("So 42 baps = 40 daps.\n\nTherefore, 40 daps equal 42 baps.", "40")[0]
    assert grade_math500("The answer is 40 daps.", "40")[0]
    assert grade_math500("This describes a plane.\n\nThe correct option is (C).", "\\text{(C)}")[0]
    assert grade_math500("Therefore, the graph of the parabola has 2 $y$-intercepts.", "2")[0]
    assert grade_math500("There are $4$ different possible rational roots: $1, -1, \\frac{1}{2}, -\\frac{1}{2}$.", "4")[0]
    assert grade_math500("$$(1+1+1+1)^2 = 16.$$\n\nEquality holds when $a = b = c = d$.", "16")[0]
    assert grade_math500("So it must be less than 3 + 1 = 4. The only integer strictly between 2 and 4 is 3.", "3")[0]

    # 2. CRUXEval-O cases
    assert grade_cruxeval("[THOUGHT]..[/THOUGHT]\n[ANSWER]\n```python\nassert f(1) == True\n```\n[/ANSWER]", "True") == (True, "True")
    assert not grade_cruxeval("[ANSWER]\nassert f(1) == 1\n[/ANSWER]", "True")[0], "True != 1"
    assert not grade_cruxeval("[ANSWER]\nassert f(1) == False\n[/ANSWER]", "0")[0], "False != 0"
    assert grade_cruxeval("[ANSWER]\nassert f(\"a==b\") == \"c==d\"\n[/ANSWER]", "'c==d'")[0]
    assert grade_cruxeval("[ANSWER]\nassert f([]) == set()\n[/ANSWER]", "set()")[0]
    assert not grade_cruxeval("[ANSWER]\nassert f([1, 2]) == (1, 2)\n[/ANSWER]", "[1, 2]")[0]
    assert not grade_cruxeval("[ANSWER]\nassert f(1) == len([1,2])\n[/ANSWER]", "2")[0]

    # 3. GSM8K cases
    assert grade_gsm8k("Total is \\boxed{\\$1,200.00}.", "1200") == (True, "1200.00")
    assert grade_gsm8k("Answer #### 42", "42")[0]
    assert grade_gsm8k("We get $15,000 dollars.", "15000")[0]
    assert grade_gsm8k("\\boxed{\\frac{3}{2}}", "1.5")[0]
    assert grade_gsm8k("\\boxed{2:00 \\text{ pm}}", "2") == (True, "2")
    assert grade_gsm8k("Remaining stars are 40. There are 40 / 5 = 8 rows of 5 stars.", "8") == (True, "8")
    assert grade_gsm8k("$$10 + 3 = 13$$\n\nJerry will be 13 years old in 3 years.", "13") == (True, "13")
    assert grade_gsm8k("He will need 120 ÷ 15 = 8 packs of gum to last him 30 days.", "8") == (True, "8")
    assert grade_gsm8k("Since 30 = 15 * 2, total is 50 dollars.", "50") == (True, "50")
    assert not grade_gsm8k("\\boxed{41}", "42")[0]

    # 4. MMLU-Pro cases
    assert grade_mmlu_pro("Reasoning...\nThe answer is (J).", "J", 10) == (True, "J")
    assert grade_mmlu_pro("Therefore \\boxed{(B)}", "B", 10) == (True, "B")
    assert grade_mmlu_pro("Answer: D", "D", 4) == (True, "D")
    assert grade_mmlu_pro("Let's think step by step. The answer is **(G)**.", "G", 10) == (True, "G")
    assert grade_mmlu_pro("Therefore, option (H) is right.", "H", 10) == (True, "H")
    assert grade_mmlu_pro("The answer is clear and unambiguous.", "C", 10) == (False, None)
    assert grade_mmlu_pro("A contract requires consideration. I agree.", "A", 10) == (False, None)
    assert not grade_mmlu_pro("Answer: J", "B", 4)[0]

    # 5. ChatML format check
    p = format_qwen4_prompt("Hello")
    assert p == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    pm = format_qwen4_messages([
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "The answer is (A)."},
        {"role": "user", "content": "Q2"},
    ])
    assert pm == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nQ1<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>The answer is (A).<|im_end|>\n"
        "<|im_start|>user\nQ2<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    ph = format_qwen4_prompt("Hello", reasoning_effort="high")
    assert ph == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    # 6. Think stripping checks (must ignore numbers inside <think> and fail unclosed <think>)
    assert grade_item("gsm8k", {"gold": "42"}, "Maybe \\boxed{99}?</think>Final: \\boxed{42}", expect_think=True) == (True, "42")
    assert grade_item("gsm8k", {"gold": "42"}, "Wait \\boxed{42}</think>Oops \\boxed{99}", expect_think=True) == (False, "99")
    assert grade_item("gsm8k", {"gold": "42"}, "Still thinking \\boxed{42} truncated", expect_think=True) == (False, None)
    assert get_server_rss_gb(Path("/nonexistent/qwen4_server.pid")) is None
    print("run_eval.py --self-test: ALL PASSED")


def run_benchmarks(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else (res_dir.parent / "logs" / "eval.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    reasoning_effort = args.reasoning_effort
    expect_think = reasoning_effort != "off"
    max_tok_map = MAX_TOKENS_MAP_THINK if expect_think else MAX_TOKENS_MAP

    log_fp = log_path.open("a", encoding="utf-8")

    def log(msg: str) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log_fp.write(line + "\n")
        log_fp.flush()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    mmlu_fewshot: Dict[str, List[Dict[str, Any]]] = {}
    if "mmlu_pro" in benches:
        mmlu_fewshot = load_mmlu_pro_fewshot(data_dir)
        assert len(mmlu_fewshot) >= 14 and all(len(v) == 5 for v in mmlu_fewshot.values()), (
            f"Incomplete MMLU-Pro 5-shot validation map: { {k: len(v) for k, v in mmlu_fewshot.items()} }"
        )
    session = requests.Session()
    stop_flag = False

    def _sig_handler(signum, frame):
        nonlocal stop_flag
        stop_flag = True
        log(f"[SIGNAL] Caught signal {signum}, finishing current item cleanly...")

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        for bench in benches:
            if stop_flag:
                break
            dpath = data_dir / DATA_FILES[bench]
            items = load_jsonl(dpath)
            if args.limit > 0:
                items = items[: args.limit]
            rpath = res_dir / f"{bench}.jsonl"
            done_ids = set()
            done_recs: List[Dict[str, Any]] = []
            if rpath.exists():
                for rec in load_jsonl(rpath):
                    rid = str(rec["id"])
                    if rid not in done_ids:
                        done_ids.add(rid)
                        done_recs.append(rec)

            n_total = len(items)
            n_correct = sum(1 for r in done_recs if r.get("correct"))
            log(f"=== Starting benchmark {bench}: {len(done_ids)}/{n_total} already completed (acc={100.0*n_correct/len(done_ids) if done_ids else 0:.2f}%) ===")

            with rpath.open("a", encoding="utf-8") as rf:
                for idx, item in enumerate(items):
                    if stop_flag:
                        break
                    iid = get_item_id(bench, item, idx)
                    if iid in done_ids:
                        continue

                    if bench == "mmlu_pro":
                        full_prompt = build_mmlu_pro_full_prompt(item, mmlu_fewshot, reasoning_effort=reasoning_effort)
                    else:
                        full_prompt = format_qwen4_prompt(
                            build_user_prompt(bench, item), reasoning_effort=reasoning_effort
                        )
                    res = query_completion(
                        session=session,
                        base_url=args.url,
                        prompt_text=full_prompt,
                        max_tokens=max_tok_map[bench],
                        restart_cmd=args.restart_cmd,
                        log_fn=log,
                        reasoning_effort=reasoning_effort,
                    )
                    _, think_closed, think_chars = split_think_response(res["text"], expect_think)
                    ok, pred = grade_item(bench, item, res["text"], expect_think=expect_think)
                    rec = {
                        "id": iid,
                        "index": idx,
                        "correct": ok,
                        "pred": pred,
                        "gold": get_item_gold(bench, item),
                        "reasoning_effort": reasoning_effort,
                        "think_closed": think_closed,
                        "think_chars": think_chars,
                        "finish_reason": res["finish_reason"],
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "elapsed_sec": round(res["elapsed_sec"], 3),
                        "raw_response": res["text"],
                    }
                    if bench == "mmlu_pro":
                        rec["category"] = item["category"]
                    elif bench == "math500":
                        rec["subject"] = item.get("subject")
                        rec["level"] = item.get("level")

                    rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rf.flush()
                    done_ids.add(iid)
                    done_recs.append(rec)
                    if ok:
                        n_correct += 1

                    if len(done_ids) % 25 == 0 or len(done_ids) == n_total:
                        s = write_summary(data_dir, res_dir, reasoning_effort=reasoning_effort)
                        bi = s["benchmarks"][bench]
                        tc_msg = f" tc={bi['think_closed_pct']:.1f}%" if "think_closed_pct" in bi else ""
                        log(
                            f"[{bench}] {bi['done']}/{bi['total']} ({100.0*bi['done']/bi['total']:.1f}%) "
                            f"acc={bi['accuracy_pct']:.2f}% ({bi['correct']}/{bi['done']}){tc_msg} "
                            f"avg_tok={bi['avg_completion_tokens']:.1f} "
                            f"eff={bi['effective_tok_s']:.1f} t/s ETA={bi['eta_min']:.1f}m"
                        )
                        if args.restart_cmd and args.max_server_rss_gb > 0:
                            rss_gb = get_server_rss_gb(Path(args.server_pid_file))
                            if rss_gb is not None and rss_gb >= args.max_server_rss_gb:
                                log(
                                    f"[WARN] Server RSS {rss_gb:.2f} GiB >= {args.max_server_rss_gb:.1f} GiB; "
                                    f"recycling via restart-cmd..."
                                )
                                subprocess.run(args.restart_cmd, shell=True, check=False)

            s = write_summary(data_dir, res_dir, reasoning_effort=reasoning_effort)
            bi = s["benchmarks"][bench]
            log(
                f"=== Finished {bench}: {bi['correct']}/{bi['done']} = {bi['accuracy_pct']:.2f}% "
                f"({bi['effective_tok_s']:.1f} t/s, {bi['total_elapsed_sec']/60.0:.1f}m) ==="
            )
    finally:
        write_summary(data_dir, res_dir, reasoning_effort=reasoning_effort)
        log_fp.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--data-dir", default="/home/fodelf/qwen4_eval/data")
    ap.add_argument("--results-dir", default="/home/fodelf/qwen4_eval/results")
    ap.add_argument("--log-file", default="")
    ap.add_argument("--benchmarks", default="math500,cruxeval,gsm8k,mmlu_pro")
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--restart-cmd", default="")
    ap.add_argument("--max-server-rss-gb", type=float, default=55.0)
    ap.add_argument("--server-pid-file", default="/home/fodelf/qwen4_eval/logs/qwen4_server.pid")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.rescore:
        run_rescore(Path(args.data_dir), Path(args.results_dir), reasoning_effort=args.reasoning_effort)
        return
    run_benchmarks(args)


if __name__ == "__main__":
    main()
