#!/usr/bin/env python3
"""Extract 120 fresh general plain-text chunks (480-820 tok) disjoint from all judge/test/stageA/v2/v4 corpora."""
import glob
import json
import os
import re
from v7_common import (
    RAW_CORPUS_DIR,
    SPECIAL_RE,
    THINK_TAG_RE,
    V7_DIR,
    load_existing_train_ng12,
    load_forbidden,
    load_qwen4_tokenizer,
    ngrams,
    HF_DIR,
)


def clean_plain(txt: str) -> str:
    txt = (txt or "").strip()
    if not txt or SPECIAL_RE.search(txt) or THINK_TAG_RE.search(txt):
        return ""
    return txt


def stitch_and_pick(
    docs: list[str],
    tok,
    target: int,
    forbid_12: set[tuple[int, ...]],
    used_12: set[tuple[int, ...]],
    min_tok: int = 480,
    max_tok: int = 820,
    label: str = "",
) -> tuple[list[dict], dict]:
    out = []
    stats = {"candidates": len(docs), "dropped_leak": 0, "dropped_dup": 0, "kept": 0}
    buf: list[str] = []
    buf_tok = 0

    def try_emit(candidate_text: str) -> bool:
        ids = tok.encode(candidate_text, add_special_tokens=False)
        if len(ids) > max_tok:
            ids = ids[:max_tok]
            candidate_text = tok.decode(ids, skip_special_tokens=False)
            ids = tok.encode(candidate_text, add_special_tokens=False)
        if not (min_tok <= len(ids) <= max_tok):
            return False
        if SPECIAL_RE.search(candidate_text) or THINK_TAG_RE.search(candidate_text):
            return False
        ng12 = ngrams(ids, 12)
        if ng12 & forbid_12:
            stats["dropped_leak"] += 1
            return False
        if ng12 & used_12:
            stats["dropped_dup"] += 1
            return False
        used_12.update(ng12)
        out.append({"text": candidate_text, "eos": False, "domain": label})
        stats["kept"] += 1
        return True

    for doc in docs:
        if len(out) >= target:
            break
        txt = clean_plain(doc)
        if not txt:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= min_tok:
            # Flush buffer first if big enough? Simply handle single long doc directly if it fits
            try_emit(txt)
            continue
        # Accumulate short docs into [min_tok, max_tok]
        if buf_tok + len(ids) + 2 > max_tok and buf_tok >= min_tok:
            try_emit("\n\n".join(buf))
            buf, buf_tok = [], 0
            if len(out) >= target:
                break
        if buf_tok + len(ids) + 2 <= max_tok:
            buf.append(txt)
            buf_tok += len(ids) + 2
        else:
            # Overflow single doc
            buf = [txt]
            buf_tok = len(ids)
        if buf_tok >= min_tok:
            try_emit("\n\n".join(buf))
            buf, buf_tok = [], 0

    if len(out) < target and buf_tok >= min_tok:
        try_emit("\n\n".join(buf))
    return out, stats


def load_round_robin_jsonl(paths: list[str], min_chars: int = 200, max_chars: int = 12000) -> list[str]:
    lists = []
    for p in paths:
        rows = []
        for ln in open(p, "r", encoding="utf-8", errors="ignore"):
            if not ln.strip():
                continue
            t = clean_plain(json.loads(ln).get("text", ""))
            if min_chars <= len(t) <= max_chars:
                rows.append(t)
        lists.append(rows)
    out = []
    mx = max((len(x) for x in lists), default=0)
    for i in range(mx):
        for r in lists:
            if i < len(r):
                out.append(r[i])
    return out


def load_wiki_unused() -> list[str]:
    docs, cur = [], []
    for ln in open(f"{RAW_CORPUS_DIR}/wiki.train.raw", "r", encoding="utf-8", errors="ignore"):
        s = ln.strip()
        if s.startswith("= ") and not s.startswith("= =") and s.endswith(" ="):
            if cur:
                t = clean_plain("\n".join(cur))
                if len(t) >= 500:
                    docs.append(t)
                cur = []
        cur.append(ln.rstrip("\n"))
    if cur:
        t = clean_plain("\n".join(cur))
        if len(t) >= 500:
            docs.append(t)
    # Use tail half (buckets beyond front articles) first to minimize collisions with stageA/v2/judge
    return list(reversed(docs))


def load_fin_docs() -> list[str]:
    lists = []
    for fn in ("fin_article.txt", "fin_exam.txt"):
        p = f"{RAW_CORPUS_DIR}/fin/{fn}"
        raw = open(p, "r", encoding="utf-8", errors="ignore").read()
        lines = [clean_plain(x) for x in raw.splitlines() if len(x.strip()) >= 80]
        parts = ["\n".join(lines[i : i + 4]) for i in range(0, len(lines), 4)]
        lists.append([x for x in parts if len(x) >= 300])
    out = []
    mx = max((len(x) for x in lists), default=0)
    for i in range(mx):
        for l in lists:
            if i < len(l):
                out.append(l[i])
    return out


def build_extra_general(tok, forbid: dict) -> list[dict]:
    forbid_12 = forbid["ng12"]
    used_12 = load_existing_train_ng12(tok)

    law_docs = load_round_robin_jsonl([
        f"{RAW_CORPUS_DIR}/law/law_case_en.jsonl",
        f"{RAW_CORPUS_DIR}/law/law_contract_en.jsonl",
        f"{RAW_CORPUS_DIR}/law/law_statute_en.jsonl",
    ])
    sci_med_docs = load_round_robin_jsonl([
        f"{RAW_CORPUS_DIR}/sci/sci_exam_en.jsonl",
        f"{RAW_CORPUS_DIR}/med/med_exam_en.jsonl",
        f"{RAW_CORPUS_DIR}/sci/sci_arxiv_en.jsonl",
    ])
    # Code: >=15 python, rest cpp/rust/c
    py_docs = load_round_robin_jsonl([f"{RAW_CORPUS_DIR}/code/code_python.jsonl"], min_chars=400)
    sys_docs = load_round_robin_jsonl([
        f"{RAW_CORPUS_DIR}/code/code_cpp.jsonl",
        f"{RAW_CORPUS_DIR}/code/code_rust.jsonl",
        f"{RAW_CORPUS_DIR}/code/code_c.jsonl",
    ], min_chars=400)
    wiki_docs = load_wiki_unused()
    fin_docs = load_fin_docs()

    c_law, s_law = stitch_and_pick(law_docs, tok, 30, forbid_12, used_12, label="gen_law_en")
    c_sci, s_sci = stitch_and_pick(sci_med_docs, tok, 35, forbid_12, used_12, label="gen_scimed_en")
    c_py, s_py = stitch_and_pick(py_docs, tok, 18, forbid_12, used_12, label="gen_code_py")
    c_sys, s_sys = stitch_and_pick(sys_docs, tok, 30 - len(c_py), forbid_12, used_12, label="gen_code_sys")
    c_wiki, s_wiki = stitch_and_pick(wiki_docs, tok, 17, forbid_12, used_12, label="gen_wiki_en")
    c_fin, s_fin = stitch_and_pick(fin_docs, tok, 25 - len(c_wiki), forbid_12, used_12, label="gen_fin_zh")

    all_rows = c_law + c_sci + c_py + c_sys + c_wiki + c_fin
    print("[v7_gen_extra] stats:")
    for nm, st in [("law_en", s_law), ("sci_med_en", s_sci), ("code_py", s_py), ("code_sys", s_sys), ("wiki_en", s_wiki), ("fin", s_fin)]:
        print(f"  {nm:12s}: {st}")
    assert len(all_rows) == 120, f"Expected 120 extra chunks, got {len(all_rows)}"
    out_path = f"{V7_DIR}/v7_general_extra.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps({"text": r["text"], "eos": False, "domain": r["domain"]}, ensure_ascii=False) + "\n")
    print(f"[v7_gen_extra] wrote {len(all_rows)} rows -> {out_path}")
    return all_rows


if __name__ == "__main__":
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    build_extra_general(tok, forbid)
