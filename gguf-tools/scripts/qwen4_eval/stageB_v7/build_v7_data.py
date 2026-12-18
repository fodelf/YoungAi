#!/usr/bin/env python3
"""Assemble Stage B v7 training corpus (before & after PTF1 merge) + strict leak audit."""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
from collections import Counter
import numpy as np

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402

from v7_common import (  # noqa: E402
    CORPUS_DIR,
    HF_DIR,
    SPECIAL_RE,
    V7_DIR,
    load_forbidden,
    load_qwen4_tokenizer,
    ngrams,
)

V2_JSONL = f"{CORPUS_DIR}/stageB_v2_train.jsonl"
V2_PTF1 = f"{CORPUS_DIR}/stageB_v2_train_fp_top64.ptf1"
V4_JSONL = "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_train_clean.jsonl"
V4_PTF1 = "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_train_fp_top64.ptf1"
V3_ROLLOUTS = "/home/fodelf/qwen4_eval/stageB_v3/fp_rollouts.jsonl"

PTF1_MAGIC = 0x31465450
HESIT_RE = re.compile(
    r"(\?|\bWait\b|\bHmm+\b|\bActually\b|\bAlternatively\b|\bHold on\b|\bLet me double|\breconsider\b|\brecheck\b|等等|不过|不对|再想想)",
    re.I,
)


def dup_paras(txt: str) -> int:
    paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 25]
    c = Counter(paras)
    return sum(v - 1 for v in c.values() if v > 1)


def is_clean_row(row: dict, tok, forbid: dict, seen_fnvs: set[int]) -> tuple[bool, int, np.ndarray, str]:
    ids, _ = ap1.tokenize_jsonl_row(row, tok)
    if not (2 <= len(ids) <= 1536):
        return False, 0, ids, "len"
    txt = row.get("text", "")
    if SPECIAL_RE.search(txt) or "<think>" in txt:
        return False, 0, ids, "special_tok"
    fnv = ap1.ptf1_fnv(ids)
    if fnv in seen_fnvs:
        return False, fnv, ids, "dup_fnv"
    id_list = ids.tolist()
    t_ids = tok.encode(txt.rstrip(" \r\n"), add_special_tokens=False)
    ng12_all = ngrams(id_list, 12)
    ng16_all = ngrams(id_list, 16)
    if (ng12_all & forbid["ng12"]) or (ng16_all & forbid["ng16"]):
        return False, fnv, ids, "leak"
    if (ngrams(t_ids, 12) & forbid["ng12"]) or (ngrams(t_ids, 16) & forbid["ng16"]):
        return False, fnv, ids, "leak_t"
    return True, fnv, ids, "ok"


def interleave_buckets(buckets: list[list[dict]]) -> list[dict]:
    items = []
    for b_idx, grp in enumerate(buckets):
        n = len(grp)
        for i, row in enumerate(grp):
            items.append(((i + 0.5) / max(1, n), b_idx, row))
    items.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in items]


def write_ptf1(path: str, recs: list[dict]) -> None:
    assert recs
    k = int(recs[0]["k"])
    with open(path, "wb") as f:
        f.write(struct.pack("<III", PTF1_MAGIC, k, len(recs)))
        for rec in recs:
            assert int(rec["k"]) == k
            ids = np.asarray(rec["ids"], dtype="<i4")
            tid = np.asarray(rec["tid"], dtype="<i4")
            tp = np.asarray(rec["tp"], dtype="<f4")
            rest = np.asarray(rec["rest"], dtype="<f4")
            L = int(len(ids))
            assert L >= 2 and tid.shape == (L - 1, k) and tp.shape == (L - 1, k) and rest.shape == (L - 1,)
            f.write(struct.pack("<I", L))
            f.write(ids.tobytes(order="C"))
            f.write(tid.tobytes(order="C"))
            f.write(tp.tobytes(order="C"))
            f.write(rest.tobytes(order="C"))


def phase_prepare() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    seen_fnvs: set[int] = set()

    # 1. Clean general v2 rows (preserving exact v2 PTF1 availability)
    v2_rows = [json.loads(ln) for ln in open(V2_JSONL, encoding="utf-8") if ln.strip()]
    v2_recs = ap1.read_ptf1(V2_PTF1)
    v2_by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in v2_recs}
    b_v2 = []
    drop_c = Counter()
    for r in v2_rows:
        row = dict(r)
        ok, fnv, ids, why = is_clean_row(row, tok, forbid, seen_fnvs)
        if not ok:
            drop_c[f"v2:{why}"] += 1
            continue
        if fnv not in v2_by_fnv:
            drop_c["v2:missing_ptf1"] += 1
            continue
        seen_fnvs.add(fnv)
        b_v2.append({"row": row, "src": "v2_ptf1", "bucket": "gen_v2"})

    # 2. Clean v4 rows
    v4_rows = [json.loads(ln) for ln in open(V4_JSONL, encoding="utf-8") if ln.strip()]
    v4_recs = ap1.read_ptf1(V4_PTF1)
    v4_by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in v4_recs}
    b_v4 = []
    for r in v4_rows:
        row = {k: r[k] for k in ("prefix", "text", "eos") if k in r}
        ok, fnv, ids, why = is_clean_row(row, tok, forbid, seen_fnvs)
        if not ok:
            drop_c[f"v4:{why}"] += 1
            continue
        if fnv not in v4_by_fnv:
            drop_c["v4:missing_ptf1"] += 1
            continue
        seen_fnvs.add(fnv)
        b_v4.append({"row": row, "src": "v4_ptf1", "bucket": "v4_hesit"})

    # 3. Extra 120 plain-text general rows
    b_extra = []
    for ln in open(f"{V7_DIR}/v7_general_extra.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        row = {"text": r["text"], "eos": False}
        ok, fnv, ids, why = is_clean_row(row, tok, forbid, seen_fnvs)
        if not ok:
            drop_c[f"extra:{why}"] += 1
            continue
        seen_fnvs.add(fnv)
        b_extra.append({"row": row, "src": "new_ptf1", "bucket": r.get("domain", "gen_extra")})

    # 4. Clean v3 math_* rollouts (4 rows)
    b_math = []
    for ln in open(V3_ROLLOUTS, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if not r.get("id", "").startswith("math_"):
            continue
        txt = (r.get("completion") or "").rstrip(" \r\n")
        if r.get("finish_reason") != "stop" or txt.count("</think>") != 1 or dup_paras(txt) > 0:
            continue
        row = {"prefix": r["prompt"], "text": txt, "eos": True}
        ok, fnv, ids, why = is_clean_row(row, tok, forbid, seen_fnvs)
        if not ok:
            continue
        seen_fnvs.add(fnv)
        b_math.append({"row": row, "src": "new_ptf1", "bucket": "math_v3", "hesit": len(HESIT_RE.findall(txt))})

    # 5. Collect NEW Track C, Track M, Track Q from fp_full_v7 + fp_branches_v7
    b_code, b_mcq = [], []
    for src_path in (f"{V7_DIR}/fp_full_v7.jsonl", f"{V7_DIR}/fp_branches_v7.jsonl"):
        if not os.path.exists(src_path):
            continue
        for ln in open(src_path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = (r.get("text") or "").rstrip(" \r\n")
            if not r.get("verified_ok") or r.get("finish_reason") != "stop" or not r.get("has_close"):
                drop_c[f"{r.get('track','?')}:unver_or_open"] += 1
                continue
            if dup_paras(txt) > 0:
                drop_c[f"{r.get('track','?')}:dup_para"] += 1
                continue
            n_hes = len(HESIT_RE.findall(txt))
            if n_hes > 3:
                drop_c[f"{r.get('track','?')}:hesit>3"] += 1
                continue
            row = {"prefix": r["prefix"], "text": txt, "eos": True}
            ok, fnv, ids, why = is_clean_row(row, tok, forbid, seen_fnvs)
            if not ok or len(ids) > 1500:
                drop_c[f"{r.get('track','?')}:{why}"] += 1
                continue
            seen_fnvs.add(fnv)
            ent = {"row": row, "src": "new_ptf1", "bucket": f"{r['track']}_{r.get('cut_type','full')}", "hesit": n_hes, "id": r["job_id"]}
            if r["track"] == "code":
                b_code.append(ent)
            elif r["track"] == "math":
                b_math.append(ent)
            elif r["track"] == "mcq":
                b_mcq.append(ent)

    # Sort reasoning buckets prioritizing zero-hesitation & diversity, cap reasonably if huge
    b_code.sort(key=lambda x: (x.get("hesit", 0), x.get("id", "")))
    b_math.sort(key=lambda x: (0 if "cutB" in x["bucket"] else 1, x.get("hesit", 0), x.get("id", "")))
    b_mcq.sort(key=lambda x: (0 if "cutB" in x["bucket"] else 1, x.get("hesit", 0), x.get("id", "")))

    b_code_use = b_code[:70]
    b_math_use = b_math[:80]
    b_mcq_use = b_mcq[:90]

    ordered = interleave_buckets([b_v2, b_extra, b_v4, b_code_use, b_math_use, b_mcq_use])
    new_only = [it["row"] for it in ordered if it["src"] == "new_ptf1"]

    with open(f"{V7_DIR}/stageB_v7_manifest.jsonl", "w", encoding="utf-8") as f:
        for idx, it in enumerate(ordered):
            f.write(json.dumps({"idx": idx, "src": it["src"], "bucket": it["bucket"]}, ensure_ascii=False) + "\n")
    with open(f"{V7_DIR}/stageB_v7_train.jsonl", "w", encoding="utf-8") as f:
        for it in ordered:
            f.write(json.dumps(it["row"], ensure_ascii=False) + "\n")
    with open(f"{V7_DIR}/v7_new_only.jsonl", "w", encoding="utf-8") as f:
        for row in new_only:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("[build_v7 prep] dropped stats:", dict(drop_c))
    print(
        f"[build_v7 prep] kept: v2={len(b_v2)} extra={len(b_extra)} v4={len(b_v4)} "
        f"code={len(b_code_use)}/{len(b_code)} math={len(b_math_use)}/{len(b_math)} mcq={len(b_mcq_use)}/{len(b_mcq)} "
        f"| TOTAL={len(ordered)} (new_only={len(new_only)})"
    )


def phase_merge() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    rows = [json.loads(ln) for ln in open(f"{V7_DIR}/stageB_v7_train.jsonl", encoding="utf-8") if ln.strip()]

    by_fnv = {}
    for ptf in (V2_PTF1, V4_PTF1, f"{V7_DIR}/v7_new_only_fp_top64.ptf1"):
        for r in ap1.read_ptf1(ptf):
            by_fnv[ap1.ptf1_fnv(r["ids"])] = r

    merged = []
    seen = set()
    tot_tok = tgt_tok = n_eos = n_te = max_len = 0
    for idx, row in enumerate(rows):
        ids, np_len = ap1.tokenize_jsonl_row(row, tok)
        assert len(ids) <= 1536, f"Row {idx} length {len(ids)} > 1536"
        max_len = max(max_len, len(ids))
        fnv = ap1.ptf1_fnv(ids)
        assert fnv not in seen, f"Duplicate FNV at row {idx}"
        seen.add(fnv)
        rec = by_fnv.get(fnv)
        assert rec is not None and np.array_equal(rec["ids"], ids), f"Missing/mismatch PTF1 at row {idx}"
        ng12 = ngrams(ids.tolist(), 12)
        ng16 = ngrams(ids.tolist(), 16)
        assert not (ng12 & forbid["ng12"]), f"LEAK 12-gram at row {idx}"
        assert not (ng16 & forbid["ng16"]), f"LEAK 16-gram at row {idx}"
        merged.append(rec)
        tot_tok += len(ids)
        tgt_tok += max(0, len(ids) - max(1, np_len))
        if "</think>" in row.get("text", ""):
            n_te += 1
        if row.get("eos", False):
            n_eos += 1

    out_ptf1 = f"{V7_DIR}/stageB_v7_train_fp_top64.ptf1"
    write_ptf1(out_ptf1, merged)
    print(
        f"[build_v7 merge] VERIFIED: rows={len(merged)} tot_tok={tot_tok} tgt_tok={tgt_tok} "
        f"max_len={max_len} </think>={n_te} eos={n_eos} leak_12g_16g=0 -> {out_ptf1}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "merge"], required=True)
    args = ap.parse_args()
    if args.mode == "prepare":
        phase_prepare()
    else:
        phase_merge()
