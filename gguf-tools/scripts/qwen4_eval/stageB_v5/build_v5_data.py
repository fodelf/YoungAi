#!/usr/bin/env python3
"""Build Stage B v5 corpus (157 v4 non-math rows + 60 clean v2 plain-text general anchor rows) & merged PTF1."""
import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, "/home/fodelf/ds4-main/gguf-tools/scripts")
from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v4")
import prep_stageb_v4 as p4  # noqa: E402

V4_JSONL = "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_train_clean.jsonl"
V4_PTF1 = "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_train_fp_top64.ptf1"
V4_EVAL_JSONL = "/home/fodelf/qwen4_eval/stageB_v4/stageB_v4_hesit_eval.jsonl"
V2_JSONL = "/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_train.jsonl"
V2_PTF1 = "/home/fodelf/ds4-main/gguf/qwen4/corpus/stageB_v2_train_fp_top64.ptf1"

OUT_DIR = "/home/fodelf/qwen4_eval/stageB_v5"
OUT_JSONL = os.path.join(OUT_DIR, "stageB_v5_train.jsonl")
OUT_PTF1 = os.path.join(OUT_DIR, "stageB_v5_train_fp_top64.ptf1")
HF_DIR = "/home/fodelf/ds4-main/hf/Qwen4-35B-A3B"

PTF1_MAGIC = 0x31465450


def evenly_spaced(items: list, k: int) -> list:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    idxs = [int(round(i * (len(items) - 1) / max(1, k - 1))) for i in range(k)]
    # Ensure strictly distinct indices if rounding collides (not possible when len > k > 1)
    seen = set()
    out = []
    for idx in idxs:
        while idx in seen and idx + 1 < len(items):
            idx += 1
        seen.add(idx)
        out.append(items[idx])
    return out


def classify_v2(text: str) -> str:
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    if any(kw in text for kw in ("def ", "class ", "#include", "function ", "import ", "return ", "int main")):
        return "code"
    return "en"


def write_ptf1(path: str, recs: list[dict]) -> None:
    assert recs, "No PTF1 records to write"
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
            assert L >= 2
            assert tid.shape == (L - 1, k)
            assert tp.shape == (L - 1, k)
            assert rest.shape == (L - 1,)
            f.write(struct.pack("<I", L))
            f.write(ids.tobytes(order="C"))
            f.write(tid.tobytes(order="C"))
            f.write(tp.tobytes(order="C"))
            f.write(rest.tobytes(order="C"))


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = p4.load_forbidden_ngrams(tok)
    for ln in open(V4_EVAL_JSONL, "r", encoding="utf-8"):
        if ln.strip():
            forbid.update(p4.ngrams_16(tok.encode(json.loads(ln).get("text", ""), add_special_tokens=False)))

    # 1. Load 157 v4 clean rows + matching PTF1 records
    v4_rows = [json.loads(ln) for ln in open(V4_JSONL, "r", encoding="utf-8") if ln.strip()]
    v4_recs = ap1.read_ptf1(V4_PTF1)
    v4_by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in v4_recs}

    selected_rows = []
    selected_recs = []
    v4_fnvs = set()
    v4_ngrams = set()
    total_tgt_tok = 0
    max_len = 0

    for row in v4_rows:
        ids, np_len = ap1.tokenize_jsonl_row(row, tok)
        fnv = ap1.ptf1_fnv(ids)
        rec = v4_by_fnv.get(fnv)
        assert rec is not None and np.array_equal(rec["ids"], ids), f"v4 PTF1 mismatch!"
        ids_list = ids.tolist()
        ng = p4.ngrams_16(ids_list)
        assert not (ng & forbid), "v4 row overlapped forbidden 16-gram!"
        selected_rows.append(row)
        selected_recs.append(rec)
        v4_fnvs.add(fnv)
        v4_ngrams.update(ng)
        total_tgt_tok += max(0, len(ids) - max(1, np_len))
        max_len = max(max_len, len(ids))

    # 2. Load and filter v2 general plain-text anchors
    v2_rows = [json.loads(ln) for ln in open(V2_JSONL, "r", encoding="utf-8") if ln.strip()]
    v2_recs = ap1.read_ptf1(V2_PTF1)
    v2_by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in v2_recs}

    buckets = {"zh": [], "en": [], "code": []}
    seen_v2_fnvs = set()
    for row in v2_rows:
        ids, np_len = ap1.tokenize_jsonl_row(row, tok)
        if not (2 <= len(ids) <= 1536):
            continue
        fnv = ap1.ptf1_fnv(ids)
        if fnv in v4_fnvs or fnv in seen_v2_fnvs:
            continue
        rec = v2_by_fnv.get(fnv)
        if rec is None or not np.array_equal(rec["ids"], ids):
            continue
        ids_list = ids.tolist()
        ng = p4.ngrams_16(ids_list)
        if (ng & forbid) or (ng & v4_ngrams):
            continue
        seen_v2_fnvs.add(fnv)
        cat = classify_v2(row.get("text", ""))
        buckets[cat].append((cat, row, rec, len(ids), max(0, len(ids) - max(1, np_len))))

    nz, ne, nc = len(buckets['zh']), len(buckets['en']), len(buckets['code']); print(f'Eligible clean v2 candidates: zh={nz}, en={ne}, code={nc}')

    targets = {"zh": 25, "en": 20, "code": 15}
    picked = []
    picked_fnvs = set()
    counts = {"zh": 0, "en": 0, "code": 0}
    for cat in ("zh", "en", "code"):
        chosen = evenly_spaced(buckets[cat], targets[cat])
        for item in chosen:
            picked.append(item)
            picked_fnvs.add(ap1.ptf1_fnv(item[2]["ids"]))
            counts[cat] += 1

    # Fill remainder deterministically from en then zh if total < 60
    if len(picked) < 60:
        for cat in ("en", "zh", "code"):
            for item in buckets[cat]:
                if len(picked) >= 60:
                    break
                fnv = ap1.ptf1_fnv(item[2]["ids"])
                if fnv not in picked_fnvs:
                    picked.append(item)
                    picked_fnvs.add(fnv)
                    counts[cat] += 1

    assert len(picked) == 60, f"Expected 60 v2 anchors, got {len(picked)}"
    for cat, row, rec, L, ntgt in picked:
        selected_rows.append(row)
        selected_recs.append(rec)
        total_tgt_tok += ntgt
        max_len = max(max_len, L)

    # 3. Write combined jsonl & ptf1
    with open(OUT_JSONL, "w", encoding="utf-8") as jf:
        for row in selected_rows:
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_ptf1(OUT_PTF1, selected_recs)

    # 4. Full self-audit on written artifacts
    chk_rows = [json.loads(ln) for ln in open(OUT_JSONL, "r", encoding="utf-8") if ln.strip()]
    chk_recs = ap1.read_ptf1(OUT_PTF1)
    assert len(chk_rows) == 217, f"len(chk_rows)={len(chk_rows)}"
    assert len(chk_recs) == 217, f"len(chk_recs)={len(chk_recs)}"
    chk_by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in chk_recs}
    assert len(chk_by_fnv) == 217, "FNV collision detected in merged PTF1"

    chk_max_len = 0
    for idx, row in enumerate(chk_rows):
        ids, _ = ap1.tokenize_jsonl_row(row, tok)
        assert len(ids) <= 1536, f"Row {idx} exceeds 1536: {len(ids)}"
        chk_max_len = max(chk_max_len, len(ids))
        fnv = ap1.ptf1_fnv(ids)
        rec = chk_by_fnv.get(fnv)
        assert rec is not None and np.array_equal(rec["ids"], ids), f"Audit mismatch at row {idx}"
        ng = p4.ngrams_16(ids.tolist())
        assert not (ng & forbid), f"Leak audit failed at row {idx}"

    cz, ce, cc = counts['zh'], counts['en'], counts['code']; print(f'v4_rows={len(v4_rows)} v2_zh={cz} v2_en={ce} v2_code={cc} total_rows={len(chk_rows)} total_target_tok={total_tgt_tok} max_len={chk_max_len} leak_audit: PASS')


if __name__ == "__main__":
    main()
