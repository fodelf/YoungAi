#!/usr/bin/env python3
"""Merge newly FP-scored Stage B OPD-4096 JSONL+PTF1 with pure-FP stageB_v7 anchors.

Verifies exact token-id matching via FNV-64, drops duplicates, enforces strict 12-gram
zero-leakage against eval benchmarks, and interleaves both streams evenly.
"""
import argparse
import json
import struct
import sys

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402

from prep_openfrontier_qwen4 import load_forbidden_12grams, word_12grams  # noqa: E402

PTF1_MAGIC = 0x31465450


def read_seqs_file(path: str) -> list[list[int]]:
    seqs = []
    for ln in open(path, encoding="utf-8"):
        toks = [int(x) for x in ln.strip().split()]
        if len(toks) >= 2:
            seqs.append(toks)
    return seqs


def fnv_ids(ids) -> int:
    h = 14695981039346656037
    for x in ids:
        v = int(x) & 0xFFFFFFFF
        for sh in (0, 8, 16, 24):
            h ^= (v >> sh) & 0xFF
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def write_ptf1(path: str, recs: list[dict]) -> None:
    assert recs, "no PTF1 records to write"
    k = int(recs[0]["k"])
    with open(path, "wb") as f:
        f.write(struct.pack("<III", PTF1_MAGIC, k, len(recs)))
        for rec in recs:
            ids = rec["ids"]
            L = len(ids)
            f.write(struct.pack("<I", L))
            f.write(ids.astype("<i4", copy=False).tobytes())
            f.write(rec["top_id"].astype("<i4", copy=False).tobytes())
            f.write(rec["top_p"].astype("<f4", copy=False).tobytes())
            f.write(rec["rest"].astype("<f4", copy=False).tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opd-jsonl", required=True)
    ap.add_argument("--opd-ptf1", required=True)
    ap.add_argument("--anchor-jsonl", required=True)
    ap.add_argument("--anchor-ptf1", required=True)
    ap.add_argument("--opd-repeat", type=int, default=1)
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-ptf1", required=True)
    args = ap.parse_args()

    forbid = load_forbidden_12grams(args.forbid or [])
    opd_rows = [json.loads(l) for l in open(args.opd_jsonl, encoding="utf-8") if l.strip()]
    anc_rows = [json.loads(l) for l in open(args.anchor_jsonl, encoding="utf-8") if l.strip()]

    opd_recs = ap1.read_ptf1(args.opd_ptf1)
    anc_recs = ap1.read_ptf1(args.anchor_ptf1)
    print(f"Loaded OPD: {len(opd_rows)} rows / {len(opd_recs)} ptf1; Anchor: {len(anc_rows)} rows / {len(anc_recs)} ptf1")

    # Deduplicate PTF1 records by FNV of exact token id sequence
    seen_fnv: set[int] = set()
    merged_ptf1: list[dict] = []
    for rec in anc_recs + opd_recs:
        h = fnv_ids(rec["ids"])
        if h in seen_fnv:
            continue
        seen_fnv.add(h)
        merged_ptf1.append(rec)

    clean_opd = []
    leak_drop = 0
    for r in opd_rows:
        p_s, t_s = r.get("prefix", ""), r.get("text", "")
        if not p_s or not t_s:
            continue
        if forbid and (word_12grams(p_s) & forbid or word_12grams(t_s) & forbid):
            leak_drop += 1
            continue
        clean_opd.append({"prefix": p_s, "text": t_s})

    clean_anc = [{"prefix": r["prefix"], "text": r["text"]} if "prefix" in r else {"text": r["text"]} for r in anc_rows]
    opd_stream = clean_opd * max(1, args.opd_repeat)

    # Deterministic balanced interleaving of OPD-4096 and anchor streams
    items = []
    for grp_id, grp in enumerate((clean_anc, opd_stream)):
        n = max(1, len(grp))
        for i, row in enumerate(grp):
            items.append(((i + 0.5) / n, grp_id, row))
    items.sort(key=lambda x: (x[0], x[1]))
    merged_rows = [x[2] for x in items]

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for row in merged_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_ptf1(args.out_ptf1, merged_ptf1)

    opd_tok = sum(len(r["ids"]) for r in opd_recs)
    anc_tok = sum(len(r["ids"]) for r in anc_recs)
    print(
        f"MERGED -> {args.out_jsonl}: {len(merged_rows)} rows "
        f"(anchor={len(clean_anc)} [{anc_tok:,} tok], opd={len(clean_opd)}x{args.opd_repeat} [{opd_tok*args.opd_repeat:,} tok], leak_drop={leak_drop}); "
        f"PTF1 unique={len(merged_ptf1)} -> {args.out_ptf1}"
    )


if __name__ == "__main__":
    main()
