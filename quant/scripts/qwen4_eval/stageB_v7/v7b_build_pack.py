#!/usr/bin/env python3
"""Combine v7b_beyond_{code,math,mcq} into interleaved v7b_beyond_train.jsonl + v7b_frontier_probe.jsonl and audit zero-leakage."""
import json
import re
import sys

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams  # noqa: E402

SYS_PFX = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
AST_SFX = "<|im_end|>\n<|im_start|>assistant\n<think>"
HESIT_WORD_RE = re.compile(r"\b(?:wait|hmm+|actually|alternatively|hold on|reconsider|recheck)\b", re.I)


def strip_wrappers(s: str) -> str:
    if s.startswith(SYS_PFX):
        s = s[len(SYS_PFX):]
    if s.endswith(AST_SFX):
        s = s[:-len(AST_SFX)]
    return s.replace(" == ??\n[/PYTHON]", "")


def interleave_buckets(buckets: list[list[dict]]) -> list[dict]:
    items = []
    for b_idx, grp in enumerate(buckets):
        n = len(grp)
        for i, row in enumerate(grp):
            items.append(((i + 0.5) / max(1, n), b_idx, row))
    items.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in items]


def main() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    sys_len = len(tok.encode(SYS_PFX, add_special_tokens=False))

    b_code = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_code_train.jsonl", encoding="utf-8") if l.strip()]
    b_math = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_math_train.jsonl", encoding="utf-8") if l.strip()]
    b_mcq = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_mcq_train.jsonl", encoding="utf-8") if l.strip()]
    train_all = interleave_buckets([b_code, b_math, b_mcq])

    p_code = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_code_probe.jsonl", encoding="utf-8") if l.strip()]
    p_math = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_math_probe.jsonl", encoding="utf-8") if l.strip()]
    p_mcq = [json.loads(l) for l in open(f"{V7_DIR}/v7b_beyond_mcq_probe.jsonl", encoding="utf-8") if l.strip()]
    probe_all = p_code + p_math + p_mcq

    seen_fnvs = set()
    train_ng12 = set()
    max_len = 0
    hesit_hits = 0

    for idx, r in enumerate(train_all):
        clean_r = {"prefix": r["prefix"], "text": r["text"], "eos": True}
        ids, np_len = ap1.tokenize_jsonl_row(clean_r, tok)
        assert 2 <= len(ids) <= 1480, f"Row {idx} ({r.get('id')}) length {len(ids)} exceeds 1480"
        max_len = max(max_len, len(ids))
        fnv = ap1.ptf1_fnv(ids)
        assert fnv not in seen_fnvs, f"Duplicate FNV in train row {idx}"
        seen_fnvs.add(fnv)
        assert r["text"].count("</think>") == 1, f"Row {r.get('id')} bad </think> count"
        think_part = r["text"].split("</think>")[0]
        if HESIT_WORD_RE.search(think_part):
            hesit_hits += 1
            print(f"[WARN hesit in train think] {r.get('id')}: {HESIT_WORD_RE.findall(think_part)}")

        id_list = ids.tolist()
        t_ids = tok.encode(r["text"].rstrip(" \r\n"), add_special_tokens=False)
        assert not (ngrams(id_list, 12) & forbid["ng12"]) and not (ngrams(t_ids, 12) & forbid["ng12"]), f"12g leak {r.get('id')}"
        assert not (ngrams(id_list, 16) & forbid["ng16"]) and not (ngrams(t_ids, 16) & forbid["ng16"]), f"16g leak {r.get('id')}"
        core_tr_ids = tok.encode(strip_wrappers(r["prefix"]) + "\n" + r["text"], add_special_tokens=False)
        train_ng12.update(ngrams(core_tr_ids, 12))

    # Write strict pt_parse_line schema (prefix/text/eos only) + separate metadata manifest
    tr_out = f"{V7_DIR}/v7b_beyond_train.jsonl"
    man_out = f"{V7_DIR}/v7b_beyond_manifest.jsonl"
    pr_out = f"{V7_DIR}/v7b_frontier_probe.jsonl"
    with open(tr_out, "w", encoding="utf-8") as f, open(man_out, "w", encoding="utf-8") as fm:
        for idx, r in enumerate(train_all):
            f.write(json.dumps({"prefix": r["prefix"], "text": r["text"], "eos": True}, ensure_ascii=False) + "\n")
            fm.write(json.dumps({"idx": idx, "id": r["id"], "domain": r["domain"]}, ensure_ascii=False) + "\n")

    cross_ovs = []
    for pr in probe_all:
        p_ids = tok.encode(pr["prompt"], add_special_tokens=False)
        assert not (ngrams(p_ids, 12) & forbid["ng12"]), f"Probe 12g leak {pr['id']}"
        assert not (ngrams(p_ids, 16) & forbid["ng16"]), f"Probe 16g leak {pr['id']}"
        core_pr_ids = tok.encode(strip_wrappers(pr["prompt"]), add_special_tokens=False)
        ov = ngrams(core_pr_ids, 12) & train_ng12
        if ov:
            cross_ovs.append((pr["id"], [tok.decode(list(h)) for h in list(ov)[:2]]))
    if cross_ovs:
        for pid, ex in cross_ovs:
            print(f"[CROSS_OV] {pid}: {ex!r}")
        raise AssertionError(f"{len(cross_ovs)} train-probe 12g overlaps found")

    with open(pr_out, "w", encoding="utf-8") as f:
        for pr in probe_all:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    print(
        f"[v7b_build_pack] PASS: train={len(train_all)} (code={len(b_code)}, math={len(b_math)}, mcq={len(b_mcq)}, "
        f"max_len={max_len}, hesit_hits={hesit_hits}) | probe={len(probe_all)} (code={len(p_code)}, math={len(p_math)}, mcq={len(p_mcq)}) | "
        f"cross_12g_overlap=0 | leak=0"
    )


if __name__ == "__main__":
    main()
