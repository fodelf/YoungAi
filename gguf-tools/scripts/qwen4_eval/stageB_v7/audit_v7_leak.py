#!/usr/bin/env python3
"""Standalone hard zero-leakage and dataset-balance gate for Stage B v7."""
import json
import sys

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams  # noqa: E402


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else f"{V7_DIR}/stageB_v7_train_clean.jsonl"
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]
    seen_fnvs = set()
    max_len = 0
    tot_tok = tgt_tok = n_te = n_eos = n_plain = n_chat = 0
    leak_rows = 0

    for idx, row in enumerate(rows):
        ids, np_len = ap1.tokenize_jsonl_row(row, tok)
        assert 2 <= len(ids) <= 1536, f"Row {idx} invalid length {len(ids)}"
        max_len = max(max_len, len(ids))
        fnv = ap1.ptf1_fnv(ids)
        assert fnv not in seen_fnvs, f"Duplicate FNV at row {idx}"
        seen_fnvs.add(fnv)

        id_list = ids.tolist()
        t_ids = tok.encode(row["text"].rstrip(" \r\n"), add_special_tokens=False)
        hit12 = (ngrams(id_list, 12) & forbid["ng12"]) or (ngrams(t_ids, 12) & forbid["ng12"])
        hit16 = (ngrams(id_list, 16) & forbid["ng16"]) or (ngrams(t_ids, 16) & forbid["ng16"])
        if hit12 or hit16:
            leak_rows += 1
            print(f"[FAIL LEAK] row={idx} hit12={len(hit12)} hit16={len(hit16)} ex={[tok.decode(list(h)) for h in list(hit12|hit16)[:2]]!r}")

        tot_tok += len(ids)
        tgt_tok += max(0, len(ids) - max(1, np_len))
        if row.get("prefix"):
            n_chat += 1
        else:
            n_plain += 1
        if "</think>" in row.get("text", ""):
            n_te += 1
        if row.get("eos", False):
            n_eos += 1

    print(
        f"[audit_v7_leak] {path}: rows={len(rows)} plain={n_plain} chat={n_chat} "
        f"tot_tok={tot_tok} tgt_tok={tgt_tok} max_len={max_len} </think>={n_te} eos={n_eos} leak_rows={leak_rows}"
    )
    assert leak_rows == 0, f"HARD ABORT: {leak_rows} rows overlapped forbidden 12/16-grams!"
    print("AUDIT_V7_LEAK_PASS")


if __name__ == "__main__":
    main()
