#!/usr/bin/env python3
"""Step 2 for v7c: Leak-filter v7c traces, build Surgical Confidence-Gated Hybrid PTF1, and merge with v7a pure FP."""
import argparse
import json
import re
import struct
import sys
import numpy as np

sys.path.insert(0, "/home/fodelf/qwen4_eval/stageB_v3")
import audit_ptf1 as ap1  # noqa: E402
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams  # noqa: E402

EOS_ID = 248046
THINK_END_ID = 248069
PTF1_MAGIC = 0x31465450
HESIT_WORDS = {
    "?", "wait", "hmm", "hmmm", "actually", "maybe", "perhaps", "alternatively",
    "hold", "reconsider", "recheck", "等等", "不过", "不对", "再想想",
}
SYS_PFX = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
AST_SFX = "<|im_end|>\n<|im_start|>assistant\n<think>"


def strip_wrappers(s: str) -> str:
    if s.startswith(SYS_PFX):
        s = s[len(SYS_PFX):]
    if s.endswith(AST_SFX):
        s = s[:-len(AST_SFX)]
    return s.replace(" == ??\n[/PYTHON]", "")


def collect_hesit_ids(tok) -> set[int]:
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    hids = set()
    if vocab:
        for _, tid in vocab.items():
            txt = tok.decode([int(tid)], skip_special_tokens=False)
            s = txt.strip().lower()
            if 1 <= len(s) <= 31 and s in HESIT_WORDS:
                hids.add(int(tid))
    else:
        for tid in range(tok.vocab_size):
            txt = tok.decode([tid], skip_special_tokens=False)
            s = txt.strip().lower()
            if 1 <= len(s) <= 31 and s in HESIT_WORDS:
                hids.add(tid)
    assert len(hids) >= 30, f"Expected >=30 hesit token IDs, got {len(hids)}"
    return hids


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


def interleave_tagged(a: list[tuple[dict, dict]], b: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    items = []
    for grp_i, grp in enumerate((a, b)):
        n = len(grp)
        for i, pair in enumerate(grp):
            items.append(((i + 0.5) / max(1, n), grp_i, pair))
    items.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in items]


def cmd_filter_leak() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    probes = [json.loads(l) for l in open(f"{V7_DIR}/v7b_frontier_probe.jsonl", encoding="utf-8") if l.strip()]
    probe_ng12: set[tuple[int, ...]] = set()
    for pr in probes:
        probe_ng12.update(ngrams(tok.encode(strip_wrappers(pr["prompt"]), add_special_tokens=False), 12))

    rows = [json.loads(l) for l in open(f"{V7_DIR}/v7c_beyond_train.jsonl", encoding="utf-8") if l.strip()]
    mans = [json.loads(l) for l in open(f"{V7_DIR}/v7c_beyond_manifest.jsonl", encoding="utf-8") if l.strip()]
    assert len(rows) == len(mans)

    kept_rows, kept_mans, dropped = [], [], []
    for r, m in zip(rows, mans):
        ids, _ = ap1.tokenize_jsonl_row(r, tok)
        id_list = ids.tolist()
        t_ids = tok.encode(r["text"].rstrip(" \r\n"), add_special_tokens=False)
        forbid_hit = (
            (ngrams(id_list, 12) & forbid["ng12"])
            or (ngrams(t_ids, 12) & forbid["ng12"])
            or (ngrams(id_list, 16) & forbid["ng16"])
            or (ngrams(t_ids, 16) & forbid["ng16"])
        )
        core_ids = tok.encode(strip_wrappers(r["prefix"]) + "\n" + r["text"], add_special_tokens=False)
        probe_hit = ngrams(core_ids, 12) & probe_ng12
        if forbid_hit or probe_hit:
            dropped.append((m["id"], bool(forbid_hit), bool(probe_hit)))
            continue
        m_new = dict(m)
        m_new["idx"] = len(kept_rows)
        kept_rows.append(r)
        kept_mans.append(m_new)

    with open(f"{V7_DIR}/v7c_beyond_train.jsonl", "w", encoding="utf-8") as fr, \
         open(f"{V7_DIR}/v7c_beyond_manifest.jsonl", "w", encoding="utf-8") as fm:
        for r, m in zip(kept_rows, kept_mans):
            fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            fm.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"[v7c_filter_leak] kept={len(kept_rows)} dropped={len(dropped)} details={dropped}", flush=True)
    assert len(kept_rows) >= 220, f"Too few clean rows after leak filter: {len(kept_rows)}"


def cmd_blend() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    hesit_ids = collect_hesit_ids(tok)
    print(f"[v7c_blend] Dynamically collected {len(hesit_ids)} hesitation token IDs")

    rows = [json.loads(l) for l in open(f"{V7_DIR}/v7c_beyond_train.jsonl", encoding="utf-8") if l.strip()]
    recs = ap1.read_ptf1(f"{V7_DIR}/v7c_beyond_raw_fp_top64.ptf1")
    by_fnv = {ap1.ptf1_fnv(r["ids"]): r for r in recs}

    blended_recs = []
    c_bucket = {"0.0": 0, "0.30": 0, "0.60": 0, "dec_nudge": 0}
    c_scrub = 0
    te_ps = []
    eos_ps = []
    tot_tgt = 0

    for idx, row in enumerate(rows):
        ids, np_len = ap1.tokenize_jsonl_row(row, tok)
        fnv = ap1.ptf1_fnv(ids)
        rec = by_fnv.get(fnv)
        if rec is None or not np.array_equal(rec["ids"], ids):
            raise RuntimeError(f"Row {idx} missing or mismatched in v7c_beyond_raw_fp_top64.ptf1")

        L = int(rec["L"])
        K = int(rec["k"])
        new_tid = rec["tid"].copy()
        new_tp = rec["tp"].copy()
        new_rest = rec["rest"].copy()

        t_start = max(0, np_len - 1)
        for t in range(t_start, L - 1):
            y = int(ids[t + 1])
            tot_tgt += 1
            tids_t = new_tid[t]
            tps_t = new_tp[t].astype(np.float64)
            rest_t = float(max(0.0, new_rest[t]))

            dist = {}
            for q in range(K):
                tid_q = int(tids_t[q])
                pq = float(max(0.0, tps_t[q]))
                if tid_q >= 0 and pq > 0.0:
                    dist[tid_q] = dist.get(tid_q, 0.0) + pq

            scrubbed = False
            if y not in hesit_ids:
                hmass = sum(p for tid_q, p in dist.items() if tid_q in hesit_ids)
                if hmass > 0.05:
                    for tid_q in list(dist.keys()):
                        if tid_q in hesit_ids:
                            del dist[tid_q]
                    denom = max(1e-12, 1.0 - hmass)
                    for tid_q in dist:
                        dist[tid_q] /= denom
                    rest_t = rest_t / denom
                    c_scrub += 1
                    scrubbed = True

            py = dist.get(y, 0.0)
            a1 = max(dist.items(), key=lambda kv: kv[1])[0] if dist else -1

            if y in (THINK_END_ID, EOS_ID):
                alpha = min(0.75, max(0.0, (0.75 - py) / max(1e-6, 1.0 - py))) if py < 0.75 else 0.0
                bucket = "dec_nudge"
            elif py < 0.05:
                alpha = 0.60
                bucket = "0.60"
            elif py < 0.15 or y != a1:
                alpha = 0.30
                bucket = "0.30"
            else:
                alpha = 0.0
                bucket = "0.0"
            c_bucket[bucket] += 1

            if alpha > 0.0:
                scaled = {tid_q: (1.0 - alpha) * pq for tid_q, pq in dist.items()}
                scaled[y] = scaled.get(y, 0.0) + alpha
                top_items = sorted(scaled.items(), key=lambda kv: (-kv[1], kv[0]))[:K]
                while len(top_items) < K:
                    top_items.append((-1, 0.0))
                out_ids = np.array([kv[0] for kv in top_items], dtype=np.int32)
                out_ps = np.array([max(0.0, kv[1]) for kv in top_items], dtype=np.float32)
                s_top = float(out_ps.astype(np.float64).sum())
                rem = max(0.0, 1.0 - s_top)
                if rem == 0.0 and s_top > 1.0:
                    out_ps = (out_ps.astype(np.float64) / s_top).astype(np.float32)
                    rem = max(0.0, 1.0 - float(out_ps.astype(np.float64).sum()))
                new_tid[t] = out_ids
                new_tp[t] = out_ps
                new_rest[t] = np.float32(rem)
            elif scrubbed:
                top_items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))[:K]
                while len(top_items) < K:
                    top_items.append((-1, 0.0))
                out_ps = np.array([max(0.0, kv[1]) for kv in top_items], dtype=np.float32)
                new_tid[t] = np.array([kv[0] for kv in top_items], dtype=np.int32)
                new_tp[t] = out_ps
                new_rest[t] = np.float32(max(0.0, 1.0 - float(out_ps.astype(np.float64).sum())))

            s_chk = float(new_tp[t].astype(np.float64).sum()) + float(new_rest[t])
            assert abs(s_chk - 1.0) < 1e-4, f"Row {idx} step {t} bad prob sum {s_chk}"
            assert np.all(new_tp[t] >= 0.0) and new_rest[t] >= 0.0
            if y in (THINK_END_ID, EOS_ID):
                hits = np.where(new_tid[t] == y)[0]
                p_final = float(new_tp[t][hits[0]]) if len(hits) else 0.0
                if y == THINK_END_ID:
                    te_ps.append(p_final)
                else:
                    eos_ps.append(p_final)

        blended_recs.append({"k": K, "L": L, "ids": rec["ids"], "tid": new_tid, "tp": new_tp, "rest": new_rest})

    out_hyb = f"{V7_DIR}/v7c_beyond_hybrid_top64.ptf1"
    write_ptf1(out_hyb, blended_recs)
    pct = {k: round(100.0 * v / max(1, tot_tgt), 2) for k, v in c_bucket.items()}
    print(f"[v7c_blend] Wrote {len(blended_recs)} surgical hybrid PTF1 seqs ({tot_tgt} target tokens) -> {out_hyb}")
    print(f"[v7c_blend] bucket dist: {c_bucket} ({pct}%), scrubbed_hesit_steps={c_scrub}")
    print(f"[v7c_blend] </think> p: min={min(te_ps):.4f} mean={sum(te_ps)/len(te_ps):.4f} n={len(te_ps)}")
    print(f"[v7c_blend] EOS      p: min={min(eos_ps):.4f} mean={sum(eos_ps)/len(eos_ps):.4f} n={len(eos_ps)}")
    alpha0_frac = c_bucket["0.0"] / max(1, tot_tgt)
    assert alpha0_frac >= 0.55, f"REPLAN TRIGGER: alpha=0.0 fraction {alpha0_frac:.4f} < 0.55"


def cmd_merge() -> None:
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)

    rows_a = [json.loads(l) for l in open(f"{V7_DIR}/stageB_v7_train_clean.jsonl", encoding="utf-8") if l.strip()]
    recs_a = ap1.read_ptf1(f"{V7_DIR}/stageB_v7_train_fp_top64.ptf1")
    by_fnv_a = {ap1.ptf1_fnv(r["ids"]): r for r in recs_a}
    pairs_a = []
    seen = set()
    for r in rows_a:
        clean_r = {k: r[k] for k in ("prefix", "text", "eos") if k in r}
        ids, _ = ap1.tokenize_jsonl_row(clean_r, tok)
        fnv = ap1.ptf1_fnv(ids)
        assert fnv not in seen, "Dup FNV in v7a"
        rec = by_fnv_a.get(fnv)
        assert rec is not None and np.array_equal(rec["ids"], ids), "Missing/mismatch in v7a ptf1"
        seen.add(fnv)
        pairs_a.append((clean_r, rec))

    rows_b = [json.loads(l) for l in open(f"{V7_DIR}/v7c_beyond_train.jsonl", encoding="utf-8") if l.strip()]
    recs_b = ap1.read_ptf1(f"{V7_DIR}/v7c_beyond_hybrid_top64.ptf1")
    by_fnv_b = {ap1.ptf1_fnv(r["ids"]): r for r in recs_b}
    pairs_b = []
    for r in rows_b:
        clean_r = {k: r[k] for k in ("prefix", "text", "eos") if k in r}
        ids, _ = ap1.tokenize_jsonl_row(clean_r, tok)
        fnv = ap1.ptf1_fnv(ids)
        assert fnv not in seen, "Dup FNV between v7a and v7c_beyond"
        rec = by_fnv_b.get(fnv)
        assert rec is not None and np.array_equal(rec["ids"], ids), "Missing/mismatch in v7c hybrid ptf1"
        seen.add(fnv)
        pairs_b.append((clean_r, rec))

    merged = interleave_tagged(pairs_a, pairs_b)
    out_jsonl = f"{V7_DIR}/stageB_v7c_train.jsonl"
    out_ptf1 = f"{V7_DIR}/stageB_v7c_train_top64.ptf1"

    max_len = 0
    tot_tok = tgt_tok = 0
    out_recs = []
    with open(out_jsonl, "w", encoding="utf-8") as fj:
        for row, rec in merged:
            ids, np_len = ap1.tokenize_jsonl_row(row, tok)
            assert len(ids) <= 1536
            max_len = max(max_len, len(ids))
            tot_tok += len(ids)
            tgt_tok += max(0, len(ids) - max(1, np_len))
            id_list = ids.tolist()
            assert not (ngrams(id_list, 12) & forbid["ng12"]) and not (ngrams(id_list, 16) & forbid["ng16"]), "LEAK!"
            fj.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_recs.append(rec)

    write_ptf1(out_ptf1, out_recs)
    print(
        f"[v7c_merge] PASS: rows={len(merged)} (v7a={len(pairs_a)} + beyond={len(pairs_b)}), "
        f"tot_tok={tot_tok} tgt_tok={tgt_tok} max_len={max_len} leak=0 -> {out_jsonl} & {out_ptf1}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["filter_leak", "blend", "merge"], required=True)
    args = ap.parse_args()
    if args.mode == "filter_leak":
        cmd_filter_leak()
    elif args.mode == "blend":
        cmd_blend()
    else:
        cmd_merge()
