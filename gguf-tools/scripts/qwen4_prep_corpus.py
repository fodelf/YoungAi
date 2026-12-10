#!/usr/bin/env python3
"""qwen4_prep_corpus.py — Build disjoint Qwen4 Stage A, Stage B, and Judge corpora with 10-gram leak audit."""
import argparse
import glob
import json
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qwen4_teacher import load_qwen4_tokenizer  # noqa: E402

SPECIAL_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>|</?think>")


def clean_doc(text: str) -> str:
    text = text.strip()
    if not text or SPECIAL_RE.search(text):
        return ""
    return text


def load_wiki_articles(path: str) -> list[str]:
    docs: list[str] = []
    cur: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("= ") and not s.startswith("= =") and s.endswith(" ="):
                if cur:
                    txt = clean_doc("\n".join(cur))
                    if len(txt) >= 350:
                        docs.append(txt)
                    cur = []
            cur.append(line.rstrip("\n"))
    if cur:
        txt = clean_doc("\n".join(cur))
        if len(txt) >= 350:
            docs.append(txt)
    return docs


def load_cal_docs(path: str) -> list[str]:
    docs: list[str] = []
    buf: list[str] = []
    clen = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = clean_doc(line)
            if not s:
                continue
            buf.append(s)
            clen += len(s)
            if clen >= 2200:
                docs.append("\n\n".join(buf))
                buf, clen = [], 0
    return docs


def load_code_docs(code_dir: str, cap: int = 60) -> list[str]:
    files = sorted(glob.glob(os.path.join(code_dir, "code_*.jsonl")))
    per_file: list[list[str]] = []
    for fp in files:
        rows: list[str] = []
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = clean_doc(obj.get("text", ""))
                if 450 <= len(txt) <= 12000:
                    rows.append(txt)
                    if len(rows) >= cap:
                        break
        per_file.append(rows)
    docs: list[str] = []
    max_len = max((len(r) for r in per_file), default=0)
    for i in range(max_len):
        for r in per_file:
            if i < len(r):
                docs.append(r[i])
    return docs


def load_zh_docs(corpus_dir: str, jsonl_cap: int = 120, fin_cap: int = 160) -> list[str]:
    srcs: list[list[str]] = []
    for pat in ("law/*_zh.jsonl", "med/*_zh.jsonl", "sci/*_zh.jsonl"):
        for fp in sorted(glob.glob(os.path.join(corpus_dir, pat))):
            rows: list[str] = []
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    txt = clean_doc(obj.get("text", ""))
                    if len(txt) >= 220:
                        rows.append(txt)
                        if len(rows) >= jsonl_cap:
                            break
            if rows:
                srcs.append(rows)
    for fp in sorted(glob.glob(os.path.join(corpus_dir, "fin/*.txt"))):
        raw = open(fp, "r", encoding="utf-8", errors="ignore").read()
        parts = [clean_doc(p) for p in re.split(r"\n\s*\n", raw) if len(p.strip()) >= 220]
        if len(parts) < 20:
            lines = [clean_doc(x) for x in raw.splitlines() if len(x.strip()) >= 80]
            parts = ["\n".join(lines[i : i + 4]) for i in range(0, len(lines), 4)]
            parts = [p for p in parts if len(p) >= 250]
        if parts:
            srcs.append(parts[:fin_cap])
    docs: list[str] = []
    max_len = max((len(s) for s in srcs), default=0)
    for i in range(max_len):
        for s in srcs:
            if i < len(s):
                docs.append(s[i])
    return docs


def ngrams_10(ids: list[int]) -> set[tuple[int, ...]]:
    if len(ids) < 10:
        return set()
    return {tuple(ids[i : i + 10]) for i in range(len(ids) - 9)}


def take_token_stream(docs: list[str], tok, target: int, seen_ng: set[tuple[int, ...]]) -> tuple[list[int], list[int]]:
    out: list[int] = []
    used_indices: list[int] = []
    sep = tok.encode("\n\n", add_special_tokens=False)
    for idx, doc in enumerate(docs):
        ids = tok.encode(doc, add_special_tokens=False)
        if len(ids) < 32:
            continue
        ng = ngrams_10(ids)
        if ng & seen_ng:
            continue
        cand = (sep + ids) if out else ids
        cand_ng = ngrams_10(cand)
        if cand_ng & seen_ng:
            continue
        out.extend(cand)
        seen_ng.update(ng)
        seen_ng.update(cand_ng)
        used_indices.append(idx)
        if len(out) >= target:
            break
    if len(out) < target:
        raise RuntimeError(f"Insufficient disjoint tokens: got {len(out)} < {target}")
    trimmed = out[:target]
    return trimmed, used_indices


def take_jsonl_records(
    docs_by_dom: list[tuple[str, list[str], int]],
    tok,
    seen_ng: set[tuple[int, ...]],
    min_tok: int = 550,
    max_tok: int = 850,
) -> tuple[list[dict[str, str]], list[list[int]]]:
    records: list[dict[str, str]] = []
    rec_ids: list[list[int]] = []
    for dom, docs, quota in docs_by_dom:
        got = 0
        for doc in docs:
            ids = tok.encode(doc, add_special_tokens=False)
            if len(ids) < 80:
                continue
            if len(ids) > max_tok:
                ids = ids[:max_tok]
                text = clean_doc(tok.decode(ids, skip_special_tokens=False))
                if not text:
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                if len(ids) > max_tok + 32:
                    continue
            else:
                text = doc
            if len(ids) < min_tok:
                continue
            ng = ngrams_10(ids)
            if ng & seen_ng:
                continue
            seen_ng.update(ng)
            records.append({"text": text})
            rec_ids.append(ids)
            got += 1
            if got >= quota:
                break
        if got < quota:
            raise RuntimeError(f"Domain {dom}: only got {got}/{quota} disjoint Stage B records")
    return records, rec_ids


def stitch_short_docs(docs: list[str], tok, min_chars: int = 1800) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    cur = 0
    for d in docs:
        buf.append(d)
        cur += len(d)
        if cur >= min_chars:
            out.append("\n\n".join(buf))
            buf, cur = [], 0
    return out


def write_ids(path: str, ids: list[int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(x) for x in ids) + "\n")


def read_ids(path: str) -> list[int]:
    with open(path, "r", encoding="utf-8") as f:
        return [int(x) for x in f.read().split()]


def write_jsonl(path: str, recs: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def interleave_groups(recs: list[dict[str, str]], quotas: tuple[int, ...]) -> list[dict[str, str]]:
    items: list[tuple[float, int, dict[str, str]]] = []
    off = 0
    for g, q in enumerate(quotas):
        for i in range(q):
            items.append(((i + 0.5) / q, g, recs[off + i]))
        off += q
    items.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in items]


def audit_splits(split_ng: dict[str, set[tuple[int, ...]]], cal_ng_map: dict[str, set[tuple[int, ...]]]) -> None:
    all_splits = dict(split_ng)
    all_splits.update(cal_ng_map)
    names = list(all_splits.keys())
    leaks = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if names[i].startswith("over_refusal_cal_") and names[j].startswith("over_refusal_cal_"):
                continue
            inter = len(all_splits[names[i]] & all_splits[names[j]])
            if inter:
                print(f"LEAK {names[i]} vs {names[j]}: {inter} shared 10-grams", file=sys.stderr)
                leaks += inter
    if leaks:
        raise RuntimeError(f"10-gram leak audit FAILED: {leaks} overlaps")
    print(f"[audit] PASS: 0 shared 10-grams across all {len(split_ng)} splits x {len(all_splits)} sets")


def load_cal_token_ngrams(cal_dir: str, tok) -> tuple[dict[str, set[tuple[int, ...]]], set[tuple[int, ...]]]:
    res: dict[str, set[tuple[int, ...]]] = {}
    all_ng: set[tuple[int, ...]] = set()
    for fn in sorted(glob.glob(os.path.join(cal_dir, "over_refusal_cal_*.jsonl"))):
        name = os.path.basename(fn)
        s: set[tuple[int, ...]] = set()
        with open(fn, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for m in obj.get("messages", []):
                    ids = tok.encode(m.get("content", ""), add_special_tokens=False)
                    s.update(ngrams_10(ids))
        res[name] = s
        all_ng.update(s)
    return res, all_ng


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--cal-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stageb-v2", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = load_qwen4_tokenizer(args.hf_dir)

    wiki = load_wiki_articles(os.path.join(args.corpus_dir, "wiki.train.raw"))
    cal = load_cal_docs(os.path.join(args.corpus_dir, "calibration_datav5.txt"))
    doc_cap = 1200 if args.stageb_v2 else 60
    zh_cap = 1200 if args.stageb_v2 else 120
    fin_cap = 1200 if args.stageb_v2 else 160
    code = load_code_docs(os.path.join(args.corpus_dir, "code"), cap=doc_cap)
    zh = load_zh_docs(args.corpus_dir, jsonl_cap=zh_cap, fin_cap=fin_cap)
    print(f"[loaded] wiki={len(wiki)} cal={len(cal)} code={len(code)} zh={len(zh)}")

    def bucket(items: list[str], mods: tuple[int, ...]) -> list[str]:
        return [x for i, x in enumerate(items) if (i % 10) in mods]

    cal_ng_map, seen_global = load_cal_token_ngrams(args.cal_dir, tok)
    split_ng: dict[str, set[tuple[int, ...]]] = {}

    if args.stageb_v2:
        frozen = {
            "judge_wt2_512": "judge_wt2_512.ids",
            "judge_code_2048": "judge_code_2048.ids",
            "judge_zh_2048": "judge_zh_2048.ids",
            "stageA_fit_n15360": "stageA_fit_n15360.ids",
        }
        for name, fn in frozen.items():
            ids = read_ids(os.path.join(args.out_dir, fn))
            ng = ngrams_10(ids)
            split_ng[name] = ng
            seen_global.update(ng)
        en_tr_docs = stitch_short_docs(bucket(wiki, (5, 6, 7)) + bucket(cal, (5, 6, 7)), tok, 1800)
        code_tr_docs = stitch_short_docs(bucket(code, (5, 6, 7)), tok, 1800)
        zh_tr_docs = stitch_short_docs(bucket(zh, (5, 6, 7)), tok, 1100)
        sb_tr_recs, sb_tr_ids = take_jsonl_records(
            [("en", en_tr_docs, 100), ("code", code_tr_docs, 60), ("zh", zh_tr_docs, 140)],
            tok, seen_global, min_tok=480, max_tok=820,
        )
        split_ng["stageB_v2_train"] = set().union(*(ngrams_10(x) for x in sb_tr_ids))
        en_ev_docs = stitch_short_docs(bucket(wiki, (8, 9)) + bucket(cal, (8, 9)), tok, 1800)
        sb_ev_recs, sb_ev_ids = take_jsonl_records(
            [
                ("en", en_ev_docs, 10),
                ("code", stitch_short_docs(bucket(code, (8, 9)), tok, 1800), 10),
                ("zh", stitch_short_docs(bucket(zh, (8, 9)), tok, 1100), 10),
            ],
            tok, seen_global, min_tok=480, max_tok=820,
        )
        split_ng["stageB_v2_eval"] = set().union(*(ngrams_10(x) for x in sb_ev_ids))
        sb_tr_mixed = interleave_groups(sb_tr_recs, (100, 60, 140))
        write_jsonl(os.path.join(args.out_dir, "stageB_v2_train.jsonl"), sb_tr_mixed)
        write_jsonl(os.path.join(args.out_dir, "stageB_v2_eval.jsonl"), sb_ev_recs)
        audit_splits(split_ng, cal_ng_map)
        print(
            f"[stageb-v2] train={len(sb_tr_mixed)} recs ({sum(len(x) for x in sb_tr_ids)} tok) "
            f"eval={len(sb_ev_recs)} recs ({sum(len(x) for x in sb_ev_ids)} tok)"
        )
        return

    j_wt2, _ = take_token_stream(bucket(wiki, (0,)), tok, 512, seen_global)
    split_ng["judge_wt2_512"] = ngrams_10(j_wt2)

    j_code, _ = take_token_stream(bucket(code, (0,)), tok, 2048, seen_global)
    split_ng["judge_code_2048"] = ngrams_10(j_code)

    j_zh, _ = take_token_stream(bucket(zh, (0,)), tok, 2048, seen_global)
    split_ng["judge_zh_2048"] = ngrams_10(j_zh)

    sa_wiki, _ = take_token_stream(bucket(wiki, (1, 2, 3, 4)), tok, 3840, seen_global)
    sa_code, _ = take_token_stream(bucket(code, (1, 2, 3, 4)), tok, 3840, seen_global)
    sa_zh, _ = take_token_stream(bucket(zh, (1, 2, 3, 4)), tok, 3840, seen_global)
    sa_cal, _ = take_token_stream(bucket(cal, (1, 2, 3, 4)), tok, 3840, seen_global)
    stage_a = sa_wiki + sa_code + sa_zh + sa_cal
    split_ng["stageA_fit_n15360"] = (
        ngrams_10(sa_wiki) | ngrams_10(sa_code) | ngrams_10(sa_zh) | ngrams_10(sa_cal)
    )

    sb_tr_recs, sb_tr_ids = take_jsonl_records(
        [
            ("en", stitch_short_docs(bucket(wiki, (5, 6, 7)), tok, 2000), 11),
            ("code", stitch_short_docs(bucket(code, (5, 6, 7)), tok, 2000), 11),
            ("zh", stitch_short_docs(bucket(zh, (5, 6, 7)), tok, 1200), 11),
        ],
        tok,
        seen_global,
        min_tok=480,
        max_tok=820,
    )
    split_ng["stageB_train"] = set().union(*(ngrams_10(x) for x in sb_tr_ids))

    sb_ev_recs, sb_ev_ids = take_jsonl_records(
        [
            ("en", stitch_short_docs(bucket(wiki, (8, 9)), tok, 2000), 3),
            ("code", stitch_short_docs(bucket(code, (8, 9)), tok, 2000), 3),
            ("zh", stitch_short_docs(bucket(zh, (8, 9)), tok, 1200), 3),
        ],
        tok,
        seen_global,
        min_tok=480,
        max_tok=820,
    )
    split_ng["stageB_eval"] = set().union(*(ngrams_10(x) for x in sb_ev_ids))

    n_per = len(sb_tr_recs) // 3
    sb_tr_mixed = interleave_groups(sb_tr_recs, (n_per, n_per, n_per))

    write_ids(os.path.join(args.out_dir, "judge_wt2_512.ids"), j_wt2)
    write_ids(os.path.join(args.out_dir, "judge_code_2048.ids"), j_code)
    write_ids(os.path.join(args.out_dir, "judge_zh_2048.ids"), j_zh)
    write_ids(os.path.join(args.out_dir, "stageA_fit_n15360.ids"), stage_a)
    with open(os.path.join(args.out_dir, "stageA_fit_n15360.ids.layout"), "w", encoding="utf-8") as f:
        f.write("win 128\nen_wiki 0 3840\ncode 3840 3840\nzh 7680 3840\nen_cal 11520 3840\n")
    write_jsonl(os.path.join(args.out_dir, "stageB_train.jsonl"), sb_tr_mixed)
    write_jsonl(os.path.join(args.out_dir, "stageB_eval.jsonl"), sb_ev_recs)

    audit_splits(split_ng, cal_ng_map)
    print(
        f"[counts] wt2={len(j_wt2)} code={len(j_code)} zh={len(j_zh)} stageA={len(stage_a)} "
        f"stageB_train={len(sb_tr_mixed)} recs ({sum(len(x) for x in sb_tr_ids)} tok) "
        f"stageB_eval={len(sb_ev_recs)} recs ({sum(len(x) for x in sb_ev_ids)} tok)"
    )


if __name__ == "__main__":
    main()
