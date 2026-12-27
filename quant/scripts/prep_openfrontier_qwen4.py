#!/usr/bin/env python3
"""Prepare OpenFrontier-10K default split for Qwen4-35B-A3B --ptrain (prefix+text ChatML).

Two subcommands:
  1) export-parquet <parquet> <raw_jsonl>   (needs pyarrow; converts parquet rows to clean JSONL)
  2) build-qwen4 <raw_jsonl> <out_dir>      (pure stdlib; builds Qwen4 ChatML prefix+text JSONL,
                                             leak-checks against eval sets, stratified train/eval split)
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

FORBIDDEN_CTRL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]")


def export_parquet(parquet_path: str, out_jsonl: str) -> None:
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path)
    cols = {c: tbl[c].to_pylist() for c in ("id", "messages", "domain", "source", "model", "difficulty")}
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
    n = tbl.num_rows
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in range(n):
            msgs = cols["messages"][i]
            if not msgs or len(msgs) != 2:
                continue
            rec = {
                "id": cols["id"][i],
                "domain": cols["domain"][i],
                "source": cols["source"][i],
                "model": cols["model"][i],
                "difficulty": cols["difficulty"][i],
                "user": msgs[0]["content"],
                "assistant": msgs[1]["content"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Exported {n} rows -> {out_jsonl}")


def format_qwen4_row(user: str, assistant: str, strip_think: bool = False) -> tuple[str, str, bool] | None:
    for tok in FORBIDDEN_CTRL:
        if tok in user or tok in assistant:
            return None
    u = user.strip()
    a = assistant.strip()
    if not u or not a:
        return None
    if a.startswith("<think>") and "</think>" in a:
        if a.count("<think>") != 1 or a.count("</think>") != 1:
            return None
        if strip_think:
            ans = a.split("</think>", 1)[1].strip()
            if not ans:
                return None
            prefix = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{u}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
            return prefix, ans, False
        body = a[len("<think>"):]
        if body.startswith("\n"):
            body = body[1:]
        prefix = (
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            f"<|im_start|>user\n{u}<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
        return prefix, body, True
    if "<think>" in a or "</think>" in a:
        return None
    prefix = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{u}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    return prefix, a, False


def est_qwen4_tokens(s: str) -> int:
    # Conservative upper-bound estimator (code/latex/symbols tokenize denser than prose)
    by_char = int(len(s) / 3.35) + 1
    by_tok = int(len(WORD_RE.findall(s)) * 1.15) + 1
    return max(by_char, by_tok)


def word_12grams(s: str) -> set[tuple[str, ...]]:
    ws = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", s.lower())
    if len(ws) < 12:
        return set()
    return {tuple(ws[i : i + 12]) for i in range(len(ws) - 11)}


def load_forbidden_12grams(paths: list[str]) -> set[tuple[str, ...]]:
    forbid: set[tuple[str, ...]] = set()
    for p in paths:
        if not os.path.isfile(p) or p.endswith(".ids"):
            continue
        for ln in open(p, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            for key in ("prompt", "question", "text", "prefix"):
                if isinstance(obj.get(key), str):
                    forbid.update(word_12grams(obj[key]))
            if isinstance(obj.get("messages"), list):
                for m in obj["messages"]:
                    if isinstance(m.get("content"), str):
                        forbid.update(word_12grams(m["content"]))
    return forbid


def stratified_sample(by_dom: dict[str, list[dict]], k: int, rng: random.Random) -> list[dict]:
    total = sum(len(v) for v in by_dom.values())
    if k >= total:
        out = [x for v in by_dom.values() for x in v]
        rng.shuffle(out)
        return out
    quotas: dict[str, int] = {}
    rem_frac: list[tuple[float, str]] = []
    used = 0
    for dom, items in sorted(by_dom.items()):
        exact = k * len(items) / total
        q = min(len(items), max(1, int(exact))) if k >= len(by_dom) else int(exact)
        quotas[dom] = q
        used += q
        rem_frac.append((exact - int(exact), dom))
    while used > k:
        dom = max(quotas, key=lambda d: quotas[d])
        quotas[dom] -= 1
        used -= 1
    rem_frac.sort(reverse=True)
    for _, dom in rem_frac:
        if used >= k:
            break
        if quotas[dom] < len(by_dom[dom]):
            quotas[dom] += 1
            used += 1
    picked = []
    for dom, items in sorted(by_dom.items()):
        picked.extend(items[: quotas[dom]])
    rng.shuffle(picked)
    return picked


def build_qwen4(args: argparse.Namespace) -> None:
    forbid = load_forbidden_12grams(args.forbid or [])
    print(f"Loaded forbidden word 12-grams: {len(forbid):,}")

    # Leave safety margin under exact maxlen so C tokenizer never splits a row into 2 chunks
    cap = args.maxlen - args.margin
    kept: list[dict] = []
    stats = Counter()
    for ln in open(args.raw_jsonl, encoding="utf-8"):
        if not ln.strip():
            continue
        stats["raw"] += 1
        r = json.loads(ln)
        fmt = format_qwen4_row(r["user"], r["assistant"], strip_think=args.strip_think)
        if fmt is None:
            stats["bad_ctrl_or_think"] += 1
            continue
        prefix, text, is_think = fmt
        p_est = est_qwen4_tokens(prefix)
        t_est = est_qwen4_tokens(text)
        total_est = p_est + t_est + 16
        if total_est > cap:
            stats["over_maxlen"] += 1
            continue
        if len(text) < 16:
            stats["too_short"] += 1
            continue
        if forbid and (word_12grams(r["user"]) & forbid or word_12grams(text) & forbid):
            stats["leak_filtered"] += 1
            continue
        kept.append({
            "id": r["id"],
            "domain": r["domain"],
            "source": r["source"],
            "model": r["model"],
            "think": is_think,
            "est_tok": total_est,
            "chars": len(prefix) + len(text),
            "prefix": prefix,
            "text": text,
        })
        stats["kept"] += 1

    print("Filter stats:", dict(stats))
    os.makedirs(args.out_dir, exist_ok=True)

    rng = random.Random(args.seed)
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for item in kept:
        by_dom[item["domain"]].append(item)
    for items in by_dom.values():
        rng.shuffle(items)

    eval_items = stratified_sample(by_dom, args.eval_n, rng)
    eval_ids = {x["id"] for x in eval_items}
    train_pool_by_dom = {d: [x for x in v if x["id"] not in eval_ids] for d, v in by_dom.items()}
    train_pool_all = [x for v in train_pool_by_dom.values() for x in v]
    rng.shuffle(train_pool_all)
    pilot_train = stratified_sample(train_pool_by_dom, args.pilot_n, rng)
    replay_rows: list[dict] = []
    for rp in args.replay_jsonl or []:
        for ln in open(rp, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            msgs = obj.get("messages")
            if not msgs or len(msgs) != 2:
                continue
            u, a = msgs[0]["content"], msgs[1]["content"]
            fmt = format_qwen4_row(u, a, strip_think=True)
            if fmt is None:
                continue
            prefix, text, _ = fmt
            if est_qwen4_tokens(prefix) + est_qwen4_tokens(text) + 16 > cap:
                continue
            if forbid and (word_12grams(u) & forbid or word_12grams(text) & forbid):
                stats["replay_leak_filtered"] += 1
                continue
            replay_rows.append({
                "id": f"replay_{len(replay_rows)}",
                "domain": "benign_cal_replay",
                "source": os.path.basename(rp),
                "model": "replay",
                "think": False,
                "est_tok": est_qwen4_tokens(prefix) + est_qwen4_tokens(text) + 16,
                "chars": len(prefix) + len(text),
                "prefix": prefix,
                "text": text,
            })
    if replay_rows:
        pilot_train = pilot_train + replay_rows * max(1, args.replay_repeat)
        stats["replay_added"] = len(replay_rows) * max(1, args.replay_repeat)

    extra_rows: list[dict] = []
    for ep in args.extra_ptrain_jsonl or []:
        for ln in open(ep, encoding="utf-8"):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            p_str, t_str = obj.get("prefix", ""), obj.get("text", "")
            if not p_str or not t_str:
                continue
            if est_qwen4_tokens(p_str) + est_qwen4_tokens(t_str) + 16 > cap:
                continue
            if forbid and (word_12grams(p_str) & forbid or word_12grams(t_str) & forbid):
                stats["extra_leak_filtered"] += 1
                continue
            extra_rows.append({
                "id": obj.get("id", f"extra_{len(extra_rows)}"),
                "domain": f"native_think_{obj.get('kind', 'extra')}",
                "source": os.path.basename(ep),
                "model": "qwen4_self",
                "think": True,
                "est_tok": est_qwen4_tokens(p_str) + est_qwen4_tokens(t_str) + 16,
                "chars": len(p_str) + len(t_str),
                "prefix": p_str,
                "text": t_str,
            })
    if extra_rows:
        pilot_train = pilot_train + extra_rows * max(1, args.extra_repeat)
        stats["extra_added"] = len(extra_rows) * max(1, args.extra_repeat)
    if replay_rows or extra_rows:
        rng.shuffle(pilot_train)

    def write_ptrain_jsonl(path: str, rows: list[dict]) -> tuple[int, int]:
        tot_chars = 0
        with open(path, "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps({"prefix": x["prefix"], "text": x["text"]}, ensure_ascii=False) + "\n")
                tot_chars += x["chars"]
        return len(rows), tot_chars

    tag = args.prefix_tag
    p_eval = os.path.join(args.out_dir, f"{tag}_{args.maxlen}_eval.jsonl")
    p_pilot = os.path.join(args.out_dir, f"{tag}_{args.maxlen}_pilot_{args.pilot_n}.jsonl")
    p_full = os.path.join(args.out_dir, f"{tag}_{args.maxlen}_train_full.jsonl")
    p_manifest = os.path.join(args.out_dir, f"{tag}_{args.maxlen}_manifest.json")

    ev_n, ev_c = write_ptrain_jsonl(p_eval, eval_items)
    pi_n, pi_c = write_ptrain_jsonl(p_pilot, pilot_train)
    fu_n, fu_c = write_ptrain_jsonl(p_full, train_pool_all)

    manifest = {
        "maxlen": args.maxlen,
        "margin": args.margin,
        "seed": args.seed,
        "filter_stats": dict(stats),
        "eval": {"path": p_eval, "rows": ev_n, "chars": ev_c, "est_tok": ev_c // 4,
                 "domains": Counter(x["domain"] for x in eval_items)},
        "pilot_train": {"path": p_pilot, "rows": pi_n, "chars": pi_c, "est_tok": pi_c // 4,
                        "domains": Counter(x["domain"] for x in pilot_train)},
        "full_train": {"path": p_full, "rows": fu_n, "chars": fu_c, "est_tok": fu_c // 4,
                       "domains": Counter(x["domain"] for x in train_pool_all)},
    }
    with open(p_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"EVAL  ({ev_n} rows): ~{ev_c//4:,} tok ({ev_c:,} chars)")
    print(f"PILOT ({pi_n} rows): ~{pi_c//4:,} tok ({pi_c:,} chars), avg ~{(pi_c//4)//max(1,pi_n)} tok/row")
    print(f"FULL  ({fu_n} rows): ~{fu_c//4:,} tok ({fu_c:,} chars)")
    print("Pilot domains:", dict(manifest["pilot_train"]["domains"]))
    print("Eval  domains:", dict(manifest["eval"]["domains"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("export-parquet")
    p1.add_argument("parquet")
    p1.add_argument("out_jsonl")

    p2 = sub.add_parser("build-qwen4")
    p2.add_argument("raw_jsonl")
    p2.add_argument("out_dir")
    p2.add_argument("--maxlen", type=int, default=4096)
    p2.add_argument("--margin", type=int, default=160)
    p2.add_argument("--pilot-n", type=int, default=300)
    p2.add_argument("--eval-n", type=int, default=60)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--strip-think", action="store_true")
    p2.add_argument("--prefix-tag", default="of10k_qwen4")
    p2.add_argument("--replay-jsonl", nargs="*", default=[])
    p2.add_argument("--replay-repeat", type=int, default=1)
    p2.add_argument("--extra-ptrain-jsonl", nargs="*", default=[])
    p2.add_argument("--extra-repeat", type=int, default=1)
    p2.add_argument("--forbid", nargs="*", default=[])

    args = ap.parse_args()
    if args.cmd == "export-parquet":
        export_parquet(args.parquet, args.out_jsonl)
    else:
        build_qwen4(args)


if __name__ == "__main__":
    main()
