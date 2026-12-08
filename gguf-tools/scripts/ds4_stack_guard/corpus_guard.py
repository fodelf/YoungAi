#!/usr/bin/env python3
"""Deterministic corpus, closure boundary, leak, and training-config validator (Gate 0)."""
import argparse
import array
import json
import math
import pathlib
import re
import struct
import sys

DEFAULT_REPO = pathlib.Path(__file__).resolve().parents[3]

FORBID_RE = re.compile(
    r"pelican|鹈鹕|flamingo|火烈鸟|bicycle|自行车|unicycle|独轮车|pendulum|挂钟|钟摆|\blru\b"
    r"|giraffe|长颈鹿|chameleon|变色龙|octopus|章鱼|kangaroo|袋鼠|hedgehog|刺猬|snail|蜗牛|tortoise|陆龟"
    r"|ferris|gramophone|留声机|摩天轮|ringbuffer|环形缓冲",
    re.I,
)
RAW_CODE_DUMP_RE = re.compile(
    r"<!DOCTYPE|<html|<svg|<style|@keyframes|^\s*(?:from\s+[A-Za-z0-9_.]+\s+import\s+|def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[:(])",
    re.I | re.M,
)
SIMPLIFY_RE = re.compile(
    r"keep it minimal|keep it basic|\bsimpler\b|\bsimplicity\b|\buse simple shapes?\b|\boverkill\b|简陋|算了|简单起见",
    re.I,
)
STRUCT_SIGNAL_RE = re.compile(
    r"state|invar|edge|test|verify|check|layout|group|coord|rotat|pivot|angle|valid|error|cycle|timeout|retry|"
    r"边界|校验|规划|结构|坐标|联动|并发|拓扑|超时|断言",
    re.I,
)
ID_THINK_END = 128822
DSH_CLOSE_CUE_RE = re.compile(
    r"(?:let'?s\b|use\s+(?:write|bash|edit|read|glob|todo_write)\b|first\s+(?:inspect|check|todo|run)\b|"
    r"now\s+(?:write|create|build|check|inspect|run|start|output|test)\b|"
    r"(?:check|inspect|verify|see)\s+(?:installed|available|node|directory|repo|environment|browser|git|tools|workspace|current|files)\b|"
    r"\b(?:check|inspect|write|create)\.\s*\Z|开始写|直接写|下面写|先检查|调用|执行)",
    re.I,
)


def load_ban(ban_path=None):
    p = pathlib.Path(ban_path) if ban_path else (DEFAULT_REPO / "gguf-tools/data/posttrain/evo_ban.txt")
    ban_cjk, ban_asc = [], []
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if all(ord(c) < 128 for c in s):
            ban_asc.append(s.lower())
        else:
            ban_cjk.append(s)
    asc_re = re.compile(r"\b(" + "|".join(re.escape(w) for w in ban_asc) + r")\b", re.I) if ban_asc else None
    return ban_cjk, asc_re


def find_leaks(txt: str, ban_cjk, asc_re, forbid_re=FORBID_RE):
    return forbid_re.findall(txt) + [w for w in ban_cjk if w in txt] + (asc_re.findall(txt) if asc_re else [])


def validate_row(
    row: dict,
    idx: int,
    ban_cjk,
    asc_re,
    is_new_file: bool = False,
    is_head_only: bool = False,
):
    prefix = row.get("prefix")
    text = row.get("text")
    assert isinstance(prefix, str) and prefix, f"row[{idx}]: missing/empty prefix"
    assert isinstance(text, str) and text, f"row[{idx}]: missing/empty text"

    leaks = find_leaks(prefix + "\n" + text, ban_cjk, asc_re)
    assert not leaks, f"row[{idx}]: ban/benchmark leak detected: {leaks[:5]}"

    if is_head_only:
        assert row.get("eos") is False, f"row[{idx}]: head_only row must set eos=False"
        assert "</think>" not in text, f"row[{idx}]: head_only row must NOT contain </think> (forbids fake closure)"
        assert "<｜end▁of▁sentence｜>" not in text, f"row[{idx}]: head_only row must NOT contain EOS"
        assert "invoke name=" not in text, f"row[{idx}]: head_only row must NOT contain tool calls"
        assert text.count("```") == 0, f"row[{idx}]: markdown code fence inside head_only <think>"
        raw_hit = RAW_CODE_DUMP_RE.search(text)
        assert not raw_hit, f"row[{idx}]: raw code dump in head_only <think>: {raw_hit.group(0)!r}"
        simp_hit = SIMPLIFY_RE.search(text)
        assert not simp_hit, f"row[{idx}]: simplification/corner-cutting phrase in head_only <think>: {simp_hit.group(0)!r}"
        assert 400 <= len(text) <= 8000, f"row[{idx}]: head_only <think> len {len(text)} outside [400, 8000]"
        return

    has_eos = (row.get("eos") is not False) or ("<｜end▁of▁sentence｜>" in text)
    assert has_eos, f"row[{idx}]: missing explicit EOS closure (eos=False without EOS token)"
    assert "</think>" in text, f"row[{idx}]: missing </think> boundary"

    th = text[: text.index("</think>")]
    assert th.count("```") == 0, f"row[{idx}]: markdown code fence inside <think>"
    raw_hit = RAW_CODE_DUMP_RE.search(th)
    assert not raw_hit, f"row[{idx}]: raw code dump in <think>: {raw_hit.group(0)!r}"
    simp_hit = SIMPLIFY_RE.search(th)
    assert not simp_hit, f"row[{idx}]: simplification/corner-cutting phrase in <think>: {simp_hit.group(0)!r}"

    assert not th.endswith("\n\n"), f"row[{idx}]: trailing blank line \\n\\n before </think>"
    assert not re.search(r"(?m)^#+\s*[^\n]*\Z", th.rstrip(" \r")), f"row[{idx}]: truncated heading before </think>"
    assert not re.search(r":\s*\Z", th), f"row[{idx}]: hanging colon before </think>"
    assert len(th) <= 9500, f"row[{idx}]: <think> too long ({len(th)} > 9500)"

    if "invoke name=" in text:
        th_tail = th.rstrip()[-140:]
        assert DSH_CLOSE_CUE_RE.search(th_tail), (
            f"row[{idx}]: dsh <think> lacks natural action-transition closure cue (possible mid-thought truncation): {th_tail[-80:]!r}"
        )

    if 'invoke name="write"' in text and "<｜User｜>" in prefix:
        after_u = prefix[prefix.index("<｜User｜>") :]
        assert after_u.count("<｜User｜>") >= 2 and "<｜DSML｜ calls>" in after_u, (
            f"row[{idx}]: synthetic Turn-1 dsh write without prior tool-call/result turns (breaks Turn-1 bash reflex)"
        )

    if is_new_file:
        assert 800 <= len(th) <= 9000, f"row[{idx}]: new-file <think> length {len(th)} outside [800, 9000]"
        sig_n = len(STRUCT_SIGNAL_RE.findall(th))
        assert sig_n >= 4, f"row[{idx}]: weak planning density ({sig_n} < 4 structural signals)"


def parse_cfg(cfg_text: str) -> dict:
    kv = {}
    for ln in cfg_text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def validate_config(
    cfg_text: str,
    golden_dir: str,
    max_chunks: int = 26,
    parent_ckpt=None,
    max_budget_s: int = 200,
) -> dict:
    kv = parse_cfg(cfg_text)
    if parent_ckpt:
        p_str = str(parent_ckpt)
        if pathlib.Path(p_str).exists():
            assert not (pathlib.Path(p_str) / "exit_ctrl.bin").exists(), f"Forbidden exit_ctrl.bin in {p_str}"
        for key in ("init", "vq_init"):
            assert key in kv, f"config missing {key}="
            assert kv[key] == p_str, f"{key}={kv[key]!r} must point to parent_ckpt {p_str}"
    else:
        g_ckpt = pathlib.Path(golden_dir) / "ckpt_f32"
        for key in ("init", "vq_init"):
            assert key in kv, f"config missing {key}="
            assert kv[key] == str(g_ckpt) or kv[key].endswith("golden_r219/ckpt_f32"), (
                f"{key}={kv[key]!r} must point to {g_ckpt}"
            )

    assert "dec_boost" in kv and float(kv["dec_boost"]) >= 5.0, f"dec_boost must be >= 5.0, got {kv.get('dec_boost')}"
    lr = float(kv.get("lr", "0"))
    assert 1.0e-5 <= lr <= 2.5e-5, f"lr={lr} outside [1.0e-5, 2.5e-5]"
    budget_s = int(kv.get("budget_s", "9999"))
    assert 30 <= budget_s <= max_budget_s, f"budget_s={budget_s} outside [30, {max_budget_s}]"
    assert kv.get("layers") == "0-39", f"layers={kv.get('layers')} != 0-39"
    assert int(kv.get("rank", "0")) == 128, f"rank={kv.get('rank')} != 128"
    assert int(kv.get("topk", "0")) == 20, f"topk={kv.get('topk')} != 20"
    assert int(kv.get("maxlen", "0")) == 1024, f"maxlen={kv.get('maxlen')} != 1024"
    assert int(kv.get("expand", "1")) == 0, f"expand={kv.get('expand')} != 0"
    assert int(kv.get("probe_n", "1")) == 0, f"probe_n={kv.get('probe_n')} != 0"
    assert "fitrows/rows.jsonl" not in kv.get("data", ""), "fitrows/rows.jsonl forbidden in data="
    assert max_chunks >= 1
    return kv


def validate_ptf(ptf_p: pathlib.Path, min_records: int, head_only_indices=None) -> dict:
    ho_set = set(head_only_indices or ())
    sz = ptf_p.stat().st_size
    n_rec = 0
    min_soft = None
    with ptf_p.open("rb") as f:
        while f.tell() < sz:
            hdr = f.read(12)
            assert len(hdr) == 12, f"Truncated PTF header at record {n_rec}"
            magic, k, n = struct.unpack("<III", hdr)
            assert magic == 0x31465450 and k == 20, f"Invalid PTF header magic={hex(magic)} k={k}"
            for _ in range(n):
                len_buf = f.read(4)
                assert len(len_buf) == 4, f"Truncated PTF seq len at record {n_rec}"
                L = struct.unpack("<I", len_buf)[0]
                assert L >= 4, f"PTF record[{n_rec}] too short (L={L})"
                seq = array.array("i")
                seq.frombytes(f.read(L * 4))
                assert len(seq) == L, f"Truncated PTF seq at record {n_rec}"
                if n_rec in ho_set:
                    tail_n = min(len(seq), 80)
                    assert ID_THINK_END not in seq[-tail_n:], (
                        f"PTF head_only record[{n_rec}] must not contain ID_THINK_END ({ID_THINK_END}) in target tail"
                    )
                    assert seq[-1] != 1, f"PTF head_only record[{n_rec}] must not end with EOS (1)"
                else:
                    assert ID_THINK_END in seq, f"PTF record[{n_rec}] missing ID_THINK_END ({ID_THINK_END})"
                f.seek((L - 1) * k * 4, 1)
                tp = array.array("f")
                tp.frombytes(f.read((L - 1) * k * 4))
                assert len(tp) == (L - 1) * k, f"Truncated PTF tp at record {n_rec}"
                rst = array.array("f")
                rst.frombytes(f.read((L - 1) * 4))
                assert len(rst) == L - 1, f"Truncated PTF rst at record {n_rec}"
                for r in rst:
                    assert math.isfinite(r) and -1e-5 <= r <= 1.001, (
                        f"PTF record[{n_rec}] invalid rest prob {r}"
                    )
                soft = sum(1 for i in range(L - 1) if tp[i * k + 1] > 0.0 or rst[i] > 1e-6)
                assert soft >= 20, (
                    f"PTF record[{n_rec}] has too few soft teacher targets ({soft} < 20)"
                )
                min_soft = soft if min_soft is None else min(min_soft, soft)
                n_rec += 1
        assert f.tell() == sz, f"PTF trailing bytes/offset mismatch ({f.tell()} != {sz})"
    assert n_rec >= min_records, f"PTF record count {n_rec} < required {min_records}"
    return {"ptf_records": n_rec, "ptf_min_soft": min_soft or 0}


def validate_run(
    run_dir,
    golden_dir=None,
    require_ptf: bool = False,
    max_chunks: int = 26,
    ban_path=None,
    max_total_chars: int = 260_000,
    max_row_chars: int = 65_000,
    max_budget_s: int = 200,
):
    rd = pathlib.Path(run_dir)
    for bad in rd.rglob("exit_ctrl.bin"):
        raise AssertionError(f"Forbidden exit_ctrl.bin present at {bad}")

    manifest_p = rd / "data/manifest.json"
    train_p = rd / "data/train.jsonl"
    eval_p = rd / "data/eval.jsonl"
    cfg_p = rd / "data/train.cfg"
    ptf_p = rd / "data/teacher.ptf"

    for req in (manifest_p, train_p, eval_p, cfg_p):
        assert req.is_file() and req.stat().st_size > 0, f"Missing/empty required file: {req}"
    if require_ptf:
        assert ptf_p.is_file() and ptf_p.stat().st_size > 0, f"Missing/empty teacher table: {ptf_p}"

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    new_idxs = set(manifest["new_indices"])
    ret_idxs = set(manifest["retention_indices"])
    new_file_idxs = set(manifest.get("new_file_indices", []))
    head_only_idxs = set(manifest.get("head_only_indices", []))
    assert head_only_idxs.issubset(new_idxs), (
        "head_only_indices must be a subset of new_indices (retention/eval must be closed)"
    )
    assert not manifest.get("truncated_think"), "manifest flags truncated_think=True (forbidden)"
    assert len(ret_idxs) >= len(new_idxs) and len(new_idxs) >= 1, (
        f"Retention guard failed: retention={len(ret_idxs)} < new={len(new_idxs)}"
    )
    if "estimated_chunks" in manifest:
        assert int(manifest["estimated_chunks"]) <= max_chunks, (
            f"estimated_chunks={manifest['estimated_chunks']} > {max_chunks}"
        )
    if "new_chunks" in manifest and "retention_chunks" in manifest:
        assert int(manifest["new_chunks"]) <= int(manifest["retention_chunks"]), (
            f"Chunk share guard failed: new_chunks={manifest['new_chunks']} > retention_chunks={manifest['retention_chunks']}"
        )

    ban_cjk, asc_re = load_ban(ban_path)
    train_rows = [json.loads(ln) for ln in train_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_rows = [json.loads(ln) for ln in eval_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(train_rows) == len(new_idxs) + len(ret_idxs), "manifest index count != train.jsonl row count"
    assert len(eval_rows) >= 1, "eval.jsonl is empty"
    ptf_stats = (
        validate_ptf(ptf_p, min_records=len(train_rows), head_only_indices=head_only_idxs)
        if require_ptf
        else None
    )

    row_lens = [len(r["prefix"]) + len(r["text"]) for r in train_rows]
    tot_chars = sum(row_lens)
    max_chars = max(row_lens) if row_lens else 0
    assert tot_chars <= max_total_chars, f"train corpus too large for time budget: {tot_chars} > {max_total_chars} chars"
    assert max_chars <= max_row_chars, f"single train row too long for time budget: {max_chars} > {max_row_chars} chars"

    for i, row in enumerate(train_rows):
        validate_row(
            row, i, ban_cjk, asc_re,
            is_new_file=(i in new_file_idxs),
            is_head_only=(i in head_only_idxs),
        )
    for i, row in enumerate(eval_rows):
        validate_row(row, 10000 + i, ban_cjk, asc_re, is_new_file=False)

    gdir = str(golden_dir or manifest.get("golden_dir") or "")
    assert gdir, "golden_dir must be specified"
    parent_ckpt = manifest.get("parent_ckpt")
    kv = validate_config(
        cfg_p.read_text(encoding="utf-8"),
        gdir,
        max_chunks=max_chunks,
        parent_ckpt=parent_ckpt,
        max_budget_s=max_budget_s,
    )
    out = {
        "train_rows": len(train_rows),
        "new_rows": len(new_idxs),
        "retention_rows": len(ret_idxs),
        "eval_rows": len(eval_rows),
        "total_chars": tot_chars,
        "max_row_chars": max_chars,
        "dec_boost": float(kv["dec_boost"]),
        "budget_s": int(kv["budget_s"]),
    }
    if ptf_stats is not None:
        out.update(ptf_stats)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--golden-dir", default=None)
    ap.add_argument("--require-ptf", action="store_true")
    ap.add_argument("--max-chunks", type=int, default=26)
    a = ap.parse_args()
    stats = validate_run(a.run_dir, a.golden_dir, require_ptf=a.require_ptf, max_chunks=a.max_chunks)
    print("CORPUS_GUARD_OK:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
