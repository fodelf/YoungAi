#!/usr/bin/env python3
"""Fast held-out diagnostic probes for size/anatomy adjectives and interactive controls."""
import argparse
import json
import pathlib
import re
import struct
import sys
import tempfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from time_guard import BudgetGuard  # noqa: E402
from train_and_gate import GG, PY, ROOT, ZC, _stop_gpu_procs, restore_8001  # noqa: E402

HF_DIR = ROOT / "hf/DeepSeek-V4.1-Flash-1017"
TOOLS = ROOT / "speed-bench/bugmd_ids_tools.py"

ADJ_SPECS = (
    ("know_zh", ROOT / "gguf/go-onebit/code/peldist/know/know_zh.ids", 982, 43,
     ROOT / "gguf/v41judge/teacher_know_know_zh_n982_DeepSeek-V4.1-Flash-1017.bin"),
    ("know_en", ROOT / "gguf/go-onebit/code/peldist/know/know_en.ids", 481, 43,
     ROOT / "gguf/v41judge/teacher_know_know_en_n481_DeepSeek-V4.1-Flash-1017.bin"),
    ("peld_00", ROOT / "gguf/go-onebit/code/peldist/api/peld_00.ids", 1536, 48,
     ROOT / "gguf/v41judge/teacher_api_peld_00_n1536_DeepSeek-V4.1-Flash-1017.bin"),
    ("peld_01", ROOT / "gguf/go-onebit/code/peldist/api/peld_01.ids", 1536, 48,
     ROOT / "gguf/v41judge/teacher_api_peld_01_n1536_DeepSeek-V4.1-Flash-1017.bin"),
    ("peld_02", ROOT / "gguf/go-onebit/code/peldist/api/peld_02.ids", 1536, 48,
     ROOT / "gguf/v41judge/teacher_api_peld_02_n1536_DeepSeek-V4.1-Flash-1017.bin"),
    ("peld_03", ROOT / "gguf/go-onebit/code/peldist/api/peld_03.ids", 1536, 48,
     ROOT / "gguf/v41judge/teacher_api_peld_03_n1536_DeepSeek-V4.1-Flash-1017.bin"),
)
ADJ_TOKENS = (("大", 547), ("长", 1122), ("喉", 23331), ("large", 3226), ("long", 1606))
SVG_HOLD_PATH = ROOT / "gguf/go-onebit/evo/vloop/r216-backbone-restore/data/rows_api_svg_hold.jsonl"


def parse_tokprobe_line(text: str):
    """Parse geometric mean probability and hit count from bugmd_ids_tools tokprobe output."""
    m_g = re.search(r"几何均值\s+p\(tok\)\s*=\s*([0-9.eE+-]+)", text)
    if not m_g:
        return None
    m_h = re.search(r"位置\s+(\d+)/(\d+)", text)
    argmax_hits = int(m_h.group(1)) if m_h else 0
    hits = int(m_h.group(2)) if m_h else 0
    return {"gmean": float(m_g.group(1)), "argmax_hits": argmax_hits, "hits": hits}


def summarize_adj_rows(rows: list) -> dict:
    """Aggregate size/anatomy probe ratios across held-out sequences and key slots."""
    ratios = [r["ratio"] for r in rows if r.get("hits", 0) > 0]
    by_key = {(r["seq"], r["token"]): r["ratio"] for r in rows}
    return {
        "adj_ratio_mean": round(sum(ratios) / max(1, len(ratios)), 6),
        "peld_00_hou": round(by_key.get(("peld_00", "喉"), 0.0), 6),
        "know_en_large": round(by_key.get(("know_en", "large"), 0.0), 6),
        "know_zh_hou": round(by_key.get(("know_zh", "喉"), 0.0), 6),
    }


def _read_etgd_full(path: pathlib.Path) -> list:
    raw = path.read_bytes()
    _, k, s, _ = struct.unpack_from("<4I", raw, 0)
    fmt = f"<Iiff{k}i{k}f"
    sz = struct.calcsize(fmt)
    rows = []
    for i in range(s):
        vals = struct.unpack_from(fmt, raw, 16 + i * sz)
        best_k = max(range(k), key=lambda j: vals[4 + k + j])
        rows.append({"pos": vals[0], "target": vals[1], "p_tgt": float(vals[2]), "top1": vals[4 + best_k]})
    return rows


def _resolve_cand(spec: str) -> pathlib.Path:
    p = pathlib.Path(spec)
    return (p if p.is_absolute() else (ROOT / p)).resolve()


def _run_adj_probe(guard: BudgetGuard, cand_rel: str, td: pathlib.Path) -> dict:
    rows = []
    for seq_name, ids_p, ntok, np_len, ref_p in ADJ_SPECS:
        idsn = td / f"{seq_name}_n{ntok}.ids"
        idsn.write_text("\n".join(ids_p.read_text(encoding="utf-8").splitlines()[:ntok]) + "\n", encoding="utf-8")
        stu = td / f"stu_{seq_name}.bin"
        try:
            guard.run_cmd(
                f"adj_score_{seq_name}",
                ["./ds4", "-m", GG, "--cuda", "--mem-budget-mb", "40000", "--weight-cache-mb", "88000",
                 "--zchain", ZC, "--posttrain", cand_rel, "--score-ids", str(idsn), "--score-out", str(stu)],
                stage_max_s=60, min_reserve_s=15, cwd=ROOT, log_path=td / f"ds4_{seq_name}.log",
            )
            for tok_str, tok_id in ADJ_TOKENS:
                _, ft = guard.run_cmd(
                    f"tok_fp_{seq_name}_{tok_id}",
                    [PY, str(TOOLS), "tokprobe", str(ref_p), str(idsn), str(tok_id), str(np_len)],
                    stage_max_s=20, cwd=ROOT,
                )
                fp_m = parse_tokprobe_line(ft)
                if not fp_m:
                    continue
                _, st = guard.run_cmd(
                    f"tok_st_{seq_name}_{tok_id}",
                    [PY, str(TOOLS), "tokprobe", str(stu), str(idsn), str(tok_id), str(np_len)],
                    stage_max_s=20, cwd=ROOT,
                )
                st_m = parse_tokprobe_line(st)
                if not st_m:
                    continue
                ratio = (st_m["gmean"] / fp_m["gmean"]) if fp_m["gmean"] > 0 else 0.0
                rows.append({
                    "seq": seq_name, "token": tok_str, "tok_id": tok_id, "hits": fp_m["hits"],
                    "fp_gmean": round(fp_m["gmean"], 6), "stu_gmean": round(st_m["gmean"], 6),
                    "ratio": round(ratio, 6), "fp_argmax": fp_m["argmax_hits"], "stu_argmax": st_m["argmax_hits"],
                })
        finally:
            stu.unlink(missing_ok=True)
    return {"rows": rows, "summary": summarize_adj_rows(rows)}


def _run_btn_probe(guard: BudgetGuard, cand_rel: str, td: pathlib.Path) -> dict:
    sys.path.insert(0, str(ROOT / "gguf-tools/scripts"))
    from api_teacher import hf_byte_table

    tok, _ = hf_byte_table(str(HF_DIR))
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>")
    row = json.loads(SVG_HOLD_PATH.read_text(encoding="utf-8").splitlines()[0])
    text_clean = row["text"].rstrip(" \r\n")
    pre = tok.encode(row["prefix"], add_special_tokens=False).ids
    enc_txt = tok.encode(text_clean, add_special_tokens=False)
    ids = [bos] + pre + enc_txt.ids
    pre_len = 1 + len(pre)

    m_btn = re.search(r"<button\b", text_clean, re.I)
    assert m_btn is not None, "Missing <button> in held-out SVG row"
    btn_tok_i = next(i for i, (_, e) in enumerate(enc_txt.offsets) if e > m_btn.start())
    btn_abs = pre_len + btn_tok_i
    w0 = max(0, btn_abs - 1024)
    w1 = min(len(ids), btn_abs + 2560)
    win_ids = ids[w0:w1]

    ctrl_positions = []
    seen = set()
    for m in re.finditer(r"<button\b|</button>|toggleBtn|speedSlider|暂停", text_clean, re.I):
        if m.start() < m_btn.start() - 20:
            continue
        for i, (cs, ce) in enumerate(enc_txt.offsets):
            if ce > m.start() and cs < m.end():
                abs_t = pre_len + i
                if w0 < abs_t < w1 and abs_t not in seen:
                    seen.add(abs_t)
                    ctrl_positions.append((abs_t, m.group(0)))

    win_ids_p = td / "svg_hold_btn.ids"
    win_ids_p.write_text("\n".join(map(str, win_ids)) + "\n", encoding="utf-8")
    etgd_p = td / "svg_hold_btn.etgd"
    guard.run_cmd(
        "btn_score",
        ["./ds4", "-m", GG, "--cuda", "--mem-budget-mb", "40000", "--weight-cache-mb", "88000",
         "--zchain", ZC, "--posttrain", cand_rel, "--score-ids", str(win_ids_p),
         "--score-topk", "20", str(etgd_p), "--score-no-logits", "--v41-chunk", "512"],
        stage_max_s=60, min_reserve_s=15, cwd=ROOT, log_path=td / "ds4_btn.log",
    )
    erows = _read_etgd_full(etgd_p)
    ctrl_ps, ctrl_top1, ctrl_details = [], 0, []
    for abs_t, label in ctrl_positions:
        rp = abs_t - 1 - w0
        er = erows[rp]
        assert er["target"] == ids[abs_t], f"etgd mismatch at rp={rp}: {er['target']} != {ids[abs_t]}"
        ctrl_ps.append(er["p_tgt"])
        is_top1 = er["top1"] == er["target"]
        ctrl_top1 += int(is_top1)
        ctrl_details.append({"pos": abs_t, "label": label, "target": er["target"], "p_tgt": round(er["p_tgt"], 6), "top1_hit": is_top1})

    txt_rows = [er for idx, er in enumerate(erows[:-1]) if (w0 + 1 + idx) >= pre_len]
    svg_top1 = sum(1 for er in txt_rows if er["top1"] == er["target"]) / max(1, len(txt_rows))
    return {
        "window_tokens": len(win_ids),
        "ctrl_tokens": len(ctrl_ps),
        "btn_ctrl_prob": round(sum(ctrl_ps) / max(1, len(ctrl_ps)), 6),
        "btn_top1_rate": round(ctrl_top1 / max(1, len(ctrl_ps)), 6),
        "svg_hold_top1": round(svg_top1, 6),
        "details": ctrl_details[:20],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--restore-cand", default=None)
    ap.add_argument("--no-restore", action="store_true")
    ap.add_argument("--max-total-s", type=float, default=360.0)
    a = ap.parse_args()

    cand_dir = _resolve_cand(a.cand_dir)
    restore_dir = _resolve_cand(a.restore_cand) if a.restore_cand else cand_dir
    out_p = pathlib.Path(a.out_json)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    assert not (cand_dir / "exit_ctrl.bin").exists(), f"Forbidden exit_ctrl.bin in {cand_dir}"

    guard = BudgetGuard(a.max_total_s, out_p.with_suffix(".timing.json"))
    cand_rel = str(cand_dir.relative_to(ROOT))
    report = {"cand": cand_rel}
    try:
        _stop_gpu_procs()
        with tempfile.TemporaryDirectory(prefix="vis_diag_") as td:
            td_p = pathlib.Path(td)
            report["adj_probe"] = _run_adj_probe(guard, cand_rel, td_p)
            report["btn_probe"] = _run_btn_probe(guard, cand_rel, td_p)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        guard.save_report()
        adj_s = report["adj_probe"]["summary"]
        btn_s = report["btn_probe"]
        print(
            "[VISUAL_DIAG]",
            json.dumps({
                "cand": cand_rel, **adj_s,
                "btn_ctrl_prob": btn_s["btn_ctrl_prob"],
                "btn_top1_rate": btn_s["btn_top1_rate"],
                "svg_hold_top1": btn_s["svg_hold_top1"],
            }),
            flush=True,
        )
    finally:
        if not a.no_restore:
            restore_8001(restore_dir)


if __name__ == "__main__":
    main()
