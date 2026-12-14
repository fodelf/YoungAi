import json, math, os, re, shutil, struct, subprocess, sys, tempfile, time
from collections import Counter
import numpy as np
sys.path.insert(0, '/home/fodelf/ds4-main/gguf-tools/scripts')
from qwen4_teacher import load_qwen4_tokenizer

sys.path.insert(0, "/home/fodelf/qwen4_eval")
import run_eval as reval

DS4_BIN = "/home/fodelf/qwen4_eval/bin/ds4"
FP_MODEL = "/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-fp-ref.gguf"
HF_DIR = "/home/fodelf/ds4-main/hf/Qwen4-35B-A3B"
Q1_MODEL = "/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit.gguf"
OLD_V2 = "/home/fodelf/ds4-main/gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine"
NEW_V3 = "/home/fodelf/qwen4_eval/stageB_v3/Qwen4-35B-A3B-1bit-restore-engine-v3"
CAL4_V2 = "/home/fodelf/qwen4_eval/stageB_v3/over-refusal-cal-1bit-v2/ckpt_e01"

THINK_START_ID = 248068
THINK_END_ID = 248069

tok = load_qwen4_tokenizer(HF_DIR)
assert tok.convert_tokens_to_ids("<think>") == THINK_START_ID
assert tok.convert_tokens_to_ids("</think>") == THINK_END_ID

data = {
    reval.get_item_id("math500", x, i): x
    for i, x in enumerate(reval.load_jsonl(reval.Path("/home/fodelf/qwen4_eval/data/math500_test.jsonl")))
}
v3_rows = {
    r["id"]: r
    for r in (json.loads(l) for l in open("/home/fodelf/qwen4_eval/results_think_v3/math500.jsonl", encoding="utf-8"))
}

# Find loop truncation point cleanly (right after 2nd repetition occurrence, capped at <= 3800 generated tokens)
def choose_prefix(tid: str, raw: str):
    paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if len(p.strip()) >= 25]
    pc = Counter(paras)
    top_p, cnt = pc.most_common(1)[0] if pc else ("", 0)
    pos1 = raw.find(top_p) if cnt >= 2 else -1
    pos2 = raw.find(top_p, pos1 + 1) if pos1 >= 0 else -1
    pos3 = raw.find(top_p, pos2 + 1) if pos2 >= 0 else -1
    if pos3 > 0:
        cut = min(len(raw), pos3 + 120)
    elif pos2 > 0:
        cut = min(len(raw), pos2 + len(top_p) + 120)
    else:
        cut = len(raw)
    # Remove any forced </think> tail so we only analyze pre-closure generation
    pref = raw[:cut]
    if "</think>" in pref:
        pref = pref.split("</think>")[0]
    return pref, pos1, pos2, pos3

def run_score(ids_list, cmd_args, label):
    td = tempfile.mkdtemp(prefix="fscore_")
    try:
        ids_path = os.path.join(td, "seq.ids")
        out_path = os.path.join(td, "logits.bin")
        with open(ids_path, "w") as f:
            f.write(" ".join(str(x) for x in ids_list) + "\n")
        cmd = [DS4_BIN, "--cuda"] + cmd_args + ["--no-dspark", "--score-ids", ids_path, "--score-out", out_path]
        t0 = time.monotonic()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = time.monotonic() - t0
        if p.returncode != 0:
            raise RuntimeError(f"{label} failed rc={p.returncode}:\n{p.stdout[-1500:]}")
        # Check mount log once
        m_lines = [ln for ln in p.stdout.splitlines() if "反修" in ln or "校准" in ln or "engram" in ln.lower()]
        with open(out_path, "rb") as bf:
            s_hdr, v_hdr = struct.unpack("<ii", bf.read(8))
        assert s_hdr == len(ids_list), f"S mismatch: {s_hdr} vs {len(ids_list)}"
        mm = np.memmap(out_path, dtype=np.float32, mode="r", offset=8, shape=(s_hdr, v_hdr))
        return mm, td, dt, m_lines
    except Exception:
        shutil.rmtree(td, ignore_errors=True)
        raise

def extract_fp_ref(mm, gen_start, S):
    # Positions pos in [gen_start .. S-2] predict generated token ids[pos+1]
    n_pos = S - 1 - gen_start
    fp_p_te = np.empty(n_pos, dtype=np.float64)
    fp_margin_te = np.empty(n_pos, dtype=np.float64)
    fp_top1 = np.empty(n_pos, dtype=np.int32)
    fp_tids = np.empty((n_pos, 64), dtype=np.int32)
    fp_tps = np.empty((n_pos, 64), dtype=np.float32)
    fp_rest = np.empty(n_pos, dtype=np.float64)

    for b0 in range(0, n_pos, 128):
        b1 = min(n_pos, b0 + 128)
        rows = np.array(mm[gen_start + b0 : gen_start + b1], dtype=np.float32)
        rmax = np.max(rows, axis=1, keepdims=True)
        ex = np.exp(rows - rmax)
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        probs = ex / sum_ex
        lse = rmax[:, 0] + np.log(sum_ex[:, 0])

        fp_p_te[b0:b1] = probs[:, THINK_END_ID]
        fp_margin_te[b0:b1] = rows[:, THINK_END_ID] - rmax[:, 0]
        fp_top1[b0:b1] = np.argmax(rows, axis=1)

        idx64 = np.argpartition(probs, -64, axis=1)[:, -64:]
        vals64 = np.take_along_axis(probs, idx64, axis=1)
        order = np.argsort(-vals64, axis=1)
        idx64 = np.take_along_axis(idx64, order, axis=1)
        vals64 = np.take_along_axis(vals64, order, axis=1)
        fp_tids[b0:b1] = idx64
        fp_tps[b0:b1] = vals64
        fp_rest[b0:b1] = np.maximum(0.0, 1.0 - np.sum(vals64, axis=1, dtype=np.float64))

    return {
        "p_te": fp_p_te,
        "margin_te": fp_margin_te,
        "top1": fp_top1,
        "tids": fp_tids,
        "tps": fp_tps,
        "rest": fp_rest,
    }

def eval_student_against_fp(mm, gen_start, S, ids_arr, fp):
    n_pos = S - 1 - gen_start
    stu_p_te = np.empty(n_pos, dtype=np.float64)
    stu_margin_te = np.empty(n_pos, dtype=np.float64)
    stu_top1 = np.empty(n_pos, dtype=np.int32)
    kls = np.empty(n_pos, dtype=np.float64)

    for b0 in range(0, n_pos, 128):
        b1 = min(n_pos, b0 + 128)
        rows = np.array(mm[gen_start + b0 : gen_start + b1], dtype=np.float32)
        rmax = np.max(rows, axis=1, keepdims=True)
        ex = np.exp(rows - rmax)
        sum_ex = np.sum(ex, axis=1, keepdims=True)
        probs = ex / sum_ex

        stu_p_te[b0:b1] = probs[:, THINK_END_ID]
        stu_margin_te[b0:b1] = rows[:, THINK_END_ID] - rmax[:, 0]
        stu_top1[b0:b1] = np.argmax(rows, axis=1)

        tids = fp["tids"][b0:b1]
        tps = fp["tps"][b0:b1].astype(np.float64)
        rt = fp["rest"][b0:b1]
        p_s_topk = np.take_along_axis(probs, tids, axis=1).astype(np.float64)
        rs = np.maximum(1.0 - np.sum(p_s_topk, axis=1), 1e-30)

        kl_batch = np.sum(np.where(tps > 0.0, tps * (np.log(np.maximum(tps, 1e-30)) - np.log(np.maximum(p_s_topk, 1e-30))), 0.0), axis=1)
        kl_batch += np.where(rt > 1e-12, rt * (np.log(np.maximum(rt, 1e-30)) - np.log(rs)), 0.0)
        kls[b0:b1] = kl_batch

    gen_targets = ids_arr[gen_start + 1 : S]
    same_fp = (stu_top1 == fp["top1"])
    match_gen = (stu_top1 == gen_targets)
    return {
        "p_te": stu_p_te,
        "margin_te": stu_margin_te,
        "top1": stu_top1,
        "kl": kls,
        "same_fp": same_fp,
        "match_gen": match_gen,
    }

ARMS = [
    ("bare", [Q1_MODEL if False else "-m", Q1_MODEL, "--zchain", "off", "--posttrain-cal", "off"]),
    ("old_v2", ["-m", Q1_MODEL, "--zchain", OLD_V2, "--posttrain-cal", "off"]),
    ("v3", ["-m", Q1_MODEL, "--zchain", NEW_V3, "--posttrain-cal", "off"]),
    ("v3_cal4", ["-m", Q1_MODEL, "--zchain", NEW_V3, "--posttrain-cal", CAL4_V2]),
]
# Fix bare tuple cleanly
ARMS[0] = ("bare", ["-m", Q1_MODEL, "--zchain", "off", "--posttrain-cal", "off"])

targets = [
    "test/prealgebra/378.json",
    "test/geometry/434.json",
    "test/geometry/183.json",
    "test/precalculus/44.json",
]

report = {}

for tid in targets:
    vr = v3_rows[tid]
    item = data[tid]
    prompt_str = reval.format_qwen4_prompt(reval.build_user_prompt("math500", item), "high")
    p_ids = tok.encode(prompt_str, add_special_tokens=False)
    pref_str, cpos1, cpos2, cpos3 = choose_prefix(tid, vr["raw_response"])
    g_ids = tok.encode(pref_str, add_special_tokens=False)
    # Hard safety cap so runtime and memory stay compact (<= 4096 tokens)
    if len(p_ids) + len(g_ids) > 4096:
        g_ids = g_ids[: 4096 - len(p_ids)]
    ids_list = p_ids + g_ids
    ids_arr = np.array(ids_list, dtype=np.int32)
    S = len(ids_list)
    gen_start = len(p_ids) - 1
    n_pos = S - 1 - gen_start

    # Map character loop boundaries to token offset inside generated range [0..n_pos)
    t_pos1 = len(tok.encode(vr["raw_response"][:cpos1], add_special_tokens=False)) if cpos1 >= 0 else -1
    t_pos2 = len(tok.encode(vr["raw_response"][:cpos2], add_special_tokens=False)) if cpos2 >= 0 else -1
    t_pos3 = len(tok.encode(vr["raw_response"][:cpos3], add_special_tokens=False)) if cpos3 >= 0 else -1

    print(f"\n==================== {tid} (L={item['level']}) ====================", flush=True)
    print(f"Prompt tok={len(p_ids)}, Gen prefix tok={len(g_ids)}, Total S={S}, n_pos={n_pos} | loop token offsets: pos1={t_pos1}, pos2={t_pos2}, pos3={t_pos3}", flush=True)

    # 1. FP score
    mm_fp, td_fp, dt_fp, m_fp = run_score(ids_list, ["-m", FP_MODEL, "--engram-dir", HF_DIR, "--zchain", "off", "--posttrain-cal", "off"], f"fp:{tid}")
    try:
        fp = extract_fp_ref(mm_fp, gen_start, S)
    finally:
        del mm_fp
        shutil.rmtree(td_fp, ignore_errors=True)
    fp_match_gen = float(np.mean(fp["top1"] == ids_arr[gen_start + 1 : S]))
    print(f"  [fp] time={dt_fp:.1f}s | sum_p_te={fp['p_te'].sum():.4f} | mean_margin={fp['margin_te'].mean():.3f} | match_v3_gen={100*fp_match_gen:.2f}%", flush=True)

    arm_res = {}
    for aname, args in ARMS:
        mm, td, dt, m_lines = run_score(ids_list, args, f"{aname}:{tid}")
        try:
            st = eval_student_against_fp(mm, gen_start, S, ids_arr, fp)
        finally:
            del mm
            shutil.rmtree(td, ignore_errors=True)
        arm_res[aname] = st
        ratio = st["p_te"].sum() / max(fp["p_te"].sum(), 1e-9)
        print(
            f"  [{aname:7s}] time={dt:.1f}s | sum_p_te={st['p_te'].sum():.4f} (ratio={ratio:.3f}x) | "
            f"kl={st['kl'].mean():.4f} | same_fp={100*st['same_fp'].mean():.2f}% | "
            f"match_gen={100*st['match_gen'].mean():.2f}% | mean_margin={st['margin_te'].mean():.3f} (gap={(st['margin_te']-fp['margin_te']).mean():+.3f})",
            flush=True,
        )
        if aname in ("old_v2", "v3_cal4"):
            print("    mounts:", " | ".join(m_lines), flush=True)

    # Top-10 highest p_FP(</think>) positions across this prefix + loop boundaries
    top_idx = np.argsort(-fp["p_te"])[:10]
    print("\n  --- Top-10 FP </think> probability sites ---", flush=True)
    top_sites = []
    for pos in top_idx:
        p_fp_val = float(fp["p_te"][pos])
        abs_tok = gen_start + int(pos)
        ctx_txt = tok.decode(ids_list[max(len(p_ids), abs_tok - 20) : abs_tok + 1], skip_special_tokens=False)
        fp_t1 = tok.decode([int(fp["top1"][pos])])
        v3c_t1 = tok.decode([int(arm_res["v3_cal4"]["top1"][pos])])
        site_info = {
            "gen_pos": int(pos),
            "p_fp": round(p_fp_val, 5),
            "p_bare": round(float(arm_res["bare"]["p_te"][pos]), 5),
            "p_old_v2": round(float(arm_res["old_v2"]["p_te"][pos]), 5),
            "p_v3": round(float(arm_res["v3"]["p_te"][pos]), 5),
            "p_v3_cal4": round(float(arm_res["v3_cal4"]["p_te"][pos]), 5),
            "m_fp": round(float(fp["margin_te"][pos]), 2),
            "m_v3c": round(float(arm_res["v3_cal4"]["margin_te"][pos]), 2),
            "fp_top1": fp_t1,
            "v3c_top1": v3c_t1,
            "ctx": ctx_txt[-75:],
        }
        top_sites.append(site_info)
        print(
            f"    pos={pos:4d} | p_FP={p_fp_val:.4f} | bare={site_info['p_bare']:.4f} old_v2={site_info['p_old_v2']:.4f} "
            f"v3={site_info['p_v3']:.4f} v3_cal4={site_info['p_v3_cal4']:.4f} | margin FP={site_info['m_fp']:+.2f} v3c={site_info['m_v3c']:+.2f} "
            f"| top1 FP={fp_t1!r} v3c={v3c_t1!r} | tail={ctx_txt[-60:]!r}",
            flush=True,
        )

    # Pre-loop vs inside-loop Sum p(</think>) breakdown if t_pos1 > 0
    if t_pos1 > 0 and t_pos2 > t_pos1:
        print("\n  --- Pre-loop vs Cycle-1 vs Cycle-2 </think> prob & margin ---", flush=True)
        segs = [("pre_loop", 0, t_pos1), ("cycle_1", t_pos1, min(t_pos2, n_pos))]
        if t_pos2 < n_pos:
            segs.append(("cycle_2+", t_pos2, min(t_pos3 if t_pos3 > t_pos2 else n_pos, n_pos)))
        for sname, a, b in segs:
            if b <= a: continue
            line = f"    [{sname:8s} {a:4d}..{b:4d} ({b-a:4d} tok)] FP_sum={fp['p_te'][a:b].sum():.4f}"
            for aname in ("bare", "old_v2", "v3", "v3_cal4"):
                st = arm_res[aname]
                line += f" | {aname}={st['p_te'][a:b].sum():.4f}(KL={st['kl'][a:b].mean():.3f})"
            print(line, flush=True)

    # Position buckets (H3 long-context GDN/quantization drift test)
    print("\n  --- Position buckets (gen_pos slices) ---", flush=True)
    buckets = [(0, 512), (512, 1024), (1024, 2048), (2048, n_pos)]
    b_rep = {}
    for lo, hi in buckets:
        hi_c = min(hi, n_pos)
        if lo >= hi_c: continue
        row_b = {}
        line = f"    [{lo:4d}..{hi_c:4d} ({hi_c-lo:4d}t)] FP_sum_te={fp['p_te'][lo:hi_c].sum():.3f} m={fp['margin_te'][lo:hi_c].mean():+.2f}"
        for aname in ("bare", "old_v2", "v3", "v3_cal4"):
            st = arm_res[aname]
            kl_m = float(st["kl"][lo:hi_c].mean())
            sm_m = float(100.0 * st["same_fp"][lo:hi_c].mean())
            mg_gap = float((st["margin_te"][lo:hi_c] - fp["margin_te"][lo:hi_c]).mean())
            te_s = float(st["p_te"][lo:hi_c].sum())
            row_b[aname] = {"kl": round(kl_m, 4), "same_pct": round(sm_m, 2), "margin_gap": round(mg_gap, 3), "sum_p_te": round(te_s, 4)}
            line += f" | {aname}: KL={kl_m:.3f} same={sm_m:.1f}% mgap={mg_gap:+.2f}"
        print(line, flush=True)
        b_rep[f"{lo}_{hi_c}"] = row_b

    report[tid] = {
        "n_pos": n_pos,
        "loop_tok": {"pos1": t_pos1, "pos2": t_pos2, "pos3": t_pos3},
        "fp_sum_p_te": round(float(fp["p_te"].sum()), 5),
        "arms": {
            aname: {
                "sum_p_te": round(float(arm_res[aname]["p_te"].sum()), 5),
                "ratio_vs_fp": round(float(arm_res[aname]["p_te"].sum() / max(fp["p_te"].sum(), 1e-9)), 4),
                "mean_kl": round(float(arm_res[aname]["kl"].mean()), 5),
                "same_fp_pct": round(float(100.0 * arm_res[aname]["same_fp"].mean()), 2),
                "match_gen_pct": round(float(100.0 * arm_res[aname]["match_gen"].mean()), 2),
                "mean_margin_gap": round(float((arm_res[aname]["margin_te"] - fp["margin_te"]).mean()), 3),
            }
            for aname in ("bare", "old_v2", "v3", "v3_cal4")
        },
        "top_sites": top_sites,
        "buckets": b_rep,
    }

with open("/home/fodelf/qwen4_eval/stageB_v3/forensic_score_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\nFORENSIC_SCORE_DONE", flush=True)
