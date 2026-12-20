#!/usr/bin/env python3
"""Guarded incremental training, Gate 1 (0s train-log), Gate 2 (FP4 + universal + probe), and :8001 atomic restore."""
import argparse
import json
import os
import pathlib
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from corpus_guard import validate_run  # noqa: E402
from time_guard import BudgetExceeded, BudgetGuard  # noqa: E402

ROOT = pathlib.Path("/home/fodelf/ds4-main")
GG = "gguf/v41/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative.gguf"
ZC = "gguf/v41/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine"
R215_DIAG = ROOT / "gguf/go-onebit/evo/vloop/r215-exit-ctrl/diag"
R216 = ROOT / "gguf/go-onebit/evo/vloop/r216-backbone-restore"
AM = str(ROOT / "build/quant/bench/anchor_metrics")
PY = "/home/fodelf/v41env/bin/python"

SIMP_IDS = (26684, 44785, 35608, 34593, 32744, 4959, 9438, 27296, 6573, 40880, 4654)
FENCE_IDS = (9854, 28986, 20759, 35739, 106931, 84154, 5230, 29617)
ID_THINK_END = 128822


def parse_gate1_metrics(log_text: str) -> dict:
    m_tr0 = re.search(r"第 0 步\(起点 = init 的 ③\):.*?训练前 \d+ 题\s+([0-9.]+)", log_text)
    m_tr1 = re.search(r"轮 \d+ 末.*?训练前 \d+ 题\s+([0-9.]+)\(", log_text)
    m_ev0 = re.search(r"第 0 步泛化留出.*?:\s*([0-9.]+)", log_text)
    m_ev1 = re.search(r"轮 \d+ 末泛化留出\s+([0-9.]+)\(", log_text)
    m_dc0 = re.search(r"第 0 步决策位.*?KL\s+([0-9.]+)", log_text)
    m_dc1 = re.search(r"轮 \d+ 决策位.*?KL\s+([0-9.]+)", log_text)
    assert all((m_tr0, m_tr1, m_ev0, m_ev1, m_dc0, m_dc1)), "Incomplete training metrics in train log"
    return {
        "train_kl_e0": float(m_tr0.group(1)),
        "train_kl_e1": float(m_tr1.group(1)),
        "eval_kl_e0": float(m_ev0.group(1)),
        "eval_kl_e1": float(m_ev1.group(1)),
        "dec_kl_e0": float(m_dc0.group(1)),
        "dec_kl_e1": float(m_dc1.group(1)),
    }


def parse_train_step_losses(train_log_text: str) -> dict:
    losses = [float(m.group(1)) for m in re.finditer(r"\bstep\s+\d+\s+ep\s+\d+\s+loss\s+([0-9.]+)", train_log_text)]
    if not losses:
        return {"num_steps": 0, "max_step_loss": None, "p90_step_loss": None}
    s = sorted(losses)
    return {
        "num_steps": len(losses),
        "max_step_loss": max(losses),
        "p90_step_loss": s[int(0.9 * (len(s) - 1))],
    }


def check_gate1(m: dict, max_step_loss=None, max_init_train_kl=None):
    fails = []
    if not (m["train_kl_e1"] < m["train_kl_e0"]):
        fails.append(f"train_kl did not decrease ({m['train_kl_e0']:.4f} -> {m['train_kl_e1']:.4f})")
    if m["eval_kl_e1"] > m["eval_kl_e0"] * 1.03:
        fails.append(f"eval_kl drifted >3% ({m['eval_kl_e0']:.4f} -> {m['eval_kl_e1']:.4f})")
    dec_lim = (m["dec_kl_e0"] + 0.012) if m["dec_kl_e0"] < 0.08 else (m["dec_kl_e0"] * 1.03)
    if m["dec_kl_e1"] > dec_lim:
        fails.append(f"dec_kl drifted ({m['dec_kl_e0']:.4f} -> {m['dec_kl_e1']:.4f} > {dec_lim:.4f})")
    if max_step_loss is not None and max_step_loss > 0.40:
        fails.append(f"step loss explosion ({max_step_loss:.4f} > 0.40; mismatched/spliced teacher)")
    if max_init_train_kl is not None and m["train_kl_e0"] > max_init_train_kl:
        fails.append(f"step-0 train_kl too high ({m['train_kl_e0']:.4f} > {max_init_train_kl:.4f}; prompt/teacher mismatch)")
    return len(fails) == 0, fails


def _read_etgd(path: pathlib.Path):
    raw = path.read_bytes()
    _, k, s, _ = struct.unpack_from("<4I", raw, 0)
    fmt = f"<Iiff{k}i{k}f"
    sz = struct.calcsize(fmt)
    rows = []
    for i in range(s):
        vals = struct.unpack_from(fmt, raw, 16 + i * sz)
        rows.append(dict(zip(vals[4 : 4 + k], vals[4 + k :])))
    return rows


def extract_probe_metrics(pel_etgd: pathlib.Path, pf_etgd: pathlib.Path, pf_ids_p: pathlib.Path) -> dict:
    p = _read_etgd(pel_etgd)
    pf = _read_etgd(pf_etgd)
    pf_ids = [int(x) for x in pf_ids_p.read_text(encoding="utf-8").split()]
    te_pf = pf_ids.index(ID_THINK_END)
    post_fn_pos = next(i for i in range(te_pf, len(pf_ids) - 1) if pf_ids[i + 1] in FENCE_IDS[:4])
    return {
        "pel_simpl": round(sum(p[15044].get(k, 0.0) for k in SIMP_IDS), 6),
        "pel_fence": round(sum(p[17069].get(k, 0.0) for k in FENCE_IDS), 6),
        "pel_te": round(p[17069].get(ID_THINK_END, 0.0), 6),
        "pf_code_close": round(pf[te_pf - 1].get(ID_THINK_END, 0.0), 6),
        "pf_post_fn": round(sum(pf[post_fn_pos].get(k, 0.0) for k in FENCE_IDS), 6),
    }


def check_gate2(cur: dict, base: dict, min_pf_close: float = 0.0, aesthetic_base=None, min_think_gain: float = 0.0):
    fails = []
    if cur["bytes"] >= 500_000_000:
        fails.append(f"bytes={cur['bytes']} >= 500M")
    if cur.get("exit_ctrl"):
        fails.append("exit_ctrl.bin present")
    if cur["code_judge_smin"] < base["code_judge_smin"] - 0.0020:
        fails.append(f"code_judge={cur['code_judge_smin']:.4f} < {base['code_judge_smin'] - 0.0020:.4f}")
    if cur["official_pel1_smin"] < base["official_pel1_smin"] - 0.0010:
        fails.append(f"official_pel1={cur['official_pel1_smin']:.4f} < {base['official_pel1_smin'] - 0.0010:.4f}")
    if cur["coord_smin"] < base["coord_smin"] - 0.0025:
        fails.append(f"coord={cur['coord_smin']:.4f} < {base['coord_smin'] - 0.0025:.4f}")
    if cur["pel_fence"] > max(0.05, base["pel_fence"] + 0.015):
        fails.append(f"pel_fence={cur['pel_fence']:.4f} > limit")
    simpl_tol = 0.025 if base["pel_simpl"] > 0.5 else 0.010
    if cur["pel_simpl"] > max(0.02, base["pel_simpl"] + simpl_tol):
        fails.append(f"pel_simpl={cur['pel_simpl']:.4f} > limit")
    if cur["pel_te"] < min(0.55, base["pel_te"] - 0.05):
        fails.append(f"pel_te={cur['pel_te']:.4f} < limit")
    if cur["pf_code_close"] < min(0.88, base["pf_code_close"] - 0.03):
        fails.append(f"pf_code_close={cur['pf_code_close']:.4f} < limit")
    if min_pf_close > 0.0 and cur["pf_code_close"] < min_pf_close:
        fails.append(f"pf_code_close={cur['pf_code_close']:.4f} < target {min_pf_close:.4f}")
    if "pf_post_fn" in cur and "pf_post_fn" in base and cur["pf_post_fn"] < base["pf_post_fn"] - 0.012:
        fails.append(f"pf_post_fn={cur['pf_post_fn']:.4f} < {base['pf_post_fn'] - 0.012:.4f}")
    if aesthetic_base is not None:
        req_think = aesthetic_base["think_off1_b2_smin"] + min_think_gain
        if cur.get("think_off1_b2_smin", -1.0) < req_think:
            fails.append(f"think_off1_b2={cur.get('think_off1_b2_smin', -1.0):.4f} < {req_think:.4f}")
        req_gfx = aesthetic_base["graphics_judge_smin"] - 0.0015
        if cur.get("graphics_judge_smin", -1.0) < req_gfx:
            fails.append(f"graphics_judge={cur.get('graphics_judge_smin', -1.0):.4f} < {req_gfx:.4f}")
    return len(fails) == 0, fails


def _gpu_procs_alive() -> list[str]:
    alive = []
    for proc in ("ds4-server", "ds4"):
        r = subprocess.run(["pgrep", "-x", proc], capture_output=True)
        if r.returncode == 0:
            alive.append(proc)
    return alive


def _wait_gpu_procs_exit(timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        if not _gpu_procs_alive():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def _stop_gpu_procs():
    for proc in ("ds4-server", "ds4"):
        subprocess.run(["pkill", "-x", proc], check=False)
    if _wait_gpu_procs_exit(10.0):
        return
    for proc in ("ds4-server", "ds4"):
        subprocess.run(["pkill", "-9", "-x", proc], check=False)
    if _wait_gpu_procs_exit(5.0):
        return
    raise RuntimeError(f"ds4-server or ds4 did not exit after SIGKILL: {_gpu_procs_alive()}")


def _linux_mem_available_mb(meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo")) -> int | None:
    if not meminfo_path.is_file():
        return None
    for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"MemAvailable:\s+(\d+)\s+kB", line)
        if m:
            return int(m.group(1)) // 1024
    return None


def _top_rss_summary(limit: int = 8) -> str:
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid,ppid,rss,comm", "--sort=-rss"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()][: limit + 1]
        return "; ".join(lines)
    except Exception as exc:
        return f"ps unavailable ({exc})"


def _link_sidecars(ckpt_dir: pathlib.Path, golden_fp4: pathlib.Path):
    (ckpt_dir / "exit_ctrl.bin").unlink(missing_ok=True)
    for fixed in ("head_fp4.bin", "base.fnv"):
        dst = ckpt_dir / fixed
        if not dst.exists():
            os.link(golden_fp4 / fixed, dst)
    for lyr in range(10, 30):
        nm = f"vqpatch_L{lyr:02d}.bin"
        dst = ckpt_dir / nm
        if not dst.exists():
            os.link(golden_fp4 / nm, dst)


def _score_probes(guard: BudgetGuard, cand_rel: str, ed: pathlib.Path, tag: str) -> dict:
    ed.mkdir(parents=True, exist_ok=True)
    pel_split = json.loads((R215_DIAG / "meta.json").read_text())["pel_split"]
    pel_etgd = ed / f"pel_{tag}.etgd"
    pf_etgd = ed / f"pf_{tag}.etgd"
    guard.run_cmd(
        f"probe_pel_{tag}",
        ["./ds4", "-m", GG, "--cuda", "--mem-budget-mb", "40000", "--weight-cache-mb", "88000",
         "--zchain", ZC, "--posttrain", cand_rel, "--score-ids", str(R215_DIAG / "pel.ids"),
         "--score-topk", "20", str(pel_etgd), "--score-no-logits", "--score-split", str(pel_split), "--v41-chunk", "512"],
        stage_max_s=105, min_reserve_s=20, cwd=ROOT, log_path=ed / f"sc_pel_{tag}.log",
    )
    guard.run_cmd(
        f"probe_pf_{tag}",
        ["./ds4", "-m", GG, "--cuda", "--mem-budget-mb", "40000", "--weight-cache-mb", "88000",
         "--zchain", ZC, "--posttrain", cand_rel, "--score-ids", str(R215_DIAG / "pf_held.ids"),
         "--score-topk", "20", str(pf_etgd), "--score-no-logits", "--v41-chunk", "512"],
        stage_max_s=65, min_reserve_s=15, cwd=ROOT, log_path=ed / f"sc_pf_{tag}.log",
    )
    return extract_probe_metrics(pel_etgd, pf_etgd, R215_DIAG / "pf_held.ids")


AESTHETIC_ANCHORS = [
    ("think_off1_b2", ROOT / "gguf/v41judge/ids_pelican_think_off1_b2_n10326.txt", 10326,
     ROOT / "gguf/v41judge/teacher_pelican_think_off1_b2_n10326_DeepSeek-V4.1-Flash-1017.bin", 110),
    ("graphics_judge", ROOT / "gguf/v41judge/ids_graphics_judge_n15360.txt", 15360,
     ROOT / "gguf/v41judge/teacher_graphics_judge_n15360_DeepSeek-V4.1-Flash-1017.bin", 120),
]


def _score_anchor_pair(guard: BudgetGuard, cand_rel: str, ed: pathlib.Path, tag: str, sname: str, ids_p: pathlib.Path, ntok: int, ref_p: pathlib.Path, stage_max_s: int = 120):
    """Score one token-id subset against its FP reference logits and return (smin, am_text)."""
    ed.mkdir(parents=True, exist_ok=True)
    idsn = ed / f"{sname}_n{ntok}.ids"
    idsn.write_text("\n".join(ids_p.read_text().splitlines()[:ntok]) + "\n", encoding="utf-8")
    stu = ed / f"stu_{sname}.bin"
    rows = ed / f"{sname}_{tag}.rows"
    try:
        guard.run_cmd(
            f"score_{sname}_{tag}",
            ["./ds4", "-m", GG, "--cuda", "--mem-budget-mb", "40000", "--weight-cache-mb", "88000",
             "--zchain", ZC, "--posttrain", cand_rel, "--score-ids", str(idsn), "--score-out", str(stu)],
            stage_max_s=stage_max_s, min_reserve_s=15, cwd=ROOT, log_path=ed / f"ds4_{sname}.log",
        )
        am_out = ed / f"{sname}_{tag}.am.txt"
        guard.run_cmd(
            f"am_{sname}_{tag}",
            [AM, "--ref-raw", str(ref_p), "--ids", str(idsn), "--student", str(stu), "--row-out", str(rows)],
            stage_max_s=90, min_reserve_s=15, cwd=ROOT, log_path=am_out,
        )
        am_txt = am_out.read_text(encoding="utf-8")
    finally:
        stu.unlink(missing_ok=True)
    return float(re.search(r"Σmin\s*=\s*([0-9.]+)", am_txt).group(1)), am_txt


def _score_aesthetic_anchors(guard: BudgetGuard, cand_rel: str, ed: pathlib.Path, tag: str) -> dict:
    """Evaluate held-out <think> aesthetic design and graphics-judge Σmin anchors."""
    out = {}
    for sname, ids_p, ntok, ref_p, smax in AESTHETIC_ANCHORS:
        smin, _ = _score_anchor_pair(guard, cand_rel, ed, tag, sname, ids_p, ntok, ref_p, stage_max_s=smax)
        out[f"{sname}_smin"] = smin
    return out


def _score_gate2(guard: BudgetGuard, cand_dir: pathlib.Path, golden_dir: pathlib.Path, ed: pathlib.Path, tag: str, base: dict, min_pf_close: float = 0.0, aesthetic_base=None, min_think_gain: float = 0.0):
    ed.mkdir(parents=True, exist_ok=True)
    assert not (cand_dir / "exit_ctrl.bin").exists()
    tot_b = sum(f.stat().st_size for f in cand_dir.iterdir() if f.is_file())
    cand_rel = str(cand_dir.relative_to(ROOT))
    cj_smin, _ = _score_anchor_pair(
        guard, cand_rel, ed, tag, "code_judge",
        ROOT / "gguf/go-onebit/code/judge.ids", 15360,
        ROOT / "gguf/v41judge/teacher_code_judge_n15360_DeepSeek-V4.1-Flash-1017.bin", 120,
    )
    pel_smin, _ = _score_anchor_pair(
        guard, cand_rel, ed, tag, "official_pel1",
        ROOT / "gguf/go-onebit/code/pelican/official_pel1.ids", 17803,
        ROOT / "gguf/v41judge/teacher_pelican_official_pel1_n17803_DeepSeek-V4.1-Flash-1017.bin", 120,
    )

    _, reg_txt = guard.run_cmd(
        f"regions_{tag}",
        [PY, str(R216 / "pelican_region_breakdown.py"), str(ed / f"official_pel1_{tag}.rows")],
        stage_max_s=20, cwd=ROOT,
    )
    probes = _score_probes(guard, cand_rel, ed, tag)
    coord_smin = float(re.search(r"\[coord\s*\].*?Σmin:\s*([0-9.]+)", reg_txt).group(1))
    extra = _score_aesthetic_anchors(guard, cand_rel, ed, tag) if aesthetic_base is not None else {}

    cur = {
        "cand": cand_rel, "bytes": tot_b, "exit_ctrl": False,
        "code_judge_smin": cj_smin, "official_pel1_smin": pel_smin, "coord_smin": coord_smin, **probes, **extra,
    }
    ok, fails = check_gate2(cur, base, min_pf_close=min_pf_close, aesthetic_base=aesthetic_base, min_think_gain=min_think_gain)
    cur["passed"], cur["fails"] = ok, fails
    print(f"[GATE2 {tag}] passed={ok} metrics={json.dumps(cur)}", flush=True)
    return cur


def restore_8001(serve_cand: pathlib.Path) -> None:
    _stop_gpu_procs()
    avail_mb = _linux_mem_available_mb()
    if avail_mb is not None and avail_mb < 100000:
        raise RuntimeError(
            f"MemAvailable {avail_mb} MB < 100000 MB before starting :8001; top RSS: {_top_rss_summary()}"
        )
    cmd = [
        "./build/bin/young-server", "--cuda", "-m", str(ROOT / GG), "--zchain", str(ROOT / ZC),
        "--mem-budget-mb", "110000", "--host", "127.0.0.1", "--port", "8001",
        "--trace", str(ROOT / "gguf/v41/night/trace/serve_20261202_232725.txt"),
        "--asr", str(ROOT / "gguf/asr/moonshine-tiny-zh"),
        "--posttrain", str(serve_cand.relative_to(ROOT)),
    ]
    log_path = ROOT / "server_8001.log"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
    for _ in range(90):
        rc = proc.poll()
        if rc is not None:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]) if log_path.is_file() else ""
            raise RuntimeError(f"ds4-server exited early with rc={rc} while starting {serve_cand}:\n{tail}")
        r = subprocess.run(["curl", "-sf", "-m", "2", "http://127.0.0.1:8001/metrics"], capture_output=True, text=True)
        if r.returncode == 0 and '"state":"idle"' in r.stdout:
            print(f"[RESTORE_8001] idle on {serve_cand.relative_to(ROOT)}", flush=True)
            return
        time.sleep(2)
    raise RuntimeError(f":8001 did not reach idle within 180s ({serve_cand})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--golden-dir", required=True)
    ap.add_argument("--build-ptf-cmd", default=None)
    ap.add_argument("--resume-gate2", action="store_true",
                    help="Skip build_ptf/ptrain and re-verify Gate 0+1 then run pack+Gate 2 on existing out/ckpt_e01")
    ap.add_argument("--max-total-s", type=float, default=540.0)
    ap.add_argument("--min-pf-close", type=float, default=0.0)
    ap.add_argument("--parent-cand", default=None)
    ap.add_argument("--check-aesthetic-gates", action="store_true")
    ap.add_argument("--min-think-gain", type=float, default=0.0010)
    a = ap.parse_args()

    rd = pathlib.Path(a.run_dir).resolve()
    gd = pathlib.Path(a.golden_dir).resolve()
    golden_fp4 = gd / "cand_fp4"
    golden_ckpt = gd / "ckpt_f32"
    base_p = gd / "baseline_metrics.json"
    parent_cand = (
        (ROOT / a.parent_cand).resolve()
        if a.parent_cand and not pathlib.Path(a.parent_cand).is_absolute()
        else (pathlib.Path(a.parent_cand).resolve() if a.parent_cand else golden_fp4)
    )
    serve_cand = parent_cand
    guard = BudgetGuard(a.max_total_s, rd / "eval/timing_report.json")
    report = {"run_dir": str(rd), "golden_dir": str(gd), "promoted": False, "serve_cand": str(serve_cand)}

    try:
        report["gate0"] = validate_run(rd, gd, require_ptf=(a.resume_gate2 or a.build_ptf_cmd is None))
        _stop_gpu_procs()

        base = json.loads(base_p.read_text(encoding="utf-8"))
        if "pel_fence" not in base:
            probes = _score_probes(guard, str(golden_fp4.relative_to(ROOT)), gd / "probe_cache", "golden")
            base.update(probes)
            base_p.write_text(json.dumps(base, indent=2), encoding="utf-8")
        report["baseline"] = base

        aesthetic_base = None
        if a.check_aesthetic_gates:
            ab_p = parent_cand.parent / "eval/aesthetic_baseline.json"
            if ab_p.is_file():
                aesthetic_base = json.loads(ab_p.read_text(encoding="utf-8"))
            else:
                aesthetic_base = _score_aesthetic_anchors(
                    guard, str(parent_cand.relative_to(ROOT)), parent_cand.parent / "eval/aesthetic_base", "pbase",
                )
                ab_p.parent.mkdir(parents=True, exist_ok=True)
                ab_p.write_text(json.dumps(aesthetic_base, indent=2), encoding="utf-8")
            report["aesthetic_baseline"] = aesthetic_base

        out_dir = rd / "out"
        train_log = rd / "train.log"
        if not a.resume_gate2:
            if a.build_ptf_cmd:
                guard.run_cmd("build_ptf", shlex.split(a.build_ptf_cmd), stage_max_s=120, min_reserve_s=600, cwd=ROOT)
                validate_run(rd, gd, require_ptf=True)

            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            guard.run_cmd(
                "ptrain",
                ["./ds4", "--cuda", "-m", GG, "--zchain", ZC, "--mem-budget-mb", "110000", "--no-dspark",
                 "--ptrain", str((rd / "data/train.cfg").relative_to(ROOT))],
                stage_max_s=780, min_reserve_s=320, cwd=ROOT, log_path=train_log,
            )
        else:
            assert train_log.is_file() and (out_dir / "ckpt_e01").is_dir(), (
                f"--resume-gate2 requires existing {train_log} and {out_dir / 'ckpt_e01'}"
            )

        g1_m = parse_gate1_metrics(train_log.read_text(encoding="utf-8", errors="replace"))
        out_tlog = out_dir / "train.log"
        step_stats = (
            parse_train_step_losses(out_tlog.read_text(encoding="utf-8", errors="replace"))
            if out_tlog.is_file()
            else {"num_steps": 0, "max_step_loss": None, "p90_step_loss": None}
        )
        manifest_d = json.loads((rd / "data/manifest.json").read_text(encoding="utf-8"))
        max_init_kl = 0.17 if manifest_d.get("parent_ckpt") else None
        g1_ok, g1_fails = check_gate1(
            g1_m, max_step_loss=step_stats["max_step_loss"], max_init_train_kl=max_init_kl
        )
        report["gate1"] = {"passed": g1_ok, "fails": g1_fails, **g1_m, **step_stats}
        print(f"[GATE1] passed={g1_ok} {json.dumps(report['gate1'])}", flush=True)
        if not g1_ok:
            report["failed_gate"] = "gate1"
            return 2

        ckpt_e1 = out_dir / "ckpt_e01"
        _link_sidecars(ckpt_e1, golden_fp4)
        cand1 = rd / "cand_fp4"
        cand1_ready = (
            a.resume_gate2
            and len(list(cand1.glob("amp_L*.bin"))) == 40
            and (cand1 / "head_fp4.bin").is_file()
            and (cand1 / "base.fnv").is_file()
            and len(list(cand1.glob("vqpatch_L*.bin"))) == 20
            and not (cand1 / "exit_ctrl.bin").exists()
            and (cand1 / "amp_L39.bin").stat().st_mtime >= (ckpt_e1 / "amp_L39.bin").stat().st_mtime
        )
        if not cand1_ready:
            if cand1.exists():
                shutil.rmtree(cand1)
            guard.run_cmd(
                "pack_fp4",
                [PY, str(R216 / "pack_amp_fp4_2stage.py"), str(ckpt_e1.relative_to(ROOT)), str(cand1.relative_to(ROOT)), "--k2-res", "256"],
                stage_max_s=180, min_reserve_s=380, cwd=ROOT,
            )
        g2_raw = _score_gate2(
            guard, cand1, gd, rd / "eval/raw", "raw", base, a.min_pf_close,
            aesthetic_base=aesthetic_base, min_think_gain=a.min_think_gain,
        )
        report["gate2_raw"] = g2_raw
        if g2_raw["passed"]:
            serve_cand = cand1
            report["promoted"] = True
            report["serve_cand"] = str(serve_cand.relative_to(ROOT))
            return 0

        min_b50_s = 800 if aesthetic_base is not None else 540
        if guard.remaining() >= min_b50_s:
            blend_dir = rd / "out_b50"
            if blend_dir.exists():
                shutil.rmtree(blend_dir)
            manifest_d = json.loads((rd / "data/manifest.json").read_text(encoding="utf-8"))
            blend_base = pathlib.Path(manifest_d["parent_ckpt"]) if manifest_d.get("parent_ckpt") else golden_ckpt
            guard.run_cmd(
                "blend_b50",
                [PY, str(R216 / "blend_r216_f32.py"), str(ckpt_e1.relative_to(ROOT)), os.path.relpath(str(blend_base), str(ROOT)),
                 str(blend_dir.relative_to(ROOT)), "--alpha", "0.50", "--k", "128"],
                stage_max_s=180, min_reserve_s=480, cwd=ROOT,
            )
            _link_sidecars(blend_dir, golden_fp4)
            cand_b = rd / "cand_b50_fp4"
            if cand_b.exists():
                shutil.rmtree(cand_b)
            guard.run_cmd(
                "pack_b50_fp4",
                [PY, str(R216 / "pack_amp_fp4_2stage.py"), str(blend_dir.relative_to(ROOT)), str(cand_b.relative_to(ROOT)), "--k2-res", "256"],
                stage_max_s=180, min_reserve_s=380, cwd=ROOT,
            )
            g2_b = _score_gate2(
                guard, cand_b, gd, rd / "eval/b50", "b50", base, a.min_pf_close,
                aesthetic_base=aesthetic_base, min_think_gain=a.min_think_gain,
            )
            report["gate2_b50"] = g2_b
            if g2_b["passed"]:
                serve_cand = cand_b
                report["promoted"] = True
                report["serve_cand"] = str(serve_cand.relative_to(ROOT))
                return 0

        report["failed_gate"] = "gate2"
        return 2
    except BudgetExceeded as exc:
        report["failed_gate"] = f"budget:{exc}"
        print(f"[BUDGET_ABORT] {exc}", flush=True)
        return 124
    finally:
        (rd / "eval").mkdir(parents=True, exist_ok=True)
        (rd / "eval/gate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        guard.save_report()
        restore_8001(serve_cand)


if __name__ == "__main__":
    sys.exit(main())
