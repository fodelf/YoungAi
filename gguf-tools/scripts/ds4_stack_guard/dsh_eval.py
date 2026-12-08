#!/usr/bin/env python3
"""Single-prompt bounded dsh runner with live Spark trace stall/fence watchdog and scorecard output."""
import argparse
import inspect
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

REPO = pathlib.Path("/Users/fodelf/git/ds4-main")
PELICAN_PROMPT = "创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画"
TRACE_PATH = "/home/fodelf/ds4-main/gguf/v41/night/trace/serve_20261202_232725.txt"
CURRENT_TRACE = "/home/fodelf/ds4-main/gguf/v41/night/trace/current"
AUDIT_SCRIPT = pathlib.Path("/Users/fodelf/.gemini/antigravity/brain/961a8211-1f4f-4cb9-828f-ed63a1e8461e/r218_verify/audit_r218_chrome.py")

_REMOTE_RESOLVE_TRACE = f"""
def _resolve_trace_path():
    cur, fb = {CURRENT_TRACE!r}, {TRACE_PATH!r}
    if os.path.islink(cur) and os.path.exists(cur):
        return cur
    if os.path.isfile(cur) and os.path.getsize(cur) < 512:
        cand = open(cur, encoding='utf-8', errors='replace').read().strip()
        if cand.startswith('/') and os.path.exists(cand):
            return cand
        return fb
    return cur if os.path.exists(cur) else fb
"""


def parse_active_generated(trace_text: str, start_req: int) -> list[dict]:
    """Parse active request blocks from live `--- generated text ---` streams."""
    heads = list(re.finditer(r"^===== request (\d+)\b[^\n]*=====$", trace_text, re.M))
    rows = []
    for i, h in enumerate(heads):
        n = int(h.group(1))
        if n < start_req:
            continue
        end_idx = heads[i + 1].start() if i + 1 < len(heads) else len(trace_text)
        body = trace_text[h.end():end_idx]
        if f"===== end request {n} =====" in body:
            continue
        m_gen = re.search(r"(?:^|\n)--- generated text ---\n(.*)$", body, re.S)
        gen = m_gen.group(1) if m_gen else ""
        gen = gen.split("\n--- parsed message ---", 1)[0]
        gen = re.sub(r"^(?:\n*--- trace: [^\n]* ---\n*)+", "", gen)
        in_think = "</think>" not in gen
        if in_think:
            th, body_txt = gen, ""
        else:
            th, body_txt = gen.split("</think>", 1)
        fences = th.count("```")
        fenced_chars = sum(len(m.group(0)) for m in re.finditer(r"```.*?```", th, re.S))
        if fences % 2 == 1:
            fenced_chars += len(th) - th.rfind("```")
        hmm = len(re.findall(r"\bHmm\b", th))
        seg = th if in_think else body_txt
        seen, rep = set(), 0
        for k in range(0, max(0, len(seg) - 200), 50):
            s = seg[k:k + 200]
            if s in seen:
                rep += 1
            seen.add(s)
        rows.append({
            "req": n,
            "in_think": in_think,
            "th_len": len(th),
            "gen_len": len(gen),
            "fences": fences,
            "fenced_chars": fenced_chars,
            "hmm": hmm,
            "rep": rep,
        })
    return rows


def _resolve_remote_trace(spark_host: str) -> str:
    """Resolve live trace file path on Spark (`trace/current` pointer or symlink -> fallback)."""
    py = "\n".join(["import os", _REMOTE_RESOLVE_TRACE, "print(_resolve_trace_path())"])
    r = subprocess.run(["ssh", spark_host, "python3", "-"], input=py, capture_output=True, text=True, check=True, timeout=15)
    return r.stdout.strip().splitlines()[-1]


def _spark_trace_check(spark_host: str, start_req: int) -> list[dict]:
    """Read live Spark trace via SSH using `parse_active_generated` as single source of truth."""
    py = "\n".join([
        "import os, re",
        inspect.getsource(parse_active_generated),
        _REMOTE_RESOLVE_TRACE,
        "p = _resolve_trace_path()",
        "txt = open(p, encoding='utf-8', errors='replace').read() if os.path.exists(p) else ''",
        f"for row in parse_active_generated(txt, {start_req}):",
        "    print(f\"ACTIVE {row['req']} {1 if row['in_think'] else 0} {row['th_len']} {row['gen_len']} {row['fences']} {row['fenced_chars']} {row['hmm']} {row['rep']}\")",
    ])
    try:
        r = subprocess.run(["ssh", spark_host, "python3", "-"], input=py, capture_output=True, text=True, timeout=10)
    except subprocess.SubprocessError:
        return []
    rows = []
    for ln in r.stdout.splitlines():
        m = re.match(r"ACTIVE (\d+) ([01]) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)", ln)
        if m:
            rows.append({
                "req": int(m.group(1)),
                "in_think": bool(int(m.group(2))),
                "th_len": int(m.group(3)),
                "gen_len": int(m.group(4)),
                "fences": int(m.group(5)),
                "fenced_chars": int(m.group(6)),
                "hmm": int(m.group(7)),
                "rep": int(m.group(8)),
            })
    return rows


def _live_metrics_check(url: str = "http://127.0.0.1:18431/metrics"):
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            live = json.loads(resp.read().decode("utf-8", "replace")).get("live") or {}
        state = str(live.get("state") or "idle")
        elapsed_s = float(live.get("elapsed_s") or 0.0)
        generated = int(live.get("generated") or 0)
        return state, elapsed_s, generated
    except Exception:
        return "unknown", 0.0, 0


def _terminate_child_dsh(tag: str) -> None:
    pat = f"local-{tag}/patch.yml"
    subprocess.run(["pkill", "-TERM", "-f", pat], check=False)
    time.sleep(2)
    subprocess.run(["pkill", "-KILL", "-f", pat], check=False)


def _watchdog_reason(
    rows: list[dict],
    lstate: str,
    lelap: float,
    lgen: int,
    elapsed: float,
    timeout_s: int,
    max_think_s: int,
    max_think_tok: int,
    max_body_s: int,
) -> str | None:
    """Return abort reason when live trace or `/metrics` exceeds phase limits."""
    if elapsed >= timeout_s:
        return f"wall_timeout_{timeout_s}s"
    active_metric = lstate not in ("idle", "unknown")
    for row in rows:
        req_n = row["req"]
        if row["in_think"]:
            if row["rep"] >= 4:
                return f"req_{req_n}_think_repeat_200={row['rep']}"
            if row["fences"] >= 80:
                return f"req_{req_n}_fences_in_think={row['fences']}"
            if row["fenced_chars"] >= 12000:
                return f"req_{req_n}_fenced_chars={row['fenced_chars']}"
            if row["hmm"] >= 55:
                return f"req_{req_n}_hmm_spiral={row['hmm']}"
            if row["th_len"] > 65000:
                return f"req_{req_n}_th_len={row['th_len']}"
            if active_metric and (lelap >= max_think_s or lgen >= max_think_tok):
                return f"req_{req_n}_think_budget_s={lelap:.0f}_tok={lgen}"
        else:
            if row["rep"] >= 8:
                return f"req_{req_n}_body_repeat_200={row['rep']}"
            if active_metric and lelap >= max_body_s:
                return f"req_{req_n}_body_timeout_s={lelap:.0f}"
    if not rows and active_metric and lelap >= max_body_s:
        return f"live_req_no_trace_timeout_s={lelap:.0f}_tok={lgen}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-think-s", type=int, default=600)
    ap.add_argument("--max-think-tok", type=int, default=20000)
    ap.add_argument("--max-body-s", type=int, default=900)
    ap.add_argument("--verify-dir", required=True)
    ap.add_argument("--spark-host", default="spark")
    a = ap.parse_args()

    run_dir = REPO / "gguf/dsh/runs" / f"local-{a.tag}"
    if run_dir.exists():
        sys.exit(f"Run dir already exists: {run_dir}")

    t_check = subprocess.run(["curl", "-sf", "-m", "2", "http://127.0.0.1:18431/metrics"], capture_output=True)
    if t_check.returncode != 0:
        subprocess.run(["pkill", "-f", "18431:127.0.0.1:8001"], check=False)
        subprocess.run(["ssh", "-f", "-N", "-o", "ExitOnForwardFailure=yes", "-L", "18431:127.0.0.1:8001", a.spark_host], check=True)

    remote_trace = _resolve_remote_trace(a.spark_host)
    start_py = "\n".join([
        "import os, re",
        f"p = {remote_trace!r}",
        "txt = open(p, encoding='utf-8', errors='replace').read() if os.path.exists(p) else ''",
        "print(len(re.findall(r'^===== request \\d+\\b', txt, re.M)) + 1)",
    ])
    r_cnt = subprocess.run(["ssh", a.spark_host, "python3", "-"], input=start_py, capture_output=True, text=True, check=True, timeout=15)
    start_req = int(r_cnt.stdout.strip().splitlines()[-1])

    proc = subprocess.Popen(["bash", "tests/asst/dsh_compare.sh", "local", PELICAN_PROMPT, a.tag], cwd=REPO)
    t0 = time.monotonic()
    last_log = 0.0
    abort_why = None

    while True:
        try:
            rc = proc.wait(timeout=15)
            break
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - t0
            lstate, lelap, lgen = _live_metrics_check()
            rows = _spark_trace_check(a.spark_host, start_req)
            if elapsed - last_log >= 30.0:
                last_log = elapsed
                print(
                    f"[DSH_LIVE] elapsed={elapsed:.0f}s state={lstate} metric_s={lelap:.0f} gen={lgen} active={rows}",
                    flush=True,
                )
            abort_why = _watchdog_reason(
                rows,
                lstate,
                lelap,
                lgen,
                elapsed,
                a.timeout,
                a.max_think_s,
                a.max_think_tok,
                a.max_body_s,
            )
            if abort_why:
                print(f"[DSH_WATCHDOG] aborting child dsh: {abort_why}", flush=True)
                _terminate_child_dsh(a.tag)
                rc = proc.wait(timeout=20)
                break

    print(f"[DSH_DONE] rc={rc} elapsed={time.monotonic()-t0:.1f}s abort_why={abort_why}", flush=True)
    subprocess.run(["python3", "tests/asst/dsh_scorecard.py", "gguf/dsh/runs/official-pel1", "gguf/dsh/runs/official-pel2", str(run_dir.relative_to(REPO))], cwd=REPO, check=False)
    subprocess.run(["python3", "tests/asst/dsh_scorecard.py", "--plan", "gguf/dsh/runs/official-pel1", "gguf/dsh/runs/official-pel2", str(run_dir.relative_to(REPO))], cwd=REPO, check=False)

    tr_local = pathlib.Path(f"/tmp/dsh_trace_{a.tag}.txt")
    subprocess.run(["scp", "-q", f"{a.spark_host}:{remote_trace}", str(tr_local)], check=False)
    if tr_local.exists():
        subprocess.run(["python3", "tests/asst/dsh_scorecard.py", "--trace", str(tr_local), "--from", str(start_req)], cwd=REPO, check=False)

    ws_dir = run_dir / "ws"
    raw_htmls = sorted(ws_dir.rglob("*.html")) if ws_dir.exists() else []
    htmls = [
        p for p in raw_htmls
        if not any(part.startswith(".") or part == "node_modules" for part in p.relative_to(ws_dir).parts[:-1])
    ]
    top_htmls = [p for p in htmls if p.parent == ws_dir]
    if top_htmls:
        htmls = top_htmls
    vdir = pathlib.Path(a.verify_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    if htmls:
        target = max(htmls, key=lambda p: p.stat().st_size)
        dst = vdir / target.name
        shutil.copy2(target, dst)
        if AUDIT_SCRIPT.exists():
            subprocess.run(["python3", str(AUDIT_SCRIPT), str(vdir), str(dst)], check=False)
        txt = dst.read_text(encoding="utf-8", errors="replace")
        btns = len(re.findall(r"<(?:button|input|select)\b", txt, re.I))
        txts = len(re.findall(r"<(?:h[1-6]|p|text|tspan)\b", txt, re.I))
        prims = len(re.findall(r"<(?:path|circle|ellipse|rect|polygon|polyline|line)\b", txt, re.I))
        print(f"HTML_METRICS: file={dst} bytes={len(txt.encode())} buttons_inputs={btns} text_els={txts} svg_prims={prims}")
    else:
        print("HTML_METRICS: 0 html files produced in ws/")


if __name__ == "__main__":
    main()
