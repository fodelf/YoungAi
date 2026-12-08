#!/usr/bin/env python3
"""Strict total & per-stage wall-clock budget guard with process-group termination."""
import json
import os
import pathlib
import signal
import subprocess
import time
from typing import Optional


class BudgetExceeded(RuntimeError):
    """Raised when a wall-clock stage or total pipeline budget is exhausted."""


def _kill_group(proc: subprocess.Popen, grace_s: float = 2.0) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                proc.send_signal(sig)
        except OSError:
            pass
        if sig == signal.SIGTERM:
            try:
                proc.wait(timeout=grace_s)
                return
            except subprocess.TimeoutExpired:
                continue
        else:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass


class BudgetGuard:
    """Tracks cumulative wall-clock time across stages and kills overruns cleanly."""

    def __init__(self, max_total_s: float, report_path: Optional[pathlib.Path] = None):
        self.max_total_s = float(max_total_s)
        self.start = time.monotonic()
        self.deadline = self.start + self.max_total_s
        self.report_path = pathlib.Path(report_path) if report_path else None
        self.events = []

    def elapsed(self) -> float:
        return round(time.monotonic() - self.start, 3)

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def save_report(self) -> None:
        if not self.report_path:
            return
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_total_s": self.max_total_s,
            "total_elapsed_s": self.elapsed(),
            "remaining_s": round(self.remaining(), 3),
            "events": self.events,
        }
        self.report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def require(self, min_s: float, stage_name: str) -> None:
        rem = self.remaining()
        if rem < min_s:
            self.events.append({
                "stage": stage_name, "took_s": 0.0, "rc": -1,
                "timed_out": True, "note": f"remaining={rem:.1f}s < required={min_s:.1f}s",
            })
            self.save_report()
            raise BudgetExceeded(f"{stage_name}: remaining {rem:.1f}s < required {min_s:.1f}s")

    def record(self, stage_name: str, took_s: float, rc: int, timed_out: bool = False, note: str = "") -> None:
        self.events.append({
            "stage": stage_name, "took_s": round(took_s, 3), "elapsed_s": self.elapsed(),
            "remaining_s": round(self.remaining(), 3), "rc": rc, "timed_out": timed_out, "note": note,
        })
        self.save_report()

    def run_cmd(
        self,
        stage_name: str,
        cmd,
        stage_max_s: float,
        min_reserve_s: float = 0.0,
        cwd=None,
        log_path: Optional[pathlib.Path] = None,
        check: bool = True,
    ):
        self.require(min_reserve_s, stage_name)
        rem = self.remaining()
        if rem <= 0.0:
            raise BudgetExceeded(f"{stage_name}: total budget {self.max_total_s}s exhausted")
        timeout = max(0.05, min(float(stage_max_s), rem))
        t0 = time.monotonic()
        log_f = None
        if log_path:
            log_path = pathlib.Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            start_new_session=True,
            stdout=log_f if log_f else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        out_txt = ""
        try:
            if log_f:
                rc = proc.wait(timeout=timeout)
            else:
                out_txt, _ = proc.communicate(timeout=timeout)
                rc = proc.returncode
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            took = time.monotonic() - t0
            if log_f:
                log_f.close()
            elif proc.stdout:
                proc.stdout.close()
            self.record(stage_name, took, -1, timed_out=True, note=f"exceeded timeout={timeout:.2f}s")
            raise BudgetExceeded(f"{stage_name} exceeded timeout={timeout:.2f}s (total cap={self.max_total_s}s)")
        if log_f:
            log_f.close()
        took = time.monotonic() - t0
        self.record(stage_name, took, rc)
        print(
            f"[TIME] stage={stage_name} took={took:.1f}s elapsed={self.elapsed():.1f}s "
            f"remaining={self.remaining():.1f}s rc={rc}",
            flush=True,
        )
        if check and rc != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if log_path else out_txt[-1200:]
            raise subprocess.CalledProcessError(rc, cmd, output=tail)
        return rc, out_txt
