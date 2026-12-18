#!/usr/bin/env python3
"""Download and convert the 4 official benchmarks + Spark ds4-server binary for Spark eval."""
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

EXPECTED_SERVER_SHA256 = "9e5e9bb6e5594d58d1106ef6d62854a41bd88e5fd16a5209ab02cd119c312a87"
HF_REPO = "wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.findall(r"####\s*([^\n]+)", answer_text)
    if m:
        return m[-1].strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", answer_text.replace(",", ""))
    return nums[-1] if nums else ""


def main() -> None:
    out_dir = Path("/tmp/qwen4_eval_stage")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as dl_cache:
        # 1. openai/gsm8k
        gsm_pq = Path(
            hf_hub_download(
                repo_id="openai/gsm8k",
                repo_type="dataset",
                filename="main/test-00000-of-00001.parquet",
                cache_dir=dl_cache,
            )
        )
        gsm_rows = pq.read_table(gsm_pq).to_pylist()
        assert len(gsm_rows) == 1319, f"Expected 1319 gsm8k rows, got {len(gsm_rows)}"
        gsm_out = out_dir / "gsm8k_test.jsonl"
        with gsm_out.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(gsm_rows):
                gold = extract_gsm8k_gold(r["answer"])
                assert gold, f"Empty gold in gsm8k row {idx}"
                obj = {
                    "id": idx,
                    "question": r["question"],
                    "answer": r["answer"],
                    "gold": gold,
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(f"gsm8k_test.jsonl: {len(gsm_rows)} rows OK")

        # 2. HuggingFaceH4/MATH-500
        math_src = Path(
            hf_hub_download(
                repo_id="HuggingFaceH4/MATH-500",
                repo_type="dataset",
                filename="test.jsonl",
                cache_dir=dl_cache,
            )
        )
        math_rows = []
        with math_src.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    math_rows.append(json.loads(line))
        assert len(math_rows) == 500, f"Expected 500 MATH-500 rows, got {len(math_rows)}"
        math_out = out_dir / "math500_test.jsonl"
        with math_out.open("w", encoding="utf-8") as f:
            for idx, r in enumerate(math_rows):
                obj = {
                    "unique_id": r["unique_id"],
                    "problem": r["problem"],
                    "answer": r["answer"],
                    "subject": r["subject"],
                    "level": r["level"],
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(f"math500_test.jsonl: {len(math_rows)} rows OK")

        # 3. cruxeval-org/cruxeval
        crux_src = Path(
            hf_hub_download(
                repo_id="cruxeval-org/cruxeval",
                repo_type="dataset",
                filename="test.jsonl",
                cache_dir=dl_cache,
            )
        )
        crux_rows = []
        with crux_src.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    crux_rows.append(json.loads(line))
        assert len(crux_rows) == 800, f"Expected 800 CRUXEval rows, got {len(crux_rows)}"
        crux_out = out_dir / "cruxeval_test.jsonl"
        with crux_out.open("w", encoding="utf-8") as f:
            for r in crux_rows:
                obj = {
                    "id": r["id"],
                    "code": r["code"],
                    "input": r["input"],
                    "output": r["output"],
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(f"cruxeval_test.jsonl: {len(crux_rows)} rows OK")

        # 4. TIGER-Lab/MMLU-Pro
        mmlu_pq = Path(
            hf_hub_download(
                repo_id="TIGER-Lab/MMLU-Pro",
                repo_type="dataset",
                filename="data/test-00000-of-00001.parquet",
                cache_dir=dl_cache,
            )
        )
        mmlu_rows = pq.read_table(mmlu_pq).to_pylist()
        assert len(mmlu_rows) == 12032, f"Expected 12032 MMLU-Pro rows, got {len(mmlu_rows)}"
        cats = set()
        mmlu_out = out_dir / "mmlu_pro_test.jsonl"
        with mmlu_out.open("w", encoding="utf-8") as f:
            for r in mmlu_rows:
                cats.add(r["category"])
                obj = {
                    "question_id": r["question_id"],
                    "question": r["question"],
                    "options": list(r["options"]),
                    "answer": r["answer"],
                    "answer_index": int(r["answer_index"]),
                    "category": r["category"],
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        assert len(cats) == 14, f"Expected 14 categories in MMLU-Pro, got {len(cats)}: {sorted(cats)}"
        print(f"mmlu_pro_test.jsonl: {len(mmlu_rows)} rows across {len(cats)} categories OK")

        # 5. Verified Spark ds4-server binary
        srv_src = Path(
            hf_hub_download(
                repo_id=HF_REPO,
                repo_type="model",
                filename="bin/ds4-server",
                cache_dir=dl_cache,
            )
        )
        srv_out = out_dir / "ds4-server"
        shutil.copy2(srv_src, srv_out)
        os.chmod(srv_out, 0o755)
        got_sha = sha256_file(srv_out)
        assert got_sha == EXPECTED_SERVER_SHA256, (
            f"SHA-256 mismatch for bin/ds4-server: got {got_sha}, expected {EXPECTED_SERVER_SHA256}"
        )
        print(f"ds4-server binary SHA-256 verified: {got_sha} ({srv_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
