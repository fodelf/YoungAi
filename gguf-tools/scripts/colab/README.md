# Colab Cloud Publishing Toolkit (`gguf-tools/scripts/colab`)

Reusable GPU cloud pipelines for publishing new `DeepSeek-V4.1-Flash` releases directly inside Google Cloud (`~320 MB/s` official weight download + zero-corpus quantization/packing + `~30–65 MB/s` Xet/S3 Hugging Face upload), replacing slow home-broadband uploads.

> **Prerequisite**: Install `colab` CLI (`uv tool install google-colab-cli`), authenticate (`colab whoami`), and ensure your Hugging Face token is saved at `~/.cache/huggingface/token` (never pass or commit raw tokens).

---

## 1. Base GGUF 3-Stage Parallel Pipeline (`colab_base_launch.sh` + `colab_base_worker.py`)

Runs **Download(`L+1`) ∥ Zero-Corpus Quantize(`L`) ∥ FIFO `v41_to_gguf` Split + SHA-256 Verify + HF Upload + Unlink(`L-1`)** inside Colab:

- Only packs minimal C/CUDA sources (`~312 KB`) and safetensors header stubs (`~6 MB`), avoiding any local bulk upload.
- Uses HTTP `Range` sparse files for `vision` slices (`~25 MB/shard`) and `engram` wkv tails (`~157 MB/shard`), skipping the `203 GB` Engram embeddings while preserving Spark's exact `realpath()` KV offsets.
- Hard-verifies `L00`, `L14`, `model-common`, every split part against `SHA256SUMS`, and full stream SHA-256 before/during HF upload.

### Example (Next Release, e.g. `DeepSeek-V4.1-Flash-<MMDD>`)

```bash
# 1. Recommended ~2-minute Gate-0 bit-identity smoke check first (L00 vs Spark):
./gguf-tools/scripts/colab/colab_base_launch.sh \
  --source-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --target-repo wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF \
  --spark-hf-dir /home/<user>/ds4-main/hf/DeepSeek-V4.1-Flash-1214 \
  --spark-qdir /home/<user>/ds4-main/gguf/v41/DeepSeek-V4.1-Flash-1214-vq8sh14-q4k \
  --spark-gguf /home/<user>/ds4-main/gguf/v41/DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf \
  --sha256sums /path/to/SHA256SUMS \
  --session quant1214 --gpu T4 --gate0-only

# 2. Launch full 3-stage parallel pipeline:
./gguf-tools/scripts/colab/colab_base_launch.sh \
  --source-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --target-repo wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF \
  --spark-hf-dir /home/<user>/ds4-main/hf/DeepSeek-V4.1-Flash-1214 \
  --spark-qdir /home/<user>/ds4-main/gguf/v41/DeepSeek-V4.1-Flash-1214-vq8sh14-q4k \
  --spark-gguf /home/<user>/ds4-main/gguf/v41/DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf \
  --sha256sums /path/to/SHA256SUMS \
  --session quant1214 --gpu T4

# 3. Monitor & clean stop after PIPELINE_ALL_DONE:
./gguf-tools/scripts/colab/colab_base_launch.sh --session quant1214 --status
./gguf-tools/scripts/colab/colab_base_launch.sh --session quant1214 --stop
```

---

## 2. DSE4v2 Engram Dictionary Table Pipeline (`colab_engram_launch.sh` + `colab_engram_worker.py`)

Streams official `F8_E4M3` Engram tables via HTTP `Range` (`~100 GB` each, zero local disk bloat), packs into `IQ4_NL` DSE4v2 on Colab GPU (`engram_q2_cuda.cu`) with C reference Gate-0 parity check (`ref_check.c` + `src/common/ds4_engram4.h`), splits into 20 parts/table (`40` total), uploads to HF, and writes `SHA256SUMS.engram4`.

```bash
# 1. Optional Gate-0 smoke test first (--mode gate0 or part1):
./gguf-tools/scripts/colab/colab_engram_launch.sh \
  --source-repo deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --target-repo wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF \
  --session engram1214 --gpu T4 --mode all

# 2. Monitor & clean stop after [ALL DONE]:
./gguf-tools/scripts/colab/colab_engram_launch.sh --session engram1214 --status
./gguf-tools/scripts/colab/colab_engram_launch.sh --session engram1214 --stop
```

---

## Safety Checklist
- Always verify Gate-0 bit identity before trusting Colab output when Spark sidecars (`posttrain-*`) or `SHA256SUMS` depend on exact weights.
- Always run `--stop` (or `colab stop -s <session>`) immediately after `PIPELINE_ALL_DONE` / `[ALL DONE]` to stop compute-unit billing.
