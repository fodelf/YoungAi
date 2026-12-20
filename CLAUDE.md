# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**DwarfStar** (`ds4`) is a self-contained native inference engine **purpose-built for DeepSeek V4 Flash** (and, on very high-memory machines, DeepSeek V4 PRO). It is *not* a generic GGUF runner and does **not** link against GGML — it reimplements the loading, tokenizer, prompt/DSML rendering, KV cache, graph scheduling, server API, and a native coding agent for this one model family. It only runs the DeepSeek V4 GGUFs published for this project (asymmetric quant: routed MoE experts at `IQ2_XXS`/`Q2_K`, everything else left high-precision). `README.md`(英文主版) / `README.zh-CN.md` 是对外门面(卖点+指标+用法+工作台截图 docs/img/), 算法/完整结果表/没走通的路/手动安装在 `docs/TECHNICAL.md` / `docs/TECHNICAL.zh-CN.md`; V4 时代的完整功能说明(服务端 API、磁盘 KV、运行时参数、Capability Evaluation)归档在 `docs/archive/README_v4_upstream.md`; 模型见 `docs/MODEL_CARD.md`。

Two production backends, both run the full V4.1 1017 base (113.6 GB) on one 128 GB machine:
- **CUDA on Linux (DGX Spark / GB10)**: the deployment target; every end-to-end gate and every number we publish is measured here.
- **Metal on Apple Silicon (128 GB Mac)**: full model runs since PR #3 (2026-10-19, contributor's M5 Max: decode 35–42 t/s, prefill 627 t/s on 25.5k).
  Our own Mac has **16 GB** ⇒ on it only offline/kernel suites (`--metal-v41`, `--metal-kernels`, `--server`); Mac full-model numbers in the docs are the contributor's, say so.
- The **CPU path is reference/debug only**.

## Layout (2026-12-20 三主线重整后)

单文件 ≤500 行是硬规矩（`make linecount` 守卫，豁免走 `.linecount-exempt`，只收
vendored/单函数 EXCEPTION/冻结转录三类）。全部编译产物统一落入 `build/`（`build/bin/`、`build/obj/`、`build/tests/`、`build/tools/`、`build/quant/`），根目录与源码树零产物残留。源码按**三大主线 + 公共基座**组织：

```
quant/        【量化】离线量化、反修放大器、标定与质量判决(原 gguf-tools/, 独立 quant/Makefile, 产物 ../build/quant/):
              quantize/(HF→GGUF 量化器) amp/(反修/放大器/zsolve.c) calib/(标定) bench/(判决尺)
              imatrix/ tts/(ONNX→GGUF) data/(冻结数据与后训练料) scripts/(含 quant_layer.sh/download_*.sh) docs/ migrate/ legacy/
engine/       【引擎】纯 C 原生推理/服务/后训练引擎与多后端:
              include/(young.h, young_gpu*.h, young_internal.h, young_distributed.h, young_kvstore.h, young_v41_api.h)
              core/ cuda/(young_cuda.cu 聚合根 + *.inc.cu) metal/(ObjC + shaders/*.metal 运行时双路径加载)
              dist/ kv/ sidecar/(young_corr/zchain/zfinetune) multimodal/(vision/spatial/css/asr/seg/swift)
              server/ cli/ agent/ eval/ bench/(含 speed-bench/) tools/(含 colab/ sync_spark.sh)
client/       【客户端与工作台】跨平台桌面端 + 本地 AI 工作台 + 个人助理:
              desktop/(young 原生 WebView 壳) web/(studio/chat/monitor/rl.html, PWA 图标)
              studio/(young-studio 主进程外壳) model/(子进程托管/清单/后训练编排) assistant/(+ tools/)
              sandbox/(守门/内核锁/云手机 young-phone + scripts/phone_*.sh) skill/ skills/(自带技能包)
              modules/(db/ office/ image/ video/ tts/ push/) packaging/(dmg/deb/nsis/release/hf_install/qwen4_install/install.sh)
common/       【公共基座】三主线共享的唯一格式基元: young_gguf/quantfmt/fp8/float/st/json/sha256/pretok/paths/vq_fmt.h/z/loss/posttrain
              webfetch/(engine/agent 与 client/assistant 共用) win32/(MinGW POSIX 兼容头) third_party/(rax/linenoise/stb_image)
tests/        unit/ engine/(t_*.c, server_tests_*.c, fixtures/, test-vectors/) client/(desktop/ asst/ office/ image/ seg/ video/ tts/ push/ phone/ net/)
docs/         正式对外文档 + assistant/ + design/ + img/ + logs/(fable5.md 等) + research/ + archive/
website/      GitHub Pages 静态官网
```

运行时用户数据目录默认 `~/.young/`（若不存在且 `~/.ds4/` 存在则自动兼容沿用），HTTP 头/API key 默认 `X-Young-*` / `sk-young-`（向后兼容旧 `X-DS4-*` / `sk-ds4-`）。C 内部历史符号前缀 `ds4_*` / `DS4_*` 与底层模型/盘上格式魔数保持不变。

## Build

The build is a single hand-written `Makefile` (no CMake/configure). All build outputs land under `build/`:

```sh
make              # macOS: Metal engine + client -> build/bin/{young-cli,young-server,young-bench,young-eval,young-agent,young-seg,young-studio,young}
make engine       # only engine binaries
make client       # only young + young-studio (+ young-phone on Linux)
make quant        # offline quantization toolchain -> build/quant/
make cuda-spark   # Linux: = cuda-generic (CUDA_ARCH=native)
make cuda-generic # Linux: CUDA for a generic local GPU
make cuda CUDA_ARCH=sm_120   # Linux: CUDA with an explicit nvcc arch
make cpu          # CPU-only reference/debug build (adds -DDS4_NO_GPU)
make win-all      # Cross-compile Windows .exe binaries -> build/bin/
make clean        # rm -rf build
make -C quant all amp legacy calib bench tools-test   # quantization toolchain targets
```

- On **Linux**, plain `make` only prints the target list — you must pick a `cuda-*`/`cpu` target explicitly.
- C is **C99**, `-O3 -ffast-math`, native CPU arch. GPU kernels: `engine/metal/*.m` (Objective-C, `-fobjc-arc -fno-common`) 运行时双路径拼接 `metal/*.metal`（打包版）或 `engine/metal/shaders/*.metal`（源码树）；`engine/cuda/young_cuda.cu`(聚合根) 由 `nvcc` 编译。
- 对象文件全部放 `build/obj/`。CPU 变体加 `-DDS4_NO_GPU`(`*_cpu.o`)，Windows 交叉编译放 `build/obj/win/`。

## Run

```sh
./build/bin/young-cli -p "Explain Redis streams" # one-shot; no -p => interactive REPL
./build/bin/young-server --cuda -m gguf/v41/<model>.gguf --zchain <反修目录>
./build/bin/young-server --metal -m <model>.gguf --zchain <反修目录> --engram-dir <分片目录> --mem-budget-mb 110000
./build/bin/young-agent                          # in-process native coding agent (sessions in ~/.young/kvcache or ~/.ds4/kvcache)
./build/bin/young-studio --port 8000             # 工作台主进程 (GET / = client/web/studio.html, /api/*, 托管 young-server 子进程)
./build/bin/young                                # 原生 WebView 桌面客户端
```

`./ds4flash.gguf` (a symlink) is the default model for every binary; pass `-m gguf/<file>` to override. Use `--metal`/`--cuda`/`--cpu` to force a backend, `--chdir /path/to/repo` when launching from elsewhere.

## Test

Read `docs/CONTRIBUTING.md` before changing inference code — it defines the correctness and speed regression tracks.

```sh
make test                             # young_unit + office/image/seg/video/tts/asst/push/client + eval self-test + young_test + linecount
./build/tests/young_test --list       # 11 个 suite; 模型缺失的套件打 SKIP 不 FAIL
./build/tests/young_test --server     # 服务端单测(离线)
./build/tests/young_test --engine-units --rax --tp-allreduce --tier-plan
./build/tests/young_test --metal-kernels   # 孤立 Metal kernel 数值(要 Metal 设备)
./build/tests/young_unit              # common/ 金标: dequant 七类型逐字节 + fp8 + GGUF 往返
make cuda-regression                  # Linux/CUDA only
make -C quant tools-test              # 量化工具链 12 项 -D*_TEST 自测
```

Override test inputs with `ds4_test` flags: `--model FILE`, `--vector-file FILE`, `--long-prompt FILE`, `--local-golden FILE`, `--mpp-case NAME`, `--keep-metal4`.

For generation-drift-sensitive changes, also run the deterministic q1..q4 eval gate (expected token counts are in `docs/archive/README_v4_upstream.md` → Capability Evaluation):

```sh
./ds4-eval -m ds4flash.gguf --plain --questions 4 --tokens 2048 --temp 0 --seed 1
```

Speed regressions use `ds4-bench` (instantaneous prefill/gen t/s at context frontiers, not a whole-run average):

```sh
./ds4-bench -m ds4flash.gguf --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128 --csv /tmp/ds4-speed.csv
```

Quantization/GGUF changes are scored with `gguf-tools/bench/quality-testing` (`make -C gguf-tools quality-score`, then `score_official` + `compare_scores`; lower `avg_nll` is better).

## Architecture (the cross-file picture)

- **Backend abstraction.** `ds4_gpu.h`(伞头, 六子头带 extern "C") is the GPU tensor/graph
  interface, implemented by `src/metal/` and `src/cuda/`; `-DDS4_NO_GPU` selects the CPU
  reference in `src/core/`. `src/core/` owns everything host-side. Model weights are
  **mmap-backed and never eagerly copied** — Metal wraps mmap regions as no-copy
  `MTLBuffer` views and uses an `MTLResidencySet` to budget GPU VM.

- **Compressed KV cache is a first-class *disk* citizen.** DeepSeek V4's KV is heavily compressed (raw sliding window + ratio-4 indexer-selected + ratio-128 compressed layers). `src/core/core_payload*.c`/`core_snapshot_*.c` serialize the `DSV4` session payload; `src/kv/` manages the on-disk KV cache (`<sha1>.kv`, plain read/write — *not* mmap). The server keeps exactly **one live in-memory checkpoint**; the disk cache is the resume mechanism. File format (48-byte `KVC` header, rendered text, `DSV4` payload, optional `KTM` tool-id map) documented in `docs/archive/README_v4_upstream.md` → Disk KV Cache.

- **Server (`src/server/`).** OpenAI/Anthropic/Responses-compatible HTTP. Inference serialized through one graph worker. Key subtlety: stateless clients resend JSON tool calls, so the server keeps an **exact-DSML replay map** (tool id -> exact sampled DSML bytes, radix-tree via `rax.c`) so re-rendered prompts byte-match the live KV checkpoint. During tool-call *syntax* the server forces `temperature=0`.

- **Distributed inference (`src/dist/`).** Layer-sliced across machines (`--role coordinator|worker`, `--layers 0:19` / `20:output`). Custom binary TCP protocol; activations flow worker→worker, coordinator owns tokenization/sampling. A rolling 64-bit token-prefix hash guards stale worker KV. Saved sessions use the same single-file `DSV4` payload.

- **Native agent (`src/agent/`).** Drives inference in-process; the session *is* the on-disk KV cache. `/list`, `/switch <sha>`, `/save`, `/del`, `/strip`.

- **反修/量化工具链 (`gguf-tools/`).** 独立 Makefile。判决尺=参考前向(`caliper_ref.sh`,
  五指标, 见 memory 铁律); 迁移金标账本在 `gguf-tools/migrate/golden.txt`。格式基元
  一律走 `src/common`——工具侧禁止再抄第二份 dequant/GGUF/safetensors 实现。

**全仓零 env 配置**(2026-08-31 大扫除收口): 引擎与工具链不读任何 `DS4_*` 环境变量——行为写死进代码(命名常量+why 注释), 取料/运维入口全走 CLI 参数(`--cap-dir`/`--eval-ids`/`--mem-budget-mb`/`--spec` 等, 见 `docs/archive/README_v4_upstream.md` → Runtime Configuration)。**禁止新增 env 配置**(铁律 2026-08-22), 脚本 `${VAR:-默认}` 直喂二进制同样算。

## 当前主记录

**`docs/logs/fable5.md` 是项目主记录**(用户 2026-07-02 指定): 结论、判决、战役日志全在那里,
重构(2026-08-25, restructure 分支)的全部记录也在。`docs/archive/` 存已收官战役的
设计稿(双机 q2 提速的 project.md 等 6 月文稿在归档前的根目录历史里)。北极星=
合适体积+模型全能力还原(非编程域专项), "go"命名的战役设施已随 2026-08-25 重构清退。

## 自学习训练：先复盘，再决定下一轮

处理训练启动、续训、结果或失败复盘时，先读 `fable5.md` 最新记录，再用 SSH 核对远端原始结果、预登记方案和服务状态；现成日志能回答的，直接查日志。每轮结果按以下顺序交代：

1. **指标与判决**：父本和候选的主判一致位数/总数、百分比、修复/破坏位数、KL（与教师概率分布的差距，越小越好）、完整独立留出、各道门槛和距90%的差额。训练集、短开发集单列；Same是教师首选词一致率，不当成任务成功率。
2. **开跑依据**：对照开跑前的假设、已有实测和论文原文，说明这轮唯一主要改动、预期改善哪个指标、理论成立的条件。论文只支持局部结论时，明确它没有保证主判提分。
3. **预期与结果在哪里分叉**：逐条写预期、实测、已证实和仍未知。训练损失下降、数值校验通过、短开发集上升，都不能代替主判收益；不同梯度的两次训练不能当作只改变一个因素的因果对照。
4. **下一步建议**：先串清“现有结论→候选机制→理论适用条件及本项目的证据缺口→可检验预测→最小验证→不同结果后的动作”，再选一个优先问题；写清固定什么、改变什么、什么结果会否定假设。论文题目相近不算适用证据，诊断必须能区分至少两个可能解释。稳定性或测量有效性未过门时，先诊断；失败候选仅作分析，续训仍从最后通过全部门的父本开始。
5. **完整收尾**：报告从研究准备到构建、训练、判分、复判、恢复服务及最终核账的总用时，核实实际挂载权重和健康状态。超时、未测和构建依赖未提交改动都明说；结果只记进 `fable5.md` 并指向原始证据。

启动前先落盘可核对的方案：上述依据、唯一待验收候选、原有验收门槛、停止条件及整组截止时间。通过主判一致位数严格增加、原有KL和完整留出保护门，并对同一权重复判一致后才接力；多对1位也算累进，失败轮不累进。复盘和已授权工作自主推进，无需逐轮重复请示。

铁律保持：底座、原stage②、原v17、rank64和部署体积固定；主判内容、错位及答案不用于造料或扫参数，数值计算走现有C/GPU。每组总时限60分钟，所有分支共用同一时钟，预留至少10分钟给验收、必要复判、恢复和核账，估计放不下就停止追加分支。开跑前确认超时停止、恢复服务、健康核验和结果落盘可由作业自身完成；会话回来轮询不能作为唯一收尾保障。

## Guardrails (hard)

- Watchdog red line **12/12 GiB** (both hosts on dual-Mac runs); `--mem-budget-mb` + L1 resident gate must refuse startup over budget (flag 不传=护栏不武装, 加载大模型的脚本必须传). **Any model-loading script must prove memory safety (RSS budget + watchdog) before it runs.** Never double-load an 80+ GiB base on one host.
- After a local rebuild, consider whether the other machine needs the synced binary too (shared engine objects). Never delete files on the other host without explicit confirmation — "cleanup" means killing the process, not removing files.
- **Per-merge correctness gates**: `make test` 全绿(含 linecount); 推理路改动加
  `--dump-logprobs` parity 与 `ds4_test --logprob-vectors`(有模型的机器);
  routing/quant/repack changes additionally run `ds4-eval q1..q4 --temp 0 --seed 1`。
  量化质量判决只认参考前向尺(caliper), 真代码基准必须 completions 口径(memory 铁律)。

## Project rules (from `docs/AGENT.md` — follow these)

- **No C++.** Pure C99, with Objective-C only where Metal requires it. Python 禁止进入
  数值/算法链(全仓零 Python 裁决; 仅存的 .py 是外部 API 采集/绘图/金标夹具生成器)。
- **Keep model loading mmap-backed**; do not eagerly copy the full GGUF.
- **Correctness before speed.** Don't keep a faster path with unexplained attention/KV/logit drift.
- **单文件 ≤500 行**(make linecount 强制); 注释写"为什么"不复述代码。
- **★只写 GPU 版本, 禁写 CPU 路径★**(铁律 2026-08-28): 新代码一律只走 GPU; 缺原语就接
  生产的 GPU 实现, 不许为了"能编过"补标量参考版。单测/探针同样必须走生产 GPU 路
  (`-DDS4QUANT_CUDA` + 链 `vq_gpu.o` + `-lcudart -lcublas -lstdc++`; `vq_gpu.o` 是 C++
  目标, 缺 `-lstdc++` 会报 `__cxa_guard_acquire` 未定义)。实撞代价: 单测走了
  CPU 参考路, 量化报 4.33s/矩阵(推一层 55 分钟), 而生产 GPU 一层只要 60-80s —— **失真 40 倍
  且自洽**, 拿它对比目标全是废话。已有的 CPU fallback 是历史遗留, 不扩散不新增, 不拿它出
  任何速度/质量读数。
- **macOS CPU danger:** running the CPU inference path on macOS can crash the kernel — avoid large CPU runs there.
- **Instance lock is intentional:** do not run multiple huge-model processes concurrently.

## Debugging

```sh
./ds4 --dump-tokens -p "..."                              # tokenize (incl. DS4 specials) and exit
./ds4 --dump-logprobs /tmp/out.json --temp 0 -p "..."     # greedy continuation + top-k alternatives
./ds4 --score-ids ids.txt --score-out /tmp/score.bin      # teacher-forced 逐位 logits(解码路, 100% 决定论)
./ds4-server --trace /tmp/ds4-trace.txt ...               # log rendered prompts, cache decisions, tool events
```
