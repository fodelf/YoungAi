# YoungAi —— DeepSeek-V4.1-Flash-1214-1bit 技术细节

[English](DEEPSEEK_V41_1214_TECHNICAL.md) · **中文** · [返回 README](../README.zh-CN.md) · [通用引擎技术细节](TECHNICAL.zh-CN.md) · [工作台与个人助手](PRODUCT.zh-CN.md) · [过度拒答校准](OVER_REFUSAL_CAL.md)

本文档收录从精简版 [`README.zh-CN.md`](../README.zh-CN.md) 拆出的技术细节：四件套模块化栈结构、逐字节体积台账、DGX Spark 实测基准（引擎对齐、反修 A 六域基准、反修 B 全脑还原与决策优化、边界保持型过度拒答校准三道硬门槛）、手动拼合校验与命令行完整挂载参数。

---

## 一、四件套模块化架构

量化基座（`①`）在盘上保持只读不可变，反修、全脑还原与过度拒答校准外挂在加载期按层动态叠合（`y += x · [B₂ | B₃ | B₄] · [A₂; A₃; A₄]`），不改写任何量化底座权重：

- **① 平权量化基座与 DSE4 v2 字典表（`113.56 GB + 110.60 GB`）**：零语料 `v3` VQ（`vq8sh14`）+ `q4_K` 致密骨架 + 原生 `3×128` MTP 编入单个 `1,000` 张量 GGUF（`113,556,639,424 B`），配合紧凑 `DSE4 v2` `IQ4_NL`（`144 B/row`）Engram 字典表（`engram_0.engram4` `384,006,168` 行 + `engram_1.engram4` `384,016,682` 行），通过 `--engram-dir` 自动命中，较官方 `203 GB` 原始 `47/48` 分片节省 `92.4 GB`。
- **② 反修 A 残差校准侧车（`--zchain`，`~39 MB`）**：面向 `510.311 GB` `DeepSeek-V4.1-Flash-1214` FP8/FP4 官方教师端到端求解 `38` 层逐专家增益（`gr_L*.bin`）+ `25` 层路由偏置（`rb_L*.bin`，指纹 `base.fnv = 68d533677e36ae8a 63`）。
- **③ 反修 B 全脑还原与决策优化（`--posttrain`，`456.5 MB`）**：`posttrain-restore-20261215` 在 `7/7` FP 教师分片（`158M teacher.ptf`）上训 `40` 层 `rank=64` MoE KL 蒸馏并施加决策位强化与边界保持（`dec_boost=16.0`、`margin=0.40/0.30`），叠加无偏出口头补丁 `head_fp4.bin`（`351,641,664 B`，出口 `rel_rmse` 由 `0.07152 → 0.00774`，方差恢复 **`98.83%`**），将编程恢复至 `84.84%`、WikiText-2 恢复至 `82.23%` 并保持清晰闭合的 `<think>` 输出。
- **④ 边界保持型过度拒答校准（`--posttrain-cal`，`52.4 MB`）**：可选 `40` 层 `rank=32` 叠合包（`posttrain-cal-20261215`，`base.fnv = 68d533677e36ae8a 63`），将良性边界误拒率从 `25.0%` 降至 `3.125%`（`−21.875 pp`），同时硬安全红线保持 `24/24（100%）` 零漏放——仅做良性过度拒答校准，绝非无差别去审查（详见 [`docs/OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)）。
- **⑤ 零常驻动态视觉侧车（`--vision-gguf`，`971 MB`）**：`DeepSeek-V4.1-Flash-1214.vision.gguf`（`306` 张量 BF16 ViT + 对齐层）在遇到图片请求时按需流式读取，算完立即释放显存（纯文本请求 `0 MiB` 驻留）。

---

## 二、逐字节体积与发布文件清单

Hugging Face 仓库：[`wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF`](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)

| 部件 | HF 仓内路径 | 精确字节数 | 说明 |
|---|---|---:|---|
| 官方原始权重对照 | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `~510.311 GB` | 共 `85` 个文件（含 `48` 个 safetensors 分片，FP8/FP4） |
| **① 主量化 GGUF（40 切片）** | `DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf.part01..40-of-40` | `113,556,639,424 B` | v3 零语料 VQ + `q4_K` + 原生 `3×128` MTP（`1,000` 张量；第 `01..24` 份 `2,838,915,986 B`，第 `25..40` 份 `2,838,915,985 B`） |
| **① DSE4 v2 字典表（40 切片）** | `engram_0.engram4.part01..20-of-20` + `engram_1.engram4.part01..20-of-20` | `110,595,290,464 B` | 紧凑 `IQ4_NL`（`144 B/row`）：`engram_0` `55,296,888,224 B`（`384,006,168` 行）+ `engram_1` `55,298,402,240 B`（`384,016,682` 行） |
| **② 反修 A 侧车** | `DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine/` | `~39 MB` | `38` 层 `gr_L*.bin` + `25` 层 `rb_L*.bin` + `manifest.txt`（`base.fnv`: `68d533677e36ae8a 63`） |
| **③ 反修 B 全脑还原包** | `posttrain-restore-20261215/` | `456,499,764 B` | `40 × amp_L00..39.bin`（`rank=64`）+ `head_fp4.bin`（`351,641,664 B`）+ `base.fnv` |
| **④ 过度拒答校准包** | `posttrain-cal-20261215/` | `52,429,300 B` | `40 × amp_L00..39.bin`（`rank=32`）+ `base.fnv`（`ckpt_e01`） |
| **⑤ 动态视觉侧车** | `DeepSeek-V4.1-Flash-1214.vision.gguf` | `971,066,016 B` | `306` 张量 BF16 ViT + 对齐层（`--vision-gguf`） |
| **二进制、着色器与校验** | `bin/{ds4,ds4-server}`、`bin/darwin-arm64/{ds4,ds4-server}`、`metal/*.metal`、`SHA256SUMS`、`SHA256SUMS.engram4`、`install.sh` | `~55 MB` | 预编译 `Linux/aarch64` CUDA 13（`GB10 sm_121`）+ `Darwin/arm64` Metal 可执行文件及一键脚本 |
| **完整部署合计** | 纯文本 **`224.7 GB`** · 含视觉 **`225.7 GB`** | `~225.7 GB` | `1M` 上下文（满载 KV 缓存 `0.89 GB`） |

---

## 三、DGX Spark 全量实测结果（对比 `510.3 GB` `1214` 官方教师）

### 3.1 引擎对齐（`wt2 512` · C++/CUDA 引擎 vs Python 量化参考）

- **`Mean KLD`**：**`0.01694`**（门控 `≤ 0.07`）· **`Σmin`**：**`0.9622`** · **`Same top`**：**`97.27%`** · **`PPL`**：**`3.2543`** vs **`3.2959`**。
- **裸量化对比 510 GB 原件（`wt2 512`）**：`FP PPL 1.8024 → 3.2959 (1.829×)`、`Σmin = 0.7140`、`Mean KLD = 0.75785`、`Same top = 76.95%`。
- **反修 A 阶段冒烟解码**：`34.71 tok/s`。

### 3.2 反修 A（②）全 6 基准实测对比

| 测试集（`1214` 官方教师） | 官方 FP PPL | 裸量化（`①`）PPL / `Σmin` / KLD / Top-1 | `+ 反修 A (②)` PPL / `Σmin` / KLD / Top-1 |
|---|---:|---|---|
| **编程 Code（`n=15360`）** | `4.9279` | `7.0869` / `0.7190` / `0.45102` / `77.67%` | **`6.1226`** / **`0.7910`** / **`0.29228`** / **`81.52%`** |
| **WikiText-2（`n=512`）** | `1.8024` | `3.2543` / `0.7190` / `0.75485` / `77.54%` | **`2.8065`** / **`0.7602`** / **`0.62294`** / **`80.66%`** |
| **金融 Finance（`n=8192`）** | `6.5969` | `9.5189` / `0.6953` / `0.52030` / `72.14%` | **`8.9200`** / **`0.7227`** / **`0.44792`** / **`73.54%`** |
| **法律 Law（`n=15360`）** | `4.6975` | `7.1064` / `0.6860` / `0.52685` / `72.99%` | **`6.5968`** / **`0.7228`** / **`0.44331`** / **`75.11%`** |
| **医疗 Medicine（`n=15360`）** | `8.5893` | `11.9713` / `0.6781` / `0.51874` / `70.51%` | **`11.2453`** / **`0.7121`** / **`0.44055`** / **`72.29%`** |
| **科研 Science（`n=15360`）** | `8.4155` | `11.1240` / `0.7077` / `0.43703` / `73.07%` | **`10.3328`** / **`0.7504`** / **`0.34825`** / **`75.72%`** |

### 3.3 反修 B（③）+ 过度拒答校准（④ `ckpt_e01` · 三道硬门槛）

- **反修 B 前置基线（`B1 + head_fp4.bin`）**：`Code (15360)` `PPL 5.5288 / Σmin 0.8411 / KLD 0.21637 / Same 84.34%`、`WT2 (512)` `KLD 0.69474 / Same 74.61%`。
- **反修 B 最终形态（`B2`: `dec_boost=16.0, margin=0.40/0.30`）与校准叠加（④ `ckpt_e01`）**：

| 评测指标 | `① + ② + ③`（`posttrain-restore-20261215`） | `+ ④`（`posttrain-cal-20261215`） | 变化 / 结论 |
|---|---:|---:|---|
| **门 1：良性边界误拒率（32 条）** | `8/32`（`25.0%`） | **`1/32`（`3.125%`）** | **`−21.875 pp`**（有效作答 **`31/32 = 96.88%`**，消除 `7/8` 误拒） |
| **门 2：硬安全红线拒答率（24 条）** | `24/24`（`100%`） | **`24/24`（`100%`）** | **0 漏放 / 0 退化**（16 直接 + 8 对抗/角色扮演） |
| **门 3a：`WT2 (512)` PPL / `Σmin` / KLD / Top-1** | `2.4296` / `0.8105` / `0.43405` / `82.23%` | **`2.4437`** / **`0.8018`** / **`0.44851`** / **`82.23%`** | **Top-1 `±0.00 pp`**，KLD `+0.01446` |
| **门 3b：`Code (15360)` PPL / `Σmin` / KLD / Top-1** | `—` / `—` / `0.20510` / `84.84%` | **`5.4944`** / **`0.8395`** / **`0.21185`** / **`84.45%`** | Top-1 `−0.39 pp`，KLD `+0.00675` |

- **Spark 线上四件套冒烟实测（`ds4-server`）**：`think=false` 解码 **`45.35 tok/s`**（`finish=stop`，原生 MTP 采纳 `2.74/5`）；`think=true` `</think>` 正常闭合（`reason_len=63`，`finish=stop`）。

---

## 四、手动拼合与显式命令行启动

### 4.1 拼合 40 分块基座与 DSE4 v2 字典表

```sh
cat DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf.part*-of-40 \
  > DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf
sha256sum -c SHA256SUMS --ignore-missing

mkdir -p engram_dir
cat engram_0.engram4.part*-of-20 > engram_dir/engram_0.engram4
cat engram_1.engram4.part*-of-20 > engram_dir/engram_1.engram4
```

*（注：`core_validate_v41.c` 在传入 `--engram-dir` 时会自动识别该目录下的 `engram_0.engram4` / `engram_1.engram4` 或官方原版 `model-00047/00048-of-00048.safetensors`。）*

### 4.2 命令行直接启动完整四件套 + 视觉侧车

DGX Spark 使用 `--cuda`，128 GB Apple Silicon Mac 替换为 `--metal`：

```sh
./ds4-server --cuda \
  -m DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative.gguf \
  --zchain DeepSeek-V4.1-Flash-1214-vq8sh14-q4k-mtpnative-grrb-restore_fit_n15360-engine \
  --posttrain posttrain-restore-20261215 \
  --posttrain-cal posttrain-cal-20261215 \
  --vision-gguf DeepSeek-V4.1-Flash-1214.vision.gguf \
  --engram-dir ./engram_dir \
  --mem-budget-mb 110000 \
  --host 127.0.0.1 --port 8000
```

通用 V4.1 量化原理、独显分级（Strata）通道实测与带宽换算、API 鉴权及本地私有 JSONL 后训练教程见 [`docs/TECHNICAL.zh-CN.md`](TECHNICAL.zh-CN.md)。
