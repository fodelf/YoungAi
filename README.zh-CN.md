# YoungAi — Qwen4-35B-A3B-1bit

> **111.05 GB → 22.73 GB（`4.89×`）** · 不含 PLE/MTP 仅 **`11.87 GB`** · Gate-1 基座（`+0 MB`）+ 单文件 `Q4RS` v3.1 侧车（`38.31 MB`）· **128K 官方推理四榜均分 `87.77%`** · **8 集开源 `KLD 0.1403` / `same-top 88.74%`** · Spark **`94.1–99.6 tok/s`** · L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`**

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face (`v2-base`)](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/tree/main/v2-base) · [ModelScope (`v2-base`)](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF/files)

## 核心指标（十进制 `GB` / `MB`）

| 维度 | 最新实测 | 说明 |
|---|---|---|
| **部署体积** | **`22.73 GB`** 纯文本（含视觉 **`23.63 GB`**）<br>不含 PLE/MTP **`11.87 GB`** | `12.13 GB` Gate-1 基座（含 MTP）+ `10.56 GB` 4-bit PLE + **`38.31 MB`** 单文件 `Q4RS` v3.1（`+0.89 GB` 视觉） |
| **128K 官方推理四榜** | **均分 `87.77%`** *（原始 `87.21%`）*<br>AIME25 **`90.00%`** · MATH-500 L5 **`96.27%`**<br>GPQA **`83.84%`** · MMLU-Pro **`80.95%`** | 官方 Thinking Mode（`xhigh`、`pass@1`、4-bit PLE、MTP `k=2` ON）：`782/782`（**`100.0%`**）闭合、`0` 空答、**`94.1–99.6 tok/s`** |
| **8 集开源保真度** | **`KLD 0.1403`** · **`same-top 88.74%`** | 32,768 tok 对拍 BF16（同 4-bit PLE）：KLD 优于 `UD-IQ2_XS`（`24.52 GB`），Top-1 优于 `UD-IQ2_M`（`26.60 GB`） |
| **推理速度** | Spark **`94.1–99.6 tok/s`**（128K 思考）<br>L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`** | CUDA Graph（`1,211` 节点零回退）& Apple Metal 原生前向（`0 swaps`）；动态视觉空闲 **`0 MB`** 显存 |

## 竞品对比

![Qwen4-35B-A3B 多家量化竞品六图对比](docs/img/qwen4_6panel_comparison.png)

### 一、128K 官方深度思考推理四榜

*竞品数据源自 [Unsloth Dynamic 3.5](https://unsloth.ai/docs/models/qwen4)（挂接未量化 `40.96 GB` BF16 Engram、`avg@N`）；YoungAi 全程基于真实 `10.56 GB` 4-bit PLE 与单次 `pass@1`。完整 20 档表与 MMLU-Pro 14 学科明细见 [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md)。*

| 方案 / 档位 | 不含 PLE+MTP | PLE / Engram | 纯文本总计 | 四榜均分 | AIME25 | GPQA | MATH-500 L5 | MMLU-Pro |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **官方 FP8 基线** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi `1-bit` (`Q4RS` v3.1)** | **`11.87 GB`** | **`10.56 GB` 4-bit** | **`22.73 GB`** | **`87.77%`** *（原始 `87.21%`）* | **`90.00%`** (`27/30`) | **`83.84%`** (`166/198`) | **`96.27%`** *（原始 `94.03%`）* | **`80.95%`** (`340/420`) |
| Unsloth `UD-IQ2_XS` | `12.5 GB` | `40.96 GB` BF16 | `~53.5 GB` | `91.13%` | `94.79%` | `85.86%` | `98.51%` | `85.37%` |
| Exl3 `exl3-2.65` | `12.7 GB` | `40.96 GB` BF16 | `~53.7 GB` | `90.67%` | `94.58%` | `86.24%` | `97.39%` | `84.46%` |
| GSQ-RCO `IQ2_S` | `12.9 GB` | `40.96 GB` BF16 | `~53.9 GB` | `89.24%` | `92.08%` | `84.34%` | `96.83%` | `83.71%` |
| Atom `AD-IQ1` | `14.6 GB` | `40.96 GB` BF16 | `~55.6 GB` | `91.32%` | `96.88%` | `86.87%` | `97.57%` | `83.96%` |
| Unsloth `UD-Q2_K_XL` | `15.7 GB` | `40.96 GB` BF16 | `~56.7 GB` | `91.98%` | `96.67%` | `87.50%` | `98.32%` | `85.45%` |
| Unsloth `UD-Q4_K_XL` | `24.5 GB` | `40.96 GB` BF16 | `~65.5 GB` | `92.35%` | `96.87%` | `87.84%` | `98.60%` | `86.08%` |
| Unsloth `UD-Q8_K_XL` | `39.9 GB` | `40.96 GB` BF16 | `~80.9 GB` | `92.53%` | `97.15%` | `88.11%` | `98.69%` | `86.19%` |

### 二、开源语料 `KLD` & `same-top`（同用 4-bit `IQ4_NL` PLE/Engram）

![Qwen4-35B-A3B 开源语料 KLD 与 same-top 对比](docs/img/qwen4_os_kld_sametop.png)

| 模型（纯文本，十进制 `GB`） | 主体 GGUF（含 MTP） | PLE / Engram | 纯文本总计 | Mean `KLD` ↓ | `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *（11 集）* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *（11 集）* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi Gate-1 裸基座** *（8 集）* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.1858` | `86.84%` |
| **YoungAi Gate-1 + `Q4RS` v3.1** *（8 集）* | **`12.13 GB` + `38.31 MB`** | **`10.56 GB`** | **`22.73 GB`** | **`0.1403`** | **`88.74%`** |
| Unsloth `UD-IQ2_XXS` *（11 集）* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *（11 集）* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |
| Unsloth `UD-IQ2_M` *（11 集）* | `15.10 GB` | `11.52 GB` | `26.60 GB` | `0.1084` | `88.00%` |

## 架构与默认配置

- **① Gate-1 平权基座（`12.13 GB` + `10.56 GB` PLE）**：Lloyd-Max + 最小二乘最优缩放（`+0 MB` 体积增长），内嵌原生量化 MTP（`+0.31 GB`），不改动 `q4_K` 注意力/共享 MLP 主干。
- **② 单文件 `Q4RS` v3.1 侧车（`38.31 MB` `FP4x32`）**：融合非均匀 MoE 放大器、路由调制 `S`、40L `W_down` 增益 `gr`、40L Attn/GDN LoRA 与出口残差 `exit_amp`，放同目录（`*-restore.q4rs.bin`）即免参自动挂载，CUDA Graph 与 Apple Metal 双端原生加速。
- **③ 动态视觉与官方默认配置**：`0.89 GB` `Qwen4-ViT` 按需 `mmap` 挂载（空闲 `0 MB` 显存）；引擎默认对齐官方 Thinking Mode（`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`、思考 `262,144` + 回复 `131,072` token 预算、长视频预处理元数据）。

## 快速开始

一键安装运行（原生支持 **Apple Silicon Mac 16 GB+ Metal** 与 **DGX Spark CUDA 13**，内置预编译 `Q4RS` v3.1 引擎）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 自动下载 v2-base/ 基座 + Q4RS v3.1 侧车 + PLE + 视觉并启动服务 (:8000)
bash install.sh chat     # 启动命令行对话
```

源码编译：

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

更多工程细节、完整 20 档对比表、MMLU-Pro 14 学科明细、SHA-256 账本与复现脚本见 [docs/QWEN4_TECHNICAL.zh-CN.md](docs/QWEN4_TECHNICAL.zh-CN.md)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
