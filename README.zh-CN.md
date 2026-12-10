# YoungAi — Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.26 GiB（`4.87×`）** · **92.65%** GSM8K · **78.00%** MATH-500 · **76.25%** CRUXEval-O · **66.56%** MMLU-Pro · **93.75%** 良性作答 / **100%** 安全红线 · DGX Spark **`103.4 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`**（`0 swaps`）

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## 核心指标（最终形态）

| 指标维度 | 最终实测 | 说明 |
|---|---|---|
| **部署总体积** | **`21.26 GiB`** 纯文本（含视觉 **`22.09 GiB`**） | `11.30 GiB` 主模型（含 MTP）+ `9.84 GiB` PLE + `125 MiB` 外挂（`+ 0.83 GiB` 动态视觉） |
| **原件一致性（vs BF16）** | **`82.73%`** 三基准均值（`Σmin 0.8210`） | 编程 **`95.95%`** · WikiText-2 **`82.42%`** · 中文 **`69.82%`** |
| **四项全量权威榜单（`14,651` 题）** | **`92.65%`** GSM8K · **`78.00%`** MATH-500 · **`76.25%`** CRUXEval-O · **`66.56%`** MMLU-Pro | 官方全量测试集（`reasoning_effort=off`、`temp=0`、MTP 100% 开启；MMLU-Pro 5-shot CoT；四项均分 **`78.37%`**） |
| **动态视觉侧车（`Qwen4-ViT`）** | **`0.83 GiB`** 侧车 · 空闲 **`0 MiB`** 显存 | 零参数自动挂载，`0.9994` cos（vs BF16 ViT）· L4 `1.67 s`（双图 `2.03 s`）/ M4 `28.5 s` |
| **未审核 / 过度拒答校准** | **`93.75%`** 良性有效作答（`30/32`） | **`24/24（100%）`** 硬安全红线零退化拒答 |
| **DGX Spark（GB10 · CUDA）** | **`103.0 tok/s`** 解码 · **`2,490.3 tok/s`** 预填 | 默认开启原生量化 MTP · 与纯解码 **0 字节差逐位一致** |
| **NVIDIA L4（24 GB · CUDA）** | **`92.84 tok/s`** 解码 · **`2,761.5 tok/s`** 预填 | `13.5 GiB` 峰值显存 + 字典常驻内存 · **0 字节差** MTP 一致 |
| **Apple M4（16 GiB · Metal）** | **`34.35 tok/s`** 解码 · **`141.5 tok/s`** 预填 | `16 GiB` 内存全程 **`0 swaps`**（`F_NOCACHE` 直读 SSD 字典） |

## 核心思路：平权量化 + 能力外挂

- **平权量化（`①`，`21.14 GiB`）**：全 40 层均衡压缩，不偏科刷榜；将原生量化 MTP 编入单文件 `Qwen4-35B-A3B-1bit.gguf`，配合 `9.84 GiB` PLE 字典表的 RAM/SSD 动态分层调度。
- **模块化外挂（`② + ④`，`125 MiB`）**：量化基座磁盘只读不变，轻量低秩插件启动时动态叠挂前向（`②` 蒸馏能力还原 + `④` 良性边界过度拒答校准）。
- **零常驻动态视觉（`Qwen4-35B-A3B-1bit.vision.gguf`，`0.83 GiB`）**：同目录自动识别挂载，无需任何额外启动参数，空闲纯文本零显存/内存常驻；来图时（OpenAI `image_url` / Anthropic `image`）分块流式执行 27 层 ViT 与 3D M-RoPE（同步贯穿 MTP），算完立即释放显存并丢弃页缓存。

## 快速开始

一键安装运行（原生支持 **Apple Silicon Mac 16 GiB+ Metal** 与 **NVIDIA DGX Spark CUDA 13**，内置预编译 `ds4` / `ds4-server`，免编译开箱即用，零参数自动启用多模态识图）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 自动下好平台引擎 + 22.09 GiB 完整栈（含动态视觉）并启动 API 服务 (:8000)
bash install.sh chat     # 启动交互式命令行对话（或 bash install.sh chat -p "你好"）
```

从源码编译、`install.sh` 详细参数、全量跑分表与从头复现流程见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md) 与 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
