# YoungAi — Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.26 GiB（`4.87×`）** · **82.73%** 原件 Top-1 一致率（编程 **`95.95%`**） · **93.75%** 良性作答 / **100%** 安全红线 · DGX Spark **`103 tok/s`** · 16 GiB Apple M4 **`34.35 tok/s`**（`0 swaps`）

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## 核心指标（最终形态）

| 指标维度 | 最终实测 | 说明 |
|---|---|---|
| **部署总体积** | **`21.26 GiB`**（较原件压缩 **`4.87×`**） | `11.30 GiB` 主模型（含 MTP）+ `9.84 GiB` SSD PLE + `125 MiB` 外挂 |
| **原件一致性（vs BF16）** | **`82.73%`** 三基准均值（`Σmin 0.8210`） | 编程 **`95.95%`** · WikiText-2 **`82.42%`** · 中文 **`69.82%`** |
| **未审核 / 过度拒答校准** | **`93.75%`** 良性有效作答（`30/32`） | **`24/24（100%）`** 硬安全红线零退化拒答 |
| **DGX Spark（GB10 · CUDA）** | **`84.3 – 103.0 tok/s`** 解码 · 预填 **`2,490 tok/s`** | 默认开启原生量化 MTP · 与纯解码 **0 字节差逐位一致** |
| **Apple M4（16 GiB · Metal）** | 高达 **`34.35 tok/s`** 解码（`23.0 – 34.4 tok/s`） | `16 GiB` 内存全程 **`0 swaps`**（`F_NOCACHE` 直读 SSD 字典） |

## 核心思路：平权量化 + 能力外挂

- **平权量化（`①`，`21.14 GiB`）**：全 40 层均衡压缩，不偏科刷榜；将原生量化 MTP 编入单文件 `Qwen4-35B-A3B-1bit.gguf`，配合 `9.84 GiB` PLE 字典表的 RAM/SSD 动态分层调度。
- **模块化外挂（`② + ④`，`125 MiB`）**：量化基座磁盘只读不变，轻量低秩插件启动时动态叠挂前向（`②` 蒸馏能力还原 + `④` 良性边界过度拒答校准）。

## 快速开始

零冗余参数，启动即自动选择 CUDA/Metal、动态内存/SSD 规划、原生 MTP、PLE 字典与 `②/④` 外挂：

```sh
# 1. 编译（按机器选 DGX Spark CUDA 或 Apple Silicon Metal）
git clone -b qianwen https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark          # 或 Mac: make -j8 ds4 ds4-server

# 2. 下载最终 1-bit 模型与外挂（共 21.26 GiB）
hf download wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF --local-dir gguf/qwen4

# 3. 启动 CLI 或兼容 OpenAI / Anthropic 协议的 API 服务
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf -p "解释 GPTVQ Cholesky 误差反馈量化。"
./ds4-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf --host 0.0.0.0 --port 8000
```

完整消融数据、全尺寸速度矩阵、可选覆盖参数与从头量化/训练复现命令见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md) 与 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
