---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
language:
- zh
- en
tasks:
- image-text-to-text
tags:
- deepseek
- mixture-of-experts
- vector-quantization
- gguf
- vision
- cuda
- dgx-spark
- metal
- apple-silicon
- on-device
pipeline_tag: image-text-to-text
---

# YoungAi — DeepSeek-V4.1-Flash-1214-1bit

> **510.3 GB → 113.6 GB 模型 + 110.6 GB 字典表** · **1M 上下文** · DGX Spark **`45.35 tok/s`** · **原生视觉** · 零依赖纯 C 原生引擎（CUDA / Metal / CPU）

**中文** · [English](README.en.md) · [技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md) · [GitHub 仓库](https://github.com/fodelf/YoungAi) · [ModelScope 魔搭仓库](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)

## 体积指标

| 部件 | 占用体积 | 说明 |
|---|---:|---|
| **官方原版权重（`DeepSeek-V4.1-Flash-1214`）** | `510.3 GB` | 上游完整参考权重（`85` 个文件） |
| **量化主模型** | **`113.6 GB`** | 适配 `128 GB` 统一内存 · 支持 `1M` 上下文（满载 KV 缓存 `0.89 GB`） |
| **紧凑字典表** | **`110.6 GB`** | 运行时按需从磁盘读取（比官方 `203 GB` 原始分片节省 `92.4 GB`） |
| **能力增强外挂** | **`496 MB`** | 反修 A（`39.7 MB`）+ 反修 B（`456.5 MB`），由 `install.sh` 自动下载并挂载 |
| **视觉模块** | **`971 MB`** | 仅在发送图片时按需加载（空闲占用 `0 MB`） |
| **本地总占用** | **`225.6 GB`** | 相比原版 `510.3 GB` 缩小 **`2.26×`** |

## 核心技术指标

| 指标维度 | 实测结果 | 说明 |
|---|---|---|
| **编程一致率（对比官方原版）** | **`84.84%`** | `15,360` 代码 token Top-1 一致率（`Mean KLD 0.20510`） |
| **通用英文一致率（对比官方原版）** | **`82.23%`** | WikiText-2 Top-1 一致率 · 困惑度 `PPL 2.43` |
| **DGX Spark 推理速度** | **`45.35 tok/s`** | 完整栈线上解码实测吞吐 |
| **上下文与多模态** | **`1M` tokens** | 原生图像输入（`DeepSeek-ViT`）· 清晰闭合的 `<think>` 推理 |
| **已实测硬件** | **DGX Spark · A100-80GB · L4 · T4** | 各长度完整数据见 [技术细节 §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md#34-多机型速度实测明细) |

## 速度实测

| 设备型号 | 配置 | 字典表 | 预填 (Prefill) | 解码 (Decode) |
|---|---|---|---:|---:|
| **DGX Spark (GB10)** | `128 GB` 统一内存 | 开启 | **1,184 tok/s** | **46.6 tok/s** |
| **NVIDIA A100-SXM4-80GB** | `80 GB` 显存 + `167 GiB` 内存（Colab） | 关闭 | **1,760 tok/s** | **42.0 tok/s** |
| **NVIDIA L4** | `22.5 GB` 显存 + `53 GiB` 内存（Colab） | 关闭 | **48.9 tok/s** | **4.0 tok/s** |
| **NVIDIA Tesla T4** | `15 GB` 显存 + `51 GiB` 内存（Colab） | 关闭 | **13.0 tok/s** | **2.8 tok/s** |

*各提示长度完整实测曲线、硬件带宽探测、显存/内存分层参数及云端 PCIe/磁盘限速说明见 [技术细节 §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md#34-多机型速度实测明细) 与 [通用引擎技术细节 §5.2](docs/TECHNICAL.zh-CN.md#52-速度)。*

## 实测效果展示

![DeepSeek-V4.1-Flash-1214 1-bit 鹈鹕骑自行车 2D SVG 动画](docs/img/pelican-local-1214.png)

*DGX Spark 本地完整栈实测生成（`DeepSeek-V4.1-Flash-1214`，提示词：“创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画”，单文件 `29.2 KB`、`46.6 tok/s`，Chrome Headless 零报错通过动画审计）。*

## 快速开始

- **桌面客户端（`young`）**：[**GitHub Releases**](https://github.com/fodelf/YoungAi/releases)
- **命令行 / API 一键部署**（Linux / macOS · NVIDIA CUDA / Apple Silicon Metal / CPU）：

```sh
curl -fsSL https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF/resolve/master/install.sh -o install.sh
bash install.sh          # 一键下载、校验并启动 OpenAI / Anthropic 兼容 API (:8000)
bash install.sh chat     # 启动交互式命令行对话
```

*如为 Linux `x86_64` 其他 NVIDIA 显卡（`A100` / `L4` / `T4` 等）或纯 CPU 环境，可执行 `bash install.sh download` 后本机编译（`make cuda-generic` 或 `make cpu`）。常用参数：`--engram-dir DIR`（复用本地已有字典表）、`--no-posttrain`（关闭反修 B 全脑还原外挂）、`--bare`（仅运行裸量化基座）。*

## 支持项目

如果本项目对你在本地运行 DeepSeek-V4.1-Flash-1214 有帮助，欢迎到 [GitHub 仓库](https://github.com/fodelf/YoungAi) 点一颗 **Star ⭐**，并在 [ModelScope 魔搭模型页](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) 点一个 **赞 ❤️**！

---

- **相关文档**：[1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [通用引擎技术细节](docs/TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md)
- **作者与许可证**：吴文周 · `310066827@qq.com` · 分叉自 [antirez/ds4](https://github.com/antirez/ds4) · MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)）
