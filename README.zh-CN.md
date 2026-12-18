<div align="center">

<img src="web/icon-192.png" width="84" height="84" alt="YoungAi Logo" />

<h1>YoungAi</h1>

<p><strong>零依赖纯 C 原生 1-bit 大模型推理引擎（CUDA / Metal / CPU）+ 跨平台桌面工作台</strong></p>

<p>
  <a href="https://github.com/fodelf/YoungAi/releases"><img src="https://img.shields.io/github/v/release/fodelf/YoungAi?style=flat-square&color=3b7cf6" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/backend-CUDA%20%7C%20Metal%20%7C%20CPU-orange?style=flat-square" alt="Backend" />
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146"><img src="https://img.shields.io/badge/Discord-%E7%A4%BE%E5%8C%BA-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
</p>

<p>
  <a href="README.md">English</a> ·
  <b>中文</b> ·
  <a href="https://github.com/fodelf/YoungAi/releases">桌面客户端下载</a> ·
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146">Discord 社区</a> ·
  <a href="docs/PRODUCT.zh-CN.md">工作台指南</a>
</p>

</div>

---

## 核心特性

- **消费级硬件跑旗舰模型**：纯 C 原生引擎，推理无需 Python 或第三方框架依赖，支持本地运行 **DeepSeek-V4.1-Flash-1214**（1M 上下文）与 **Qwen4-35B-A3B**（约 22 GB 轻量高速）。
- **VRAM + RAM + SSD 自动多级缓存**：支持独立显卡（如 RTX 5090 / 4090 / A100 / L4）+ 系统内存 + 高速 NVMe SSD 协同分级调度；128 GB 统一内存设备（DGX Spark / Mac）可整模型常驻获得峰值速度。
- **一体化桌面工作台（`young`）**：集成对话助理、代码项目 Agent（Git 分支/改动实时预览）、记忆、技能、数据库连接器、定时任务、模型一键下载管理与本地微调，同时提供 OpenAI / Anthropic 兼容 API。
- **默认开启非审核校准**：显著降低日常研发与技术问题误拒（良性作答率 **96.88%** / **93.75%**），同时严格守住 **100% (24/24)** 安全红线（可用 `--no-cal` 关闭）。

---

## 支持模型总览

| 模型 | 体积（原版 → 本地） | 核心实测指标 | 实测推理速度 | 硬件建议 | 下载与技术细节 |
|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | `510.3 GB → 225.7 GB`<br>（缩小 `2.26×`，含视觉与查找表） | 编程一致率：**`84.84%`**（开校准 **`84.45%`**）<br>英文 WikiText-2：**`82.23%`** · `PPL 2.43`<br>良性有效作答：**`96.88%`**（`31/32`）<br>硬安全红线：**`100%`**（`24/24`）<br>`1M` 上下文 · 原生视觉 · `<think>` | **DGX Spark**：`46.6 / 1,184 tok/s`<br>**A100-80GB**：`42.0 / 1,760 tok/s`<br>**NVIDIA L4**：`4.0 / 48.9 tok/s`<br>**Tesla T4**：`2.8 / 13.0 tok/s` | **独显 + 内存 + SSD**：`RTX 5090 / A100 / L4`（`24–80 GB` 显存 + `64 GB` 内存 + NVMe SSD）<br>**统一内存**：`128 GB`（DGX Spark / Mac，整模型常驻） | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)<br>[ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)<br>[技术细节文档](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB`<br>（含视觉 `+ 0.83 GiB`，缩小 `4.87×`） | 深度思考：**`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O<br>原件一致率：**`82.88%`**（编程 **`96.09%`**）<br>良性作答：**`93.75%`**（`30/32`）· 红线 **`100%`**（`24/24`） | **DGX Spark**：`110.7 / 2,490.3 tok/s`<br>**NVIDIA L4**：`92.84 / 2,761.5 tok/s`<br>**Apple M4 (16 GiB)**：`34.35 / 141.5 tok/s`（零 swap） | **Apple Silicon Mac**：`16 GB+` 统一内存<br>**独显 + 内存**：`RTX 4090 / 5090 / L4`（`12–24 GB` 显存 + `16–32 GB` 内存）<br>**大内存加速**：`32 GB+`（Spark / Mac） | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)<br>[ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF)<br>[技术细节文档](docs/QWEN4_TECHNICAL.zh-CN.md) |

<div align="center">
  <img src="docs/img/pelican-local-1214.png" width="760" alt="DGX Spark 本地生成效果展示" />
  <br />
  <sub><em>DGX Spark 本地运行 DeepSeek-V4.1-Flash-1214 生成的 2D SVG 动画（46.6 tok/s，单文件 HTML 零报错通过浏览器审计）。</em></sub>
</div>

---

## 快速开始

### 方式一：桌面客户端（推荐）

前往 [**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) 下载对应系统的安装包（macOS Apple Silicon / Intel `.dmg`、Linux `.deb`、Windows `.exe`），打开 **YoungAi** 即可在同一界面一键下载、切换、微调与对话。

### 方式二：命令行 / API 一键部署

**Qwen4-35B-A3B-1bit**（`16 GB+` Mac / `12–24 GB+` 独显 / DGX Spark）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o qwen4_install.sh
bash qwen4_install.sh          # 自动下载、校验并启动 OpenAI / Anthropic 兼容 API (:8000)
bash qwen4_install.sh chat     # 启动交互式命令行对话
```

**DeepSeek-V4.1-Flash-1214**（`RTX 5090 / A100 / L4 + 内存 + NVMe SSD` 或 `128 GB` 统一内存）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh                # 一键下载、校验并启动 OpenAI / Anthropic 兼容 API (:8000)
bash install.sh chat           # 启动交互式命令行对话
```

> **常用参数**：`--endpoint https://hf-mirror.com`（国内镜像，直连不通时也会自动切换）、`--engram-dir DIR`（复用本地已有字典表）、`--no-cal`（关闭过度拒答校准）、`--no-xet`（改走普通 HTTPS/LFS）。Linux `x86_64` 其他显卡或纯 CPU 环境可先执行 `download` 后本机编译（`make cuda-generic` 或 `make cpu`）。

---

## 技术文档与架构细节

量化方法、各层精度与速度实测、消融实验以及校准合规评测全部下沉至 `docs/` 目录：

- [DeepSeek-V4.1-1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [Qwen4 技术细节](docs/QWEN4_TECHNICAL.zh-CN.md)
- [过度拒答校准详细评测](docs/OVER_REFUSAL_CAL.md) · [通用引擎与分层架构](docs/TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md)

---

## 社区与支持

欢迎在 [GitHub 仓库](https://github.com/fodelf/YoungAi) 点一颗 **Star ⭐**，加入 [Discord 社区](https://discord.com/channels/1583324651172659283/1583324652313514146) 交流反馈，并在 [Hugging Face](https://huggingface.co/wenzhouwu) 或 [ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) 点一个 **赞 ❤️**！

- **作者**：吴文周（`310066827@qq.com`）· 分叉自 [antirez/ds4](https://github.com/antirez/ds4)
- **许可证**：MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)；Qwen4 基础权重源自 `Apache-2.0`）
