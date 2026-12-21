<div align="center">

<img src="client/web/icon-192.png" width="84" height="84" alt="YoungAi Logo" />

<h1>YoungAi</h1>

<p><strong>让消费级电脑，本地流畅运行旗舰级大模型</strong></p>

<p>告别高昂云端账单，也不用昂贵的多卡服务器。手边一台 16 GB 内存的 MacBook，或家用 RTX 显卡电脑，打开 YoungAi 就能离线畅用 DeepSeek 与 Qwen4。</p>

<p>
  <a href="https://github.com/fodelf/YoungAi/releases"><img src="https://img.shields.io/github/v/release/fodelf/YoungAi?style=flat-square&color=3b7cf6" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey?style=flat-square" alt="Platform" />
  <img src="https://img.shields.io/badge/backend-CUDA%20%7C%20Metal%20%7C%20CPU-orange?style=flat-square" alt="Backend" />
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146"><img src="https://img.shields.io/badge/Discord-%E7%A4%BE%E5%8C%BA-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord" /></a>
</p>

<p>
  <a href="README.md">English</a> ·
  <b>中文</b> ·
  <a href="https://github.com/fodelf/YoungAi/releases">下载桌面客户端</a> ·
  <a href="https://discord.com/channels/1583324651172659283/1583324652313514146">Discord 社区</a> ·
  <a href="docs/PRODUCT.zh-CN.md">工作台指南</a>
</p>

</div>

---

## 你的日常设备，现在就能跑旗舰模型

大模型不该只属于机房。YoungAi 把原本遥不可及的旗舰能力，直接装进你的个人电脑：

| 你的设备 | 可流畅运行的模型 | 实际体验 |
|---|---|---|
| **16 GB MacBook（M1–M4）** | **Qwen4-35B-A3B**（1-bit） | 零 swap 离线畅聊与写代码 —— M4 (16 GB) **`34.3 tok/s`**，M1 Pro (16 GB) **`18.4 tok/s`**。 |
| **家用独显电脑（RTX 4090 / 5090 + 内存 + NVMe SSD）** | **Qwen4-35B-A3B** 与 **DeepSeek-V4.1-Flash-1214** | 跑 Qwen4 飞快，连原版 510 GB 的 DeepSeek-V4.1（`1M` 上下文）也能自动协同显存、内存与固态硬盘跑在桌面端。 |
| **128 GB 统一内存主机（Mac Studio / DGX Spark）** | **双模型整包常驻** | 释放本地峰值性能 —— DeepSeek-V4.1 **`46.6 tok/s`**，Qwen4-35B **`110.7 tok/s`**。 |

---

## 为什么选择 YoungAi

- **消费级硬件也能跑得又稳又快**：1-bit 量化让旗舰模型体积缩小 `2.26×–4.87×`，配合显存 + 内存 + 固态硬盘自动分级调度，显存装不下的大模型照样流畅运行。
- **开箱即用，告别配环境**：纯 C 原生引擎搭配桌面客户端，推理无需 Python、Conda 或任何繁琐依赖；内置一键下载、断点续传与国内镜像自动加速，同时提供 OpenAI / Anthropic 兼容 API。
- **一站式本地 AI 工作台**：对话助理、代码 Agent（Git 改动实时预览与安全编辑）、记忆、技能、数据库连接器、定时任务与本地微调一应俱全，数据全程留在自己电脑里。
- **懂你又靠谱，默认更少误拒**：默认开启非审核校准，大大减少日常编程与技术问题的莫名拒答（良性作答率 **96.88%** / **93.75%**），同时牢牢守住 **100% (24/24)** 安全红线（可用 `--no-cal` 随时关闭）。

---

## 支持模型一览

| 模型 | 体积（原版 → 本地） | 核心实测指标 | 实测推理速度 | 硬件建议 | 下载与技术细节 |
|---|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | `510.3 GB → 225.7 GB`<br>（缩小 `2.26×`，含视觉与查找表） | 编程一致率：**`84.84%`**（开校准 **`84.45%`**）<br>英文 WikiText-2：**`82.23%`** · `PPL 2.43`<br>良性有效作答：**`96.88%`**（`31/32`）<br>硬安全红线：**`100%`**（`24/24`）<br>`1M` 上下文 · 原生视觉 · `<think>` | **DGX Spark**：`46.6 / 1,184 tok/s`<br>**A100-80GB**：`42.0 / 1,760 tok/s`<br>**NVIDIA L4**：`4.0 / 48.9 tok/s`<br>**Tesla T4**：`2.8 / 13.0 tok/s` | **独显 + 内存 + SSD**：`RTX 5090 / A100 / L4`（`24–80 GB` 显存 + `64 GB` 内存 + NVMe SSD）<br>**统一内存**：`128 GB`（DGX Spark / Mac，整模型常驻） | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)<br>[ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF)<br>[技术细节文档](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB`<br>（含视觉 `+ 0.83 GiB`，缩小 `4.87×`） | 深度思考：**`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O<br>原件一致率：**`82.88%`**（编程 **`96.09%`**）<br>良性作答：**`93.75%`**（`30/32`）· 红线 **`100%`**（`24/24`） | **DGX Spark**：`110.7 / 2,490.3 tok/s`<br>**NVIDIA L4**：`92.84 / 2,761.5 tok/s`<br>**Apple M4 (16 GB)**：`34.35 / 141.5 tok/s`（零 swap）<br>**Apple M1 Pro (16 GB)**：`18.4 / 116.9 tok/s` | **Apple Silicon Mac**：`16 GB+` 统一内存<br>**独显 + 内存**：`RTX 4090 / 5090 / L4`（`12–24 GB` 显存 + `16–32 GB` 内存）<br>**大内存加速**：`32 GB+`（Spark / Mac） | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)<br>[ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF)<br>[技术细节文档](docs/QWEN4_TECHNICAL.zh-CN.md) |

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/img/studio-workbench.png" width="100%" alt="YoungAi 本地桌面工作台" />
      <br />
      <sub><em><b>YoungAi 本地工作台</b> — 集成本地个人助理、代码 Agent（实时 Git Diff 与沙盒工具）、记忆、技能、模型管理与本地微调。</em></sub>
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/img/pelican-local-1214.png" width="100%" alt="DGX Spark 本地生成效果展示" />
      <br />
      <sub><em><b>全离线「鹈鹕骑自行车」实测</b> — DeepSeek-V4.1-Flash-1214 本地生成的 2D SVG 动画（DGX Spark 实测 46.6 tok/s，单文件 HTML 零报错）。</em></sub>
    </td>
  </tr>
</table>

---

## 两分钟上手

### 方式一：桌面客户端（推荐）

前往 [**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) 下载对应系统安装包（macOS Apple Silicon / Intel `.dmg`、Windows `.exe`、Linux `.deb`）。打开 **YoungAi**，支持国内自动加速与断点续传，一键下载、切换、微调与对话都在同一个界面完成。

### 方式二：命令行 / OpenAI & Anthropic 兼容 API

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

## 技术文档

想深入了解量化方案、精度与速度实测、消融实验以及校准合规评测？完整细节都在 `docs/` 目录：

- [DeepSeek-V4.1-1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [Qwen4 技术细节](docs/QWEN4_TECHNICAL.zh-CN.md)
- [过度拒答校准详细评测](docs/OVER_REFUSAL_CAL.md) · [通用引擎与分层架构](docs/TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md)

---

## 社区与支持

如果 YoungAi 让你在自己的电脑上用上了顺手的本地大模型，欢迎在 [GitHub 仓库](https://github.com/fodelf/YoungAi) 点一颗 **Star ⭐**，来 [Discord 社区](https://discord.com/channels/1583324651172659283/1583324652313514146) 聊聊体验与建议，并在 [Hugging Face](https://huggingface.co/wenzhouwu) 或 [ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) 点一个 **赞 ❤️**！

- **作者**：吴文周（`310066827@qq.com`）· 分叉自 [antirez/ds4](https://github.com/antirez/ds4)
- **许可证**：MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)；Qwen4 基础权重源自 `Apache-2.0`）
