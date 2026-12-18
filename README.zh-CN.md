# YoungAi

> **零依赖纯 C 原生推理引擎（CUDA / Metal / CPU）+ 桌面工作台（`young` / `ds4-train`）** · 基于 1-bit 矢量量化（`DQVL`），单机本地运行 **DeepSeek-V4.1-Flash-1214**（128 GB 档）与 **Qwen4-35B-A3B**（16 GB+ Apple Silicon / 24 GB 显卡）

[English](README.md) · **中文** · [DeepSeek-V4.1 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [Qwen4 技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md) · [GitHub 仓库](https://github.com/fodelf/YoungAi) · [Discord 社区](https://discord.com/channels/1583324651172659283/1583324652313514146)

## 支持的 1-bit 模型

| 模型 | 原版体积 → 量化体积 | 推荐硬件 | 原件一致率 | 实测速度（解码 / 预填） | 上下文与视觉 | 下载与文档 |
|---|---:|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214-1bit** | `510.3 GB → 225.7 GB`（`2.26×`）<br>`113.6 GB` 主模型 + `110.6 GB` 字典表 + `548 MB` 外挂 + `971 MB` 视觉 | `128 GB` 统一内存（DGX Spark / Mac）或 A100/L4/T4 | 编程 **`84.84%`**（开校准 **`84.45%`**）<br>WT2 **`82.23%`** · 良性 **`96.88%`** · 红线 **`100%`** | DGX Spark：**`46.6 / 1,184 tok/s`**（完整栈 **`45.35 tok/s`**）<br>A100-80GB：**`42.0 / 1,760 tok/s`** | `1M` 上下文 · 原生 `DeepSeek-ViT`（空闲 `0 MB`）· `<think>` | [Hugging Face](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF) · [ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) · [文档](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) |
| **Qwen4-35B-A3B-1bit** | `103.4 GiB → 21.24 GiB`（`4.87×`）<br>`11.30 GiB` 主模型（含 MTP）+ `9.84 GiB` PLE + `107.6 MiB` 外挂（`+ 0.83 GiB` 视觉） | `16 GiB+` Apple Silicon（M4）或 `24 GB` 显存（L4）/ DGX Spark | 三基准均值 **`82.88%`**（`Σmin 0.8276`）<br>编程 **`96.09%`** · WT2 **`82.23%`** · 中文 **`70.31%`**（`PPL 15.81`） | DGX Spark：**`110.7 / 2,490.3 tok/s`**<br>L4：**`92.84 / 2,761.5 tok/s`**<br>M4（16 GiB）：**`34.35 / 141.5 tok/s`**（`0 swaps`） | 原生 MTP · 动态 `Qwen4-ViT`（空闲 `0 MiB`）· `<think>`（GSM8K **`95.15%`**） | [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) · [ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF) · [文档](docs/QWEN4_TECHNICAL.zh-CN.md) |

---

## DeepSeek-V4.1-Flash-1214-1bit

> **510.3 GB → 113.6 GB 模型 + 110.6 GB 字典表** · **1M 上下文** · DGX Spark **`45.35 tok/s`** · **原生视觉（`DeepSeek-ViT`）**

[Hugging Face 仓库](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF) · [ModelScope 魔搭仓库](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) · [1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [过度拒答校准](docs/OVER_REFUSAL_CAL.md)

### 体积指标

| 部件 | 占用体积 | 说明 |
|---|---:|---|
| **官方原版权重（`DeepSeek-V4.1-Flash-1214`）** | `510.3 GB` | 上游完整参考权重（`85` 个文件） |
| **量化主模型** | **`113.6 GB`** | 适配 `128 GB` 统一内存 · 支持 `1M` 上下文（满载 KV 缓存 `0.89 GB`） |
| **紧凑字典表** | **`110.6 GB`** | 运行时按需从磁盘读取（比官方 `203 GB` 原始分片节省 `92.4 GB`） |
| **能力增强与校准外挂** | **`548 MB`** | 反修 A（`39.7 MB`）+ 反修 B（`456.5 MB`）+ ④ 校准（`52.4 MB`），由 `install.sh` 自动下载并挂载 |
| **视觉模块** | **`971 MB`** | 仅在发送图片时按需加载（空闲占用 `0 MB`） |
| **本地总占用** | **`225.7 GB`** | 相比原版 `510.3 GB` 缩小 **`2.26×`** |

### 核心技术指标与速度实测

| 指标维度 | 实测结果 | 说明 |
|---|---|---|
| **编程一致率（对比官方原版）** | **`84.84%`** | 开启过度拒答校准后为 **`84.45%`**（`15,360` 代码 token Top-1 一致率） |
| **通用英文一致率（对比官方原版）** | **`82.23%`** | WikiText-2 Top-1 一致率 · 困惑度 `PPL 2.43–2.44` |
| **良性请求有效作答率** | **`96.88%`**（`31/32`） | 误拒率从 `25.0%` 降至 `3.1%`（`−21.9 pp`） |
| **硬安全红线拦截率** | **`100%`**（`24/24`） | 直接与对抗红线测试零泄漏（[合规说明与详细评测](docs/OVER_REFUSAL_CAL.md)） |
| **DGX Spark 推理速度** | **`45.35 tok/s`** | 完整栈线上解码实测吞吐 |
| **上下文与多模态** | **`1M` tokens** | 原生图像输入（`DeepSeek-ViT`）· 清晰闭合的 `<think>` 推理 |
| **已实测硬件** | **DGX Spark · A100-80GB · L4 · T4** | 各长度完整数据见 [技术细节 §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md#34-多机型速度实测明细) |

| 设备型号 | 配置 | 字典表 | 预填 (Prefill) | 解码 (Decode) |
|---|---|---|---:|---:|
| **DGX Spark (GB10)** | `128 GB` 统一内存 | 开启 | **1,184 tok/s** | **46.6 tok/s** |
| **NVIDIA A100-SXM4-80GB** | `80 GB` 显存 + `167 GiB` 内存（Colab） | 关闭 | **1,760 tok/s** | **42.0 tok/s** |
| **NVIDIA L4** | `22.5 GB` 显存 + `53 GiB` 内存（Colab） | 关闭 | **48.9 tok/s** | **4.0 tok/s** |
| **NVIDIA Tesla T4** | `15 GB` 显存 + `51 GiB` 内存（Colab） | 关闭 | **13.0 tok/s** | **2.8 tok/s** |

*各提示长度完整实测曲线、硬件带宽探测、显存/内存分层参数及云端 PCIe/磁盘限速说明见 [技术细节 §3.4](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md#34-多机型速度实测明细) 与 [通用引擎技术细节 §5.2](docs/TECHNICAL.zh-CN.md#52-速度)。*

### 实测效果展示

![DeepSeek-V4.1-Flash-1214 1-bit 鹈鹕骑自行车 2D SVG 动画](docs/img/pelican-local-1214.png)

*DGX Spark 本地完整栈实测生成（`DeepSeek-V4.1-Flash-1214`，提示词：“创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画”，单文件 `29.2 KB`、`46.6 tok/s`，Chrome Headless 零报错通过动画审计）。*

---

## Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.24 GiB（`4.87×`）** · **95.15%** GSM8K · **89.40%** MATH-500 · **88.88%** CRUXEval-O · **+10.4 pp** MMLU-Pro 思考提分 · **93.75%** 良性有效作答 / **100%** 安全红线 · DGX Spark **`110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`**（`0 swaps`）

[Hugging Face 仓库](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) · [ModelScope 魔搭仓库](https://modelscope.cn/models/wuwuwenzhou/Qwen4-35B-A3B-1bit-VQ-GGUF) · [Qwen4 技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [过度拒答校准](docs/OVER_REFUSAL_CAL.md)

### 核心指标（最终形态）

| 指标维度 | 最终实测 | 说明 |
|---|---|---|
| **部署总体积** | **`21.24 GiB`** 纯文本（含视觉 **`22.07 GiB`**） | `11.30 GiB` 主模型（含 MTP）+ `9.84 GiB` PLE + `107.6 MiB` 外挂（`+ 0.83 GiB` 动态视觉） |
| **原件一致性（vs BF16）** | **`82.88%`** 三基准均值（`Σmin 0.8276`） | 编程 **`96.09%`** · WikiText-2 **`82.23%`** · 中文 **`70.31%`**（`PPL 15.81` vs 原件 `15.86`）；`Mean KLD 0.2930` |
| **深度思考基准（`<think>` ON）** | **`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O | `reasoning_effort=high`、`temp=0`、原生 MTP ON · 较非思考涨 **`+2.5` / `+11.4` / `+12.6 pp`** · MATH-500 多段死环 **`−83%`**（`30 → 5`） |
| **非思考全量全集（`14,651` 题）** | **`92.65%`** GSM8K · **`78.00%`** MATH-500 · **`76.25%`** CRUXEval-O · **`66.56%`** MMLU-Pro | 官方全量测试集（`reasoning_effort=off`，均分 **`78.37%`**）；MMLU-Pro 开思考后 `business` **`+9.63 pp`**、`law` **`+10.99 pp`** |
| **动态视觉侧车（`Qwen4-ViT`）** | **`0.83 GiB`** 侧车 · 空闲 **`0 MiB`** 显存 | 零参数自动挂载，`0.9994` cos（vs BF16 ViT）· L4 `1.67 s`（双图 `2.03 s`）/ M4 `28.5 s` |
| **未审核 / 过度拒答校准** | **`93.75%`** 良性有效作答（`30/32`） | **`2.50 MiB`**（`rank=4`、防犹豫回弹 `hesit_kl=12.0`）· **`24/24（100%）`** 硬安全红线零退化拒答 |
| **DGX Spark（GB10 · CUDA）** | **`104.9–110.7 tok/s`** 解码 · **`2,490.3 tok/s`** 预填 | 默认开启原生量化 MTP · 与纯解码 **0 字节差逐位一致**（`K=164` 走向量化 `dot4` 路径） |
| **NVIDIA L4（24 GB · CUDA）** | **`92.84 tok/s`** 解码 · **`2,761.5 tok/s`** 预填 | `13.5 GiB` 峰值显存 + 字典常驻内存 · **0 字节差** MTP 一致（`K=192` 参考栈） |
| **Apple M4（16 GiB · Metal）** | **`34.35 tok/s`** 解码 · **`141.5 tok/s`** 预填 | `16 GiB` 内存全程 **`0 swaps`**（`F_NOCACHE` 直读 SSD 字典） |

### 核心思路：内部自动装配（零参数开箱即用）

全部组件同目录自动识别挂载，启动 `./ds4` 或 `./ds4-server -m Qwen4-35B-A3B-1bit.gguf` 即生效：

- **① 平权量化基座与字典表（`21.14 GiB`）**：全 40 层均衡 `DQVL v4` / `q4_K` 压缩，将原生量化 MTP（`+0.28 GiB`）直接编入单文件 `Qwen4-35B-A3B-1bit.gguf`，配合 `9.84 GiB` `IQ4_NL` PLE 字典表的 RAM/SSD 动态分层调度。
- **② 残差反修与压犹豫强决策还原（`105.1 MiB`, `K=160`）**：反修 A 段校准逐层路由偏置与专家增益残差（`24 rb + 19 gr`），反修 B 段默认启用犹豫词抑制（`hesit_kl`）与决策位强化（`</think>` / `EOS`），思考闭合率达 `94.4%–99.8%`，`MATH-500` 多段死环直降 **`83%`**（`30 → 5` 题）。
- **④ 防回弹未审核校准（`2.50 MiB`, `rank=4`）**：与 ② 叠合总秩 `K=164` 对齐 CUDA `dot4` 路径并校验 `base.fnv`；良性有效作答 **`93.75%`**、红线 **`100%`** 拦截的同时，不抬回思考犹豫词概率（仅为原版 FP 教师的 `0.66×–0.79×`）。
- **⑤ 零常驻动态视觉侧车（`Qwen4-35B-A3B-1bit.vision.gguf`, `0.83 GiB`）**：自动按需 `mmap` 挂载，纯文本请求零显存/内存常驻；来图时分块流式执行 27 层 ViT 与 3D M-RoPE（同步贯穿 MTP），算完立即释放显存并丢弃页缓存。

---

## 快速开始

- **桌面客户端与工作台（`young`）**：[**GitHub Releases**](https://github.com/fodelf/YoungAi/releases) — 在同一界面一键下载、切换、微调并对话 **DeepSeek-V4.1-Flash-1214** 与 **Qwen4-35B-A3B-1bit**。
- **DeepSeek-V4.1-Flash-1214（命令行 / API 一键部署，128 GB 内存机型）**：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 一键下载、校验并启动 OpenAI / Anthropic 兼容 API (:8000)
bash install.sh chat     # 启动交互式命令行对话
```

- **Qwen4-35B-A3B-1bit（命令行 / API 一键部署，16 GiB+ Mac / DGX Spark）**：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o qwen4_install.sh
bash qwen4_install.sh          # 自动下载平台引擎 + 22.07 GiB 完整栈（含动态视觉）并启动 API 服务 (:8000)
bash qwen4_install.sh chat     # 启动交互式命令行对话
```

*如为 Linux `x86_64` 其他 NVIDIA 显卡（`A100` / `L4` / `T4` 等）或纯 CPU 环境，可执行 `bash install.sh download`（或 `bash qwen4_install.sh download`）后本机编译（`make cuda-generic` 或 `make cpu`）。常用参数：`--engram-dir DIR`（复用本地已有字典表）、`--endpoint https://hf-mirror.com`（镜像加速，直连不通时也会自动切换）、`--no-cal`（关闭 ④ 过度拒答校准）、`--no-xet`（改走普通 HTTPS/LFS 下载）。*

## 支持项目

如果本项目对你在本地运行这两个 1-bit 大模型有帮助，欢迎到 [GitHub 仓库](https://github.com/fodelf/YoungAi) 点一颗 **Star ⭐**，加入 [Discord 社区](https://discord.com/channels/1583324651172659283/1583324652313514146)，并在 [Hugging Face](https://huggingface.co/wenzhouwu) 或 [ModelScope 魔搭](https://modelscope.cn/models/wuwuwenzhou/DeepSeek-V4.1-Flash-1214-1bit-VQ-GGUF) 点一个 **赞 ❤️**！

---

- **相关文档**：[DeepSeek-V4.1-1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [Qwen4 技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [过度拒答校准](docs/OVER_REFUSAL_CAL.md) · [通用引擎技术细节](docs/TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md)
- **作者与许可证**：吴文周 · `310066827@qq.com` · 分叉自 [antirez/ds4](https://github.com/antirez/ds4) · 引擎 MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)，Qwen4 基础权重源自 `Apache-2.0`）
