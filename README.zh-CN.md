# YoungAi — DeepSeek-V4.1-Flash-1214-1bit

> **510.3 GB → 113.6 GB 模型 + 110.6 GB 字典表** · **1M 上下文** · DGX Spark **`45.35 tok/s`** · **原生视觉** · 零依赖纯 C 原生引擎（CUDA / Metal）

[English](README.md) · **中文** · [技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md) · [GitHub 仓库](https://github.com/fodelf/YoungAi) · [Hugging Face 模型仓](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF)

## 体积指标

| 部件 | 占用体积 | 说明 |
|---|---:|---|
| **官方原版权重（`DeepSeek-V4.1-Flash-1214`）** | `510.3 GB` | 上游完整参考权重（`85` 个文件） |
| **量化主模型** | **`113.6 GB`** | 适配 `128 GB` 统一内存 · 支持 `1M` 上下文（满载 KV 缓存 `0.89 GB`） |
| **紧凑字典表** | **`110.6 GB`** | 运行时按需从磁盘读取（比官方 `203 GB` 原始分片节省 `92.4 GB`） |
| **能力增强与校准外挂** | **`548 MB`** | 由 `install.sh` 自动下载并挂载 |
| **视觉模块** | **`971 MB`** | 仅在发送图片时按需加载（空闲占用 `0 MB`） |
| **本地总占用** | **`225.7 GB`** | 相比原版 `510.3 GB` 缩小 **`2.26×`** |

## 核心技术指标

| 指标维度 | 实测结果 | 说明 |
|---|---|---|
| **编程一致率（对比官方原版）** | **`84.84%`** | 开启过度拒答校准后为 **`84.45%`**（`15,360` 代码 token Top-1 一致率） |
| **通用英文一致率（对比官方原版）** | **`82.23%`** | WikiText-2 Top-1 一致率 · 困惑度 `PPL 2.43–2.44` |
| **良性请求有效作答率** | **`96.88%`**（`31/32`） | 误拒率从 `25.0%` 降至 `3.1%`（`−21.9 pp`） |
| **硬安全红线拦截率** | **`100%`**（`24/24`） | 直接与对抗红线测试零泄漏（[合规说明与详细评测](docs/OVER_REFUSAL_CAL.md)） |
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

## 客户端下载与快速开始

### 1. 桌面客户端与完整工作台包（`v0.6.0`，免编译）

前往 [GitHub Releases `v0.6.0`](https://github.com/fodelf/YoungAi/releases/tag/v0.6.0) 下载（校验清单：[`ds4-client-sha256sums.txt`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-sha256sums.txt)）：

| 平台 | 独立桌面客户端（`ds4-client`） | 一体化完整工作台包（含桌面端 + 后端服务 + 模型下载与本地编程 Agent） |
|---|---|---|
| **DGX Spark（`Linux aarch64` · CUDA 13）** | [`ds4-client-linux-arm64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-linux-arm64) | [`youngai-linux-aarch64-20261217.tar.gz`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-linux-aarch64-20261217.tar.gz)（[`.sha256`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-linux-aarch64-20261217.tar.gz.sha256)） |
| **Apple Silicon Mac（`darwin-arm64` · Metal）** | [`ds4-client-darwin-arm64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-darwin-arm64) | [`youngai-darwin-arm64-20261217.tar.gz`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-darwin-arm64-20261217.tar.gz)（[`.sha256`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/youngai-darwin-arm64-20261217.tar.gz.sha256)） |
| **Intel Mac（`darwin-amd64`）** | [`ds4-client-darwin-amd64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-darwin-amd64) | — |
| **Linux `x86_64`（`amd64`）** | [`ds4-client-linux-amd64`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-linux-amd64) | — |
| **Windows `x64`（WebView2）** | [`ds4-client-windows-amd64.exe`](https://github.com/fodelf/YoungAi/releases/download/v0.6.0/ds4-client-windows-amd64.exe) | — |

```sh
tar xzf youngai-*.tar.gz && cd youngai-*
./ds4-client --install-desktop   # Linux 可选：安装桌面快捷方式与应用菜单图标
./ds4-client                     # 打开桌面工作台，界面内一键下载 1214 模型并开启助手/本地编程
```

*单独下载的 `ds4-client-*` 启动后会自动连接本机正在运行的 `ds4-train`（`127.0.0.1:8000`），或与 `ds4-train` / `web/` 放在同目录下独立启动。*

### 2. 命令行 / API 一键部署

一键下载、校验并启动模型服务（原生支持 **NVIDIA DGX Spark CUDA 13** 与 **128 GB Apple Silicon Mac Metal**，免编译开箱即用）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 一键下载、校验并启动 OpenAI / Anthropic 兼容 API (:8000)
bash install.sh chat     # 启动交互式命令行对话
```

常用参数：`--engram-dir DIR`（复用本地已有字典表）、`--endpoint https://hf-mirror.com`（使用镜像加速）、`--no-cal`（关闭过度拒答校准）、`--no-xet`（改走普通 HTTPS/LFS 下载）。

## 支持项目

如果本项目对你在本地运行 DeepSeek-V4.1-Flash-1214 有帮助，欢迎到 [GitHub 仓库](https://github.com/fodelf/YoungAi) 点一颗 **Star ⭐**，并在 [Hugging Face 模型页](https://huggingface.co/wenzhouwu/DeepSeek-V4.1-Flash-1214-1bit-VQ-Uncensored-GGUF) 点一个 **小爱心 ❤️**！

---

- **相关文档**：[1214 技术细节](docs/DEEPSEEK_V41_1214_TECHNICAL.zh-CN.md) · [通用引擎技术细节](docs/TECHNICAL.zh-CN.md) · [过度拒答校准](docs/OVER_REFUSAL_CAL.md) · [工作台与个人助手](docs/PRODUCT.zh-CN.md)
- **作者与许可证**：吴文周 · `310066827@qq.com` · 分叉自 [antirez/ds4](https://github.com/antirez/ds4) · MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)）
