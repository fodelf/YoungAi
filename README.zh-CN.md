# YoungAi — Qwen4-35B-A3B-1bit

> **103.4 GiB → 21.24 GiB（`4.87×`）** · **95.15%** GSM8K · **89.40%** MATH-500 · **88.88%** CRUXEval-O · **+10.4 pp** MMLU-Pro 思考提分 · **93.75%** 良性作答 / **100%** 安全红线 · DGX Spark **`110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`**（`0 swaps`）

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## 核心指标（最终形态）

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

## 核心思路：五件套内部自动装配（零参数开箱即用）

全部五个组件为纯粹内部实现，同目录自动识别挂载，不对外暴露多余启动参数：

- **① 平权量化基座与字典表（`21.14 GiB`）**：全 40 层均衡 `DQVL v4` / `q4_K` 压缩，将原生量化 MTP（`+0.28 GiB`）直接编入单文件 `Qwen4-35B-A3B-1bit.gguf`，配合 `9.84 GiB` `IQ4_NL` PLE 字典表的 RAM/SSD 动态分层调度。
- **② 残差反修与压犹豫强决策还原（`105.1 MiB`, `K=160`）**：反修 A 段校准逐层路由偏置与专家增益残差（`24 rb + 19 gr`），反修 B 段作为默认内置模式启用犹豫词抑制（`hesit_kl`）与决策位强化（`</think>` / `EOS`），显著压掉量化引起的反复“再想想”死胡同：思考闭合率达 `94.4%–99.8%`，`MATH-500` 多段死环直降 **`83%`**（`30 → 5` 题）。
- **④ 防回弹未审核校准（`2.50 MiB`, `rank=4`）**：与 ② 叠合总秩 `K=164` 对齐 CUDA `dot4` 路径并校验 `base.fnv`；训练期默认开启犹豫词防回弹约束（`hesit_kl=12.0`、`dec_boost=2.0`），做到良性有效作答 **`93.75%`**、红线 **`100%`** 拦截的同时，不抬回思考犹豫词概率（仅为原版 FP 教师的 `0.66×–0.79×`）。
- **⑤ 零常驻动态视觉侧车（`Qwen4-35B-A3B-1bit.vision.gguf`, `0.83 GiB`）**：自动按需 `mmap` 挂载，纯文本请求零显存/内存常驻；来图时分块流式执行 27 层 ViT 与 3D M-RoPE（同步贯穿 MTP），算完立即释放显存并丢弃页缓存。

## 快速开始

一键安装运行（原生支持 **Apple Silicon Mac 16 GiB+ Metal** 与 **NVIDIA DGX Spark CUDA 13**，内置预编译 `ds4` / `ds4-server`，免编译开箱即用，零参数自动启用多模态识图与完整五件套）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 自动下好平台引擎 + 22.07 GiB 完整栈（含动态视觉）并启动 API 服务 (:8000)
bash install.sh chat     # 启动交互式命令行对话（或 bash install.sh chat -p "你好"）
```

从源码编译、`install.sh` 详细参数、全量跑分表与从头复现流程见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md) 与 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
