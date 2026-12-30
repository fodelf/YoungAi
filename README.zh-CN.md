# YoungAi — Qwen4-35B-A3B-1bit

> **111.05 GB → 22.72 GB（`4.89×`）** · 不含 PLE/MTP 仅 **`11.85 GB`** · 统一反修侧车仅 **`26.40 MB`（缩小 `4.27×`）** · **官方 128K 思考基准（`xhigh` · 4-bit PLE · `pass@1`）：AIME25 `83.33%`（`25/30`）· MATH-500 L5 `91.04%`（`122/134`，原始正则 `88.81%`）· GPQA Diamond `72.22%`（`143/198`）· MMLU-Pro `76.67%`（`322/420`）· 四榜均分 `80.82%`（实测 `95.6–98.9 tok/s`）** · **8 套开源基准（`32,768` tok）：`same-top 86.38%` / `KLD 0.2039`** · DGX Spark **`96–110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GB M4 **`34.35 tok/s`**（`0 swaps`）

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## 核心指标（`unified_ab_v1` 极简体积最终形态）

*全篇体积统一采用标准十进制 **`GB`（`10⁹` 字节）/ `MB`（`10⁶` 字节）**，与 Hugging Face、ModelScope 及 Unsloth 口径一致。*

| 指标维度 | 最新实测 | 说明 |
|---|---|---|
| **部署总体积** | **`22.72 GB`** 纯文本（含视觉 **`23.61 GB`**）<br>不含 PLE/MTP 仅 **`11.85 GB`** | `12.13 GB` 只读基座（含 `+0.31 GB` MTP）+ `10.56 GB` 4-bit `IQ4_NL` PLE + **`26.40 MB`** 统一外挂（较 `v6` `112.80 MB` 缩小 **`4.27×`**；`+ 0.89 GB` 动态视觉） |
| **官方 128K 思考推理四榜（`unified_ab_v1`，4-bit PLE）** | **四榜均分 `80.82%`** *（原始正则 `80.26%`）*<br>AIME25 **`83.33%`** · MATH-500 L5 **`91.04%`** · GPQA **`72.22%`** · MMLU-Pro **`76.67%`** | Qwen4 官方 Thinking Mode（`xhigh`、`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`、`max_tokens=131072`、`pass@1`、原生 MTP `k=2` ON）：**`100.0%`** 思考正常闭合、`0` 空答、DGX Spark 稳态 **`95.6–98.9 tok/s`** |
| **开源基准保真度（8 集 `32,768` tok）** | **`86.38%`** `same-top` · **`KLD 0.2039`**（`cal=off`）<br>**`86.12%`** `same-top` · **`KLD 0.2107`**（`cal=on`） | 对拍 BF16 原件（共享 `IQ4_NL` PLE，与 Unsloth KLD 同口径）：8/8 未见开源集 KLD 净降 `-16.5%`（16K WikiText-2：`0.2734 / 80.58%`，降 `-19.9%`；裸基座：`85.48% / 0.2442`） |
| **防死环与前沿盲测门（`Gate 3 / 3B`, `<think>` ON）** | Gate 3 **`8/8`**（`0` 守护）· Gate 3B **`33/39 (84.62%)`** | 盲测探针（`temp=0`、原生 MTP ON）：**数学 `12/12`** · **MCQ `12/12`** · **编程 `9/15`** · 犹豫词 **`94 < BF16 110 (0.855×)`** · **`103.62 tok/s`** |
| **动态视觉侧车（`Qwen4-ViT`）** | **`0.89 GB`** 侧车 · 空闲 **`0 MB`** 显存 | 零参数自动挂载，`0.9994` cos（vs BF16 ViT）· L4 `1.67 s`（双图 `2.03 s`）/ M4 `28.5 s` |
| **未审核 / 过度拒答校准（`④ svd2`）** | **`90.63%`** 良性有效作答（`29/32`）· **`28/32`** 正常收口 | **`1.31 MB`**（`rank=2` QR+SVD，较 `v6` 缩小 `2×`、较 `v1` 缩小 `16×`）· **`24/24（100%）`** 硬安全红线零退化拒答（`24/24` 收口） |
| **DGX Spark（GB10 · CUDA）** | **`95.6–104.7 tok/s`** 官方 Thinking（`k=2`）<br>**`103.6–110.7 tok/s`** 贪心 · **`2,490.3 tok/s`** 预填 | 精确两趟 `top_k/top_p` CUDA 快速采样 + Qwen4 原生 MTP `k=2` CUDA Graph · 即使在 `85K–125K` 长上下文仍稳定保持 `~98–101 tok/s` |
| **NVIDIA L4（24 GB · CUDA）** | **`92.84 tok/s`** 解码 · **`2,761.5 tok/s`** 预填 | `14.51 GB` 峰值显存 + 字典常驻内存 · **0 字节差** MTP 一致（`K=192` 参考栈） |
| **Apple M4（16 GB · Metal）** | **`34.35 tok/s`** 解码 · **`141.5 tok/s`** 预填 | `16 GB` 内存全程 **`0 swaps`**（`F_NOCACHE` 直读 SSD 字典） |

## 多家量化竞品对比（六图总览 + 完整数据明细）

![Qwen4-35B-A3B 多家量化竞品六图对比](docs/img/qwen4_6panel_comparison.png)

### 一、128K 官方深度思考推理四榜对比（YoungAi 1-bit vs. Unsloth / GSQ-RCO / Atom / Exl3）

*评测口径透明说明：竞品数据均摘自 [Unsloth Dynamic 3.5 官方 Qwen4-35B-A3B 评测](https://unsloth.ai/docs/models/qwen4)，竞品在推理测试中均挂接 **未量化的 `40.96 GB` BF16 Engram**（实机总计 `~53–55 GB`）并采用 `avg@16/8/4/2`（且未将 1-bit `UD-IQ1_S/M` 列入推理对比）。**YoungAi 1-bit** 全程在真实本地部署态 **4-bit `IQ4_NL` PLE（`10.56 GB`，纯文本总计仅 `22.72 GB`，不含 PLE/MTP 为 `11.85 GB`）** 下以单次 `pass@1` 跑完官方 Thinking Mode（`xhigh`, `temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, `max_tokens=131072`, 原生 MTP `k=2` ON）。其中 `MATH-500 L5` 人工复核准确率为 `91.04%`（`122/134`，核验出 3 题等价数学格式误判；自动正则原始分 `88.81%`, `119/134`，原始四榜均分 `80.26%`）；`MMLU-Pro` 为 14 学科分层抽样 420 题（`30 题/学科`, `seed=42`，14 学科完整明细见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md)）。*

| 方案 / 量化档位 | 不含 PLE+MTP 体积 | PLE / Engram | 纯文本总计 | 四榜均分 | AIME25 | GPQA Diamond | MATH-500 L5 | MMLU-Pro |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **官方 FP8 基线** | `~35 GB` | `40.96 GB` BF16 | `~76 GB` | **`93.48%`** | `100.00%` | `88.89%` | `99.25%` | `85.79%` |
| **YoungAi `1-bit`（`unified_ab_v1`）** *（pass@1）* | **`11.85 GB`** | **`10.56 GB` 4-bit `IQ4_NL`** | **`22.72 GB`** | **`80.82%`** *（原始 `80.26%`）* | **`83.33%`** (`25/30`) | **`72.22%`** (`143/198`) | **`91.04%`** *（原始 `88.81%`）* | **`76.67%`** (`322/420`) |
| Unsloth Un3.5 `UD-IQ2_XS` | `12.5 GB` | `40.96 GB` BF16 | `~53.5 GB` | `91.13%` | `94.79%` | `85.86%` | `98.51%` | `85.37%` |
| Exl3 `exl3-2.65` | `12.7 GB` | `40.96 GB` BF16 | `~53.7 GB` | `90.67%` | `94.58%` | `86.24%` | `97.39%` | `84.46%` |
| GSQ-RCO `IQ2_S` | `12.9 GB` | `40.96 GB` BF16 | `~53.9 GB` | `89.24%` | `92.08%` | `84.34%` | `96.83%` | `83.71%` |
| GSQ-RCO `Q2_K_XL` | `14.0 GB` | `40.96 GB` BF16 | `~55.0 GB` | `90.68%` | `93.75%` | `86.81%` | `97.20%` | `84.95%` |
| Atom `AD-IQ1` | `14.6 GB` | `40.96 GB` BF16 | `~55.6 GB` | `91.32%` | `96.88%` | `86.87%` | `97.57%` | `83.96%` |
| Unsloth Un3.5 `UD-Q2_K_XL` | `15.7 GB` | `40.96 GB` BF16 | `~56.7 GB` | `91.98%` | `96.67%` | `87.50%` | `98.32%` | `85.45%` |
| Exl3 `exl3-3.65` | `17.0 GB` | `40.96 GB` BF16 | `~58.0 GB` | `91.46%` | `95.62%` | `86.55%` | `97.76%` | `85.91%` |
| GSQ-RCO `Q3_K_XL` | `18.3 GB` | `40.96 GB` BF16 | `~59.3 GB` | `91.91%` | `95.83%` | `86.93%` | `99.07%` | `85.79%` |
| Atom `AD-25.49GB` | `19.7 GB` | `40.96 GB` BF16 | `~60.7 GB` | `91.97%` | `95.83%` | `87.82%` | `98.51%` | `85.74%` |
| Unsloth Un3.5 `UD-Q4_K_XL` | `24.5 GB` | `40.96 GB` BF16 | `~65.5 GB` | `92.35%` | `96.87%` | `87.84%` | `98.60%` | `86.08%` |
| Unsloth Un3.5 `UD-Q8_K_XL` | `39.9 GB` | `40.96 GB` BF16 | `~80.9 GB` | `92.53%` | `97.15%` | `88.11%` | `98.69%` | `86.19%` |

*（20 档全量多家对比表与 MMLU-Pro 14 学科完整明细见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md)。）*

### 二、开源标准语料 `KLD` 与 `same-top` 对比（统一十进制 `GB` · 同用 4-bit `IQ4_NL` PLE/Engram）

![Qwen4-35B-A3B 开源语料 KLD 与 same-top 对比](docs/img/qwen4_os_kld_sametop.png)

*Unsloth 数据源自 [Unsloth 官方 Qwen4-35B-A3B 量化表](https://unsloth.ai/docs/models/qwen4)（11 套开源测试集，GGUF 含 MTP + `11.52 GB` Engram，共用 4-bit `IQ4_NL` Engram）。YoungAi 数据实测于 8 套 Hugging Face 开源测试集（`32,768` token，BF16 原件 + 同款 4-bit `IQ4_NL` PLE，分集明细见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md)）。*

| 模型（纯文本，统一十进制 `GB`） | 主体 GGUF（含 MTP） | PLE / Engram | 纯文本总体积 | 多域 Mean `KLD` ↓ | 多域 `same-top` ↑ |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` *（11 开源集）* | `10.37 GB` | `11.52 GB` | `21.89 GB` | `0.3008` | `80.10%` |
| Unsloth `UD-IQ1_M` *（11 开源集）* | `11.46 GB` | `11.52 GB` | `22.98 GB` | `0.2458` | `81.99%` |
| **YoungAi `1bit` 裸基座** *（8 开源集）* | `12.13 GB` | `10.56 GB` | `22.69 GB` | `0.2442` | `85.48%` |
| **YoungAi `unified_ab_v1`（`cal=off`）** *（8 开源集）* | **`12.13 GB` + `25.09 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2039`** | **`86.38%`** |
| **YoungAi `unified_ab_v1 + ④`（`cal=on`）** *（8 开源集）* | **`12.13 GB` + `26.40 MB`** | **`10.56 GB`** | **`22.72 GB`** | **`0.2107`** | **`86.12%`** |
| Unsloth `UD-IQ2_XXS` *（11 开源集）* | `12.40 GB` | `11.52 GB` | `23.92 GB` | `0.1935` | `84.00%` |
| Unsloth `UD-IQ2_XS` *（11 开源集）* | `13.00 GB` | `11.52 GB` | `24.52 GB` | `0.1616` | `85.42%` |

## Qwen4 官方默认配置（已内置于引擎与客户端）

`young-server`、`young-cli` 及 Web/CLI 客户端针对 Qwen4-35B-A3B 均默认对齐官方推荐配置（DeepSeek V4.1 默认配置完全隔离不受影响）：

- **Thinking Mode 采样参数**：`temperature=1.0`、`top_p=0.95`、`top_k=20`、`min_p=0.0`、`presence_penalty=0.0`、`repetition_penalty=1.0`（`reasoning_effort=xhigh` 映射为 `DS4_THINK_MAX`）。底层已接入精确两趟 `T_K` 定理 `top_k/top_p` CUDA 快速采样与 Qwen4 原生 MTP `k=2` CUDA Graph，DGX Spark 官方思考模式吞吐稳态达 **`96–105 tok/s`**。
- **充足输出长度（`1M` 上下文内独立预算）**：未传 `max_tokens` 时自动按官方上限分段护航——**深度思考内容 `262,144` token** + **最终回复 `131,072` token**（合计 `393,216` token，同步通过 `/v1/models` 暴露）。
- **长视频理解与抽帧预处理默认值**：`/v1/models` 同步暴露 Qwen4 官方 `default_video_preprocessor` 元数据（`longest_edge: 469762048` 对应 `224k` 视频 token、`shortest_edge: 4096`、`fps: 2`、`do_sample_frames: true`、`num_frames: -1`）。*（说明：`young-server` 当前通过 `Qwen4-ViT` 原生解码文本与静态 `image_url`/`image` 图片；若在 vLLM/SGLang 中跑小时级视频抽帧，可传 `--media-io-kwargs '{"video": {"num_frames": -1}}'` 与 `extra_body={"mm_processor_kwargs": {"fps": 2, "do_sample_frames": True}}`。）*

## 核心思路：极简体积统一反修（零推理核改动 · 零额外延迟）

全部组件置于主 GGUF 同目录自动挂载，不改动 1-bit 平权基座任何字节、不改动 Q4_K 注意力（GDN/QSA）与共享 MLP 主干：

- **① 平权量化只读基座与字典表（`22.69 GB`）**：全 40 层均衡 `DQVL v4` / `q4_K` 压缩，将原生量化 MTP（`+0.31 GB`）直接编入单文件 `Qwen4-35B-A3B-1bit.gguf`（`12.13 GB`），配合 `10.56 GB` `IQ4_NL` PLE 字典表的 RAM/SSD 动态分层调度。
- **② 统一极简体积 A+B 反修侧车（`25.09 MB`，较 `v6` 缩小 `4.39×`）**：将 40 层逐专家 `W_down` 行增益（`gr`，`11.14 MB` `FP4x32`）、40 层低秩放大器（`K=160`，`13.93 MB` `FP4x32`）与 24 层路由偏置（`rb`，`24.8 KB`）合一为单目录侧车，并在 891 条（`~907K` token、`maxlen=4096`）无泄漏多域 FP 语料上以 **对称 `0.5·KL + 0.5·2·JSD`**（`rb_jsd=0.5`, `dec_boost=2.0`, `hesit_kl=1.5`）端到端联合训练——8 套公认开源集平均 KLD 净降 **`-16.5%`**（`0.2442 → 0.2039`）、`same-top` 净升 **`+0.90 pp`**（`85.48% → 86.38%`），且零额外推理开销。
- **④ QR+SVD 降秩未审核校准（`1.31 MB`, `rank=2`）**：在统一 ② 之上从零重蒸馏（通过 `base.fnv` 强校验），再做精确 QR+SVD 截断至 `rank=2`（保留 `89.0%` Frobenius 能量，总秩 `K=162`），剥离高阶过拟合噪声，做到 Gate 3 **`8/8`** 全对、`0` 死环守护的同时将良性正常收口率拉至 **`28/32`**、红线 **`24/24（100%）`** 拦截。
- **⑤ 零常驻动态视觉侧车（`Qwen4-35B-A3B-1bit.vision.gguf`, `0.89 GB`）**：自动按需 `mmap` 挂载，纯文本请求零显存/内存常驻；来图时分块流式执行 27 层 ViT 与 3D M-RoPE（同步贯穿 MTP），算完立即释放显存并丢弃页缓存。

## 快速开始

一键安装运行（原生支持 **Apple Silicon Mac 16 GB+ Metal** 与 **NVIDIA DGX Spark CUDA 13**，免编译开箱即用，零参数自动启用多模态识图与完整外挂栈）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 自动下好平台引擎 + ~23.6 GB 完整栈（含动态视觉）并启动 API 服务 (:8000)
bash install.sh chat     # 启动交互式命令行对话（或 bash install.sh chat -p "你好"）
```

从当前 `qianwen-data` 分支源码编译（内置官方 Thinking Mode `top_k/top_p` + MTP `k=2` 加速引擎与 `262K/131K` 默认上限）：

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

全量 20 档竞品明细表、MMLU-Pro 14 学科完整细分、8 集开源 KLD / same-top 明细表、精确字节账本与复现脚本见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md)、[`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)、[`quant/scripts/qwen4_eval/open_source_kld/`](quant/scripts/qwen4_eval/open_source_kld/) 与 [`quant/scripts/qwen4_eval/unified_ab_v1/`](quant/scripts/qwen4_eval/unified_ab_v1/)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
