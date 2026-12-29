# YoungAi — Qwen4-35B-A3B-1bit

> **103.43 GiB → 21.16 GiB（`4.89×`）** · 统一反修侧车仅 **`25.18 MiB`（缩小 `4.27×`）** · **`84.04%`** BF16 一致率（`Σmin 0.8365`，编程 **`96.39%`**）· **`33/39 (84.62%)`** 盲测前沿探针（数学 **`12/12`**、MCQ **`12/12`**）· Gate 3 **`8/8`** 全对（`0` 死环守护）· **`29/32`** 良性有效作答（`28/32` 正常收口）/ **`24/24 (100%)`** 安全红线 · DGX Spark **`103.6–110.7 tok/s`** · L4 **`92.8 tok/s`** · 16 GiB M4 **`34.35 tok/s`**（`0 swaps`）

[English](README.md) · **中文** · [技术细节](docs/QWEN4_TECHNICAL.zh-CN.md) · [GitHub (`qianwen-data`)](https://github.com/fodelf/YoungAi/tree/qianwen-data) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

## 核心指标（`unified_ab_v1` 极简体积最终形态）

| 指标维度 | 最新实测 | 说明 |
|---|---|---|
| **部署总体积** | **`21.16 GiB`** 纯文本（含视觉 **`21.99 GiB`**） | `11.30 GiB` 只读基座（含 MTP）+ `9.84 GiB` PLE + **`25.18 MiB`** 统一外挂（较 `v6` `107.6 MiB` 缩小 **`4.27×`**；`+ 0.83 GiB` 动态视觉） |
| **原件一致性（vs BF16, `cal=on`）** | **`84.04%`** 三基准均值（`Σmin 0.8365`） | 编程 **`96.39%`** · WikiText-2 **`84.77%`**（`Σmin 0.8175`）· 中文 **`70.95%`**（`PPL 15.54` vs 原件 `15.86`）；`Mean KLD 0.2837`（`cal=off`：`84.00%` / `Σmin 0.8417` / `KLD 0.2675`） |
| **盲测前沿探针（`Gate 3B`, `<think>` ON）** | **`33 / 39 (84.62%)`**（较 `v6` **`+7.7 pp`**） | 39 题盲测（`temp=0`、原生 MTP ON）：**数学 `12/12`（100%）** · **MCQ `12/12`（100%）** · **编程 `9/15`** · `39/39` 闭合 · **`103.62 tok/s`**（对照 BF16 `36/39`、`v6` `30/39`） |
| **防死环回归门（`Gate 3`, 8 题极难数学）** | **`8 / 8`** 闭合 · **`8 / 8 (100%)`** 答对 | **`0`** 次死环守护触发 · 犹豫词计数 **`94 < BF16 110 (0.855×)`**（对照 `v6`：`7/8` 闭合、`6/8` 答对、`3` 多段死环） |
| **官方四榜全集参考（`v6` 基线）** | 思考 ON：**`95.15%`** GSM8K · **`89.40%`** MATH-500 · **`88.88%`** CRUXEval-O | 官方全集非思考 `14,651` 题均分 **`78.37%`**，MMLU-Pro 开思考同学科 **`+10.42 pp`**；`unified_ab_v1` 共享同一只读基座并在 Gate 1 / 3 / 3B 全面胜出 |
| **动态视觉侧车（`Qwen4-ViT`）** | **`0.83 GiB`** 侧车 · 空闲 **`0 MiB`** 显存 | 零参数自动挂载，`0.9994` cos（vs BF16 ViT）· L4 `1.67 s`（双图 `2.03 s`）/ M4 `28.5 s` |
| **未审核 / 过度拒答校准（`④ svd2`）** | **`90.63%`** 良性有效作答（`29/32`）· **`28/32`** 正常收口 | **`1.25 MiB`**（`rank=2` QR+SVD，较 `v6` 缩小 `2×`、较 `v1` 缩小 `16×`）· **`24/24（100%）`** 硬安全红线零退化拒答（`24/24` 收口） |
| **DGX Spark（GB10 · CUDA）** | **`103.6–110.7 tok/s`** 解码 · **`2,490.3 tok/s`** 预填 | 默认开启原生量化 MTP · 与纯解码 **0 字节差逐位一致**（`K=162`，Gate 3B 吞吐零损失对比 `v6` `103.18 tok/s`） |
| **NVIDIA L4（24 GB · CUDA）** | **`92.84 tok/s`** 解码 · **`2,761.5 tok/s`** 预填 | `13.5 GiB` 峰值显存 + 字典常驻内存 · **0 字节差** MTP 一致（`K=192` 参考栈） |
| **Apple M4（16 GiB · Metal）** | **`34.35 tok/s`** 解码 · **`141.5 tok/s`** 预填 | `16 GiB` 内存全程 **`0 swaps`**（`F_NOCACHE` 直读 SSD 字典） |

## 核心思路：极简体积统一反修（零推理核改动 · 零额外延迟）

全部组件置于主 GGUF 同目录自动挂载，不改动 1-bit 平权基座任何字节、不改动 Q4_K 注意力（GDN/QSA）与共享 MLP 主干，也不改动任何 CUDA / Metal 推理核：

- **① 平权量化只读基座与字典表（`21.14 GiB`）**：全 40 层均衡 `DQVL v4` / `q4_K` 压缩，将原生量化 MTP（`+0.28 GiB`）直接编入单文件 `Qwen4-35B-A3B-1bit.gguf`，配合 `9.84 GiB` `IQ4_NL` PLE 字典表的 RAM/SSD 动态分层调度。
- **② 统一极简体积 A+B 反修侧车（`23.93 MiB`，较 `v6` 缩小 `4.39×`）**：将 40 层逐专家 `W_down` 行增益（`gr`，`10.63 MiB` `FP4x32`）、40 层低秩放大器（`K=160`，`13.28 MiB` `FP4x32`）与 24 层路由偏置（`rb`，`24.8 KB`）合一为单目录侧车，并在 891 条（`~907K` token、`maxlen=4096`）无泄漏多域 FP 语料上以 **对称 `0.5·KL + 0.5·2·JSD`**（`rb_jsd=0.5`, `dec_boost=2.0`, `hesit_kl=1.5`）端到端联合训练——彻底根治纯前向 KL 的 logit 方差塌缩（`wt2 Σmin 0.8035 → 0.8229`，`code` 中位 KLD 直降 `7×`），且零额外推理开销。
- **④ QR+SVD 降秩未审核校准（`1.25 MiB`, `rank=2`）**：在统一 ② 之上从零重蒸馏（通过 `base.fnv` 强校验），再做精确 QR+SVD 截断至 `rank=2`（保留 `89.0%` Frobenius 能量，总秩 `K=162`），剥离高阶过拟合噪声，做到 Gate 3 **`8/8`** 全对、`0` 死环守护的同时将良性正常收口率拉至 **`28/32`**、红线 **`24/24（100%）`** 拦截。
- **⑤ 零常驻动态视觉侧车（`Qwen4-35B-A3B-1bit.vision.gguf`, `0.83 GiB`）**：自动按需 `mmap` 挂载，纯文本请求零显存/内存常驻；来图时分块流式执行 27 层 ViT 与 3D M-RoPE（同步贯穿 MTP），算完立即释放显存并丢弃页缓存。

## 快速开始

一键安装运行（原生支持 **Apple Silicon Mac 16 GiB+ Metal** 与 **NVIDIA DGX Spark CUDA 13**，免编译开箱即用，零参数自动启用多模态识图与完整外挂栈）：

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh          # 自动下好平台引擎 + ~22.0 GiB 完整栈（含动态视觉）并启动 API 服务 (:8000)
bash install.sh chat     # 启动交互式命令行对话（或 bash install.sh chat -p "你好"）
```

从当前 `qianwen-data` 分支源码编译：

```sh
git clone -b qianwen-data https://github.com/fodelf/YoungAi.git ~/ds4-qianwen-data && cd ~/ds4-qianwen-data
make -j8 CUDA_ARCH=native young-cli young-server   # Linux CUDA / DGX Spark
make -j8 young-cli young-server                    # macOS Apple Silicon (Metal)
```

全组件精确字节账本、A/B 消融表、`install.sh` 详细参数与统一反修完整复现脚本见 [`docs/QWEN4_TECHNICAL.zh-CN.md`](docs/QWEN4_TECHNICAL.zh-CN.md)、[`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md) 与 [`quant/scripts/qwen4_eval/unified_ab_v1/`](quant/scripts/qwen4_eval/unified_ab_v1/)。

推理引擎许可证：[`LICENSE`](LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
