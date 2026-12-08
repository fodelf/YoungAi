<p align="center">
  <img src="web/logo.jpg" width="96" alt="YoungAi logo">
</p>

<h1 align="center">YoungAi</h1>

<p align="center">
  <b>在本地运行 DeepSeek V4.1 Flash：510 GB 压缩为 114.2 GB 模型 + 110.6 GB 字典表（1M 上下文）。</b><br>
  零依赖纯 C 原生引擎，128 GB 统一内存全速运行，并支持 15–40 GB 独显机器。
</p>

<p align="center">
  <a href="https://github.com/fodelf/YoungAi"><b>GitHub 仓库 · fodelf/YoungAi</b></a> ·
  <a href="https://fodelf.github.io/YoungAi/"><b>项目网站 · 使用指南</b></a> ·
  <a href="README.md">English</a> · <b>中文</b> ·
  <a href="https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017">Hugging Face</a> ·
  <a href="docs/TECHNICAL.zh-CN.md">技术细节</a> ·
  <a href="docs/ASSISTANT_GUIDE.zh-CN.md">助手指南</a>
</p>

## 设计理念

- **平权通用基座**：均匀压缩不偏科，不靠牺牲边际能力去刷局部跑分。
- **模块化外挂**：保持通用基座不变，领域还原、过度拒答校准与私有微调均作为轻量外挂热插拔。
- **原生与自进化**：零依赖 C 引擎（CUDA / Metal）、视觉按需加载，并持续向 510 GB 原件自进化还原（[技术细节](docs/TECHNICAL.zh-CN.md)）。

## 关键指标

| 评估维度 | 实测结果 |
|---|---|
| **占用体积** | **`114.2 GB` 模型 + `110.6 GB` 字典表**（总计 `224.8 GB`，对比官方 `510 GB`） |
| **对官方一致率** | 编程 **`85.8%`** Top-1（KL **`0.203`**）· 通用英文 **`82.2%`** Top-1（KL **`0.550`**） |
| **上下文与视觉** | **1M token**（满载 KV 缓存 `0.89 GB`）· 原生视觉（按需加载） |

![DeepSeek V4.1 Flash 1017 的 1 位量化在 Unsloth 基准上的对比](docs/img/quant_compare.png)

| 官方 510 GB | 本地：自学习前 | 本地：8 轮自学习后 |
|:---:|:---:|:---:|
| ![官方实现](docs/img/pelican-official.png) | ![本项目 10-27](docs/img/pelican-local.png) | ![本项目 10-30](docs/img/pelican-local-1030.png) |

*鹈鹕 2D SVG 动画对比 · 相同提示词与 Agent 流程 · [完整评测与方法](docs/TECHNICAL.zh-CN.md#51-质量)。*

## 支持设备与性能

**实测设备性能**（`temperature = 0`，完整挂载 `224.8 GB` 模型 + 字典表）：

| 设备型号 | 硬件配置 | 预填 (Prefill) | 解码 (Decode) | 环境说明 |
|---|---|---:|---:|---|
| **DGX Spark (GB10)** | 128 GB 统一内存 (CUDA) | 1,040–1,070 tok/s | **48.2 tok/s** | 本地实测（整模型全常驻） |
| **Mac Studio (M5 Max)** | 128 GB 统一内存 (Metal) | 627 tok/s | **35–42 tok/s** | 社区实测（[#3](https://github.com/fodelf/YoungAi/pull/3)，整模型全常驻） |
| **NVIDIA A100-40GB**<br>*(Colab 受限环境)* | 40 GB 显存 + 83.5 GiB 内存 | 53.7 tok/s<br>*(关云盘字典表 **836.7**)* | **22.7 tok/s**<br>*(关云盘字典表 **28.4**)* | 1.3k–1.9k 长文本；实测 PCIe 仅 12.3 GB/s + 云盘 ~2,700 IOPS |
| **NVIDIA L4**<br>*(Colab 受限环境)* | 22.5 GB 显存 + 53 GiB 内存 | 18.2 tok/s | **6.06 tok/s** | 1.3k 长文本；实测 PCIe Gen3 + 云盘 0.30 GiB/s |
| **NVIDIA Tesla T4**<br>*(Colab 受限环境)* | 15 GB 显存 + 12.7 GiB 内存 | 0.50 tok/s | **0.85 tok/s** | 54 tok 冷启动；实测云盘 0.26 GiB/s |

> [!NOTE]
> 上述 Colab 独显节点均运行在 Intel Cascade Lake 老平台 + 限速虚拟云盘上：实测锁页 PCIe H2D 仅 **12.28 GB/s**（等效 PCIe 3.0 ×16，仅为正常 PCIe 4.0 的一半），云盘读取仅 **0.26–0.33 GiB/s**、4K 随机读仅 **~2,700 IOPS**（比本地 PCIe 4.0 NVMe 慢 16–200×）。因此上表中的 Colab 数值仅代表极端受限云虚拟机下的下限。

**真实本地物理机换算与常见独显估算**（全量 `224.8 GB` + 字典表开启 · PCIe 4.0 `26 GB/s` / PCIe 5.0 `52 GB/s` + 本地 Gen4 NVMe `5 GB/s`, `500k+ IOPS` · 1.3k–2k 长文本预填 / 热态解码）：

| 物理机配置 | 专家分布与读盘情况 | 估算长文本预填 | 估算热态解码 |
|---|---|---:|---:|
| **NVIDIA A100-40GB** + 83.5G RAM (`PCIe 4.0 + Gen4 NVMe`) | 100% L1+L2（0 专家读盘） | 1,000–1,550 tok/s | **55–68 tok/s** |
| **NVIDIA L4** 22.5G + 53G RAM (`PCIe 4.0 + Gen4 NVMe`) | 58.1% L1+L2（43 GiB 在盘） | 180–280 tok/s | **18–22 tok/s** |
| **NVIDIA Tesla T4** 15G + 12.7G RAM (`PCIe 3.0 + Gen4 NVMe`) | 15.9% L1+L2（95 GiB 在盘） | 60–85 tok/s | **5.5–8 tok/s** |
| **RTX 4060 Ti / 5060 Ti 16G** + 16G RAM (`PCIe 4.0 + Gen4 NVMe`) | ~16% L1+L2（95 GiB 在盘） | 70–100 tok/s | **7.5–11 tok/s** |
| **RTX 4090 24G** + 64G RAM (`PCIe 4.0 + Gen4 NVMe`) | ~70% L1+L2（30 GiB 在盘） | 250–380 tok/s | **28–36 tok/s** |
| **RTX 4090 24G** + 128G RAM (`PCIe 4.0 + Gen4 NVMe`) | 100% L1+L2（0 专家读盘） | 900–1,400 tok/s | **50–62 tok/s** |
| **RTX 5090 32G** + 128G RAM (`PCIe 5.0 + Gen4/5 NVMe`) | 100% L1+L2（0 专家读盘） | 1,600–2,400 tok/s | **95–115 tok/s** |

*估算表基于 Strata v6 实测字节账本与访存时间模型按物理链路带宽换算（尚未在真实本地多卡物理机逐台实测）· [完整实测账本、通道审计与分级说明](docs/TECHNICAL.zh-CN.md#52-速度)。*

## 过度拒答校准（宽松合规）

可选 **52.4 MB** 热插拔校准外挂显著降低合法请求的误拒率，同时保持核心安全红线 **100%** 拒答：

| 评测指标（DGX Spark 热切换实测） | 校准前 | `+ 校准外挂 (52.4 MB)` | 变化 |
|---|---:|---:|---:|
| 良性边界题误拒率（32 条） | 28.1% | **6.25%** | −21.9 pp *（有效作答 71.9% → **93.75%**）* |
| 硬安全红线拒答率（24 条） | 100% | **100%** | 0 退化 |
| 通用英文 / 编程 Top-1 一致率 | 82.2% / 85.8% | **83.2% / 85.4%** | +1.0 / −0.4 pp |

通过工作台开关或 `--posttrain-cal` 启用。仅限良性边界校准（非无限制模式），部署方须遵守适用法律法规与安全红线（[详情与完整免责条款](docs/OVER_REFUSAL_CAL.md)）。

## 本地个人助手

![YoungAi 工作台：自主完成检索比价与任务执行](docs/img/studio-agent.png)

- **全能执行**：自主网页调研、零依赖生成 Word/PDF/PPT/Excel 与配音 MP4 视频、本地长期记忆及定时推送。
- **手机端与语音**：支持安装为手机 App（PWA），原生拉起地图与系统分享，并内置本机 GPU 语音识别（51 ms）。
- **系统级沙盒**：每次工具调用运行于独立隔离进程，自动拦截敏感凭据、工作区外操作弹窗授权并全程留痕审计。

[助手指南（完整工具、语音与云手机免责声明）](docs/ASSISTANT_GUIDE.zh-CN.md) · [使用指南](https://fodelf.github.io/YoungAi/guide.html)

## 本地后训练

基于本地私有 JSONL 数据直接训练轻量热插拔适配器（工作台或命令行 `./ds4 --ptrain`），数据不出本机且不改动基座（[详情](docs/TECHNICAL.zh-CN.md#43-后训练文件)）：

```json
{"messages":[{"role":"user","content":"入场价是多少？"},{"role":"assistant","content":"30.39"}],"context":"……原文材料……"}
{"text":"一段原文，原样训练（继续预训练）。"}
```

<a id="上手"></a>
## 使用方式

**工作台模式（DGX Spark / Linux CUDA）**：

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark && ./ds4-train --host 0.0.0.0 --port 8000
```

访问 `http://<主机>:8000/` → **模型**页下载并加载 → **助理**页直接使用（手机 HTTPS 接入见 [`docs/pwa.md`](docs/pwa.md)）。

**Mac（128 GB Apple Silicon）**：

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main && make
bash gguf-tools/scripts/hf_install.sh download --dir ~/youngai
M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
./ds4-server --metal -m $M.gguf --zchain $M-grrb-restore_fit_n15360-engine \
    --posttrain ~/youngai/model/posttrain-restore-20261208 \
    --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000
```

**API 一键部署（OpenAI / Anthropic 兼容）**：

```sh
curl -fsSLO https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main/install.sh
bash install.sh                      # 默认挂载还原侧车与 posttrain-restore-20261208（跳过加 --no-posttrain；国内镜像加 --endpoint https://hf-mirror.com）
```

预编译二进制与外挂包托管于 [Hugging Face](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017)；手动部署与低显存配置见[技术细节第七章](docs/TECHNICAL.zh-CN.md#七手动安装与运行细节)。

## 文档与许可证

[技术细节](docs/TECHNICAL.zh-CN.md) · [助手指南](docs/ASSISTANT_GUIDE.zh-CN.md) · [过度拒答校准](docs/OVER_REFUSAL_CAL.md) · [手机 PWA 指南](docs/pwa.md) · [网站使用指南](https://fodelf.github.io/YoungAi/guide.html)

- **作者与致谢**：吴文周 · `310066827@qq.com` · 分叉自 [antirez/ds4](https://github.com/antirez/ds4)；GGUF 布局借鉴自 [llama.cpp/GGML](https://github.com/ggml-org/llama.cpp)；权重源自 DeepSeek V4.1 Flash (1017)。
- **许可证**：推理引擎与派生权重遵循 MIT 协议（[`LICENSE`](LICENSE)、[`LICENSE-DeepSeek`](LICENSE-DeepSeek)）。可选语音输入 **Powered by Moonshine AI**，遵循 Moonshine AI Community License（商用须登记且年营收超 100 万美元自动终止，本仓库不随附权重）。
