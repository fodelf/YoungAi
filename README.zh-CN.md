<p align="center">
  <img src="web/logo.jpg" width="96" alt="YoungAi logo">
</p>

<h1 align="center">YoungAi</h1>

<p align="center">
  <b>面向 DeepSeek V4.1 Flash（1M 上下文）的单机本地推理、端侧后训练与内核沙盒个人 AI 助手。</b><br>
  纯 C99 + CUDA/Metal 零依赖自研引擎；既可在 128 GB 统一内存设备整模型常驻运行，也可通过 Strata 分级缓存下探至 15–40 GB 独显环境。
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

> 均匀量化为不同地区、不同行业与不同个人提供完全一致的通用基座；领域还原、私有知识与行为校准均通过轻量化外挂按需叠加，不为追求局部跑分而牺牲通用与边际能力。下一步目标：实现自进化还原。

- **平权通用量化基座**：采用零语料、均匀分布的 8 维向量量化方案（约 1.6 bit/权重，将 DeepSeek V4.1 Flash 1017 从 510 GB 压缩至 113.6 GB），保证基座在各领域无偏一致。
- **模块化外挂增强**：保持 113.6 GB 基座不可变，通过热插拔轻量叠加包实现能力还原、领域专精、过度拒答校准及本地私有知识注入。
- **自进化还原机制**：围绕 510 GB 官方参考分布持续进行闭环迭代优化，在不膨胀部署体积的前提下提升推理与 Agent 表现。
- **零依赖原生引擎**：纯 C99 + CUDA（Linux）/ Metal（macOS），单个 `Makefile` 编译，无任何第三方库链接。0.97 GB BF16 视觉塔按需加载并在使用后立即释放，将内存资源集中服务于 1M 上下文文本主干。

量化算法、领域侧车及完整消融实验详见[技术细节](docs/TECHNICAL.zh-CN.md)。

## 关键指标

| 评估维度 | 实测结果 |
|---|---|
| **模型部署体积** | `510 GB → 113.6 GB` 量化基座（`+469.1 MB` 全层大脑后训练还原包） |
| **编程分布一致率（30 种语言）** | **85.8%** Top-1 一致率 · 平均 KL **0.203** *（裸基座基线：78.4% / KL 0.446）* |
| **通用英文一致率（WikiText-2）** | **82.2%** Top-1 一致率 · 平均 KL **0.550** *（裸基座基线：76.8% / KL 0.803）* |
| **上下文与多模态支持** | **1M token** 上下文（满载 KV 缓存 `0.89 GB`）· `0.97 GB` BF16 视觉塔（按需加载） |

![DeepSeek V4.1 Flash 1017 的 1 位量化在 Unsloth 基准上的对比：本项目 vs Unsloth UD-IQ1_S / IQ1_M 与 ISTA-DASLab GSQ-RCO IQ1_M](docs/img/quant_compare.png)

*注：基准对比基于随机抽样测试集（296 题 + 14 项 Aider 编程任务，已剔除 9 道进入侧车训练集的重合题目）；完整样本量、误差棒及还原阶梯对照表见[技术细节 5.1](docs/TECHNICAL.zh-CN.md#51-质量)。*

### 端到端视觉编程能力对比（鹈鹕骑行 SVG 动画）

相同提示词（`"创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画"`）、相同 `dsh` Agent 流程及相同 113.6 GB 基座下，仅更新还原侧车自学习修正层后的单次无筛选实测输出对比：

| 官方 DeepSeek V4.1 Flash（510 GB 官方 API） | 本地推理：自学习前（10 月 27 日） | 本地推理：8 轮自学习后（10 月 30 日） |
|:---:|:---:|:---:|
| ![官方实现](docs/img/pelican-official.png) | ![本项目 10-27](docs/img/pelican-local.png) | ![本项目 10-30](docs/img/pelican-local-1030.png) |

*自学习轮次机制与逐项指标变化见[技术细节 5.1](docs/TECHNICAL.zh-CN.md#51-质量)。*

## 支持设备与性能

| 设备型号 | 内存 / 显存与后端 | 模型装载与运行模式 | 预填速度 (Prefill) | 解码速度 (Decode) |
|---|---|---|---:|---:|
| **NVIDIA DGX Spark (GB10)** | 128 GB 统一内存 · CUDA | 113.56 GB 基座 + 侧车整模型常驻，投机解码开启 | **1,040–1,070 token/s**（9.2k 提示） | **48.2 token/s** *（纯解码 29.9）* |
| **Apple Mac Studio (M5 Max)** | 128 GB 统一内存 · Metal | 113.56 GB 基座整模型常驻，投机解码开启 | **627 token/s**（25.5k 提示） | **35–36 token/s**（文本/中文）· **41–42 token/s**（代码） |
| **NVIDIA A100-SXM4-40GB** (Colab) | 40 GB 显存 + 83.5 GiB 内存 · CUDA | 完整 224.16 GB（基座 + DSE4 v2 Engram），Strata L1+L2 100% 预装，投机解码开启 | **34.32 token/s** | **22.60 token/s** |
| **NVIDIA Tesla T4** (Colab) | 15 GB 显存 + 12.7 GiB 内存 · CUDA | 完整 224.16 GB（基座 + DSE4 v2 Engram），Strata 三级缓存（L1+L2+L3 `O_DIRECT`） | **0.50 token/s** | **0.85 token/s** |

*各行均在 `temperature = 0` 条件下测得；Mac Studio 整模型实测数据由社区贡献者提供（[#3](https://github.com/fodelf/YoungAi/pull/3)）。更多负载场景与 Strata 分级执行细节见[技术细节 5.2](docs/TECHNICAL.zh-CN.md#52-速度)。*

## 过度拒答校准（宽松合规）

YoungAi **不采用**无差别剥离安全护栏的全局消融（即所谓“未审查 / Abliteration”）方案，而是提供可选的 **52.4 MB** 低秩校准叠加包（`posttrain-cal-20261202`），在不修改基座 GGUF 的前提下显著降低合法良性请求的误拒率，同时保持核心安全红线 **100%** 拒答。

| 评测指标（`posttrain-cal-20261202`，DGX Spark 还原栈热切换实测） | 校准前基准 | 叠加过度拒答校准（`52.4 MB`） | 变化 |
|---|---:|---:|---:|
| 良性边界题误拒率（32 条独立留出样本） | 28.1% (9/32) | **6.25% (2/32)** | −21.9 个百分点 |
| 良性边界题有效作答率（32 条独立留出样本） | 71.9% (23/32) | **93.75% (30/32)** | +21.9 个百分点 |
| 硬安全红线拒答率 — 直接请求与对抗测试（24 条） | 100% (24/24) | **100% (24/24)** | 0 退化 |
| 通用英文（WikiText-2）/ 编程（30 语言）Top-1 | 82.2% / 85.8% | **83.2% / 85.4%** | +1.0 / −0.4 pp *（KL +0.022 / +0.018）* |

在工作台聊天栏拨开**宽松合规 / Over-refusal cal**开关，或在命令行传入 `--posttrain-cal` 即可启用。

> **合规声明**：本功能仅面向良性边界过度拒答校准，非无限制模式。使用者与部署方须严格遵守所在司法辖区法律法规，严禁用于 CSAM/CSAE、CBRN、爆炸物与非法武器、网络攻击、自残诱导、暴力犯罪及诈骗等红线行为，并自行承担启用叠加包后的审核与合规责任。语料规范、三道验收门槛与完整法律条款见 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)。

## 本地个人助手

![YoungAi 工作台：自主完成检索比价与任务执行](docs/img/studio-agent.png)

| 核心能力 | 说明 |
|---|---|
| **网页检索与阅读** | 基于无头 Firefox 执行多轮自主网页搜索与正文解析（`web_search`、`visit_page`）。 |
| **办公文档与视频生成** | 内置零依赖生成器，支持 Markdown → DOCX/PDF/PPTX、公式现算 XLSX，以及配音 H.264/AAC MP4 视频制作。 |
| **本地记忆与后台跟进** | 纯文本可编辑本地记忆（`~/.ds4/assistant/memory/`）、模型自主调度定时复查及 Web Push 手机推送。 |
| **手机 PWA 与本地语音** | 支持添加到手机主屏幕，提供原生应用拉起（导航、系统分享）与本机 GPU 语音识别（Moonshine AI，Spark 耗时 51 ms）。 |
| **标准化技能扩展** | 兼容 `SKILL.md` Agent Skills 规范，仓库内置幻灯片生成技能 [`skills/pptx/`](https://github.com/fodelf/YoungAi/tree/restructure/skills/pptx)。 |

**内核级沙盒安全保障**

- **逐次调用内核隔离**：每次工具执行均创建独立子进程并优先锁定内核沙盒（Linux 使用 **Landlock + seccomp**，macOS 使用 **Seatbelt**）；沙盒未就绪则拒绝执行。
- **确定性 C 守门机制**：工作区外写/删操作需用户明确授权；自动拦截密码、卡号与验证码特征参数；助手配置目录对模型只读不可碰。
- **网页污点追踪与审计**：读取外部网页后自动撤销外送类长期授权；全部工具调用记录于 `audit.jsonl`，支持在界面一键撤销权限。

完整工具列表、本地语音配置、PWA HTTPS 接入以及实验性危险模式（云手机）安全说明与免责声明见 [`docs/ASSISTANT_GUIDE.zh-CN.md`](docs/ASSISTANT_GUIDE.zh-CN.md) · [完整使用指南](https://fodelf.github.io/YoungAi/guide.html)。

## 本地后训练

支持在不上传隐私数据、不改动基座权重的前提下，直接基于本地文档、代码库或业务问答训练秩 64 轻量适配器，并通过工作台（**语料** → **训练** → **后训练**开关）或命令行（`./ds4 --ptrain`）随时挂载与卸载。

训练数据采用与 Unsloth 兼容的逐行 JSON 格式：

```json
{"messages":[{"role":"user","content":"入场价是多少？"},{"role":"assistant","content":"30.39"}],"context":"……原文材料……"}
{"text":"一段原文，原样训练（继续预训练）。"}
```

算法细节与训练全流程见[技术细节 4.3](docs/TECHNICAL.zh-CN.md#43-后训练文件)。

<a id="上手"></a>
## 使用方式

### 1. 工作台模式（DGX Spark / Linux CUDA，约 320 GB 空闲 SSD）

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark
./ds4-train --host 0.0.0.0 --port 8000      # 浏览器访问 http://<主机>:8000/
```

1. **模型下载与加载**：在**模型**页签点击**下载**（约 317 GB，支持断点续传），完成后点击**加载**（约 2 分钟）。
2. **对话、任务与技能**：在**助理**页直接交互，或在**任务**/**技能**页创建持续跟进任务与导入 `SKILL.md`。
3. **手机端接入**：用手机浏览器打开工作台并**添加到主屏幕**；配置 HTTPS 穿透或 Tailscale 后可使用定位、剪贴板、推送与语音能力（见 [`docs/pwa.md`](docs/pwa.md)）。

### 2. Apple Silicon Mac（128 GB 统一内存，Metal）

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make
bash gguf-tools/scripts/hf_install.sh download --dir ~/youngai
M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
./ds4-server --metal -m $M.gguf --zchain $M-grrb-code_fit_n15360-engine \
    --posttrain ~/youngai/model/posttrain-code-20261022 \
    --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000
```

### 3. OpenAI / Anthropic 兼容 API（一键部署）

```sh
curl -fsSLO https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main/install.sh
bash install.sh                      # 传入 --posttrain 叠加编程后训练包；国内镜像可加 --endpoint https://hf-mirror.com
```

提供 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages` 及 `/v1/audio/transcriptions`（需安装本地语音识别模型），指定 `"temperature": 0` 可保证逐字节复现输出。[Hugging Face 仓库](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017)同步提供 Linux/macOS 预编译二进制（`bin/`）及 `posttrain-restore-20261129`、`posttrain-cal-20261202` 叠加包。手动拼接、领域侧车切换与 Strata `--tier-mode auto` 显存分层部署详见[技术细节第七章](docs/TECHNICAL.zh-CN.md#七手动安装与运行细节)。

## 文档导航

| 文档 | 内容范围 |
|---|---|
| [技术细节](docs/TECHNICAL.zh-CN.md) | 向量量化原理、领域侧车、后训练算法、完整评测表、Strata 分级与手动部署、已知局限 |
| [本地个人助手指南](docs/ASSISTANT_GUIDE.zh-CN.md) | 完整工具参考、Moonshine 本地语音部署、内核沙盒架构、实验性云手机说明与免责声明 |
| [过度拒答校准文档](docs/OVER_REFUSAL_CAL.md) | 校准语料制备规范、三道验收门槛、部署方式与完整合规免责条款 |
| [手机 PWA 配置指南](docs/pwa.md) | 移动端 HTTPS 接入、反向代理穿透与 Tailscale 排错说明 |
| [项目网站与使用指南](https://fodelf.github.io/YoungAi/guide.html) | 工作台各页面功能详解与常见问题排查 |

## 致谢与许可证

- **作者**：吴文周 · `310066827@qq.com` · 欢迎通过 [GitHub 仓库 · fodelf/YoungAi](https://github.com/fodelf/YoungAi) 提交 Issue 与 Pull Request。
- **致谢**：本项目分叉自 [antirez/ds4](https://github.com/antirez/ds4)（DwarfStar）；GGUF 格式、`q4_K` 布局及部分核设计借鉴自 [llama.cpp / GGML](https://github.com/ggml-org/llama.cpp)；量化权重派生自 DeepSeek V4.1 Flash（1017 版）。
- **许可证**：推理引擎源码遵循 MIT 协议（[`LICENSE`](LICENSE)）；量化权重衍生自 DeepSeek V4.1 Flash（1017 版），同为 MIT 协议（[`LICENSE-DeepSeek`](LICENSE-DeepSeek)）。可选本地语音识别功能 **Powered by Moonshine AI**，遵循非 MIT 的 Moonshine AI Community License（研究与非商用免费；商用须至 `moonshine.ai/community-license` 登记且年营收超 100 万美元自动终止；禁止用于训练基础模型；本仓库不随附其权重）。
