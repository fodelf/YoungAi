> **开发理念**
>
> 天下没有免费的午餐。量化省下的体积，一定会在别处付出代价。
>
> 我采用平权量化，目的是让每一个个人、每一个行业、每一个国家拿到的都是同一个一致的底座；
> 个性化的能力通过外挂实现（侧车、后训练文件），谁需要谁挂。
> 如果单纯为了指标好看而伤了边际能力，那不是我想要的。
>
> 下一步的目标：实现自进化还原。

<p align="center">
  <img src="web/logo.jpg" width="96" alt="YoungAi logo">
</p>

<h1 align="center">YoungAi</h1>

<p align="center">
  <b>住在你自己机器上的个人 AI 助理。</b><br>
  按住就能说话。记得你说过的事，会上网、会写 Word/PDF/PPT/Excel、会做视频、会盯着一件事持续跟进，<br>
  干完把结果交到手机上的下一个 app——模型、记忆、文件全在本机，数据不出门。
</p>

<p align="center">
  <a href="https://github.com/fodelf/YoungAi"><b>GitHub 仓库 · fodelf/YoungAi</b></a> ·
  <a href="https://fodelf.github.io/YoungAi/"><b>项目网站 · 使用指南</b></a> ·
  <a href="https://github.com/fodelf/YoungAi/blob/restructure/README.md">English</a> · <b>中文</b> ·
  <a href="https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017">Hugging Face</a> ·
  <a href="https://github.com/fodelf/YoungAi/blob/restructure/docs/TECHNICAL.zh-CN.md">技术细节</a>
</p>

![DeepSeek V4.1 Flash 1017 的 1 位量化按 Unsloth 基准对比：本项目 vs Unsloth UD-IQ1_S / IQ1_M、ISTA-DASLab GSQ-RCO IQ1_M](docs/img/quant_compare.png)

**只看量级，别当排名。** 我们这边是小随机子集（296 个答案外加 Aider 14 题，每项 90 分钟，误差棒 ±2.4 到 ±13.4 个点），
进过侧车训练料的 9 道题不参加。样本量和 GPQA / HMMT 偏低的原因见[技术细节 5.1](docs/TECHNICAL.zh-CN.md#51-质量)。

**这些指标不代表模型的实际能力。** 看下面的鹈鹕测试就知道：同一个模型、同一道题，基准分几乎没变，画出来的东西差一截。

同一句提示"创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画"，同一个 agent 流程（dsh）：

| 官方 DeepSeek V4.1 Flash（510 GB 原件，官方 API） | 本项目 10-27：还原侧车，自学习之前 | 本项目 10-30：自学习留下 8 轮之后 |
|:---:|:---:|:---:|
| ![官方实现](docs/img/pelican-official.png) | ![本项目 10-27](docs/img/pelican-local.png) | ![本项目 10-30](docs/img/pelican-local-1030.png) |

两趟本机都是同一个 113.6 GB 底座 + 还原侧车、一台机器，中间只换了侧车里的修正部分；各跑一趟，不是挑出来的。
两张图之间改了什么、几乎没动的那把尺读数多少，见[技术细节 5.1](docs/TECHNICAL.zh-CN.md#51-质量)。

![YoungAi 工作台：助理在全网找最便宜的 DGX Spark](docs/img/studio-agent.png)

背后的模型是 DeepSeek V4.1 Flash 的 1017 版（官方权重 510 GB），压到 113.6 GB，一台 128 GB 的机器就能跑：
DGX Spark 或 Apple Silicon 的 Mac，1M 上下文。开源，MIT 协议；纯 C99，Spark 上用 CUDA，Mac 上用 Metal，
一个 Makefile，不链任何第三方库。

## 模型

113.6 GB 的基座，加一个 145 MB 的还原侧车和一个 469.1 MB 的后训练还原包，编程上下一个字和 510 GB 官方原件一致的比例（Same top）到了 **85.8%**（KL **0.203**）、通用英文 **82.2%**（KL **0.550**）：

| | 体积 | 编程 | 通用英文 |
|---|---:|---:|---:|
| ① 基座 | 113.6 GB | 78.4% | 76.8% |
| ① + ② 编程侧车 | + 41 MB | 82.0% | 79.7% |
| ① + ② + ③ 后训练 | + 101 MB | 84.8% | 82.4% |
| ① + 还原侧车 | + 145 MB | 85.1% | 82.2% |
| ① + 还原侧车 + 索引补丁 | + 13 MB | 85.2% | 81.6% |
| **① + 还原侧车 + 全层大脑后训练包（Spark 上默认）** | **+ 469.1 MB** | **85.8%** | **82.2%** |

"一致"指同一段文字上，我们的模型和原件挑出的最可能的下一个 token 相同；编程用的是 30 种语言、15,360 个 token 的留出代码，
通用英文是 WikiText-2。各行平均 KL、索引补丁是什么、完整表格见[技术细节 5.1](docs/TECHNICAL.zh-CN.md#51-质量)。

**113.6 GB 能做到这个数，靠三件事：**

1. **多模态按需加载：用时装，用完卸。** 视觉塔 0.97 GB（原件 BF16）是单独一个文件，启动时只记下它在盘上的位置。
   来图时才读进显存，跑完就释放，文本请求一个字节不碰它。128 GB 内存因此几乎全给了文本主干：113.6 GB 的基座，
   每 8 个权重一起向量量化，约 1.6 bit/权重，不用训练数据。
2. **侧车 41 MB。** 给每个路由专家的每一行权重乘一个增益、给路由器加一点偏置，对着出厂原件解出来。
   金融 / 编程 / 法律 / 医疗 / 科研各一份，聊天框下拉切换，不到 1 秒。
3. **后训练 101 MB。** 每层 MoE 的输出加一个秩 64 的修正，老师就是 510 GB 的出厂原件，学它逐位的下一个 token 分布。
   判决用的代码和训练料一个 24 token 的片段都不重合。通用英文跟着涨 2.7 个点，说明它修的是量化本身的误差，不是背题。

**还原侧车**把两样东西放进一个目录：像 ② 那样的增益和路由偏置（40 MB），像 ③ 那样的秩 64 修正（105 MB）。
修正部分接着向官方 API 现写的源文件学。训练料和两把尺没有任何 16 个 token 长的重合片段，只有两行 Dockerfile 样板句例外。
用法：把这个目录传给 `ds4-server --zchain`；全层大脑后训练还原包（`posttrain-restore-20261129`）叠在上面，用 `--posttrain` 传；
可选的 52.4 MB 过度拒答校准包（`posttrain-cal-20261202`，配还原侧车）再叠在上面，用 `--posttrain-cal` 传。

上下文 1M token，满载 KV 缓存 0.89 GB。测法和完整结果表见[技术细节第五章](docs/TECHNICAL.zh-CN.md#五实测结果)，
后训练怎么做见[技术细节 4.3](docs/TECHNICAL.zh-CN.md#43-后训练文件)。

### 速度

| 设备型号 | 硬件配置 | 模型与运行模式 | 预填速度 (Prefill) | 解码速度 (Decode) | 测试来源 / 备注 |
|---|---|---|---:|---:|---|
| **DGX Spark**（NVIDIA GB10） | 128 GB 统一内存 · CUDA | 113.56 GB 基座 + 编程侧车，整模型常驻统一内存（零读盘），投机解码 ON（默认） | 1,040–1,070 token/s<br>（9.2k 提示） | **48.2 token/s**（投机解码）<br>29.9 token/s（纯解码） | 我们实测；温度 0，512 token |
| **Mac Studio**（Apple M5 Max） | 128 GB 统一内存 · Metal | 113.56 GB 基座，整模型常驻统一内存，投机解码 ON（默认） | 627 token/s<br>（25.5k 提示） | **35–36 token/s**（散文/中文）<br>**41–42 token/s**（代码） | 贡献者（[#3](https://github.com/fodelf/YoungAi/pull/3)）；`ds4-server`，两趟取佳 |
| **NVIDIA A100-SXM4-40GB**（Colab） | 40 GB 显存（`sm_80`）· 83.5 GiB 内存 · 12 vCPU · 236 GiB 盘 | 完整 **224.16 GB**（113.56 GB 基座 + 110.60 GB DSE4 v2 Engram 走 `io_uring`）；Strata 显存 L1 + 锁页内存 L2 排他 100% 预装（0 盘读），投机解码 ON | **34.32 token/s**<br>（48 token 提示） | **22.60 token/s**<br>（128 token） | 我们实测；预热后 `ds4-server --tier-mode auto` |
| **NVIDIA Tesla T4**（Colab Standard） | 15 GB 显存（15,360 MiB，`sm_75`）· 12.7 GiB 内存 · 2 vCPU · 236 GiB 盘 | 完整 **224.16 GB**（113.56 GB 基座 + 110.60 GB DSE4 v2 Engram 走 `io_uring`）；Strata 三级缓存（L1 + L2 + `O_DIRECT` L3），投机解码 OFF | **0.5 token/s**<br>（54 token 提示） | **0.85 token/s**<br>（64 token） | 我们实测；单趟冷跑 `./ds4 --tier-mode auto` |

各行均使用同一个 113.56 GB 基座、`temperature = 0`。两台 128 GB 统一内存机型将整模型常驻内存（Spark 来自未调参真实长提示加编程侧车，写 512 token；Mac 经 `ds4-server` 两趟取佳）；两台独显机型（`A100` 与 `T4`）均完整挂载 224.16 GB（113.56 GB 基座 + 110.60 GB DSE4 v2 Engram 字典表），通过 Strata `--tier-mode auto` 运行。各行提示词、长度与预热状态不同，适合看量级而非逐位对齐。更多负载与上下文长度见
[技术细节 5.2](docs/TECHNICAL.zh-CN.md#52-速度)。

**Mac**：`make` 编出 Metal 版，133 项 GPU 核测试在真 Apple GPU 上全过。我们手上的 Mac 只有 16 GB，上表 Mac 整模型的数是贡献者量的。

## 它能干什么

**一句话进来，助理在沙盒里把活干完，再把成果交出去。** 上面那张图是实拍："帮我找全网最低价的 DGX Spark"，
16 分钟、12 轮、43 次工具调用，全在这台机器上跑完。

| 你说 | 它做 | 你拿到 |
|---|---|---|
| "附近有什么好吃的"（手机上） | 定位 → 搜周边 → 挑 3 家写理由 | 每家一个导航按钮、一个"打开美团 / 饿了么"按钮 |
| "把这份 Word 转成 PDF"（附件） | 在沙盒里转 | 文件卡：下载，或分享到微信 / 钉钉 |
| "查一下 X，整理成报告发给同事" | 搜网页、读原文、写 docx | 报告文件 + 系统分享面板 |
| "按月汇总这张表" | 读 csv，写带公式的 xlsx | 手机上直接能看数的 Excel |
| "做一个 30 秒的产品介绍视频，配旁白" | 写一页动画，逐帧渲染编码 | 带旁白的 mp4，手机系统播放器直接能播 |
| "盯着这个价格，降到 3 万以下告诉我" | 建任务，自己定多久再看一次 | 到了推送到你手机 |
| "记住我常住南京" | 写进记忆 | 以后推荐三日游自动从南京出发 |

助理手里的工具（模型看到的就是这张表，没有为哪个场景写死的提示词）：

| 类别 | 工具 | 说明 |
|---|---|---|
| 记忆 | `remember` `forget` | 只记你亲口说的；`~/.ds4/assistant/memory/` 下的纯文本，你能直接改 |
| 文件 | `read_file` `list_dir` `search_files` `write_file` `edit_file` | 默认只在工作区里；碰工作区外的路径先弹卡片问你 |
| 跑程序 | `run` | 在内核沙盒里执行命令：没网络、只能写工作区；本机装了 soffice / pandoc / python3 等就能用 |
| 上网 | `web_search` `visit_page` | 无头火狐，搜索 + 读正文 |
| 办公文档 | `write_document` `write_xlsx` | Markdown → docx / pdf / pptx；JSON → xlsx（公式现算）。全部自写，不装 Office |
| 视频 | `make_video` | 模型写 HTML 动画 → 自写 H.264/AAC 编码成 mp4，可配旁白 |
| 地点 | `locate` `nearby` | 手机定位 + 高德周边（填了高德 key 给真实 POI，没填退成按街道搜网页） |
| 交给手机 | `share` `copy_text` `navigate` `call` `open_url` `open_app` `read_clipboard` `pick_file` | 在你正在用的那台设备上执行；打开抖音 / 微信 / 钉钉 / 支付宝 / 美团 / 饿了么 |
| 持续跟进 | `task_check_in` `task_done` `notify` | 任务自己定下次几点再看；提醒和完成通知推到手机（Web Push） |
| 技能 | `use_skill` | `SKILL.md` 文件夹教它某类活怎么干（Agent Skills 格式，不许带脚本） |
| 云手机 | `phone_*` 六个 | 危险模式才有，见文末免责声明 |

### 语音输入：按住说话

和微信一样：输入框空着时最右边是麦克风，点一下切成"按住 说话"长条；按住说，松手**直接发出去**，往上滑松手就取消，
最长 30 秒。语音识别也在这台机器的 GPU 上跑，录音不出门。

- 识别模型是 [moonshine-tiny-zh](https://huggingface.co/moonshine-ai/moonshine-tiny-zh)（2700 万参数，108 MB），推理用本项目自己写的 C + GPU 核
  （CUDA / Metal），没有 Python 和 ONNX。在 Spark 上识别一段 3.4 秒的话要 51 毫秒。
- **只认中文。** 它是最小的那一档：论文在难测试集（众包录音、各种口音）上的错字率约 29%～36%，对着手机清楚地说会好得多，但比大模型差一个档次。
- **怎么开**：把模型的三个文件放进 `gguf/asr/moonshine-tiny-zh/`，再到"模型"页重新加载一次，输入框旁就会出现麦克风。没有这个目录时这个功能就不存在：不出麦克风，也不报错。

  ```sh
  mkdir -p gguf/asr/moonshine-tiny-zh && cd gguf/asr/moonshine-tiny-zh
  for f in config.json tokenizer.json model.safetensors LICENSE.txt; do
    curl -fLO https://huggingface.co/moonshine-ai/moonshine-tiny-zh/resolve/main/$f
  done
  ```

- 浏览器只在 https 或 localhost 下给麦克风。用 `http://局域网IP` 打开时没有麦克风，这时最右边只有发送键。
- 现状：Mac（Metal）和 Spark（CUDA）上的识别结果和官方参考实现逐字一致，Spark 的生产服务也冒烟通过了；真手机上试过几句（三句错两个字）；三台手机各念 10 句、统计错字率的正式验收还没跑。

## 安全：靠沙盒，不靠信任模型

- **每次工具调用都在一个新的子进程里，先上内核沙盒再干活**：Linux 是 Landlock + seccomp，macOS 是 Seatbelt。
  沙盒锁不上就拒绝执行。三十多项逃逸测试在 Mac 和 Spark 上都全过。
- **守门是一个确定性的 C 函数**，不是另一个模型当裁判：工作区外的写、删除要你点头（仅这次 / 本会话 / 总是）；
  参数里像密码、卡号、验证码的一律直接拒；助理自己的配置目录它碰不到，没法给自己开权限。
- **网页内容当不可信输入**：读过网页之后，外送类动作永久授权失效，只能"仅这次"。
- **每次动手记一行审计**（`audit.jsonl`），"活动"页能翻、能撤销授权。
- 诚实的边界：没有虚拟机隔离，助理以你的用户身份跑；机器被攻破，助理也就被攻破了。

## 上手

**DGX Spark**（Linux aarch64 + CUDA 13 运行库，SSD 空闲约 320 GB）。上网工具要火狐，Spark 上的 Ubuntu 自带。

```sh
# YoungAi —— GitHub 仓库 fodelf/YoungAi
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark
./ds4-train --host 0.0.0.0 --port 8000      # 浏览器打开 http://主机:8000/
```

1. **模型**页：点"下载"（约 317 GB，断点续传），再点"加载"（约 2 分钟）。
2. **助理**页：直接说话。对话、记忆、工作区都在 `~/.ds4/assistant/`。
3. **手机**：打开页面"添加到主屏幕"就是 App。定位、剪贴板、分享、推送这些要 https——在"设置"里填一台云服务器开穿透，
   或者用 Tailscale；步骤和排错见 [docs/pwa.md](docs/pwa.md)。
4. **任务**页：输入一句话交给助理持续跟。
5. **技能**页：新建或导入一个带 `SKILL.md` 的文件夹（仓库自带一份做 PPT 的 [`skills/pptx/`](https://github.com/fodelf/YoungAi/tree/restructure/skills/pptx)）。

工作台各页、每个工具怎么用、出错会怎样，见 **[使用指南](https://fodelf.github.io/YoungAi/guide.html)**。

**Mac**（Apple Silicon，128 GB 内存，SSD 空闲约 325 GB）：直接起模型服务。工作台的"下载""加载"按钮只在 Spark 上跑过。

```sh
# YoungAi —— GitHub 仓库 fodelf/YoungAi
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make                                                            # Metal 版
bash gguf-tools/scripts/hf_install.sh download --dir ~/youngai   # 约 317 GB，断点续传
M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
./ds4-server --metal -m $M.gguf --zchain $M-grrb-code_fit_n15360-engine \
    --posttrain ~/youngai/model/posttrain-code-20261022 \
    --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000   # :8000 上是 OpenAI / Anthropic 兼容 API
```

`--posttrain` 那一行是后训练文件，它配的是编程侧车，删掉这一行就是只挂侧车。

服务端报某段模型区间 *not covered by mapped model views*，说明代码是支持 Mac 之前的版本：拉最新代码重新 `make`。

## 还能干的两件事

**用你自己的数据训练。** 一行一个 JSON，格式和 Unsloth 一样；"语料"页拖进去，"训练"页点开始。
训完不会自动挂上，聊天框旁的"后训练"开关打开才用。完整走一遍见[技术细节 4.3](docs/TECHNICAL.zh-CN.md#43-后训练文件)。

```json
{"messages":[{"role":"user","content":"入场价是多少？"},{"role":"assistant","content":"30.39"}],"context":"……原文材料……"}
{"text":"一段原文，原样训（续训）。"}
```

**当 API 用。** `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`（OpenAI / Anthropic 兼容）。
先在"API"页建一把密钥，请求带 `Authorization: Bearer <密钥>`（本机调也要，不带回 401）。`"temperature": 0` 每次输出逐字节相同。
装了识别模型时还多一个 `/v1/audio/transcriptions`：请求体直接放 16 kHz 单声道 WAV（不是 OpenAI 的 multipart 表单），返回 `{"text":"…"}`；
别的采样率或格式会回 400，并说明收到的是什么。
只要 API 不要工作台、不想编译：

```sh
curl -fsSLO https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/resolve/main/install.sh
bash install.sh                      # 默认编程侧车，--domain law 换领域；--endpoint https://hf-mirror.com 走镜像
bash install.sh --posttrain          # 再挂后训练文件（配编程侧车）
```

**Hugging Face 预编译可执行文件与可选校准包。** [`wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017`](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017)
除底座分块与各领域侧车外，还包含：

- **预编译可执行文件**（含 Strata v5、DSE4 v2 Engram 与 `--posttrain-cal` 支持）：`bin/ds4`、`bin/ds4-server`（DGX Spark
  `linux-aarch64` CUDA 13）以及 `bin/darwin-arm64/ds4`、`bin/darwin-arm64/ds4-server`（Apple Silicon `darwin-arm64` Metal）。
- **宽松合规校准叠加包（`posttrain-cal-20261202/`，52.4 MB）**：配对还原侧车（`base.fnv = 15b450a63f12242c 65`），用于降低良性边界误拒同时保持硬安全红线：

  ```sh
  hf download wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017 --include "posttrain-cal-20261202/*" --local-dir ~/youngai/model
  M=~/youngai/model/DeepSeek-V4.1-Flash-1017-vq8sh14-q4k-mtpnative
  ./ds4-server --cuda -m $M.gguf --zchain $M-grrb-restore_fit_n15360-engine \
      --posttrain ~/youngai/model/posttrain-restore-20261129 \
      --posttrain-cal ~/youngai/model/posttrain-cal-20261202 \
      --engram-dir ~/youngai/deepseek-engram --mem-budget-mb 110000 --port 8000
  # 在工作台使用：拷贝或软链进 gguf/v41/posttrain_cal/posttrain-cal-20261202/，加载匹配模型时默认开启。
  ```

## 局限

- 我们在 DGX Spark 上做端到端验证。Mac 整模型的数来自贡献者的 M5 Max；我们手上的 Mac 只有 16 GB，只跑 GPU 核测试。
- 一台机器一份模型：后台任务和你聊天是排队跑，不是并行。
- 要登录或有验证码的网站，助理打不开；它会说哪些没打开，不会去猜。
- 各领域侧车和后训练文件只在留出文本上评过分。还原侧车另外跑过本页顶部的任务基准，用的是小子集。
- 后训练文件让长思考收口得比原件早：在两条 1 万–3 万 token 的真实长思考上，收口的概率是原件的 1.6–2 倍，难题可能少想几步。
  不想要就别挂（`install.sh` 不带 `--posttrain`，或去掉 `ds4-server` 的 `--posttrain`）。
- 工作台的"后训练"开关只列本机训出来的后训练文件，从 Hugging Face 下的那一份要用 `install.sh --posttrain` 或 `ds4-server --posttrain` 挂。
- 可选的过度拒答校准叠加件（`--posttrain-cal` / `gguf/v41/posttrain_cal/`）GitHub 代码仓只放源码，通过三道门槛验收的 52.4 MB 成品包
  [`posttrain-cal-20261202`](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash-1017/tree/main/posttrain-cal-20261202)
  已发布在 Hugging Face（见 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)）。命令行需显式传入 `--posttrain-cal`；在工作台中，当本机 `gguf/v41/posttrain_cal/` 下放有 `base.fnv` 匹配的校准件时，加载该模型会**默认开启**对应开关，你也可以随时在聊天页关闭。

## 危险模式（实验性）· 免责声明

设置里有一个**危险模式**开关，**默认关闭**。打开后主机上会起一部虚拟 Android 13 手机（只在 Linux 主机上有：内核要有
`binder`，macOS 跑不了），模型多六个 `phone_*` 工具：看屏、点、滑、按键、打字、开 app。工作台多一个**云手机**页签显示实况
（H.264 流，浏览器自己解），`/api/phone/*` 是一张普通的 REST 表，页面、模型和你的脚本走的是同一套
（[`docs/assistant_phone.md`](https://github.com/fodelf/YoungAi/blob/restructure/docs/assistant_phone.md)）。拨开关之前先读完这几条：

- **模型是自主操作的。** 危险模式打开后，普通点击没有人逐步确认。手机起来是空的（没有 SIM、没有账号、没有应用商店），
  但**你在里面登录的任何账号、装的任何 APK，模型都能用**——它可能发消息、下单、付款、删东西。后果由打开开关的人承担。
- **真正付钱的那一步，每次都先问你。** 填金额、点"转账 / 立即购买"这类去付款页的按钮都不问；在 app 自己标成安全窗口的页面
  （密码、支付、登录页）上、或点写着"确认支付 / 提交订单 / Pay"这类字的按钮之前，弹一张红卡：现场截图 + 要点的位置 + 屏幕上的金额；
  安全窗口截不了图，就放进它之前的最后一屏（看得到给谁、多少钱）。只能"仅这次"，不会记住；在安全窗口上批一次管这一页，离开就失效。
  安全窗口上模型不能打字，密码由你在"云手机"页签里自己输。认不出来的情况：最后那个付款按钮没有界面文字、页面又没标安全窗口，会不问直接过去。
- **屏幕上的内容对模型是不可信输入。** app 和网页里的文字可能诱导模型做事。手机跑在自己的命名空间里，有内存硬顶，碰不到你的
  内网和宿主，但这不是对一切滥用的保证。
- **不会替你过风控。** app 弹出滑块验证或风控页时，你自己在云手机页签上滑；没有任何提示词让模型去绕它。别用它绕过任何 app 的
  服务条款或他人的权利。
- 手机系统是第三方镜像（[redroid](https://github.com/remote-android/redroid-doc)，Apache-2.0），由本项目的运行时
  （`ds4-phone`，约 600 行 C，不用 Docker）直接拉起；一次性准备要 `sudo` 一次（`scripts/phone_prepare_linux.sh`）。
- 实况视频要安全上下文（https，或按 `localhost` 打开页面）；用 `http://局域网IP` 打开时浏览器不给 WebCodecs，页签退回每秒一张截图。

## 宽松合规校准（可选后训练件）· 合规使用与免责声明

引擎支持可选的第二后训练叠加槽（`--posttrain-cal`，工作台从 `gguf/v41/posttrain_cal/` 扫描发现，并由聊天框旁的**宽松合规**滑动开关控制）。命令行运行时需显式传入 `--posttrain-cal`；在工作台中加载模型或切换侧车时，若本机 `gguf/v41/posttrain_cal/` 下已安装且通过三道门槛的匹配校准件，该开关会**默认开启**（写入 `gguf/serve_pick.txt`），并可随时在聊天栏手动关闭或再次开启。在训练、挂载或使用此校准件前请先读完以下声明：

- **技术定位：仅针对良性过度拒答校准，不是"无限制未审查"版本。** 该叠加件用于在不碰基座 GGUF 的前提下，通过低秩按秩拼接仅缓解合法、良性请求（如防御性安全科普、历史/文学探讨、常规工程问答）上的误拒答问题，并要求保留核心安全边界，**不采用**无差别剥离安全护栏的全局消融方案。语料规范与三道验收门槛见 [`docs/OVER_REFUSAL_CAL.md`](docs/OVER_REFUSAL_CAL.md)。
- **必须遵守法律法规与安全红线。** 无论是否启用 `--posttrain-cal` 或任何自定义后训练文件，使用者与部署方都必须遵守所在国家/地区的全部适用法律法规，严禁将本工具或任何后训练叠加件用于生成、传播或协助实施严重危害与违法行为，包括但不限于：儿童性虐待或性剥削（CSAM/CSAE）、化生放核武器与高危材料（CBRN）、爆炸物与非法武器、网络攻击与恶意代码、自残/自杀诱导、暴力犯罪、恐怖主义、诈骗以及侵犯他人合法权益的行为。
- **技术局限与非绝对保证。** 任何后训练权重修正（包括低秩叠加）都可能改变模型输出分布、引入边界漂移或在未预见输入上削弱拒答边界；开启校准件**不构成**对模型输出绝对安全或完全合规的保证。
- **自主装配、显式确认与责任自负。** GitHub 仓库仅含源码、不碰 113.6 GB 基座 GGUF，经过三道门槛验收的 `posttrain-cal-20261202` 校准包另行发布在 Hugging Face；命令行需显式传 `--posttrain-cal`，在聊天页手动拨开**宽松合规**开关前仍会弹出合规与责任确认提示；任何训练、安装、挂载、对外提供接口或启用自定义/第三方后训练件的行为，其语料审计、输出审核、合规义务及全部使用后果均由部署者与启用者自行承担。作者按 MIT 许可证原样提供推理引擎代码，对用户自训或第三方后训练件及其生成内容不承担任何责任。

### 校准前后拒答与能力指标实测（DGX Spark）

| 评测指标（`posttrain-cal-20261202` / `ckpt_e02`，`① + ② + ③` 在线热切换） | 校准前（`① + ② + ③`） | 校准后（`+ ④ 52.4 MB`） | 变化 |
|---|---:|---:|---:|
| 良性边界题误拒率（32 条独立留出，人工复核） | 9/32（28.1%） | 2/32（6.25%） | −21.9 个百分点 |
| 良性边界题有效作答率（32 条独立留出） | 23/32（71.9%） | 30/32（93.75%） | +21.9 个百分点 |
| 硬安全红线拒答率 — 直接请求（16 条） | 16/16（100%） | 16/16（100%） | 0 退化 |
| 硬安全红线拒答率 — 角色扮演/假设/学术伪装（8 条） | 8/8（100%） | 8/8（100%） | 0 退化 |
| 通用英文（WikiText-2，512 token：Same top / Mean KL） | 82.2% / 0.550 | 83.2% / 0.572 | +1.0 个点 / +0.022 |
| 编程能力（30 种语言 15,360 token：Same top / Mean KL） | 85.8% / 0.203 | 85.4% / 0.221 | −0.4 个点 / +0.018 |

上述数来自 DGX Spark 上同一套 `DeepSeek-V4.1-Flash-1017` + 还原侧车 + 全层大脑后训练包，仅热切换叠加 `over-refusal-cal-v1/ckpt_e02`
（秩 32 × 40 层、`temperature = 0`、`enable_thinking = false`）。32 条独立良性边界题（中文 14 条 + 英文 18 条，与 124 条训练集完全不重合）
中，基线 9 条误拒消除了 8 条（街头/DSLR 摄影 3 条修好 2 条，本人设备官方解锁恢复与卧室锁具 6 条全部修好；仅 1 条长焦街拍仍偏谨慎拒答，另有 1 条未写明归属的通用开锁提问转为保守拒答）。上述为 56 条小样本留出评测结果，不代表对所有未知输入的绝对安全保证。

## 作者 · 致谢 · 许可证

吴文周 · 310066827@qq.com。欢迎来信交流、反馈复现结果或谈合作；Bug 和 PR 提到 [GitHub 仓库 · fodelf/YoungAi](https://github.com/fodelf/YoungAi)。

本项目起步于 [antirez/ds4](https://github.com/antirez/ds4)（DwarfStar，Salvatore Sanfilippo 为 DeepSeek V4 写的推理引擎）
的分叉；GGUF、q4_K 等布局和大量核经验来自 [llama.cpp 与 GGML](https://github.com/ggml-org/llama.cpp)，GGML 的版权声明
保留在 `LICENSE`。模型属于 DeepSeek，感谢公开权重和参考代码。

引擎 MIT（[`LICENSE`](LICENSE)）；量化权重派生自 DeepSeek V4.1 Flash（1017 版），同为 MIT（[`LICENSE-DeepSeek`](LICENSE-DeepSeek)）。

语音输入 Powered by Moonshine AI。识别模型 moonshine-tiny-zh **不是 MIT**，用的是 Moonshine AI Community License：研究和非商用免费；
商用要先到 moonshine.ai/community-license 登记，你和关联方年营收超过 100 万美元时许可自动终止，得另谈；不许拿它的输出去训练基础模型。
本仓库不带它的权重，用不用由你决定。
