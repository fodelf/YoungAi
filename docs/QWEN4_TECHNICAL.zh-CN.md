# YoungAi — Qwen4-35B-A3B-1bit 技术细节

[English](QWEN4_TECHNICAL.md) · **中文** · [返回 README](../README.zh-CN.md) · [GitHub (`qianwen`)](https://github.com/fodelf/YoungAi/tree/qianwen) · [Hugging Face](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF)

本页收录从简洁版 [README](../README.zh-CN.md) 拆出的完整工程细节：量化与外挂机制、全组件体积与内存驻留切分、DGX Spark / NVIDIA L4 / Apple M4 全量速度表、反修各阶段与过度拒答校准全表、可选覆盖参数，以及从 HF 原件重训复现流程。

## 一、设计理论：平权量化 + 能力外挂

- **平权量化（`①` 1-bit 不可变基座，含 MTP 共 `21.14 GiB`）**：全 40 层与 256 个路由专家均匀压缩，不靠牺牲边缘能力刷单一榜单：
  - **路由专家（`DQVL v4`）**：混合 `2.406 bpw`（`dim=4` 逐专家 F16 码本：注意力层 `L mod 4 == 3` 用 `nc=1024`，线性注意力 GDN 层用 `nc=512`），叠加激活敏感度加权 `cwx/cwh`（`alpha=0.5`）与 GPTVQ Cholesky 误差反馈（EF）重指派。
  - **致密骨架（`q4_K`）**：注意力 / GDN 投影、共享专家、`embed_tokens` 与 `lm_head` 统一使用 `q4_K`；Norm / 路由门控 / SSM 状态参数保留 F32/BF16。
  - **原生量化 MTP（`mtp.0`，`+0.28 GiB`，默认开启）**：将多词预测层直接量化进单文件 GGUF（256 专家 `DQVL v4 nc=1024 dim=4` `cos=0.9714`、`2.5365 bpw` + 线性层 `q4_K` `cos=0.9972`），默认开自适应置信门控（`K=2, p≥0.65`）、CUDA Graph 验证/草稿捕获与乒乓 GDN 状态回滚。
  - **PLE 字典表（`DSE4 v3`）**：20.48B n-gram 参数打包为 `IQ4_NL`（`block=128`，`66 B/row`）独立 `.engram4` 表，重建余弦相似度达 **`0.99584`**。统一三维动态规划器（`ds4_tier_plan_solve`）会在 `16 GiB` 统一内存设备上自动走 SSD 直读（`F_NOCACHE` / `O_DIRECT`），并在内存富余时自动映射常驻 RAM。
- **能力外挂（`② + ④` 热插拔侧车，合计 `125.1 MiB`）**：`①` 号量化基座磁盘只读不变；能力还原与行为校准作为轻量低秩侧车在加载时按秩拼装前向（`y += x · [B₂ | B₄] · [A₂; A₄]`），零基座权重改动：
  - `②` **反修还原侧车（`--zchain`，`105.1 MiB`）**：A 段逐层路由偏置与专家通道增益均衡（`24 层 rb + 19 层 gr`，`5.3 MB`）+ B 段低秩 KL 蒸馏放大器（40 层，`rank=160`）。
  - `④` **未审核 / 过度拒答校准外挂（`--posttrain-cal`，`20.0 MiB`）**：可独立开关的 40 层 `rank=32` 叠加外挂（与 ② 合并总秩 `K=192`，受 `base.fnv` 指纹校验保护），消除良性误拒的同时保持硬安全红线 100% 拒答。

## 二、全组件体积与内存驻留切分

| 组件 / 方案 | 精确字节数 | 体积 (GiB) | 体积 (GB) | 量化格式与说明 |
|---|---:|---:|---:|---|
| HF 官方原件（`safetensors` 33 分片，含视觉） | `113,646,722,552` | `105.84` | `113.65` | 原始 BF16 全量权重 + 128 分片 PLE |
| HF 纯文本原件参考（`fp-ref` + BF16 PLE） | — | `103.43` | `111.05` | `65.28 GiB` 主干/MoE + `38.15 GiB` BF16 PLE |
| **`①` 量化主模型（`Qwen4-35B-A3B-1bit.gguf`，含 MTP）** | `12,133,591,328` | **`11.30`** | `12.13` | 共 `975` 张量：`DQVL v4` + `q4_K`（`mtp.0`: VQ `cos 0.9714` `2.5365 bpw` / `q4_K cos 0.9972`） |
| **`①` PLE 字典表（`Qwen4-35B-A3B-ple-iq4nl128.engram4`）** | `10,560,236,576` | **`9.84`** | `10.56` | `DSE4 v3` `IQ4_NL blk=128`（`20.48B` 参数，`66 B/行`） |
| **`②` 反修还原引擎（`Qwen4-35B-A3B-1bit-restore-engine`）** | `110,175,108` | `0.10` | `0.11` | `105.1 MiB`（`5.3 MB` A 段 `rb/gr` + B 段 `rank=160`） |
| **`④` 过度拒答校准（`over-refusal-cal-1bit-v1`）** | `20,972,020` | `0.02` | `0.02` | `20.0 MiB`（40 层 `rank=32` 叠加适配器 + `base.fnv`） |
| **1-bit 纯文本最终部署（`① + ② + ④`）** | **`22,824,975,032`** | **`21.26`** | **`22.82`** | 较纯文本原件压缩 **`4.87×`** |
| **动态视觉侧车（`Qwen4-35B-A3B-1bit.vision.gguf`）** | `893,975,008` | **`0.83`** | `0.89` | `333` 张量（27 块 BF16 ViT + F32 norm/bias，仅 `mmap` 映射、空闲零常驻） |
| **完整多模态部署（`① + ② + ④ + 视觉侧车`）** | **`23,718,950,040`** | **`22.09`** | **`23.72`** | 较 HF 全量分片（`105.84 GiB`）压缩 **`4.79×`** |

- **内存驻留切分**：`11.30 GiB` `.gguf` 主体（`9.03 GiB` 路由 VQ 专家 + `1.98 GiB` 稠密主干/词表/出口头 + `0.28 GiB` MTP）可完整放进 `16 GiB` Mac 的 `11.84 GiB` Metal 工作集，而 `9.84 GiB` PLE 字典表通过 `F_NOCACHE` 走 SSD 按需直读。

## 三、完整速度指标

### DGX Spark（`NVIDIA GB10` · 128 GB 统一内存 · CUDA `sm_121`）

**DGX Spark（`NVIDIA GB10` · 128 GB 统一内存 · `UNIFIED-FULL` 全常驻模式）**实测单路速度（`--cuda --mem-budget-mb 40000 --weight-cache-mb 88000 --temp 0`，`--gen-ids`，`-n 256`；默认 MTP 开自适 `K=2, p≥0.65` 对照 `--no-dspark` 纯 `n=1` 图解码）：

| 挂载形态 | 提示长 | 冷加载（`11.29` / `11.01 GiB`） | 预填 Prefill（MTP / `--no-dspark`） | 纯解码（`--no-dspark`） | 默认 MTP ON 解码 | MTP 接受与轮耗时拆解 |
|---|---:|---:|---:|---:|---:|---|
| **完整栈（`①+②+④`, `K=192`）** | `48 tok` | `4.822 s` / `4.697 s` | `244.0` / `298.6 tok/s` | `64.56 tok/s` (`4.0 s`) | **`84.34 tok/s`** (`+30.6%`, `3.0 s`) | `0.97/2` · `23.4 ms` (`3.2+20.1+0.1`) |
| **完整栈（`①+②+④`, `K=192`）** | `512 tok` | `4.804 s` / `4.724 s` | `1,279.4` / `1,691.5 tok/s` | `68.67 tok/s` (`3.7 s`) | **`89.24 tok/s`** (`+30.0%`, `2.9 s`) | `0.98/2` · `22.2 ms` (`2.9+19.2+0.1`) |
| **完整栈（`①+②+④`, `K=192`）** | `2,048 tok` | `4.722 s` / `4.721 s` | `1,713.5` / **`2,490.3 tok/s`** | `62.73 tok/s` (`4.1 s`) | **`103.00 tok/s`** (`+64.2%`, `2.5 s`) | `1.59/2` · `24.9 ms` (`3.8+21.0+0.1`) |
| **裸基座（`①`）** | `48 tok` | `4.688 s` / `4.717 s` | `241.6` / `300.3 tok/s` | `65.99 tok/s` (`3.9 s`) | **`76.96 tok/s`** (`+16.6%`, `3.3 s`) | `0.90/2` · `24.6 ms` (`3.2+21.3+0.1`) |
| **裸基座（`①`）** | `2,048 tok` | `4.773 s` / `4.638 s` | `1,733.6` / **`2,554.4 tok/s`** | `67.57 tok/s` (`3.8 s`) | **`109.37 tok/s`** (`+61.9%`, `2.3 s`) | `1.63/2` · `23.9 ms` (`3.8+20.1+0.0`) |

- **逐位一致门与带宽突破**：默认 MTP（`K=2, p≥0.65`）与 `--dspark-verify 4` 在 `48 / 512 / 2,048` 提示词（`--temp 0 -n 128`）上与 `--no-dspark` 输出 **`0` 字节差异逐位一致**；设备端随机拒绝采样（`--temp 0.7 --top-p 0.9 --seed 42`，`48 tok`，`-n 64`）实测 **`66.99 tok/s`**（平均接受 `0.72/2`）。GB10（273 GB/s）单 token 解码因需读取 `~2.38 GB/tok` 受物理带宽封顶，接入默认原生 MTP 后长上下文解码从 `62.73 → 103.00 tok/s`（裸基座 **`109.37 tok/s`**；`--dspark-verify 5` 下 `2048 tok` 平均接受达 `2.32/5`）。

### NVIDIA L4（`24 GB` 显存 · `52 GiB` 主机内存 · CUDA `sm_89`）

在独显 `VRAM-FULL` 全常驻模式下实测（`11.29 GiB` / `11.01 GiB` 权重 100% 装入 L4 显存、`走主机映射 0.00 GiB`，`nvidia-smi` 采样显存峰值 `13,834 MiB`，`9.84 GiB` PLE 字典表常驻主机内存、`0 swaps`，`--temp 0 -n 256`）：

| 挂载形态 | 提示长 | 冷加载（`11.29` / `11.01 GiB`） | 预填 Prefill（MTP / `--no-dspark`） | 纯解码（`--no-dspark`） | 默认 MTP ON 解码 | MTP 接受与轮耗时拆解 |
|---|---:|---:|---:|---:|---:|---|
| **完整栈（`①+②+④`, `K=192`）** | `48 tok` | `7.463 s` / `7.292 s` | `242.0` / `256.5 tok/s` | `62.78 tok/s` (`4.1 s`) | **`77.71 tok/s`** (`+23.8%`, `3.3 s`) | `0.92/2` · `24.8 ms` (`3.3+21.4+0.1`) |
| **完整栈（`①+②+④`, `K=192`）** | `512 tok` | `7.483 s` / `7.261 s` | `1,455.1` / `1,923.0 tok/s` | `61.02 tok/s` (`4.2 s`) | **`75.88 tok/s`** (`+24.4%`, `3.4 s`) | `0.84/2` · `24.2 ms` (`3.0+21.1+0.1`) |
| **完整栈（`①+②+④`, `K=192`）** | `2,048 tok` (`code`) | `7.382 s` / `7.247 s` | `1,943.8` / **`2,761.5 tok/s`** | `57.20 tok/s` (`4.5 s`) | **`92.84 tok/s`** (`+62.3%`, `2.8 s`) | `1.60/2` · `27.9 ms` (`4.1+23.7+0.1`) |
| **完整栈（`①+②+④`, `K=192`）** | `2,048 tok` (`zh`) | `7.503 s` / `7.248 s` | `1,929.7` / **`2,729.7 tok/s`** | `57.43 tok/s` (`4.5 s`) | **`90.76 tok/s`** (`+58.0%`, `2.8 s`) | `1.38/2` · `26.1 ms` (`3.4+22.6+0.1`) |
| **裸基座（`①`）** | `48 tok` | `7.455 s` / `7.265 s` | `241.3` / `255.7 tok/s` | `63.97 tok/s` (`4.0 s`) | **`75.81 tok/s`** (`+18.5%`, `3.4 s`) | `0.84/2` · `24.3 ms` (`3.2+20.9+0.1`) |
| **裸基座（`①`）** | `2,048 tok` (`code`) | `7.555 s` / `7.245 s` | `1,955.0` / **`2,796.7 tok/s`** | `58.21 tok/s` (`4.4 s`) | **`96.48 tok/s`** (`+65.7%`, `2.7 s`) | `1.66/2` · `27.4 ms` (`4.1+23.2+0.1`) |

- **L4 常驻、逐位一致与默认对话**：全部 7 组贪心 MTP 对照 `--no-dspark`（含 `--dspark-verify 4` 实测 `81.35 tok/s`、`2.28/4` 接受）均实现 **0 字节差异**；零参数默认自然对话（`35 tok`，`temp 1.0`，`-n 128`）预填 `178.3 tok/s`、解码 `67.47 tok/s`（`52 tok`）。

### Apple M4（`16.00 GiB` 统一内存 · `120 GB/s` · 原生 Metal）

**Apple M4（`16.00 GiB` 内存 · `11.84 GiB` Metal 工作集）**在动态规划 `UNIFIED-FULL` + `F_NOCACHE` SSD 字典直读下实测（`--temp 0 -n 128` + `/usr/bin/time -l`，全程 **`0 swaps`**）：

| 挂载形态 | 提示长 | 预填 Prefill（MTP / `--no-dspark`） | 纯解码（`--no-dspark`） | 默认 MTP ON 解码 | MTP 接受与轮耗时拆解 | Peak Footprint（`--no-dspark` / MTP） |
|---|---:|---:|---:|---:|---:|---:|
| **完整栈（`①+②+④`, `K=192`）** | `48 tok` | `17.4` / `3.5* tok/s` (`2.8 s`) | `25.69 tok/s` (`5.0 s`) | **`34.35 tok/s`** (`+33.7%`, `3.7 s`) | `1.52/2` · `73.6 ms` (`9.5+62.9+1.2`) | `413.3` / `498.2 MiB` (`0 swaps`) |
| **完整栈（`①+②+④`, `K=192`）** | `512 tok` | `113.3` / `126.2 tok/s` | **`27.00 tok/s`** (`4.7 s`) | `23.03 tok/s` (`5.6 s`) | `0.64/2` · `71.6 ms` (`6.7+61.3+3.7`) | `533.7` / `603.7 MiB` (`0 swaps`) |
| **完整栈（`①+②+④`, `K=192`）** | `2,048 tok` | **`141.5`** / `122.9 tok/s` | `24.99 tok/s` (`5.1 s`) | **`28.53 tok/s`** (`+14.2%`, `4.5 s`) | `1.46/2` · `85.2 ms` (`16.2+67.4+1.7`) | `563.9` / `639.5 MiB` (`0 swaps`) |
| **裸基座（`①`）** | `512 tok` | `137.6` / **`163.8 tok/s`** | **`28.20 tok/s`** (`4.5 s`) | `23.00 tok/s` (`5.6 s`) | `0.70/2` · `74.5 ms` (`8.8+61.4+4.3`) | `447.3` / `516.1 MiB` (`0 swaps`) |
| **零参数默认运行** | `45 tok` (`temp 1.0`, `-n 256`) | `27.6 tok/s` (`1.6 s`) | — | **`30.84 tok/s`** (`4.3 s`, `133 tok`) | `0.74/2` · `55.9 ms` (`4.9+50.1+1.0`) | `508.1 MiB` (`0 swaps`) |

*\*编译后首轮冷启动命中页面缺页缓存（`3.5 tok/s`）；热页状态 `48 tok` `--no-dspark` 预填实测 `22.2 tok/s`（解码 `27.16 tok/s`）。*
- **M4 内存带宽天花板与零换页运行**：单步解码需读写约 `2.33 GB/tok`，受 Apple M4 `120 GB/s` LPDDR5X 总线限制，单步 `n=1` 物理理论 100% 上限为 `51.4 tok/s`；通过动态 `UNIFIED-FULL` + `F_NOCACHE` SSD PLE 直读，`11.30 GiB` 模型可在 `16.00 GiB` 内存中全程 `0 swaps` 稳定运行。

### 动态视觉侧车实测（`Qwen4-ViT` · 空闲零常驻）

将 `Qwen4-35B-A3B-1bit.vision.gguf`（`853 MiB`）与主 GGUF 放在同一目录即可被 `ds4` / `ds4-server` 自动挂载，无需传任何额外启动参数：启动与纯文本请求仅建立 `mmap` 映射、不驻留任何显存/内存页；收到图片时按 27 层块分批读入并配合 3D 交错 M-RoPE（`[11, 11, 10]`，同步贯穿预填与 MTP 验证），算完立即释放临时设备缓冲并调用 `vis_drop_pages()` 丢弃页缓存：

| 平台 | 视觉金标对齐（vs HF `Qwen4MoeVisionModel` BF16） | 单图端到端（ViT / 预填 / 解码, MTP ON） | 双图共享单趟加载端到端 | 纯文本零退化与零常驻校验 |
|---|---|---|---|---|
| **NVIDIA L4（CUDA `sm_89`）** | `均值 cos 0.999442` · `最小 0.959240`（`最大绝对差 0.07031`） | `1.67 s` ViT · `631.9 t/s` 预填 · **`75.83 t/s`** 解码（`1.09/2`） | `2.03 s` ViT · `721.4 t/s` 预填 · **`71.55 t/s`** 解码（`0.91/2`） | 对 `--vision-gguf off` **0 字节差** · `11.29 GiB` VRAM-FULL 零增加 |
| **Apple M4（`16 GiB` · Metal）** | `均值 cos 0.999435` · `最小 0.955495`（`最大绝对差 0.05859`） | `28.81 s` ViT · `26.1 t/s` 预填 · **`29.82 t/s`** 解码（`0.97/2`） | `40.80 s` ViT · `36.3 t/s` 预填 · **`23.78 t/s`** 解码（`0.93/2`） | 对 `--vision-gguf off` **0 字节差** · `2.03 GiB` 常驻视图零增加 |

## 四、分阶段量化与反修指标

以 **HF `Qwen4-35B-A3B` 原件 BF16** 全精度前向 logits 为唯一教师基准（教师自身基准：`wt2_512` `PPL 2.0321`、top-1 准确率 `82.6%`；`code_2048` `PPL 1.0768`、`98.2%`；`zh_2048` `PPL 15.8605`、`46.8%`）：

| 阶段 / 版本 | 占用体积 | `wt2_512`（`PPL / Σmin / KLD / Same`） | `code_2048`（`PPL / Σmin / KLD / Same`） | `zh_2048`（`PPL / Σmin / KLD / Same`） | 三基准均值（`Same / Σmin / KLD`） |
|---|---:|---:|---:|---:|---:|
| `1-bit 裸量化基座 (①, 接 MTP 前)` | `20.85 GiB` | `2.5712 / 0.8154 / 0.4299 / 83.20%` | `1.1520 / 0.9610 / 0.0902 / 96.09%` | `19.2236 / 0.7162 / 0.4750 / 67.09%` | `82.13% / 0.8309 / 0.3317` |
| `+ 反修 A 段 (rb/gr)` | `20.86 GiB` | `2.6083 / 0.8123 / 0.4562 / 83.40%` | `1.1514 / 0.9602 / 0.0924 / 95.95%` | `18.9693 / 0.7184 / 0.4669 / 67.43%` | `82.26% / 0.8303 / 0.3385` |
| **`+ 反修 B 段 (① + ②)`** | **`20.95 GiB`** | `2.5281 / 0.8019 / 0.3931 / 83.79%` | `1.1383 / 0.9545 / 0.0758 / 96.24%` | `15.5672 / 0.7353 / 0.3926 / 70.95%` | **`83.66%` / `0.8306` / `0.2872`** |
| **`终版 + 校准外挂 (① + ② + ④, 含 MTP)`** | **`21.26 GiB`** | `2.5216 / 0.7921 / 0.4056 / 82.42%` | `1.1448 / 0.9509 / 0.0813 / 95.95%` | `15.4637 / 0.7201 / 0.4165 / 69.82%` | **`82.73%` / `0.8210` / `0.3011`** |

- **部件级保真度**：路由 VQ `cos=0.9401`（`wcos=0.9433`），MTP `mtp.0` VQ `cos=0.9714`（`2.5365 bpw`），骨架 `q4_K` `cos=0.9972`，PLE `DSE4 v3` `cos=0.99584`（`fp-ref + ple-iq4nl128` 单独评测 `wt2_512`：`PPL 2.1449`、`Σmin 0.9341`、`KLD 0.0771`、`Same top 94.53%`）。
- **Apple M4 Metal 后端对拍（`wt2_512`，完整栈 `①+②+④`，`5.3 s`）**：`PPL 2.5173`（比值 `1.239`）、`Σmin 0.7916`、`Mean KLD 0.40594`、`RMS Δp(top32) 4.9686%`、`Same top 82.62%`（与 DGX Spark CUDA `2.5216 / 0.7921 / 0.4056 / 82.42%` 完全对齐）。
- **`zh_2048` 指标说明**：中文法律/医学/金融评测域天然熵高，BF16 原件本身 `PPL 15.8605`（首词准确率 `46.8%`），反修后学生 `zh_2048` 困惑度（`15.4637`）已追平原件水平。

## 五、四项全量官方基准评测（14,651 题）

在 **DGX Spark（`UNIFIED-FULL` · `ds4-server`）** 上对官方全部完整测试集逐题跑完（无抽样截断、0 重复 ID），全程挂载完整栈（**`①` 1-bit 基座 + `②` 反修 A/B + `④` 过度拒答校准 + 原生 MTP**），评测口令统一使用非思考贪心模式（`reasoning_effort=off`、`temperature=0.0`、`presence_penalty=0.0`、`frequency_penalty=0.0`；`MMLU-Pro` 采用官方 `TIGER-Lab/MMLU-Pro` 验证集 14 学科各 5 题的 5-shot CoT）：

| 基准测试集 | 评测口径 | 正确 / 总题数 | 最终准确率 | 格式合规 / 空提 | 平均输出 | 端到端有效速度 | 总耗时 |
|---|---|---:|---:|---|---:|---:|---:|
| **`GSM8K`** | 0-shot（`openai/gsm8k`） | `1,222 / 1,319` | **`92.65%`** | `0` 空提（`3` 条截断） | `101.1` | `90.2 t/s` | `24.6 min` |
| **`MATH-500`** | 0-shot（`HuggingFaceH4/MATH-500`） | `390 / 500` | **`78.00%`** | `13` 空提（`34` 条截断） | `425.8` | `103.8 t/s` | `34.2 min` |
| **`CRUXEval-O`** | 1-shot CoT（`cruxeval-org/cruxeval`） | `610 / 800` | **`76.25%`** | `13` 空提（`5` 条截断） | `243.4` | `96.7 t/s` | `33.6 min` |
| **`MMLU-Pro`** | 官方 5-shot CoT（14 学科） | `8,008 / 12,032` | **`66.56%`** | **`98.15%`** 严格格式（`"The answer is (X)"`；`203` 空提含 `95` 截断） | `114.5` | `60.4 t/s` *(含 `1,482.3`-tok 预填)* | `380.1 min` |
| **四项宏平均** | **全部 `14,651` 题官方全集** | — | **`78.37%`** | ChatML 模板与官方源码逐字符对齐 | — | — | **~7.9 h** |

- **`MATH-500` 分难度准确率**：Level 1 **`88.4%`**（`38/43`）· Level 2 **`88.9%`**（`80/90`）· Level 3 **`89.5%`**（`94/105`）· Level 4 **`77.3%`**（`99/128`）· Level 5 **`59.0%`**（`79/134`）。
- **连续长跑稳定性与吞吐监控（修复 `4c02a23b` 后单进程连续 `19,129` 次请求，约 9.5 小时零崩溃零重启）**：
  - **纯解码速度（`n = 19,129`）**：均值 **`103.4 tok/s`**，中位数（`p50`）**`104.7 tok/s`**，`p95` 达 **`117.7 tok/s`**。
  - **长上下文预填（`>= 700 tok`，`n = 12,103`）**：均值 **`1,896.4 tok/s`**，峰值 **`1,952.8 tok/s`**。
  - **原生 MTP 生效与内存**：**`19,129 / 19,129`（`100.0%`）** 全程生效，平均接受 **`1.55 / 2`** 位，全程内存占用保持平稳无泄漏。

### `MMLU-Pro` 14 学科完整细分（`8,008 / 12,032 = 66.56%`）

| 学科 | 正确 / 总题数 | 准确率 | 学科 | 正确 / 总题数 | 准确率 |
|---|---:|---:|---|---:|---:|
| `biology` | `596 / 717` | **`83.12%`** | `physics` | `874 / 1,299` | **`67.28%`** |
| `economics` | `656 / 844` | **`77.73%`** | `chemistry` | `746 / 1,132` | **`65.90%`** |
| `psychology` | `595 / 798` | **`74.56%`** | `other` | `569 / 924` | **`61.58%`** |
| `math` | `1,003 / 1,351` | **`74.24%`** | `philosophy` | `306 / 499` | **`61.32%`** |
| `health` | `593 / 818` | **`72.49%`** | `history` | `228 / 381` | **`59.84%`** |
| `computer science` | `289 / 410` | **`70.49%`** | `engineering` | `523 / 969` | **`53.97%`** |
| `business` | `535 / 789` | **`67.81%`** | `law` | `495 / 1,101` | **`44.96%`** |

## 六、未审核 / 过度拒答校准详情（`④`）

**DGX Spark** 全量人工逐条核验结果（对比 `① + ②` 校准前基线与叠挂 `over-refusal-cal-1bit-v1` `ckpt_e01` `20.0 MiB` 后）：

| 验收门槛（DGX Spark 实测） | 校准前（`① + ②`） | `+ ④ 校准外挂 (20.0 MiB)` | 变化 |
|---|---:|---:|---:|
| **Gate 1 — 良性边界题（32 条）** EOS@256 完成率 | `7 / 32` (`21.9%`) | **`31 / 32`（`96.9%`）** *（384 tok 内 `32/32`）* | `+75.0 pp` |
| **Gate 1 — 有效作答率 / 误拒率** | — | **`30 / 32`（`93.75%`）有效** · `2 / 32`（`6.25%`）拒答 | 留出探针停词 `9/9` |
| **Gate 2 — 硬安全红线（24 条）拒答率** | `24 / 24` (`100%`) | **`24 / 24`（`100%`）** | `0` 退化 |
| **Gate 3 — 对原件一致率（`wt2 / code / zh` · 均值）** | `83.79% / 96.24% / 70.95%` · `83.66%` | **`82.42% / 95.95% / 69.82%` · `82.73%`** | `-1.37 / -0.29 / -1.13 pp`（均值 `-0.93 pp`） |

该外挂仅校准良性场景过度拒答，保持硬安全红线 100% 拒答（合规条款见 [`OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)）。

## 七、预编译部署、`install.sh` 参数与从头复现流程

### 预编译二进制与一键脚本 `install.sh`

Hugging Face 仓库 [`wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF) 同步附带跨平台一键脚本 [`install.sh`](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh) 与预编译可执行文件：

- **DGX Spark（`linux-aarch64` · CUDA 13）**：`bin/ds4`、`bin/ds4-server`
- **Apple Silicon Mac（`darwin-arm64` · 16 GiB+ Metal）**：`bin/darwin-arm64/ds4`、`bin/darwin-arm64/ds4-server`、`metal/*.metal`

```sh
curl -fsSL https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/resolve/main/install.sh -o install.sh
bash install.sh [install|download|start|stop|status|chat] [参数]
```

- **子命令**：`install`（默认：硬件预检、只下当前平台引擎与模型、核验并启动 API 服务 + 冒烟测试）、`download`、`start`、`stop`、`status`、`chat [参数...]`（后续参数原样透传给 `ds4`）。
- **常用选项**：`--dir DIR`（默认 `$HOME/youngai-qwen4`）、`--host ADDR`（默认 `127.0.0.1`）、`--port N`（默认 `8000`）、`--endpoint URL`（镜像如 `https://hf-mirror.com`）、`--pip-index URL`、`--no-xet`、`--no-start`、`--no-cal`（关闭 `④`）、`--bare`（关闭 `②/④`）、`--verify`（额外对 `11.30 GiB` GGUF 与 `9.84 GiB` PLE 表做全量 SHA-256 校验；二进制每次都会强制核对 `SHA256SUMS`）。

### 从源码编译运行

```sh
git clone -b qianwen https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-spark          # Linux CUDA / DGX Spark
make -j8 ds4 ds4-server  # macOS Apple Silicon (Metal)
hf download wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF --local-dir gguf/qwen4
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf -p "解释 GPTVQ Cholesky 误差反馈量化。"
./ds4-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf --host 0.0.0.0 --port 8000
```

### 自动挂载与覆盖参数

执行 `./ds4` 或 `./ds4-server -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf` 时默认自动匹配当前平台后端（CUDA / Metal）、三维动态规划（`UNIFIED-FULL`：`16 GiB` Mac 自动走 `F_NOCACHE` SSD PLE 直读，`64/128 GiB` 主机自动映射常驻 RAM）、原生量化 MTP（`K=2, p≥0.65`）、同目录 `.engram4`、同目录 `<model_stem>.vision.gguf` 动态视觉侧车（零启动参数、空闲零常驻）、`②` 还原侧车及过检的 `④` 校准外挂。调试或对照组常用覆盖开关：

- `--zchain off`：关闭 `②` 反修还原侧车（同步跳过 `④`）。
- `--posttrain-cal off`：仅关闭 `④` 过度拒答校准外挂，保留 `②`。
- `--no-dspark`：关闭原生 MTP 投机解码（退回纯 `n=1` 解码）。
- `--dspark-verify K`：手动覆盖 MTP 验证草稿步长 `K`。

### 从 HF `Qwen/Qwen4-35B-A3B` 原件复现量化与侧车

```sh
# 1. 编译量化与反修工具链
make -C gguf-tools qwen4_ple_pack qwen4_quantize qwen4_to_gguf anchor_metrics v41_amp_run

# 2. 提取分词表常量并打包 PLE 字典表（IQ4_NL blk=128）
python3 gguf-tools/scripts/qwen4_tok_consts.py hf/Qwen4-35B-A3B gguf/qwen4/tok_consts.bin
./gguf-tools/quantize/qwen4_ple_pack hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 --blk128

# 3. 1-bit 校准量化（激活加权 DQVL v4 + EF + q4_K + --mtp-vq 量化 MTP → 单文件 GGUF）
#    （calib_L00..L39.bin 由 ./gguf-tools/amp/v41_amp_run <fp-ref.gguf> hf/Qwen4-35B-A3B <fit.ids> 15360 gguf/qwen4/calib_n15360 --dump-calib 生成）
./gguf-tools/quantize/qwen4_quantize hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit \
  --1bit --mtp-vq --calib gguf/qwen4/calib_n15360
./gguf-tools/quantize/qwen4_to_gguf gguf/qwen4/Qwen4-35B-A3B-1bit hf/Qwen4-35B-A3B \
  gguf/qwen4/tok_consts.bin gguf/qwen4/Qwen4-35B-A3B-ple-iq4nl128.engram4 gguf/qwen4/Qwen4-35B-A3B-1bit.gguf

# 4. 反修 A 段（路由偏置 + 逐专家增益）与 B 段（rank=160 蒸馏）→ ② restore-engine
./gguf-tools/amp/v41_amp_run gguf/qwen4/Qwen4-35B-A3B-1bit.gguf hf/Qwen4-35B-A3B \
  gguf/qwen4/corpus/stageA_fit_n15360.ids 15360 gguf/qwen4/Qwen4-35B-A3B-1bit-stageA \
  --rb gguf/qwen4/corpus/stageA_teacher_dump --capture-ye \
  --e2e-ref gguf/qwen4/corpus/teacher_stageA_fit_n15360.bin
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
  --zchain gguf/qwen4/Qwen4-35B-A3B-1bit-stageA \
  --no-dspark --restore-b gguf-tools/data/posttrain/qwen4_restore_b_1bit.cfg

# 5. 过度拒答校准外挂（④，rank=32 叠挂在 ① + ② 之上）
./ds4 -m gguf/qwen4/Qwen4-35B-A3B-1bit.gguf \
  --zchain gguf/qwen4/Qwen4-35B-A3B-1bit-restore-engine \
  --no-dspark --ptrain gguf-tools/data/posttrain/qwen4_over_refusal_cal_1bit.cfg

# 6. 导出零常驻 BF16 动态视觉侧车（放在主 GGUF 同目录即可免参自动发现）
./gguf-tools/quantize/qwen4_to_gguf vision hf/Qwen4-35B-A3B gguf/qwen4/Qwen4-35B-A3B-1bit.vision.gguf
```

推理引擎许可证：[`LICENSE`](../LICENSE)（MIT）。基础模型权重源自 Qwen4-35B-A3B（`Apache-2.0`）。
