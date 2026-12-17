# YoungAi —— 工作台、个人助手与本地后训练

[English](PRODUCT.md) · **中文** · [返回 README](../README.zh-CN.md) · [技术细节](TECHNICAL.zh-CN.md) · [助手指南](ASSISTANT_GUIDE.zh-CN.md) · [网站使用指南](https://fodelf.github.io/YoungAi/guide.html)

本文档用于收敛原 README 中的产品形态说明，包括 Studio 工作台、自主个人助手、手机端 PWA、实验性云手机以及本地私有数据后训练入口，使根目录 README 聚焦于量化模型本体、实测指标与一键部署。

---

## 一、YoungAi Studio 工作台

在 Linux（`CUDA` / `CPU`）或 macOS（`Metal`）上从源码编译并启动完整工作台（`ds4-train` / `young`）：

```sh
git clone https://github.com/fodelf/YoungAi.git ~/ds4-main && cd ~/ds4-main
make cuda-generic && ./ds4-train --host 0.0.0.0 --port 8000   # macOS 用 make；纯 CPU 用 make cpu
```

浏览器打开 `http://<主机>:8000/` → **模型**页下载并加载 → **助理**页直接使用（手机端 HTTPS 与 PWA 接入配置见 [`docs/pwa.md`](pwa.md)），或使用原生 WebView 桌面客户端（源码编 `make young && ./young`，成品见 [GitHub Releases](https://github.com/fodelf/YoungAi/releases)）。

---

## 二、本地个人助手

![YoungAi 工作台：自主完成检索比价与任务执行](img/studio-agent.png)

- **全能执行**：自主网页调研、零依赖生成 Word / PDF / PPT / Excel 与配音 MP4 视频、本机长期记忆及定时 Web Push 推送。
- **手机端与语音**：支持安装为手机 PWA 应用，原生拉起导航与系统分享，并内置本机 GPU 语音识别（`moonshine-tiny-zh`，DGX Spark 实测 `51 ms`）。
- **系统级沙盒**：每次工具调用运行于独立隔离进程（Linux `Landlock + seccomp` / macOS `Seatbelt`），自动拦截敏感凭据、工作区外操作弹窗授权、网页不可信污点降级，并全程写入 `audit.jsonl` 审计日志。
- **实验性危险模式（虚拟云手机）**：在支持内核 `binder` 的 Linux 主机上可按需启用隔离 Android 13 容器（**云手机**页签实时 H.264 视频流与 6 个 `phone_*` 操控工具，涉及安全窗口与最终付款强制弹出一次性确认卡）。

完整工作流示例、全部工具权限说明、GPU ASR 下载方法与云手机免责条款见 [`docs/ASSISTANT_GUIDE.zh-CN.md`](ASSISTANT_GUIDE.zh-CN.md) 与 [网站使用指南](https://fodelf.github.io/YoungAi/guide.html)。

---

## 三、本地后训练

基于本机私有 JSONL 数据直接训练轻量热插拔适配器（工作台界面或命令行 `./ds4 --ptrain`），训练数据全程不出本机且不改动量化基座权重（[详情](TECHNICAL.zh-CN.md#43-后训练文件)）：

```json
{"messages":[{"role":"user","content":"入场价是多少？"},{"role":"assistant","content":"30.39"}],"context":"……原文材料……"}
{"text":"一段原文，原样训练（继续预训练）。"}
```

当 `gguf/v41/posttrain_cal/` 中存在与当前侧车 `base.fnv` 匹配的过度拒答校准包时，工作台聊天栏会提供**宽松合规 / Over-refusal cal** 开关及明确的合规确认提示（详见 [`docs/OVER_REFUSAL_CAL.md`](OVER_REFUSAL_CAL.md)）。

---

## 四、第三方语音组件许可说明

工作台可选语音输入功能 **Powered by Moonshine AI**，受 **Moonshine AI Community License** 约束（科研与非商用免费，商用须至 `moonshine.ai/community-license` 登记，且年营收超过 100 万美元时自动终止；本仓库及 Hugging Face 发布包均不随附该语音模型权重）。
