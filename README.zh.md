<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo-light.svg">
    <img alt="FreeToken" src="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/freetoken-logo.svg" width=65%>
  </picture>
</div>

<p align="center">
| <a href="https://www.flashml.ai/"><b>下载</b></a> | <a href="https://arxiv.org/abs/2608.16157"><b>论文</b></a> | <a href="https://join.slack.com/t/flashml/shared_invite/zt-45meohk3n-iFRJCpEP7G2IqQB6S8ESzQ"><b>开发者 Slack</b></a> | <a href="https://discord.gg/MsA277cJzZ"><b>Discord 社区</b></a> | <a href="https://github.com/FlashML-org/FreeToken/issues/482"><b>微信交流群</b></a> |
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

在您现有的硬件上释放数据中心级的智能算力 —— 在您的游戏 PC 上以极速交互体验本地运行 290B+ 前沿 MoE（混合专家）大模型。

## 项目简介

FreeToken 是一款端侧原生（edge-native）混合专家（MoE）推理服务引擎，专为在个人及消费级硬件上运行前沿规模的开源权重模型而设计。它将异构端侧资源——GPU、CPU、主机内存与高速互连——统一整合为一个弹性推理平台。核心特性包括：

- **高速端侧原生运行时（Fast Edge-Native Runtime）**：通过带宽自适应 CPU–GPU 协同执行（$q^\star$ 策略）、全层双缓冲（double-buffered）预填充流式执行、全局 LRU 专家缓存、计算图兼容执行以及 FTW 快速权重格式，提供高效的 MoE 模型推理服务。
- **语义感知缓存（Semantic-Aware Caching）**：为循环状态（recurrent state）与 KV 缓存提供语义锚点检查点（semantic anchor checkpoints），避免智能体在上下文编辑（如工具调用、思考过程块）后引发冗余的上下文重复计算。
- **弹性显存管理（Elastic Memory Management）**：支持在运行时于专家缓存与 KV 显存之间动态重分配 VRAM，无需重启引擎或重新加载模型权重。
- **广泛的 MoE 模型与生态支持**：支持多种参数规模与量化格式（如 MXFP4、NVFP4、FP8、BF16、GGUF）的前沿开源权重 MoE 模型（例如 DeepSeek-V4-Flash、Qwen3.6-35B-A3B、GLM-5.2），并提供兼容 Anthropic/OpenAI 的 API，可与真实编程及工具调用智能体（如 Codex、Claude Code、OpenCode、OpenClaw、DeepSeek Harness）无缝集成。
- **多样的消费级硬件支持**：可横向适配消费级笔记本电脑、游戏台式机与工作站 GPU，原生支持 NVIDIA RTX 30、RTX 40 与 RTX 50 系列显卡。

## 快速开始

### 桌面客户端（Desktop app）

前往 [flashml.ai](https://www.flashml.ai/) 下载适用于 Windows 或 Linux 的 FreeToken 客户端。桌面端会自动为您完成推理引擎配置，并提供图形界面用于运行模型、对话交互及引擎调优。

<div align="center">
  <img alt="FreeToken Desktop" src="https://raw.githubusercontent.com/FlashML-org/FreeToken/main/assets/desktop-console.png" width=92%>
</div>

### 命令行工具（CLI）

推荐使用 [uv](https://docs.astral.sh/uv/) 或 pip 安装 FreeToken：

```bash
uv pip install "freetoken[accel]"
```

或者从源码构建安装：

```bash
git clone https://github.com/FlashML-org/FreeToken.git && cd FreeToken
uv venv && source .venv/bin/activate
uv pip install -e ".[accel]"
```

更多详细指南请参阅：

- [安装 FreeToken](https://github.com/FlashML-org/FreeToken/blob/main/docs/install.md)
- [快速入门](https://github.com/FlashML-org/FreeToken/blob/main/docs/quickstart.md)
- [支持模型列表](https://github.com/FlashML-org/FreeToken/blob/main/docs/models.md)
- [CLI 参考手册](https://github.com/FlashML-org/FreeToken/blob/main/docs/cli.md)
- [修复旧版 FTW 检查点](https://github.com/FlashML-org/FreeToken/blob/main/docs/ftw-hotfix.md)
- [诊断加载失败的检查点](https://github.com/FlashML-org/FreeToken/blob/main/scripts/checkpoint_diagnose/README.md)

## 引用文献

如果您在研究中使用了 FreeToken，请引用我们的 [论文](https://arxiv.org/abs/2608.16157)：

```bibtex
@article{yang2026freetoken,
  title={FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution},
  author={Yang, Shuo and Fan, Xiaoze and Pan, Melissa and Xi, Haocheng and Wang, Zhe and Sun, Shanlin and Keutzer, Kurt and Han, Song and Zaharia, Matei and Xu, Chenfeng and Stoica, Ion},
  journal={arXiv preprint arXiv:2608.16157},
  year={2026}
}
```

## 致谢

FreeToken 深受 [mini-sglang](https://github.com/sgl-project/mini-sglang) 启发，并在设计与代码实现上借鉴或复用了以下优秀开源项目：
[SGLang](https://github.com/sgl-project/sglang)、[vLLM](https://github.com/vllm-project/vllm)、[FlashInfer](https://github.com/flashinfer-ai/flashinfer)、[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)、[LightLLM](https://github.com/ModelTC/lightllm) 以及 [llama.cpp](https://github.com/ggml-org/llama.cpp)。

## 开源协议

[Apache License 2.0](https://github.com/FlashML-org/FreeToken/blob/main/LICENSE)。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月18日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
