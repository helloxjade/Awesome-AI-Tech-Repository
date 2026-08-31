# 05｜大语言模型

本章从自回归语言建模出发，覆盖预训练、指令微调、偏好对齐、PEFT、量化、推理和评估。

## 学习目标

- 理解 Decoder-only LLM 的数据流、训练目标和扩展约束。
- 能比较 SFT、RLHF、DPO、LoRA 与量化方案。
- 能用质量、延迟、吞吐、显存和成本共同评估系统。

## 导航

- [Theory.md](./Theory.md)：架构、训练、对齐、微调、推理与评估。
- [Interview.md](./Interview.md)：公式题、选型题和系统设计题。
- [Practice.md](./Practice.md)：Prompt 基线、LoRA 计算与推理性能实验。
- [Resources.md](./Resources.md)：论文、官方框架和学习路径。

## 实践检查

- 计算一层 Attention 与 LoRA 的参数量。
- 估算 KV Cache 随 batch、序列长度和层数的变化。
- 为领域任务比较 prompting、RAG、PEFT 和全量微调。

[返回总目录](../README.md)
