# 05｜大语言模型

本章从自回归语言建模出发，覆盖预训练、指令微调、偏好对齐、PEFT、量化、推理和评估。

## 学习目标

- 理解 Decoder-only LLM 的数据流、训练目标和扩展约束。
- 能比较 SFT、RLHF、DPO、LoRA 与量化方案。
- 能用质量、延迟、吞吐、显存和成本共同评估系统。

## 导航

- [Theory.md](./Theory.md)：架构、训练、对齐、微调、推理与评估。
- [Interview.md](./Interview.md)：23 道精选题，附推导、例子、追问与常见错误。
- [Practice.md](./Practice.md)：Prompt 基线、LoRA 计算与推理性能实验。
- [Resources.md](./Resources.md)：论文、官方框架和学习路径。
- [五个核心机制手写实现](../examples/llm_from_scratch/README.md)：Attention、MHA、RoPE、RMSNorm、LoRA 与缓存计算。
- [手写 LoRA 训练](../examples/llm_from_scratch/TRAINING.md)：手工梯度、有限差分、SGD 与留出验证。
- [KV Cache 解码](../examples/llm_from_scratch/CACHE.md)：RoPE 位置、分块掩码与增量一致性。
- [留白练习](../exercises/README.md)：自行实现，再用数学检查验收。
- [训练与推理排障](../08_AI_Deploy_Engineer/Troubleshooting.md)：数值、显存、质量回归和性能问题。

## 实践检查

- 计算一层 Attention 与 LoRA 的参数量。
- 估算 KV Cache 随 batch、序列长度和层数的变化。
- 为领域任务比较 prompting、RAG、PEFT 和全量微调。

[返回总目录](../README.md)
