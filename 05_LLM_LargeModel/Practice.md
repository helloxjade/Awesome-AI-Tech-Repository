# LLM 实践

## 先手写五个核心机制

运行 [NumPy 手写实验](../examples/llm_from_scratch/README.md)，再尝试脱离答案实现 Attention、MHA、RoPE、RMSNorm 和 LoRA。先写出输入输出形状，再用标量参考、因果性、旋转不变量和合并等价性验证结果。训练数值和性能问题可对照 [排障手册](../08_AI_Deploy_Engineer/Troubleshooting.md)。

## 实验一：Prompt 与评测基线

**目标**：在决定微调前确认模型现有能力。

1. 收集覆盖正常、困难、边界和拒答的代表性样本。
2. 定义输出格式、正确性和安全性的评分 rubric。
3. 比较 zero-shot、few-shot 和结构化输出提示。
4. 固定模型、参数和 prompt 版本，记录逐样本结果。

**验收**：不只报告平均分；列出改进样本、退化样本和未解决错误。

## 实验二：LoRA 参数与显存估算

先运行 [手写 LoRA 训练](../examples/llm_from_scratch/TRAINING.md)，验证梯度与合并，再估算参数和显存。推理侧可用 [KV Cache 解码实验](../examples/llm_from_scratch/CACHE.md) 理解缓存增长，用 [显存预算工具](../08_AI_Deploy_Engineer/Memory_Budget.md) 练习容量计算。

选择一个公开模型配置，列出目标线性层的 \(d_{in}\)、\(d_{out}\)、数量和 rank，计算 LoRA 参数总量及相对比例。进一步估算可训练参数、梯度和优化器状态内存。

**验收**：计算能追溯到具体层；区分基座权重、adapter、激活与优化器状态；不使用脱离模型维度的缩减倍数。

## 实验三：Prefill 与 Decode 压测

固定硬件与模型，改变输入长度、输出长度和并发，分别记录 TTFT、TPOT、吞吐与峰值显存。

**复盘问题**：

- 输入加长主要影响哪个阶段？
- 并发提高后，吞吐和尾延迟如何变化？
- 量化带来的显存收益是否伴随质量或速度变化？

[返回章节首页](./README.md)
