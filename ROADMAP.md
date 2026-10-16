# AI 学习路线与复习速查

按目标选择路线，每个节点产出一份可验证结果。时间安排依基础与设备而变；先完成验收，再进入下一个节点。

## 三条路线

| 目标 | 顺序 | 阶段成果 |
| --- | --- | --- |
| 算法基础与求职 | [数学/Python](./00_Base_Math_Python/) → [机器学习](./01_ML_Traditional/) → [深度学习](./02_DL_DeepLearning/) → [NLP](./03_NLP/)/[CV](./04_CV_ComputerVision/) | 完成基线、数据划分、误差分析，能解释指标与模型取舍 |
| 大模型原理与面试 | [LLM 理论](./05_LLM_LargeModel/Theory.md) → [手写实现](./examples/llm_from_scratch/README.md) → [留白练习](./exercises/README.md) → [23 道面试题](./05_LLM_LargeModel/Interview.md) | 画出数据流、写对张量变换、推导参数量与缓存量 |
| AI 工程与上线 | [Agent 工程](./07_AI_Agent/Engineering.md) → [部署实践](./08_AI_Deploy_Engineer/Practice.md) → [排障手册](./08_AI_Deploy_Engineer/Troubleshooting.md) | 建立任务与性能基线，复现失败，验证修复及回滚 |

## 大模型路线图

```mermaid
flowchart LR
    A[张量与矩阵乘法] --> B[Attention 与因果掩码]
    B --> C[多头与位置编码]
    C --> D[归一化与残差]
    D --> E[微调 数据与 LoRA]
    C --> F[推理 KV Cache]
    E --> G[质量评估]
    F --> H[延迟 吞吐 显存]
    G --> I[排障与回归]
    H --> I
```

## 四次复习，每次完成一项验收

1. **架构**：不看代码写出 Attention 与 MHA 的每一步形状，解释 causal mask，运行手写示例检查。
2. **训练**：计算 LoRA 参数量，检查 label shift、padding 与累积梯度的缩放，回答面试 Q12–Q17。
3. **推理**：手算 2 GiB 缓存示例，再用脚本核对；解释为何它不代表整机峰值，回答 Q8–Q11。
4. **工程**：选择一个排障案例，列出假设、证据与单变量验证方案，区分已经测量与尚未验证的结论。

## 把复习变成可展示的实验

- **训练证据**：[手写 LoRA](./examples/llm_from_scratch/TRAINING.md)，同时报告梯度检查、训练/留出误差和初始化反例。
- **推理证据**：[缓存解码](./examples/llm_from_scratch/CACHE.md)，验证每个切分点、逐 token 输入与位置偏移故障。
- **评估证据**：[工程陷阱实验室](./examples/training_pitfalls/README.md)，解释实体划分与 loss 归约怎样改变结论。
- **容量证据**：[显存预算](./08_AI_Deploy_Engineer/Memory_Budget.md)，把公式假设与待测的峰值、延迟和失败率分开。

每项至少保留命令、配置、实际输出与结果边界，模板见 [实验目录](./examples/README.md)。

## 公式速查

| 主题 | 公式与条件 | 完整解释 |
| --- | --- | --- |
| Attention | `softmax(QKᵀ / sqrt(d_k))V`，softmax 前应用可见性 mask | [Q1–Q3](./05_LLM_LargeModel/Interview.md#q1) |
| LoRA 参数 | `r(d_in+d_out)`，按实际目标层累加 | [Q12](./05_LLM_LargeModel/Interview.md#q12) |
| 逻辑 KV 字节数 | `2BLSH_kv d_h bytes`，标准全注意力、等长序列 | [Q8](./05_LLM_LargeModel/Interview.md#q8) |
| 有效 batch | `micro-batch × 累积步数 × 数据并行副本数`，不是 TP/PP 总进程数 | [Q16](./05_LLM_LargeModel/Interview.md#q16) |
| 服务吞吐 | 测量区间完成数量 / 时间，说明按请求还是 token 计 | [部署理论](./08_AI_Deploy_Engineer/Theory.md) |

不等长序列的 KV 估算用活跃序列长度之和替代 B×S；padding、预分配与缓存块会影响物理占用。

[返回总目录](./README.md)
