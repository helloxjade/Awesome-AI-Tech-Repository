# 可复现实验目录

从能跑的机制，到能解释的失败。NumPy 实验使用 CPU、固定种子与小数据；没有模型下载、GPU 或 API Key。标准库工具不需要 NumPy。先按 [安装说明](./llm_from_scratch/README.md) 配置环境，再在仓库根目录运行。

## 实验与产出

| 实验 | 命令 | 应得到的证据 |
| --- | --- | --- |
| [五个前向机制](./llm_from_scratch/README.md) | `python examples/llm_from_scratch/demo.py` | 形状、因果掩码、旋转范数与合并等价 |
| [手写 LoRA 训练](./llm_from_scratch/TRAINING.md) | `python -m examples.llm_from_scratch.lora_training` | 有限差分梯度、训练/留出误差、初始化失败 |
| [带 RoPE 的缓存解码](./llm_from_scratch/CACHE.md) | `python -m examples.llm_from_scratch.cache_decode` | 整段/分块/逐 token 一致与计算量计数 |
| [工程陷阱实验室](./training_pitfalls/README.md) | `python -m examples.training_pitfalls.demo` | 实体划分、padding 分母、梯度累积的反例 |
| [推理显存预算](../08_AI_Deploy_Engineer/Memory_Budget.md) | `python scripts/estimate_memory.py` | 权重、单序列缓存、用户预留与逻辑上限 |
| [手写练习与验收](../exercises/README.md) | `python -m exercises.check_answers --reference` | 参考实现的数学检查；作答时去掉 reference 参数 |
| [离线检索评测](./retrieval_baseline/README.md) | `python examples/retrieval_baseline/demo.py --eval` | 证据标签、Recall/MRR 与不可回答误召回 |

其中 LoRA 训练是合成线性任务，缓存解码器是随机权重小模型，计算量与显存预算是逻辑估算。每项的任务、数据、结果和边界见对应说明。

## 按学习阶段选择

```mermaid
flowchart LR
    A[基础前向] --> B[留白练习]
    B --> C[手写梯度与训练]
    B --> D[缓存位置与解码]
    C --> E[训练与评估陷阱]
    D --> F[显存预算与压测设计]
```

## 修改实验时记录什么？

```text
任务与预期不变量：
Python / NumPy 版本、随机种子：
数据构造、划分与监督范围：
基线命令与输出：
只改变的主要变量：
修改后的命令与输出：
改善、退化与未解释的样例：
可验证结论及其边界：
```

运行 `python -m unittest discover -s tests -v` 检查参考实现，再保留逐实验输出。新增实验应包含至少一个独立参考或不变量检查；结果来自实际运行时，注明环境与日期。

[返回总目录](../README.md)
