# 手写练习：先实现，再用数学检查验收

在 [starter.py](./starter.py) 中补完五个函数，用现有的独立参考计算和性质检查验证答案。默认留白函数抛出 `NotImplementedError`；这是待完成的练习，不是可运行示例的故障。

## 开始

先按 [NumPy 环境说明](../examples/llm_from_scratch/README.md) 安装，在仓库根目录运行：

```bash
python -m exercises.check_answers --reference
python -m exercises.check_answers
```

第一条验证参考答案，11 项检查应通过。第二条验证你的 `starter.py`，未作答时预期失败；实现后逐项修复。检查器复用 [数学测试](../tests/test_llm_core.py)，参考代码修改后不会留下另一套不同的评分标准。

完整仓库测试和 CI 验证参考实现，不要求每位读者的练习文件已作答。这里的检查覆盖关键性质，不能证明任意输入上的完全正确。

## 五道题

| 题目 | 输入与输出 | 验收要点 | 面试关联 |
| --- | --- | --- | --- |
| Attention | Q/K/V；返回输出与权重 | 稳定 softmax、权重归一化、因果性、全屏蔽行报错 | [Q1–Q2](../05_LLM_LargeModel/Interview.md#q1) |
| MHA | `(B,T,D)` 与四个投影矩阵 | 正确拆头/拼头、输出投影、不可整除时报错 | [Q3](../05_LLM_LargeModel/Interview.md#q3) |
| RoPE | `(...,T,D)` 与位置向量 | 相邻特征配对、范数保持、共同平移内积不变 | [Q5](../05_LLM_LargeModel/Interview.md#q5) |
| RMSNorm | 输入与 `(D,)` 增益 | 只沿特征维归约、零输入有限、不减均值 | [Q6](../05_LLM_LargeModel/Interview.md#q6) |
| LoRA | 基座 W、A、B、alpha | 正确缩放、零 B 等价基座、合并等价 | [Q12](../05_LLM_LargeModel/Interview.md#q12) |

Attention 允许前导维度广播，mask 为布尔值且 True 表示可见；MHA 限定等宽自注意力。完整接口约定见 [手写实现说明](../examples/llm_from_scratch/README.md)。

## 作答顺序

1. 写出张量尺寸和一组具体的小数字，不急着写矩阵表达式。
2. 先处理不带 mask 的正常情况，再加入因果 mask 和必要的输入检查。
3. 根据失败测试定位哪个性质不满足，不以“最终形状正确”作为验收。
4. 通过后解释至少一个会产生“形状正确但内容错误”的实现方式。

<details>
<summary>完成或卡住后查看参考答案</summary>

五个函数的参考实现位于 [core.py](../examples/llm_from_scratch/core.py)。先比较数据流与矩阵方向，再比较代码行数。推荐先查看失败测试中的输入与期望结果，尝试自行解释差异。

</details>

## 进阶：从写对前向到验证系统行为

- [手写 LoRA 训练](../examples/llm_from_scratch/TRAINING.md)：推导梯度，检查零初始化与有限差分，比较留出误差。
- [KV Cache 解码实验](../examples/llm_from_scratch/CACHE.md)：解释位置偏移，检查分块与逐 token 输出一致。
- [显存预算](../08_AI_Deploy_Engineer/Memory_Budget.md)：给定预算计算逻辑容量，再列出上线前必须补测的未知量。

[返回总目录](../README.md)
