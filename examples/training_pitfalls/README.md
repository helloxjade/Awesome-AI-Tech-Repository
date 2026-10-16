# 工程陷阱实验室：指标很好，为什么仍然做错了？

三个小实验分别复现实体划分不当、padding 损失分母错误与梯度累积权重错误。所有数据由脚本生成，只依赖 NumPy，连接 [机器学习实践](../../01_ML_Traditional/Practice.md)、[深度学习实践](../../02_DL_DeepLearning/Practice.md) 与大模型训练。

## 运行

先按 [环境说明](../llm_from_scratch/README.md) 安装，在仓库根目录执行：

```bash
python -m examples.training_pitfalls.demo
python -m unittest discover -s tests -p 'test_training_pitfalls.py' -v
```

代码：[demo.py](./demo.py)。以下数字在 2026-10-03、本地 Python 3.14.2、NumPy 2.5.3 上验证。

## 1. 同一实体的记录随机划分，准确率能到 100%

生成 100 个实体，每个实体 8 条记录。标签对实体固定，但各实体的标签随机。分类器只记忆训练数据中的“实体 ID → 标签”，未知 ID 使用训练集多数类。

| 划分 | 测试准确率 | 训练/测试共享实体数 |
| --- | --- | --- |
| 按记录随机划分，640 训练 / 160 测试 | 100% | 80 |
| 按实体划分，80 训练实体 / 20 测试实体 | 45% | 0 |

如果部署目标是新实体，随机记录划分测试了记忆效果，不能代表新实体泛化。测试记录从未直接进入训练，仍不足以证明实体隔离正确。若真实任务是已知实体的未来行为，划分应按时间与可用信息设计；不是所有实体重叠都自动构成泄漏。

**动手改**：增加每个实体的记录数，观察随机划分结果；再添加真正与标签相关的特征，比较记忆与泛化。

参考：[scikit-learn 分组交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)。

## 2. 加 padding 就让 loss 降了四倍，模型却没有改变

两个有效位置的 logits 为 `[[2,0],[0,2]]`，标签为 `[0,1]`。平均交叉熵约 0.126928。追加 6 个 padding 位置，标签设为 -100，所有有效预测保持不变。

| 损失定义 | 无 padding | 6 个 padding |
| --- | --- | --- |
| 总有效损失 / 有效位置数 | 0.126928 | 0.126928 |
| padding 损失设 0，再按所有位置平均 | 0.126928 | 0.031732 |

错误发生在分母。屏蔽位置不参与监督时，它们不应进入这里定义的有效-token 平均；否则不同 padding 比例让 loss 不可直接比较。全被忽略的样本还需明确处理，实验函数对此报错。

**动手改**：只增加 padding、不改变有效 logits。解释哪一种 loss 会变化，为什么不是模型质量提升。

参考：[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)；关联：[标签与 Padding 面试题](../../05_LLM_LargeModel/Interview.md#q15)。

## 3. 不同大小的 Micro-Batch，不能直接平均平均值

标量模型 `y_hat=w*x`，w=0，四个 x 都为 1，目标为 `[0,0,0,10]`。定义总体 MSE 为四个元素等权平均。拆成前 3 个元素与最后 1 个元素：

```text
第一块平均梯度 = 0
第二块平均梯度 = -20
错误：两块梯度等权平均 = (0 - 20) / 2 = -10
正确：按有效元素数加权 = (3 × 0 + 1 × -20) / 4 = -5
直接计算完整 batch 的平均梯度 = -5
```

两种累积方式代表不同的样本权重。LLM 每个 micro-batch 的有效监督 token 数可能不同；若目标是总体 token 平均，应按有效数量归约。如果刻意定义为序列等权，需另写相应目标与归约，不能混用这套公式。

**动手改**：重分成两个等长块，再比较；然后改变有效长度，验证等权平均何时碰巧成立。

参考：[PyTorch 梯度累积示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-accumulation)；关联：[梯度累积面试题](../../05_LLM_LargeModel/Interview.md#q16)。

## 练习验收

至少能解释：当前评估代表已知实体、新实体还是未来时间；loss 的分母对应样本、序列还是有效 token；修复以后哪一个指标应改变，哪一个输出应保持不变。

保留失败定义、修正定义、实际结果与适用条件；不把合成实验的数值当成实际任务效果。

[返回实验目录](../README.md) · [返回总目录](../../README.md)
