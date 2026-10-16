# KV Cache 解码实验：位置、掩码与一致性

把嵌入、RMSNorm、双头 Attention、RoPE、残差与输出投影串成一个小型前向解码器。它采用随机权重，目的在于检验整段计算、分块 Prefill 和逐 token 缓存解码是否一致，不生成有意义的语言。

## 运行

先按 [安装说明](./README.md) 准备环境，在仓库根目录执行：

```bash
python -m examples.llm_from_scratch.cache_decode
python -m unittest discover -s tests -p 'test_cache_decode.py' -v
```

代码：[cache_decode.py](./cache_decode.py)。模型只有一层自注意力，宽度 16、2 个头、词表大小 12，无 MLP 与训练。单序列、float64，不处理批内 padding、多层缓存或生产调度。

## 核心状态

| 状态 | 形状 | 含义 |
| --- | --- | --- |
| 当前输入 | `(T,)` | 词表内整数 ID |
| 当前 Q/K/V | `(2,T,8)` | 2 个头，每头 8 维 |
| 缓存 K/V | `(2,S,8)` | 所有已处理位置的 K/V；K 已应用 RoPE |
| 输出 logits | `(T,12)` | 当前各位置的词表分数 |

历史缓存长度是 S，新输入的位置为 `S + arange(T)`。用这些绝对位置旋转新 Q/K，保留历史 K/V。V 不做旋转。

新 query 的绝对位置 p 可以读取 key 位置 `0..p`，因此允许掩码是 `query_position >= key_position`。这同样适用于一次追加多个 token 的分块输入；只用从零开始的矩形下三角 mask 会误遮挡历史。

原理背景：[RoFormer](https://arxiv.org/abs/2104.09864)；概念复习：[缓存一致性面试题](../../05_LLM_LargeModel/Interview.md#q9)。

## 验证了哪些一致性？

1. 六个 token 一次输入，与在任意位置分成两个输入块相比，逐位置 logits 一致。
2. 从空缓存逐 token 输入，与一次整段因果计算相比，输出一致。
3. 四个 token 的 prompt 后贪心生成 8 个 token，完整前缀重算与缓存版本得到相同序列。
4. 新输入追加后，旧缓存内容保持不变；缓存长度按输入块长度增长。

这是无 dropout 的确定性前向比较，使用容差检验浮点等价。即使相同 logits 下贪心生成一致，也不代表随机采样在未固定随机过程时必然一致。

## 计算量不能当作速度

默认实验 2 个头、prompt 长度 4、生成 8 个 token。需要模型计算的前缀长度为 4..11，最后生成的 token 尚未再次送入模型：

```text
完整前缀重算：2 × sum(S², S=4..11) = 984 个注意力分数元素
缓存计算：    2 × (4² + sum(S, S=5..11)) = 144 个注意力分数元素
```

这只计算逻辑 QK 分数元素数量，不包含投影、MLP、输出层、内存复制与调度。NumPy 小张量的实际耗时不能用于推断 GPU 加速比例；这里不输出延迟。

本地验证（2026-10-03）：整段与两个输入块的最大 logits 误差约 8.88e-16，生成序列相同。每个切分点与逐 token 输入的检查均通过。

## 主动复现一个缓存 bug

先运行通过的测试，然后在工作副本中把 `positions = offset + np.arange(length)` 临时改成 `positions = np.arange(length)`：

- 缓存中的历史 K 保持旧位置旋转，新 Q/K 却重新从 0 编号。
- 输出形状仍正确，但内容不再与整段计算一致。
- [回归测试](../../tests/test_cache_decode.py) 通过替换位置旋转函数自动复现这个错误，确认测试能发现它；正常实现保持正确。

复原代码后重新运行全部检查。进一步练习：让输入块包含 2–3 个 token，解释为什么正确的矩形 mask 必须使用绝对位置。

[返回手写实现](./README.md) · [返回总目录](../../README.md)
