# 五个 LLM 核心机制手写实现

在 CPU 上用 NumPy 实现 Attention、Multi-Head Attention、RoPE、RMSNorm 与 LoRA 前向计算。每个机制都给出公式、形状、实验与检查方法，适合学完理论后手写或面试复习。Python 3.11+，不需要模型权重、GPU 或 API Key。

## 安装与运行

在仓库根目录执行；下面的激活命令适用于 macOS/Linux，Windows PowerShell 使用 `.venv\Scripts\Activate.ps1`：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/llm_from_scratch/requirements.txt
python examples/llm_from_scratch/demo.py
python -m unittest discover -s tests -v
```

五个基础函数放在 [core.py](./core.py)，前向运行入口为 [demo.py](./demo.py)。它使用固定随机种子与 float64 小张量，不包含自动求导或 GPU 性能结论。迁移到框架训练时还需验证梯度与低精度行为。

## 学完前向，再做这三步

1. 在 [留白练习](../../exercises/README.md) 中自行实现五个函数，用数学检查验收。
2. 运行 [手写 LoRA 训练](./TRAINING.md)，推导并检查梯度，比较初始化与留出误差。
3. 运行 [KV Cache 解码](./CACHE.md)，把 RoPE、掩码与缓存状态串起来，验证整段/分块/逐 token 一致。

更多实验见 [实验目录](../README.md)。

## 输出概览

| 机制 | 示例输出 | 观察点 |
| --- | --- | --- |
| Attention | `(2,4,8)`，权重 `(2,4,4)` | 未来位置的注意力权重为 0 |
| MHA，2 个头 | `(2,4,8)`，权重 `(2,2,4,4)` | 拆头、拼头后恢复特征维度 |
| RoPE | `(2,4,8)` | 旋转前后的向量范数一致 |
| RMSNorm | `(2,4,8)` | gain=1 时 RMS 接近 1，eps 带来微小差异 |
| LoRA，rank=2 | `(2,4,6)`，adapter 参数 28 个 | 分支输出与合并权重输出一致 |

误差的末位随 NumPy 与平台浮点实现变化；测试用容差判断等价。

<a id="attention"></a>

## 1. Scaled Dot-Product Attention

`softmax(Q Kᵀ / sqrt(d_k)) V`。Q 为 `(...,Tq,Dk)`，K 为 `(...,Tk,Dk)`，V 为 `(...,Tk,Dv)`，输出 `(...,Tq,Dv)`；前导维度按 NumPy 规则广播。

函数返回输出和注意力权重；softmax 减去每行最大值。布尔 mask 中 **True 表示允许读取**，可广播到分数形状；所有 key 都被屏蔽的行会报错，调用方应剔除无效 query。原理见 [Transformer](https://arxiv.org/abs/1706.03762)。

**动手改**：将最后一个 token 的值放大，比较有/无因果 mask 时前面位置的输出。先预测哪些位置会变，再运行验证。

## 2. 因果 Attention 数据流

```mermaid
flowchart LR
    X[输入 X] --> Q[Q 投影]
    X --> K[K 投影]
    X --> V[V 投影]
    Q --> S[Q K 转置 / sqrt d]
    K --> S
    S --> M[屏蔽未来位置]
    M --> P[按行 Softmax]
    P --> O[权重乘 V]
    V --> O
```

掩码控制信息可见性，loss mask 控制哪些位置接受监督。两者不能互相替代。增量计算的测试先缓存历史 K/V，再只计算当前位置，验证其输出与整段因果计算一致。

<a id="mha"></a>

## 3. Multi-Head Attention

本实现是等宽自注意力：X `(B,T,D)`；四个投影矩阵均为 `(D,D)`；采用行向量约定 `X @ W`，D 必须能被头数 h 整除。

拆头为 `(B,h,T,D/h)`，调用 Attention，拼头后再做输出投影。不包含 bias、dropout、残差或 GQA。输入 `(T,T)` mask 可在所有 batch/head 间共享；每个 batch 独立的 mask 使用 `(B,1,T,T)`。

**动手改**：在 D=8 下比较 1、2、4 个头的分数形状。参数量如何变化？这里四个等宽矩阵的总参数不随 h 改变。

<a id="rope"></a>

## 4. Rotary Position Embedding

对相邻特征对 `(x_2i,x_2i+1)` 做旋转，角度为 `position × base^(-2i/D)`；输入 `(...,T,D)`，D 为正偶数，位置向量长度为 T。

RoPE 应用在 Q/K 上；这里独立展示旋转，尚未组装完整模型。不同实现的维度配对布局应与权重一致。原理见 [RoFormer](https://arxiv.org/abs/2104.09864)。

**动手改**：Q、K 的位置同时加 10，观察内积；然后只移动 K。两种变化分别对应共同平移与相对位置改变。

<a id="rmsnorm"></a>

## 5. RMSNorm

`y = x / sqrt(mean(x²) + eps) × gain`，沿最后一维归一化；gain 为 `(D,)`。保留 eps，并在零输入上验证输出有限。原理见 [RMSNorm](https://arxiv.org/abs/1910.07467)。

**动手改**：把 gain 改成不同数值，比较输出 RMS 与均值。它没有去均值，也不保证 RMS 始终为 1。

<a id="lora"></a>

## 6. LoRA Linear

W 为 `(Dout,Din)`，A 为 `(r,Din)`，B 为 `(Dout,r)`。函数计算 `X Wᵀ + (alpha/r) X Aᵀ Bᵀ`，输出为 `(...,Dout)`，与 Attention 投影的行向量权重布局不同，转置在公式中明确给出。

新增参数 `r(Din+Dout)`；示例 Din=8、Dout=6、r=2，共 28 个。以 `W_merged = W + (alpha/r) BA` 验证合并等价；训练常用随机 A、零 B，示例非零 B 用于观察更新效果。原理见 [LoRA](https://arxiv.org/abs/2106.09685)。

**动手改**：先将 B 清零，再改 alpha 或 rank，比较输出与参数数量。合并等价依赖这里的线性、无 dropout 前向定义，不直接推广到所有 adapter 变体。

## KV Cache 显存计算

[kv_cache.py](./kv_cache.py) 只用标准库。默认计算面试 [Q8](../../05_LLM_LargeModel/Interview.md#q8) 的全注意力逻辑缓存：

```bash
python examples/llm_from_scratch/kv_cache.py
python examples/llm_from_scratch/kv_cache.py --kv-heads 32
```

分别输出 **2 GiB** 与 **8 GiB**。这是缓存元素存储量，不是整个模型、每卡峰值或可用并发的承诺；滑窗、块分配、量化与前缀共享需要另行建模。

## 正确性检查

[测试代码](../../tests/test_llm_core.py) 覆盖标量 Attention 参考计算、因果性、增量一致性、MHA 拆头/投影、RoPE 范数与相对位置、RMSNorm 已知值和 LoRA 合并。先通过数学检查，再考虑替换为 PyTorch 与真实模型。

[返回 LLM 章节](../../05_LLM_LargeModel/README.md) · [返回总目录](../../README.md)
