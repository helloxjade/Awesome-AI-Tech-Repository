# 深度学习核心理论

## 1. 计算图与反向传播

神经网络是可微算子的组合。反向传播从损失出发，按链式法则反向累积梯度。自动微分负责记账，但仍需理解形状、梯度流和参数共享。

梯度检查用有限差分近似：

\[
\frac{\partial L}{\partial \theta_i}\approx
\frac{L(\theta_i+\epsilon)-L(\theta_i-\epsilon)}{2\epsilon}
\]

它适合小模型调试，不用于正常训练。

## 2. 激活与初始化

- Sigmoid 输出有界但两端饱和，深层网络易梯度消失。
- ReLU 计算简单且正区间不饱和，但可能出现长期输出零的神经元。
- GELU、SiLU 平滑地门控输入，常见于 Transformer。
- Xavier 初始化适合保持前后向方差；He 初始化常与 ReLU 搭配。具体增益取决于激活函数。

## 3. 优化器

SGD 的噪声可能帮助泛化；Momentum 累积方向减少震荡。Adam 对每个参数调整步长，初期收敛快。AdamW 将权重衰减与梯度更新解耦，不能简单把它视为“Adam 加 L2”在所有情况下完全等价。

实践中还要同时考虑学习率预热、衰减、梯度裁剪、有效 batch size 与混合精度。大 batch 往往需要相应调整学习率。

## 4. 归一化与正则化

| 方法 | 统计维度 | 典型用途 |
| --- | --- | --- |
| BatchNorm | batch 与空间维 | CNN；小 batch 时统计不稳 |
| LayerNorm | 单样本特征维 | Transformer、变长序列 |
| RMSNorm | 特征均方根 | 更简化的 Transformer 归一化 |

Dropout 随机屏蔽激活；数据增强改变输入分布；权重衰减限制参数规模；早停根据验证集停止。它们作用不同，不应机械叠加。

## 5. CNN 与 RNN

卷积通过局部连接和权重共享获得平移相关的归纳偏置。输出尺寸为：

\[
\left\lfloor\frac{H+2P-D(K-1)-1}{S}+1\right\rfloor
\]

RNN 递归维护状态，长序列中的连乘会导致梯度消失或爆炸；LSTM/GRU 使用门控缓解，但序列计算难以完全并行。

## 6. Attention 与 Transformer

Scaled Dot-Product Attention：

\[
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\]

缩放项控制点积方差，避免 softmax 过度饱和。多头机制让不同子空间独立建模关系。标准 self-attention 对序列长度的时间和注意力矩阵内存复杂度均为 \(O(n^2)\)；实际总成本还包含投影与 MLP。

Transformer 通过残差连接、归一化、位置表示和逐位置 MLP 构建。Encoder 擅长双向表征，Decoder-only 通过因果掩码自回归生成，Encoder-Decoder 适合输入输出明确分离的条件生成。

## 7. 训练排障

- loss 为 NaN：检查学习率、除零、log 输入、混合精度溢出和异常样本。
- loss 不降：检查标签、参数是否参与优化、梯度是否为零、训练模式和数据预处理。
- 训练好验证差：检查泄漏与分布差异，再考虑增强、正则化或减小模型。
- GPU 利用率低：区分数据加载、CPU 预处理、通信、kernel 碎片和 batch 太小。
