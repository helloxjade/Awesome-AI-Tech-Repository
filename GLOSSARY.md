# AI 术语表

本页给出仓库中高频术语的简明定义。定义用于快速定位，不替代各章节的完整推导。

## 数学与训练

| 术语 | 含义 |
| --- | --- |
| MLE | Maximum Likelihood Estimation，选择使观测数据概率最大的参数。 |
| MAP | Maximum A Posteriori，在似然基础上加入参数先验。 |
| Gradient | 函数对参数的偏导数组成的向量，指向最快上升方向。 |
| Regularization | 通过约束参数或训练过程降低过拟合风险。 |
| Backpropagation | 在计算图上应用链式法则，高效计算参数梯度。 |
| Epoch | 训练数据被模型完整遍历一次。 |
| Batch | 一次前后向计算处理的一组样本。 |
| Learning Rate | 控制每次参数更新步长的超参数。 |
| Weight Decay | 在更新过程中衰减权重，常用于限制参数规模。 |

## 模型与架构

| 术语 | 含义 |
| --- | --- |
| Embedding | 将离散对象映射为连续向量表示。 |
| Token | tokenizer 处理文本后得到的基本序列单元，不一定等同于词。 |
| Attention | 根据 query 与 key 的相关性对 value 加权聚合。 |
| Transformer | 以 Attention、MLP、残差和归一化为主要组件的架构。 |
| Encoder | 将输入编码为上下文化表示的网络部分。 |
| Decoder | 根据已有状态或 token 生成输出的网络部分。 |
| RoPE | Rotary Positional Embedding，通过旋转 Q/K 注入位置信息。 |
| MoE | Mixture of Experts，每个输入只激活部分专家网络。 |
| VLM | Vision-Language Model，同时处理视觉与语言输入的模型。 |

## 大模型训练与推理

| 术语 | 含义 |
| --- | --- |
| SFT | Supervised Fine-Tuning，使用指令与答案示范进行有监督微调。 |
| RLHF | Reinforcement Learning from Human Feedback，利用人类偏好信号优化模型。 |
| DPO | Direct Preference Optimization，直接从偏好样本对学习相对偏好。 |
| PEFT | Parameter-Efficient Fine-Tuning，只训练少量新增或选定参数。 |
| LoRA | 用低秩矩阵表示权重更新的 PEFT 方法。 |
| Quantization | 用更低位宽表示权重或激活，降低内存与计算成本。 |
| KV Cache | 自回归解码时缓存历史 Key/Value，避免重复计算前缀。 |
| Prefill | 并行处理输入 prompt、建立初始 KV Cache 的阶段。 |
| Decode | 自回归地逐步生成新 token 的阶段。 |
| TTFT | Time To First Token，请求到首个输出 token 的时间。 |
| TPOT | Time Per Output Token，稳定生成阶段每个输出 token 的耗时。 |

## 检索与 RAG

| 术语 | 含义 |
| --- | --- |
| RAG | Retrieval-Augmented Generation，先检索外部证据再条件生成。 |
| Sparse Retrieval | 基于词项或稀疏向量的检索，如 BM25。 |
| Dense Retrieval | 使用稠密语义向量近邻搜索的检索。 |
| ANN | Approximate Nearest Neighbor，用近似结果换取向量检索效率。 |
| Reranker | 对召回候选进行更精细相关性排序的模型或规则。 |
| Recall@k | 前 k 个结果覆盖相关目标的比例。 |
| MRR | Mean Reciprocal Rank，首个相关结果排名倒数的平均。 |
| NDCG | 考虑相关性等级和位置折扣的排序指标。 |
| RRF | Reciprocal Rank Fusion，基于多个结果排名进行融合。 |

## Agent 与工程

| 术语 | 含义 |
| --- | --- |
| Agent | 在状态、工具和反馈闭环中推进目标的系统。 |
| Tool Calling | 模型生成结构化参数，由外部系统执行工具。 |
| Idempotency | 同一操作重复执行不会产生额外副作用。 |
| Prompt Injection | 不可信内容试图改变模型指令或诱导越权的攻击。 |
| Trace | 串联模型、工具和状态转移的完整执行记录。 |
| Throughput | 单位时间完成的请求、样本或 token 数。 |
| Tail Latency | p95、p99 等高分位延迟，反映慢请求体验。 |
| Drift | 数据、标签关系或模型输出分布随时间发生变化。 |
| SLO | Service Level Objective，对可用性、延迟等指标的目标。 |
| Canary Release | 先向少量流量发布新版本，再逐步扩大。 |

[返回总目录](./README.md)
