# LLM 面试题：23 道精选题与追问

先用一分钟给出结论，再解释公式、适用条件与工程取舍。每题包含简答、推导或例子、追问和常见错误；公式中的尺寸按本题约定，不直接套到所有模型。

## 按主题复习

| 主题 | 题目 |
| --- | --- |
| Attention 与架构 | [Q1 缩放](#q1) · [Q2 因果掩码](#q2) · [Q3 多头形状](#q3) · [Q4 GQA](#q4) · [Q5 RoPE](#q5) · [Q6 RMSNorm](#q6) · [Q7 残差与归一化](#q7) |
| 推理与显存 | [Q8 KV Cache 估算](#q8) · [Q9 缓存一致性](#q9) · [Q10 Prefill/Decode](#q10) · [Q11 Flash/PagedAttention](#q11) · [Q21 推测解码](#q21) · [Q22 连续批处理](#q22) · [Q23 PD 分离](#q23) |
| 微调与训练 | [Q12 LoRA](#q12) · [Q13 QLoRA](#q13) · [Q14 SFT 数据](#q14) · [Q15 标签与 Padding](#q15) · [Q16 梯度累积](#q16) · [Q17 DPO/RLHF](#q17) |
| 工程与评估 | [Q18 量化](#q18) · [Q19 分布式](#q19) · [Q20 模型评估](#q20) |

配套 [五个手写实现](../examples/llm_from_scratch/README.md) 和 [训练与推理排障手册](../08_AI_Deploy_Engineer/Troubleshooting.md)。

<a id="q1"></a>

## Q1：Attention 为什么除以 sqrt(d_k)？

**简答**：控制点积随维度增长的尺度，减轻 softmax 饱和。

**推导**：若 Q、K 各维独立、均值为 0、方差为 1，则点积是 d_k 项乘积之和，方差约为 d_k；除以 sqrt(d_k) 后方差约为 1。独立性只是分析假设，不是训练后张量的保证。

**追问**：饱和有什么影响？概率集中在少数位置，其余位置的 softmax 梯度趋小。

**常见错误**：说“为了让概率和为 1”。归一化由 softmax 完成。

来源：[Transformer](https://arxiv.org/abs/1706.03762)；实验：[Attention](../examples/llm_from_scratch/README.md#attention)。

<a id="q2"></a>

## Q2：有因果掩码，为什么训练仍能并行？

**简答**：训练时整段目标文本已知，可以一次计算所有位置；掩码阻止当前位置读取未来，推理时未来 token 尚不存在。

**例子**：输入 `[BOS, A, B]`，对应预测目标 `[A, B, EOS]`。位置 A 预测 B 时只能看 BOS、A，不能读取输入中后面的 B。实现可用未移位 labels，由模型内部完成 shift；必须核对实际 loss 接口。

**追问**：只用下三角 mask 就够吗？还要处理 padding 和监督范围；每个参与计算的 query 应有可用 key。

**常见错误**：未来位置的 score 设成 0。softmax 后仍可能有非零概率，应在 softmax 前屏蔽。

验证：[未来 token 改变不影响过去输出](../tests/test_llm_core.py)。

<a id="q3"></a>

## Q3：Multi-Head Attention 的张量形状如何变化？

**简答**：先投影 Q/K/V，拆成多个头，每头独立计算，再拼接并输出投影。

**例子**：X 为 `(B,T,D)`，h 个头、d_h=D/h。Q/K/V 拆为 `(B,h,T,d_h)`；分数为 `(B,h,T,T)`；每头输出 `(B,h,T,d_h)`，拼回 `(B,T,D)`。一般实现允许投影维度不同，此处是等宽自注意力。

**追问**：输出投影有什么作用？混合各头信息；只拼接不等于完整 MHA。

**常见错误**：将 reshape 当成 transpose，头与位置顺序错了，最终形状可能仍正确。

来源：[Transformer](https://arxiv.org/abs/1706.03762)；实验：[MHA](../examples/llm_from_scratch/README.md#mha)。

<a id="q4"></a>

## Q4：MHA、MQA、GQA 的区别是什么？

**简答**：它们主要区别在 KV 头共享程度。MHA 的 KV 头通常与 Q 头一样多；MQA 共享一组 KV；GQA 由一组 Q 头共享一组 KV。

**例子**：32 个 Q 头、8 个 KV 头，每 4 个 Q 头共享一组 KV；相同缓存 dtype、长度与头维度下，KV 元素数是 32 个 KV 头的四分之一。

**追问**：GQA 是否让模型总显存减少四分之三？不会，权重、激活、工作区等不按该比例变化。

**常见错误**：用 Q 头数代替 KV 头数估算缓存；把共享后的逻辑展开大小当作物理缓存大小。

来源：[GQA](https://arxiv.org/abs/2305.13245)。

<a id="q5"></a>

## Q5：RoPE 为什么能表达相对位置？

**简答**：对 Q/K 的二维子空间按位置旋转，内积中的旋转差只依赖两位置的差。

**推导**：记旋转矩阵为 R，则 `(R_m q)^T(R_n k)=q^T R_(n-m) k`。共同平移位置不改变这一内积；旋转也保留向量范数。

**追问**：这是否保证任意长度外推？不能，还受训练分布、位置频率与缩放策略影响。

**常见错误**：把相邻维度配对与前后半维度配对混用；两种布局转换后可等价，但权重与实现必须一致。

来源：[RoFormer](https://arxiv.org/abs/2104.09864)；实验：[RoPE](../examples/llm_from_scratch/README.md#rope)。

<a id="q6"></a>

## Q6：RMSNorm 和 LayerNorm 有什么区别？

**简答**：RMSNorm 用均方根缩放，不减均值；LayerNorm 使用均值和方差。

**公式**：`y_i = gamma_i × x_i / sqrt(mean(x²) + eps)`，均值沿特征维度计算。gamma 是可学习增益。

**追问**：输出 RMS 一定等于 1 吗？不一定，eps 与 gamma 都会影响结果。RMSNorm 也不保证输出零均值。

**常见错误**：把 RMS 写成标准差；省略 eps，使全零输入出现除零。

来源：[RMSNorm](https://arxiv.org/abs/1910.07467)；实验：[RMSNorm](../examples/llm_from_scratch/README.md#rmsnorm)。

<a id="q7"></a>

## Q7：残差连接与 Pre-Norm 分别解决什么问题？

**简答**：残差提供直接的信息与梯度路径；Pre-Norm 在子层输入前归一化，两者配合改善深层训练的条件。

**例子**：Pre-Norm 为 `x + F(Norm(x))`，Post-Norm 为 `Norm(x + F(x))`。比较时要固定深度、初始化、学习率和训练预算，不能只换公式再归因。

**追问**：有残差是否就不会梯度爆炸？不是，子层、优化器和数值精度仍可能不稳定。

**常见错误**：认为所有现代模型的归一化位置相同；忽略最后一层 Norm 与实现差异。

延伸：[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)。

<a id="q8"></a>

## Q8：KV Cache 显存如何计算？

**简答**：标准全注意力、等长序列的逻辑缓存字节数为 `2 × B × L × S × H_kv × d_h × bytes`。2 表示 K 和 V；B 是活跃序列数、L 是层数、S 是已缓存长度、H_kv 是 KV 头数、d_h 是头维度。

**例子**：B=4、L=32、S=4096、H_kv=8、d_h=128、BF16 每元素 2 字节，合计 2 GiB。改为 32 个 KV 头则为 8 GiB；GiB 使用 2^30 字节。

**追问**：为什么估算 2 GiB 仍然 OOM？公式没有包含权重、工作区、分配粒度、运行时预留与其他请求。滑窗、量化缓存或共享前缀也会改变物理占用。

**常见错误**：漏乘 2；把参数量当缓存量；按每张卡简单除以 TP 数而不核对头分片。

配套：[缓存计算脚本](../examples/llm_from_scratch/kv_cache.py)；参考：[Hugging Face 缓存策略](https://huggingface.co/docs/transformers/kv_cache)。

<a id="q9"></a>

## Q9：KV Cache 如何保证增量解码和整段计算一致？

**简答**：历史 K/V 必须来自同一模型、相同前缀、正确位置与相同处理方式，新 token 按绝对位置计算后追加。

**例子**：缓存长度为 100，新 token 的位置应从 100 开始，不能再次从 0 开始。一次解码多个新 token 时，掩码还需包含历史与新块内的因果关系。

**追问**：两段文本看起来一样就能共享缓存吗？要核对 token ID、模型与 adapter、位置和其他影响前向计算的配置，并保持身份隔离。

**常见错误**：追加新 K/V 却用从零对齐的矩形下三角掩码，误遮住历史 key。

验证：[整段因果 Attention 与增量前缀计算一致性](../tests/test_llm_core.py)。

进阶：[带 RoPE 的缓存解码](../examples/llm_from_scratch/CACHE.md)，检查位置偏移与分块输入。

<a id="q10"></a>

## Q10：Prefill 与 Decode 为什么要分别压测？

**简答**：Prefill 并行处理输入，Decode 逐步生成；二者的工作量、批处理方式和瓶颈不同。

**例子**：长输入拖慢首 token，先分解排队、预处理和 Prefill；首 token 快但后续慢，检查 Decode、缓存读取与服务端流式发送。不能仅凭现象断定 GPU 瓶颈。

**追问**：怎样定义 TTFT？明确从客户端发出还是服务端接收开始、到首个 token 还是首个网络事件结束。

**常见错误**：吞吐提升就认为每个用户更快；忽略批处理等待和尾延迟。

延伸：[部署实践](../08_AI_Deploy_Engineer/Practice.md)。

<a id="q11"></a>

## Q11：FlashAttention 和 PagedAttention 分别优化什么？

**简答**：FlashAttention 优化注意力计算中的内存访问；PagedAttention 优化服务中的 KV Cache 存储与管理。

**解释**：前者通过分块等方法减少中间注意力矩阵的内存读写；后者按块管理缓存，减少连续预留带来的浪费。一个关注计算 IO，一个关注缓存布局与调度，可组合使用。

**追问**：FlashAttention 是否把标准稠密注意力算术复杂度从 O(T²) 变成 O(T)？没有，重点是 IO 与中间存储。

**常见错误**：把分页管理理解成把所有缓存自动移到 CPU；声称任意负载都能同幅度加速。

来源：[FlashAttention](https://arxiv.org/abs/2205.14135)、[PagedAttention](https://arxiv.org/abs/2309.06180)。

<a id="q12"></a>

## Q12：LoRA 参数量、缩放和初始化如何解释？

**简答**：冻结 W，用低秩更新 `(alpha/r) BA`；A 为 `(r,d_in)`，B 为 `(d_out,r)`，新增参数 r(d_in+d_out)。

**例子**：4096×4096 的矩阵、r=8，新增 65,536 参数；原矩阵 16,777,216 参数，比例为 1/256。只对应这一层，不包含其他训练模块。

**追问**：为什么常用随机 A、零 B？初始更新为零；第一步 B 可收到梯度，A 的梯度通常为零。若 A/B 都为零，则两者都可能无法启动学习。

**常见错误**：把低秩更新当成压缩掉原始权重；漏计目标层数量；误认为 rank 增大一定更好。

来源：[LoRA](https://arxiv.org/abs/2106.09685)；实验：[LoRA 前向与合并](../examples/llm_from_scratch/README.md#lora)。

进阶：[手写梯度与训练](../examples/llm_from_scratch/TRAINING.md)，直接验证两种初始化的梯度路径。

<a id="q13"></a>

## Q13：QLoRA 为什么省显存，为什么未必更快？

**简答**：量化冻结的基座并训练 adapter，减少基座存储；计算仍涉及低精度权重处理、激活与 adapter。

**解释**：显存分为基座、adapter/梯度/优化状态、激活和工作区。量化存储位宽不等于计算位宽，元数据也占内存。

**追问**：4-bit 模型是否能直接全量训练？不能把量化加载与受支持的训练路径等同；需核对框架、算子与可训练参数。

**常见错误**：宣称总显存严格变成 BF16 的四分之一；忽略上下文长度与 batch；没有实测就承诺速度提升。

来源：[QLoRA](https://arxiv.org/abs/2305.14314)。

<a id="q14"></a>

## Q14：SFT 数据应该优先检查什么？

**简答**：目标是否明确、答案是否正确、格式是否统一，以及重复、泄漏与任务分布。

**例子**：要训练工单分类，先覆盖标签边界和少数类别；若大部分样本只是泛化闲聊，训练 loss 下降未必改善目标任务。

**追问**：数据越多越好吗？噪声、错误标签和高度重复会改变有效分布。比较时固定测试集，报告每个数据切片。

**常见错误**：随机拆分近重复样本，使模板同时进入训练和测试；只看训练 loss 判断数据质量。

实践：[数据质量检查](../11_Dataset_Tools/README.md)。

<a id="q15"></a>

## Q15：为什么 Padding 和 Label Shift 会让 loss 误导你？

**简答**：预测目标必须对齐，padding 和不参与监督的位置必须按 loss 约定屏蔽。

**例子**：如果只训练 assistant 回复，用户 prompt 仍参与注意力，但其 labels 可以设成该损失的忽略值；PyTorch CrossEntropyLoss 常用 -100。若模型内部已经 shift，外部再 shift 会错位。

**追问**：attention mask=0 是否自动让 loss 忽略该位置？不一定，attention mask 与 loss mask 控制不同阶段。

**常见错误**：忽略 EOS 监督，导致输出不停止；padding 占比高却按总长度解释平均 loss。

参考：[CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)。

<a id="q16"></a>

## Q16：梯度累积是否等价于增大 Batch？

**简答**：在损失缩放正确、随机性和状态一致等条件下，可近似大 batch 的梯度；不是无条件等价。

**例子**：每卡 micro-batch=2，4 卡、累积 8 步，有效 batch 为 64 条序列。各步有效 token 数不同，则“每步平均 loss 再等权平均”不等于所有 token 的总体平均。

**追问**：什么时候 optimizer.step？在累积窗口末尾；学习率调度与梯度裁剪应对齐真正的更新步，分布式同步也需相应安排。

**常见错误**：每个 micro-step 都清空梯度；忘记缩放 loss；把 BatchNorm 状态当作完全等价。

实践：[训练数值排障](../08_AI_Deploy_Engineer/Troubleshooting.md#nan)。

<a id="q17"></a>

## Q17：SFT、RLHF、DPO 怎么比较？

**简答**：SFT 学习示范；典型 RLHF 训练奖励模型并优化策略；DPO 用成对偏好与参考策略直接优化相对偏好。

**解释**：DPO 比较 chosen/rejected 的策略与参考策略对数概率差，beta 控制目标中的缩放。样本配对、参考模型和序列 log-prob 处理都影响训练。

**追问**：DPO 是否不需要偏好数据？仍需要。为什么偏好提升但事实正确性下降？偏好可能奖励风格或长度，需拆开评测。

**常见错误**：把对齐当作自动增加知识；声称 DPO 在所有任务上优于 RLHF。

来源：[DPO](https://arxiv.org/abs/2305.18290)。

<a id="q18"></a>

## Q18：量化后如何证明效果可以接受？

**简答**：固定硬件与负载，对比质量、显存、延迟、吞吐，而不是只看权重大小。

**例子**：建立原精度基线，在短/长输入、代码/数学、关键业务类别上分别评测；记录格式、校准数据、计算精度和实际 kernel。

**追问**：4-bit 一定比 8-bit 快吗？不一定，取决于算子、硬件、反量化成本和负载，必须实测。

**常见错误**：只看整体平均，漏掉关键切片回退；将模型压缩比例当成整个服务内存下降比例。

实践：[部署精度与量化](./Theory.md)、[排障手册](../08_AI_Deploy_Engineer/Troubleshooting.md)。

<a id="q19"></a>

## Q19：DP、TP、PP、ZeRO/FSDP 如何区分？

**简答**：DP 按数据分；TP 分层内张量计算；PP 分模型层；ZeRO/FSDP 分片参数、梯度或优化器状态，具体范围随配置而变。

**例子**：模型放得下但需要更多吞吐，可比较多副本；放不下时再考虑分片。每层通信的 TP 对互联敏感，PP 需考虑流水线气泡与 micro-batch。

**追问**：为什么多卡反而更慢？通信、同步、切分粒度或批量不足，需查看时间线，而不是只看显存。

**常见错误**：把“参数分片”当成“每张卡完全不需要完整层参数”；未核对收集时的峰值。

来源：[ZeRO](https://arxiv.org/abs/1910.02054)；实践：[部署理论](../08_AI_Deploy_Engineer/Theory.md)。

<a id="q20"></a>

## Q20：怎样避免 Benchmark 上升而用户体验退化？

**简答**：建立与真实任务匹配的版本化评测集，同时验证能力、安全边界与系统性能。

**例子**：新模型整体分数上升，但长输入引用、格式遵循或 p95 延迟退化，应按预设的关键切片与上线阈值判断，而非只看总分。

**追问**：LLM-as-judge 怎样使用？固定 rubric 与评审配置，打乱位置、用人工样本校准，保留分歧案例；随机任务重复运行。

**常见错误**：测试集参与调参；用同一模型自评作为唯一证据；不同输入负载的成本结果直接比较。

实践：[项目验收与结果边界](../PROJECTS.md)。

<a id="q21"></a>

## Q21：推测解码为什么能加速，会改变输出质量吗？

**简答**：draft 模型一次提议多个 token，目标模型并行验证并接受与前向一致的前缀；标准做法用目标模型前向验证，因此不改变输出分布。

**解释**：Decode 逐 token 受访存限制，batch 内并行度低。一次并行验证 k 个 token，接受率够高时等于一步产出多 token。MTP、Medusa、EAGLE 等把“提议”内置到模型结构；2026 的自适应验证用 draft 自身 logits 在线估计接受概率并持续重拟合，不依赖单独置信头。

**追问**：并发很高时还有收益吗？可能没有——GPU 已被大 batch 打满，draft 开销会抵消收益。接受率取决于 draft 与目标的一致程度，弱 draft 在难样本上接受率低。

**常见错误**：把推测解码当成“用小模型生成再拼贴”，忽略验证步骤保证分布一致；声称固定加速比而不说明负载与接受率。

来源：[Speculative Decoding](https://arxiv.org/abs/2211.17192)、[EAGLE](https://arxiv.org/abs/2401.15077)；概念：[服务调度](../08_AI_Deploy_Engineer/Theory.md)。

<a id="q22"></a>

## Q22：连续批处理和静态批处理有什么区别？

**简答**：静态批处理等整批生成完才释放槽位；连续批处理在每个解码步后让完成的请求退出、新请求加入，并按需抢占，提高 GPU 利用率。

**解释**：批内序列长度差异大时，静态批要等最长序列，短序列占着槽位浪费算力。连续批处理以步为粒度调度，代价是调度复杂度，以及抢占带来的换出/重算，可能影响尾延迟。

**追问**：吞吐上升是否意味着每个请求更快？不一定，要同时看 TTFT、TPOT 与 p95。抢占策略（重算还是换出）会怎样影响已排队的请求？

**常见错误**：把连续批处理等同于“无限加大 batch”；只看平均吞吐，忽略排队与尾延迟。

来源：[Orca](https://www.usenix.org/conference/osdi22/presentation/yu)；实践：[服务性能实验](../08_AI_Deploy_Engineer/Practice.md)。

<a id="q23"></a>

## Q23：为什么要做 Prefill/Decode 分离（PD 分离）？

**简答**：Prefill 计算密集、Decode 访存密集，资源画像不同；分离到不同实例可各自独立扩缩，提高整体利用率。

**解释**：分离后 Prefill 把 KV Cache 传给 Decode 实例（经 NVLink/RDMA）。收益来自专业化与独立扩展，代价是 KV 传输开销和更复杂的路由、调度与故障域。

**追问**：分离总是更快吗？不是，取决于互联带宽、序列长度分布与并发，传输开销可能吃掉收益。多轮对话怎样进一步降 TTFT？复用前缀缓存或跨实例传输上一轮的 KV（vLLM 报告长多轮最多约 3.3×），但要确认缓存真正命中。

**常见错误**：默认分离一定更好；把“传输 KV”当成免费；只因开启前缀缓存就假设命中，不核对 token/模型/位置一致。

来源：[PagedAttention](https://arxiv.org/abs/2309.06180)、[vLLM 博客](https://blog.vllm.ai/)；排障：[首 token 延迟](../08_AI_Deploy_Engineer/Troubleshooting.md#ttft)。

## 系统设计题

1. 设计高并发推理服务：如何调度 prefill/decode、控制 KV Cache 和处理取消请求？
2. 领域微调后通用能力下降，如何定位数据、学习率和灾难性遗忘？
3. 模型升级时如何防止 benchmark 上升但真实体验回退？

[返回章节首页](./README.md)
