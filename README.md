# Awesome AI Tech Repository

> 中文 AI 学习与工程指南：23 道大模型面试题、5 个核心机制手写实现、训练与推理排障。

A Chinese AI learning and engineering guide with 20 LLM interview questions, 5 NumPy implementations, and training/inference troubleshooting.

面向 AI 入门学习者、算法岗位候选人与大模型应用开发者。覆盖数学、机器学习、深度学习、NLP、计算机视觉、LLM、RAG、Agent 与部署；核心章节按 **理论 → 实践 → 面试 → 一手资源** 组织。

> 本仓库强调“理解原理、能做取舍、可以落地”。资料会持续变化，涉及框架能力与模型指标时，请以对应官方文档为准。

## 从这三个入口开始

- **[23 道精选面试题](./05_LLM_LargeModel/Interview.md)**：简答、公式或例子、追问与常见错误，覆盖 Attention、KV Cache、LoRA、训练与评估。
- **[5 个核心机制手写实现](./examples/llm_from_scratch/README.md)**：Attention、MHA、RoPE、RMSNorm、LoRA；NumPy + CPU 即可运行，附形状与数学正确性测试。
- **[训练与推理排障手册](./08_AI_Deploy_Engineer/Troubleshooting.md)**：NaN、OOM、微调能力回归、吞吐低、首 token 慢，每类给出检查顺序与回归验证。

先运行手写示例，Python 3.11+，无需模型下载、GPU 或 API Key。以下使用 macOS/Linux 命令；Windows 激活方式见 [示例说明](./examples/llm_from_scratch/README.md)。

```bash
git clone https://github.com/helloxjade/Awesome-AI-Tech-Repository.git
cd Awesome-AI-Tech-Repository
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/llm_from_scratch/requirements.txt
python examples/llm_from_scratch/demo.py
```

输出包含每个机制的张量形状、因果掩码效果、RoPE 范数误差与 LoRA 合并误差。学习顺序与阶段验收见 [学习路线与速查](./ROADMAP.md)。

## 从“写对公式”到“验证行为”

| 继续做什么 | 可以看到什么 |
| --- | --- |
| [手写 LoRA 训练](./examples/llm_from_scratch/TRAINING.md) | 自己算梯度，用有限差分核验；比较 rank 与初始化对留出误差的影响 |
| [KV Cache 解码实验](./examples/llm_from_scratch/CACHE.md) | RoPE、缓存和掩码串成小解码器，验证整段/分块/逐 token 输出一致 |
| [工程陷阱实验室](./examples/training_pitfalls/README.md) | 复现实体划分的 100% 假象、padding 分母错误与累积梯度误权重 |
| [推理显存预算](./08_AI_Deploy_Engineer/Memory_Budget.md) | 拆开权重、单序列缓存与预留，解释逻辑容量为什么不等于服务并发 |

想检查自己是否真正会写，可以从 [五道留白练习](./exercises/README.md) 开始；完整命令与实验边界见 [实验目录](./examples/README.md)。

## 按你现在的问题找内容

| 你想解决的问题 | 从哪里开始 | 可以完成什么 |
| --- | --- | --- |
| 刚入门，不知道学习顺序 | [数学与 Python](./00_Base_Math_Python/README.md) → [机器学习](./01_ML_Traditional/README.md) | 建立基础与第一个评估基线 |
| 准备大模型工程面试 | [23 道精选题与追问](./05_LLM_LargeModel/Interview.md) · [Agent 面试](./07_AI_Agent/Interview.md) | 练习原理、计算题与系统设计 |
| 原理看懂了，但写不出来 | [五个手写实现](./examples/llm_from_scratch/README.md) | 验证张量变换、掩码和公式 |
| 不想只看答案，想自行验收 | [留白练习](./exercises/README.md) · [手写训练](./examples/llm_from_scratch/TRAINING.md) | 用不变量和梯度检查验证理解 |
| 训练 loss 很好，结果却不可信 | [工程陷阱实验室](./examples/training_pitfalls/README.md) | 核对划分单位、损失分母与累积权重 |
| RAG 回答错了，怎样定位 | [RAG 理论](./06_RAG_Application/Theory.md) · [检索实验](./examples/retrieval_baseline/README.md) | 区分检索失败与生成失败 |
| MCP 怎么接入，Agent 怎么评测 | [Agent 工程补充](./07_AI_Agent/Engineering.md) | 设计接入边界、上下文实验与评分规则 |
| 训练 NaN、推理慢或显存不够 | [排障手册](./08_AI_Deploy_Engineer/Troubleshooting.md) · [KV Cache 计算](./examples/llm_from_scratch/README.md) | 定位异常阶段，验证修复 |
| 想做一个能展示的项目 | [五个项目实战路线](./PROJECTS.md) | 按步骤、指标与验收清单完成项目 |

## 如何使用

- **系统学习**：按 00 → 08 顺序阅读，每章按 Theory → Practice → Interview 完成理解、实验与自测。
- **面试冲刺**：从目标岗位对应章节的 Interview 开始；答题时说明原理、适用条件、局限与工程权衡。
- **项目落地**：先查看 [项目实战路线](./PROJECTS.md)，再进入对应章节的 Practice。
- **查漏补缺**：先尝试复述问题，再回到 Theory 定位知识缺口，不建议只背结论。

## 快速入口

- [学习路线与速查](./ROADMAP.md)：三条目标路线、架构图和公式速查。
- [可复现实验目录](./examples/README.md)：前向、训练、缓存解码、工程反例、显存预算与练习验收。
- [项目实战路线](./PROJECTS.md)：从机器学习基线到可观测 Agent 服务的五个递进项目。
- [术语表](./GLOSSARY.md)：集中查询常见缩写、指标与工程概念。
- [贡献指南](./CONTRIBUTING.md)：新增内容、核验资料和提交改动的统一规范。

## 学习路线

| 路线 | 推荐顺序 | 适合人群 |
| --- | --- | --- |
| AI 入门 | 00 → 01 → 02 → 03/04 | 希望建立完整基础的学习者 |
| 大模型应用 | 02 → 05 → 06 → 07 → 08 | LLM、RAG、Agent 开发者 |
| 面试准备 | 对应章节 Interview → Theory → Resources | 算法与 AI 工程岗位候选人 |
| 工程进阶 | 05 → 06/07 → 08 → 11 | 关注性能、可靠性和部署的工程师 |

## 目录导航

| 章节 | 主题 | 主要内容 | 状态 |
| --- | --- | --- | --- |
| [00](./00_Base_Math_Python/) | 数学与 Python | 线代、概率、优化、Python 工程基础 | 理论 + 面试 + 实践 |
| [01](./01_ML_Traditional/) | 传统机器学习 | 监督学习、树模型、聚类、降维、评估 | 理论 + 面试 + 实践 |
| [02](./02_DL_DeepLearning/) | 深度学习 | 反向传播、优化器、归一化、经典架构 | 理论 + 面试 + 实践 |
| [03](./03_NLP/) | 自然语言处理 | 文本表示、序列任务、预训练语言模型 | 理论 + 面试 + 实践 |
| [04](./04_CV_ComputerVision/) | 计算机视觉 | 分类、检测、分割、ViT、多模态基础 | 理论 + 面试 + 实践 |
| [05](./05_LLM_LargeModel/) | 大语言模型 | 预训练、对齐、PEFT、量化与推理 | 23 道精选题 + 5 个手写实现 |
| [06](./06_RAG_Application/) | RAG | 数据处理、召回、重排、生成与评估 | 理论 + 面试 + 实践 |
| [07](./07_AI_Agent/) | AI Agent | 规划、记忆、工具、状态、安全与观测 | 理论 + 面试 + 实践 |
| [08](./08_AI_Deploy_Engineer/) | 部署工程 | 导出、推理服务、压测、容器与排障 | 理论 + 面试 + 实践 + 排障手册 |
| [09](./09_Extra_Study/) | 拓展专题 | 多模态、强化学习、安全与系统能力 | 索引 |
| [10](./10_Course_Books_Paper/) | 课程、书籍、论文 | 分阶段阅读清单与阅读方法 | 索引 |
| [11](./11_Dataset_Tools/) | 数据集与工具 | 数据、实验、评测和工程工具 | 索引 |

## 仓库规范

- 核心章节统一包含 README、Theory、Interview、Practice 和 Resources。
- 仓库不存放模型权重或大型原始数据，只保留合法来源和官方获取入口。
- 资源优先引用论文、官方文档与官方仓库；新增内容遵循 [贡献指南](./CONTRIBUTING.md)。

## 知识点的掌握标准

一个主题至少应能回答四个问题：

1. 它解决什么问题，核心假设是什么？
2. 关键公式或数据流是什么？
3. 与替代方案相比如何取舍？
4. 在真实系统中如何评估、监控和排错？

## 内容约定

- 中文叙述配合英文术语，便于检索原始资料。
- 公式中的符号会在附近解释；代码只展示关键机制，不替代完整工程。
- Resources 优先收录论文、官方文档和官方仓库，并说明适用阶段。
- 模型榜单、版本与价格变化快，不把短期排名写成长期结论。

## 更新记录

- **2026-11-29**：补充 [LLM 后训练的采样偏差](./05_LLM_LargeModel/Theory.md#采样引擎与训练器的策略差异)、[RAG 多跳证据与引用评估](./06_RAG_Application/Practice.md#实验四多跳证据与引用评估)、[Agent 多轮可靠性评测](./07_AI_Agent/Engineering.md#5-多轮任务的可靠性评测) 和 [分层 KV 缓存压测](./08_AI_Deploy_Engineer/Practice.md#实验四分层-kv-缓存压测)。
- **2026-10-15**：新增 LLM 推理服务调度（连续批处理、推测解码、PD 分离与多轮 KV 传输）、3 道推理服务面试题与 vLLM/SGLang 资源。
- **2026-10-03**：扩写 20 道大模型面试题；新增 5 个前向实现、手写 LoRA 训练、缓存解码、工程陷阱实验、留白练习、显存预算、排障手册与学习路线。
- **2026-10-01**：新增可运行的离线检索评测实验、MCP/上下文工程/Agent 评测专题、问题导航与自动检查。
- **2026-08-31**：新增章节实践单、综合项目路线、术语表和贡献规范。
- **2026-08-20**：补齐 00–11 第一版内容，统一章节结构并修复仓库内导航。
- **2026-06-05**：初始化目录与面试资料。

## License

如果这里的解释或实验帮你解决了问题，欢迎 star 收藏，也欢迎用 Issue 提交具体的错误样例，或按 [贡献指南](./CONTRIBUTING.md) 补充可验证的内容。

本仓库使用 [MIT License](./LICENSE)。
