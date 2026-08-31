# 09｜拓展学习专题

本目录收录主线之外但会显著拓宽 AI 工程能力的方向。建议先完成 [00–02](../README.md#目录导航)，再按岗位选择，不必一次学完。

## 专题地图

| 方向 | 核心问题 | 建议前置 | 起点 |
| --- | --- | --- | --- |
| 多模态 | 图像、文本、音频如何对齐与生成 | DL、NLP、CV | [CLIP](https://arxiv.org/abs/2103.00020) |
| 强化学习 | 如何从交互和延迟奖励学习策略 | 概率、优化、DL | [Spinning Up](https://spinningup.openai.com/) |
| 图神经网络 | 如何在图结构上聚合与传播信息 | 线代、DL | [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) |
| 推荐系统 | 召回、排序和反馈回路如何设计 | ML、工程 | [Recommenders](https://github.com/recommenders-team/recommenders) |
| 时间序列 | 趋势、季节性、漂移和多步预测 | 统计、ML | [Forecasting: Principles and Practice](https://otexts.com/fpp3/) |
| AI 安全 | 如何处理攻击、隐私、偏差与滥用 | LLM、Agent | [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework) |
| 分布式系统 | 一致性、容错、队列和可观测性 | Python、部署 | [Designing Data-Intensive Applications](https://dataintensive.net/) |

## 选择建议

- 做多模态产品：优先 CLIP/视觉编码器、跨模态对齐、VLM 评测。
- 做 Agent 或企业应用：优先安全、分布式系统和人机协作。
- 做推荐/广告：优先召回排序、因果推断、在线实验与反馈偏差。
- 做研究：在完成基础复现后再深入论文，不要只追逐最新术语。

## 学习产出

每个专题至少完成：一页概念图、一个可复现实验、一次失败分析和一份与替代方案的对比。

[返回总目录](../README.md)
