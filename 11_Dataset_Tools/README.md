# 11｜数据集与 AI 工具

本目录按工作流组织常用入口。使用数据集前必须查看许可、隐私、用途限制、版本和潜在污染。

## 数据集入口

| 资源 | 内容 | 使用提醒 |
| --- | --- | --- |
| [Hugging Face Datasets](https://huggingface.co/datasets) | NLP、视觉、音频与多模态数据 | 阅读 dataset card 与许可 |
| [UCI Machine Learning Repository](https://archive.ics.uci.edu/) | 经典结构化数据 | 适合教学基线 |
| [OpenML](https://www.openml.org/) | 数据、任务和实验结果 | 固定数据版本与 task |
| [Papers with Code Datasets](https://paperswithcode.com/datasets) | 按任务检索论文数据集 | 回到原始主页核对条款 |
| [Kaggle Datasets](https://www.kaggle.com/datasets) | 社区数据与竞赛数据 | 质量和许可需逐项核验 |

## 开发与实验

| 工具 | 用途 |
| --- | --- |
| [Jupyter](https://docs.jupyter.org/) | 探索与实验记录 |
| [scikit-learn](https://scikit-learn.org/stable/) | 传统 ML 与评估基线 |
| [PyTorch](https://docs.pytorch.org/) | 深度学习训练与推理 |
| [Transformers](https://huggingface.co/docs/transformers/) | 预训练模型工作流 |
| [MLflow](https://mlflow.org/docs/latest/) | 实验、模型和评测记录 |
| [DVC](https://dvc.org/doc) | 数据与流水线版本管理 |

## 数据质量检查

- 明确样本单位，检查重复、近重复、缺失、异常和标签冲突。
- 按用户、时间、设备或来源分组划分，防止实体泄漏。
- 比较训练、验证、测试与线上数据的类别和特征分布。
- 为人工标注定义指南、一致性检查和争议处理流程。
- 记录来源、许可、处理步骤、哈希/版本与可删除映射。

## 评测与可观测性

| 工具 | 用途 |
| --- | --- |
| [pytest](https://docs.pytest.org/) | 数据与模型代码测试 |
| [Great Expectations](https://docs.greatexpectations.io/) | 数据规则与质量验证 |
| [Evidently](https://docs.evidentlyai.com/) | 数据/预测漂移与评测 |
| [Prometheus](https://prometheus.io/docs/) | 服务指标采集 |

## 选择原则

先定义问题、成功指标与数据治理边界，再选择工具。工具不能替代清晰的数据契约、可复现实验和人工质量审查。

[返回总目录](../README.md)
