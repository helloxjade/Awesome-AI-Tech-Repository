# RAG 资源与选型

## 框架与检索组件

| 资源 | 用途 | 适合场景 |
| --- | --- | --- |
| [LlamaIndex](https://docs.llamaindex.ai/) | 数据接入、索引与 RAG 工作流 | 快速实验与应用 |
| [LangChain](https://docs.langchain.com/oss/python/langchain/overview) | 组合检索、模型和工具组件 | 生态集成 |
| [Haystack](https://docs.haystack.deepset.ai/) | 检索与生成 pipeline | 模块化应用 |
| [Elasticsearch](https://www.elastic.co/guide/en/elasticsearch/reference/current/index.html) | BM25、过滤、向量和混合检索 | 搜索基础设施 |
| [FAISS](https://github.com/facebookresearch/faiss) | 本地向量索引算法库 | 原型与离线检索 |
| [Milvus](https://milvus.io/docs) | 分布式向量数据库 | 大规模向量服务 |

## 模型与评估

| 资源 | 用途 |
| --- | --- |
| [Sentence Transformers](https://www.sbert.net/) | embedding 与 cross-encoder |
| [BEIR](https://github.com/beir-cellar/beir) | 异构信息检索评测 |
| [RAGAS](https://docs.ragas.io/) | RAG 指标与实验框架 |
| [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) | RAG 代表性论文 |

## 选型原则

先明确数据量、过滤条件、更新频率、延迟、运维能力和合规边界，再选组件。数据库宣传指标不能替代在真实数据、过滤比例和并发下的压测。

[返回章节首页](./README.md)
