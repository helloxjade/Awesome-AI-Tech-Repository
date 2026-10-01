# AI Agent 资源

## 论文与模式

| 资源 | 重点 | 何时阅读 |
| --- | --- | --- |
| [ReAct](https://arxiv.org/abs/2210.03629) | 推理与行动交替 | Agent 入门 |
| [Toolformer](https://arxiv.org/abs/2302.04761) | 学习使用工具 | 工具调用 |
| [Reflexion](https://arxiv.org/abs/2303.11366) | 基于反馈的语言式反思 | 研究反思机制 |
| [Generative Agents](https://arxiv.org/abs/2304.03442) | 记忆、反思与规划 | 研究认知架构 |

## 框架与指南

| 资源 | 用途 |
| --- | --- |
| [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) | 有状态图工作流、持久化与人工介入 |
| [AutoGen](https://microsoft.github.io/autogen/) | Agent 与多 Agent 应用实验 |
| [CrewAI](https://docs.crewai.com/) | 角色与任务编排 |
| [OpenAI Cookbook](https://cookbook.openai.com/) | 模型、工具调用与评估示例 |
| [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/) | LLM 应用风险清单 |

## 工程专题（2026-10-01 核验）

| 资源 | 用途 |
| --- | --- |
| [MCP 官方架构](https://modelcontextprotocol.io/docs/learn/architecture) | 理解 Host、Client、Server 与工具/资源/模板的边界 |
| [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | 学习按需检索、历史压缩与结构化笔记 |
| [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) | 设计任务、评分器与重复运行的评测流程 |

配套练习见 [Agent 工程补充](./Engineering.md)。

## 选型原则

先用普通函数或状态机实现确定性流程，再把确实需要语言理解与动态决策的节点交给模型。框架应根据持久化、人工介入、调试和部署需求选择，而不是根据演示代码行数。

[返回章节首页](./README.md)
