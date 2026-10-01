# 07｜AI Agent

Agent 是让模型在受控循环中读取状态、选择工具、观察结果并推进目标的系统。可靠 Agent 的关键不是“自主性最大”，而是状态明确、权限最小、结果可验证。

## 学习目标

- 理解规划、工具、记忆、状态与控制循环。
- 能为失败重试、终止、人工介入和安全边界做设计。
- 能判断单 Agent、固定工作流和多 Agent 的适用条件。

## 导航

- [Theory.md](./Theory.md)：架构、工具、记忆、可靠性、安全与观测。
- [Interview.md](./Interview.md)：高频原理题与系统设计题。
- [Practice.md](./Practice.md)：工具协议、状态恢复与对抗测试。
- [Resources.md](./Resources.md)：论文、框架与官方指南。
- [Engineering.md](./Engineering.md)：MCP、上下文工程与 Agent 评测实验。

## 实践检查

- 为工具调用定义明确 schema、超时、幂等与错误语义。
- 画出状态机并为每个环路定义退出条件。
- 用任务成功率和失败分类评估，而非只观察演示效果。

[返回总目录](../README.md)
