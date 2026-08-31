# 02｜深度学习基础

本章从计算图和反向传播出发，连接优化、归一化、正则化与 CNN、RNN、Transformer 等架构。

## 学习目标

- 能手推常见层的前向与反向过程。
- 理解训练不稳定、过拟合和性能瓶颈的原因。
- 能比较不同架构的归纳偏置和适用场景。

## 导航

- [Theory.md](./Theory.md)：训练机制、核心组件与架构。
- [Interview.md](./Interview.md)：高频原理题、计算题和排障题。
- [Practice.md](./Practice.md)：训练循环、梯度诊断与性能剖析。
- [Resources.md](./Resources.md)：教材、课程与官方文档。

## 建议顺序

计算图 → 反向传播 → 初始化与激活 → 优化器 → 归一化与正则化 → CNN/RNN → Attention/Transformer。

## 实践检查

- 用 NumPy 实现两层网络并做梯度检查。
- 记录训练/验证曲线，判断欠拟合、过拟合或优化失败。
- 计算卷积和 self-attention 的输出形状与复杂度。

[返回总目录](../README.md)
