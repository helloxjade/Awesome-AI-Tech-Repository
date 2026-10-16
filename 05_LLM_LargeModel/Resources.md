# LLM 资源与工具

## 论文

| 资源 | 重点 | 何时阅读 |
| --- | --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Transformer | 学完 Attention |
| [RoFormer](https://arxiv.org/abs/2104.09864) | 旋转位置编码 | 手写 RoPE 与分析相对位置 |
| [RMSNorm](https://arxiv.org/abs/1910.07467) | 均方根归一化 | 对比归一化公式与数值性质 |
| [GQA](https://arxiv.org/abs/2305.13245) | 分组共享 KV 头 | 估算缓存与理解推理取舍 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | IO 感知的注意力计算 | 区分计算优化与缓存管理 |
| [LLaMA](https://arxiv.org/abs/2302.13971) | 开放基础模型训练 | 了解预训练 |
| [LoRA](https://arxiv.org/abs/2106.09685) | 低秩参数高效微调 | 开始微调前 |
| [QLoRA](https://arxiv.org/abs/2305.14314) | 量化基座上的 LoRA | 显存受限训练 |
| [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | 直接偏好学习 | 学习对齐 |
| [PagedAttention](https://arxiv.org/abs/2309.06180) | KV Cache 管理与服务 | 学习推理系统 |

## 官方框架

| 资源 | 用途 |
| --- | --- |
| [Transformers](https://huggingface.co/docs/transformers/) | 模型加载、训练与生成 |
| [PEFT](https://huggingface.co/docs/peft/) | LoRA 等参数高效微调 |
| [DeepSpeed](https://www.deepspeed.ai/) | 分布式训练与内存优化 |
| [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) | 参数、梯度和状态分片 |
| [vLLM](https://docs.vllm.ai/) | 高吞吐 LLM 推理与服务 |
| [SGLang](https://docs.sglang.io/) | LLM/VLM 服务与结构化生成 |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/) | NVIDIA GPU 推理优化 |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 可复现的模型任务评测 |

## 使用原则

框架更新很快，版本兼容与性能结论以官方文档和在目标硬件上的压测为准。先建立原始精度和性能基线，再逐项启用优化。

[返回章节首页](./README.md)
