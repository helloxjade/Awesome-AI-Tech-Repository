# AI 部署工程资源

| 资源 | 用途 | 适合阶段 |
| --- | --- | --- |
| [ONNX](https://onnx.ai/onnx/) | 模型交换格式与算子定义 | 导出入门 |
| [ONNX Runtime](https://onnxruntime.ai/docs/) | 跨平台推理与性能调优 | 通用部署 |
| [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/) | NVIDIA GPU 图优化与推理 | GPU 优化 |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/) | NVIDIA GPU 上的 LLM 推理 | LLM 部署 |
| [vLLM](https://docs.vllm.ai/) | 高吞吐 LLM 服务：PagedAttention、连续批处理、推测解码、PD 分离 | LLM 部署 |
| [SGLang](https://docs.sglang.ai/) | 高性能 LLM 服务与 RadixAttention 前缀复用，面向 Agent 与结构化生成 | LLM 部署 |
| [Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/) | 模型服务、批处理与指标 | 服务化 |
| [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | CPU/GPU 性能分析 | 排障 |
| [Prometheus](https://prometheus.io/docs/introduction/overview/) | 指标采集与告警 | 可观测性 |
| [Kubernetes Documentation](https://kubernetes.io/docs/home/) | 容器编排与发布 | 规模化部署 |

## 使用原则

先保证输出一致，再优化性能；先定位瓶颈，再选择运行时或并行方案。官方示例用于理解能力边界，最终结论来自目标硬件和真实流量的压测。

[返回章节首页](./README.md)
