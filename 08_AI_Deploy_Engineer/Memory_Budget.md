# 推理显存预算：公式、假设与容量边界

这个标准库工具根据给定假设拆分权重、KV Cache 和运行时预留，用于练习估算与准备压测。它不读取 GPU、不加载模型，也不预测实际服务容量。

## 运行

在仓库根目录执行，无需 NumPy：

```bash
python3 scripts/estimate_memory.py
python3 scripts/estimate_memory.py --available-gib 16
python3 scripts/estimate_memory.py --length 8192
python3 scripts/estimate_memory.py --weight-bytes 0.5 --runtime-gib 3
```

代码：[estimate_memory.py](../scripts/estimate_memory.py)。默认参数是教学假设，不代表特定公开模型的实际配置。

## 输入约定

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| parameters | 7,000,000,000 | 全部驻留权重的参数数；MoE 不能只计当前激活参数 |
| weight-bytes | 2 | 每个权重的逻辑存储字节；0.5 表示理想 4-bit 存储 |
| layers / kv-heads / head-dim | 32 / 8 / 128 | 相同层配置的 KV 缓存维度 |
| length | 4096 | 每条活跃序列的缓存总长度，含已处理输入与输出 |
| cache-bytes | 2 | 每个 KV 元素的逻辑存储字节 |
| available-gib | 24 | 用户指定的可用预算，不默认等于设备标称容量 |
| runtime-gib | 2 | 用户指定预留量，工具不计算或保证其足够 |

默认假设单个未分片模型副本、所有层全注意力、序列等长，不处理张量并行、流水线并行、滑窗、前缀共享与 offload。不同层的头数或窗口不同，需要逐层求和。

## 计算过程

```text
权重字节 = 参数数 × 每参数字节
单序列 KV 字节 = 2 × 层数 × 长度 × KV 头数 × 头维度 × 每元素字节
剩余缓存预算 = 可用预算 - 权重 - 用户预留
逻辑序列上限 = max(0, floor(剩余缓存预算 / 单序列 KV))
```

默认结果：权重约 13.0385 GiB；每序列 KV 为 0.5 GiB；预留 2 GiB 后，剩余缓存预算约 8.9615 GiB，逻辑序列上限为 17。这个数字是给定假设下的算术上限，不能直接设成服务并发。

参考：[KV Cache 面试题](../05_LLM_LargeModel/Interview.md#q8)、[Hugging Face 缓存策略](https://huggingface.co/docs/transformers/kv_cache)。

## 四个容量练习

| 改变的变量 | 工具计算的逻辑上限 | 原因 |
| --- | --- | --- |
| 默认：24 GiB、4096 长度、8 KV 头 | 17 条 | 约 8.96 GiB 剩余，每条 0.5 GiB |
| 可用预算改为 16 GiB | 1 条 | 剩余约 0.96 GiB |
| 缓存长度改为 8192 | 8 条 | 每条缓存翻倍为 1 GiB |
| KV 头改为 32 | 4 条 | 每条缓存为 2 GiB |

量化权重不自动量化缓存；修改 weight-bytes 与 cache-bytes 是两个独立假设。设置 0.5 字节还必须另外估算 scales、zero points、对齐与解量化工作区。

## 从公式走到实际容量

1. 从所用模型配置核对层数、KV 头、头维度与缓存精度。
2. 实测权重加载、长输入 Prefill、持续 Decode、不同并发下的显存峰值。
3. 区分实际驻留、分配器预留、缓存块和其他进程，不把多个重叠计数直接相加。
4. 在真实长度分布下同时测量质量、TTFT、TPOT、p95、吞吐与失败率。
5. 根据最坏输入、过载策略与测得的峰值确定安全容量，再持续观察。

保存配置、公式估计、实测值和差异解释。`runtime-gib` 应来自真实测量与预算策略；降低这个参数只会改变工具输出，不会增加硬件容量。

[返回部署章节](./README.md) · [返回排障手册](./Troubleshooting.md) · [返回总目录](../README.md)
