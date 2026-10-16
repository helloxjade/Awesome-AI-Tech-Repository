# 贡献指南

欢迎修正错误、补充解释、增加面试题或更新资源。本仓库优先追求准确、可验证和易维护，而不是内容数量。

## 内容原则

1. **先解释问题**：先说明技术解决什么、依赖什么假设，再写实现或优点。
2. **给出边界**：避免“最强、一定、完全解决”等无条件结论。
3. **区分事实与经验**：公式和机制给出来源；工程经验注明适用环境。
4. **优先一手资料**：论文、官方文档和官方仓库优于二次整理。
5. **避免时效陷阱**：模型排名、版本、价格和框架支持可能快速变化。
6. **尊重许可与隐私**：不提交无权分发的数据、密钥或个人信息。

## 文档结构

00–08 的核心章节采用：

- README.md：定位、学习目标、导航和实践检查。
- Theory.md：核心概念、公式、数据流、取舍和误区。
- Interview.md：能解释“为什么”的问答与系统设计题。
- Practice.md：实验目标、步骤、验收和复盘问题。
- Resources.md：带用途说明的精选一手资源。

新增大段内容时尽量放入对应文件，避免 README 变成超长正文。

## 写作约定

- 中文为主，第一次出现时附常用英文术语或缩写。
- 标题层级连续；每个文件只有一个一级标题。
- 内部链接使用相对路径，不使用本机 file:// 地址。
- 公式符号在附近解释，代码示例只保留理解机制所需部分。
- 表格用于对比，不把长段落强行塞进单元格。
- 面试答案包含结论、原因、适用条件和局限。

## 资源条目

新增资源时至少说明“它是什么”和“什么时候使用”。检查：

- 链接指向原作者、官方组织或论文页面。
- 没有把仓库热度、宣传指标当成技术结论。
- 若 API 或行为依赖版本，注明核验日期或版本范围。
- 不批量堆叠功能重复、缺乏维护的工具。

## 提交前检查

1. 阅读修改后的完整章节，确认上下文和术语一致。
2. 检查所有相对链接目标存在。
3. 检查标题层级、表格、代码块和公式边界。
4. 搜索冲突标记、本机路径、尾随空格和敏感信息。
5. 确认差异只包含本次目标相关内容。
6. 使用简洁提交信息，例如：docs: expand RAG evaluation guide。

在仓库根目录运行：

使用 [手写示例](./examples/llm_from_scratch/README.md) 的虚拟环境；完整测试集需要 NumPy。

```bash
python -m pip install -r examples/llm_from_scratch/requirements.txt
python scripts/check_links.py
python -m unittest discover -s tests -v
python examples/llm_from_scratch/demo.py
python examples/llm_from_scratch/kv_cache.py
python -m examples.llm_from_scratch.lora_training
python -m examples.llm_from_scratch.cache_decode
python -m examples.training_pitfalls.demo
python -m exercises.check_answers --reference
python scripts/estimate_memory.py
python examples/retrieval_baseline/demo.py --eval
```

GitHub Actions 在 push 和 pull request 时执行相同检查。链接脚本检查普通行内 Markdown 相对链接的文件或目录目标，不检查外部网址、页内锚点和引用式链接；这些仍需人工核验。

`exercises/starter.py` 是留白练习，默认不通过作答检查；CI 使用参考答案。新增实验需注明任务/数据假设，保留实际运行环境，并给出独立参考或不变量检查。合成误差、逻辑计算量与显存估算不能写成真实模型或 GPU 压测结论。

## 建议的改动粒度

一次提交尽量解决一个清晰问题，例如“补充量化评估”或“修复章节导航”。大规模内容升级可按基础、应用和工程拆分，但同一批导航与目标文件应一起提交，避免产生失效链接。

[返回总目录](./README.md)
