# Python 助教 · 知识库总纲

这套知识库是"AI Agent 学习助教"的检索语料，面向准备 Agent 应用开发岗位的同学。
每个主题都按"概念 → 机制 → 常见坑 → 面试问答"组织；代码只保留能独立运行的片段。

## 覆盖范围

1. Python 基础：数据类型、函数与闭包、装饰器、异常、面向对象、异步、并发模型。
2. LangChain 与 LangGraph：Agent 范式、StateGraph、条件边、checkpointer、interrupt、子图、Send。
3. RAG：切分、embedding、dense/sparse 混合检索、RRF、rerank、评测指标。
4. MCP：协议模型、工具定义、与 Function Calling 的关系。
5. Prompt 工程：结构化输出、few-shot、提示注入与防御。
6. 面试高频题：概念辨析、工程取舍。

## 怎么用这份知识库

先理解机制，再看代码；每个"面试问答"都给出可以直接复述的 30–60 秒版本。
系统会按题目标注引用来源，回答里出现的 chunk 编号可以在 `data/index/chunks.jsonl` 里定位原文。
