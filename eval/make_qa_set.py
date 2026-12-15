"""Generate the 100-question **dev** retrieval evaluation set.

This set was used while choosing chunking/retrieval settings and is therefore
not a clean generalization estimate (its questions often mirror section
titles).  The frozen, separately authored held-out set is produced by
``eval/make_heldout_set.py`` (``eval/qa_heldout.jsonl``).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "qa_set.jsonl"

RAW = [
    ("区别 Python 的可变对象和不可变对象", ["01-python-basics#0001"], "Python 基础", 1),
    ("默认参数写成列表会有什么坑", ["01-python-basics#0001"], "Python 基础", 1),
    ("浅拷贝和深拷贝的区别", ["01-python-basics#0002"], "Python 基础", 1),
    ("为什么字典的键必须是不可变类型", ["01-python-basics#0002"], "Python 基础", 2),
    ("Python 中 str 和 bytes 的区别", ["01-python-basics#0003"], "Python 基础", 1),
    ("Windows 上 open() 不写 encoding 会怎样", ["01-python-basics#0003"], "Python 基础", 2),
    ("列表推导式和生成器表达式有什么区别", ["01-python-basics#0004"], "Python 基础", 1),
    ("Python 名称解析的 LEGB 规则", ["02-python-functions#0001"], "函数与作用域", 1),
    ("nonlocal 和 global 的用法区别", ["02-python-functions#0001"], "函数与作用域", 2),
    ("什么是闭包", ["02-python-functions#0002"], "函数与作用域", 1),
    ("循环里创建 lambda 为什么都返回最后一个值", ["02-python-functions#0003"], "函数与作用域", 2),
    ("装饰器怎么实现", ["02-python-functions#0004"], "函数与作用域", 1),
    ("functools.wraps 有什么作用", ["02-python-functions#0004"], "函数与作用域", 1),
    ("为什么需要装饰器", ["02-python-functions#0006"], "函数与作用域", 1),
    ("@property 的用途", ["03-python-oop-exceptions#0001"], "面向对象", 1),
    ("classmethod 和 staticmethod 有什么区别", ["03-python-oop-exceptions#0001"], "面向对象", 2),
    ("dataclass 设置 frozen=True 意味着什么", ["03-python-oop-exceptions#0002"], "面向对象", 2),
    ("为什么不要写裸 except", ["03-python-oop-exceptions#0003"], "异常", 1),
    ("迭代器和可迭代对象的区别", ["03-python-oop-exceptions#0004"], "迭代协议", 2),
    ("contextlib.contextmanager 怎么用", ["03-python-oop-exceptions#0005"], "上下文管理器", 2),
    ("多进程、多线程、协程怎么选", ["04-python-async#0001"], "异步", 2),
    ("asyncio.gather 的用法", ["04-python-async#0002"], "异步", 1),
    ("在协程里调用 time.sleep 会怎样", ["04-python-async#0003"], "异步", 2),
    ("asyncio.to_thread 是做什么的", ["04-python-async#0003"], "异步", 1),
    ("asyncio.wait_for 和 TaskGroup", ["04-python-async#0004"], "异步", 2),
    ("gather 的 return_exceptions 参数怎么用", ["04-python-async#0005"], "异步", 2),
    ("为什么 asyncio 不是多线程", ["04-python-async#0006"], "异步", 2),
    ("GIL 是什么", ["04-python-async#0006"], "异步", 1),
    ("Chain 和 Agent 的区别", ["05-langchain-agent#0001"], "LangChain", 1),
    ("ReAct 和 Plan-and-Execute 怎么选", ["05-langchain-agent#0002"], "LangChain", 2),
    ("旧版 initialize_agent 为什么被弃用", ["05-langchain-agent#0003"], "LangChain", 2),
    ("OpenAI 工具调用协议中的 tool_calls", ["05-langchain-agent#0004"], "LangChain", 2),
    ("Agent 的常见失败模式有哪些", ["05-langchain-agent#0005"], "LangChain", 2),
    ("StateGraph 是什么", ["06-langgraph-core#0001"], "LangGraph", 1),
    ("State 中未声明的键会怎样", ["06-langgraph-core#0001"], "LangGraph", 2),
    ("add_conditional_edges 怎么使用", ["06-langgraph-core#0003"], "LangGraph", 1),
    ("checkpointer 和 thread_id 的关系", ["06-langgraph-core#0004"], "LangGraph", 2),
    ("interrupt 恢复时节点为什么重跑", ["06-langgraph-core#0005", "12-interview#0007"], "LangGraph", 2),
    ("LangGraph 的 Send 并行分支", ["06-langgraph-core#0006"], "LangGraph", 2),
    ("子图怎么加入父图", ["06-langgraph-core#0007"], "LangGraph", 2),
    ("stream_mode 的 messages 和 updates 区别", ["06-langgraph-core#0008"], "LangGraph", 2),
    ("为什么有 guard 时不能直接流 token", ["06-langgraph-core#0008"], "LangGraph", 2),
    ("RAG 的切分策略", ["07-rag-hybrid#0001"], "RAG", 1),
    ("chunk 大小对检索有什么影响", ["07-rag-hybrid#0001"], "RAG", 2),
    ("dense 和 sparse 召回的区别", ["07-rag-hybrid#0002"], "RAG", 1),
    ("BGE-M3 sparse 是 BM25 吗", ["07-rag-hybrid#0002"], "RAG", 2),
    ("RRF 融合的公式是什么", ["07-rag-hybrid#0003"], "RAG", 1),
    ("rerank 为什么不能预先建索引", ["07-rag-hybrid#0004"], "RAG", 2),
    ("小语料为什么不用向量数据库", ["07-rag-hybrid#0005"], "RAG", 2),
    ("ChromaDB 能存 sparse 吗", ["12-interview#0003", "07-rag-hybrid#0005"], "RAG", 2),
    ("Recall@K、MRR、nDCG 怎么定义", ["07-rag-hybrid#0006"], "RAG", 2),
    ("查询改写有什么作用", ["08-rag-evaluation#0001"], "RAG", 1),
    ("多轮追问时怎么做指代消解", ["08-rag-evaluation#0002"], "RAG", 2),
    ("RAG 幻觉的成因", ["08-rag-evaluation#0003"], "RAG", 2),
    ("幻觉率白名单为什么要包含会话全部输入", ["08-rag-evaluation#0003"], "RAG", 2),
    ("小样本评估的统计学问题", ["08-rag-evaluation#0004"], "RAG", 2),
    ("RAG 工程上的常见取舍", ["08-rag-evaluation#0005"], "RAG", 1),
    ("MCP 协议是什么", ["09-mcp#0001"], "MCP", 1),
    ("MCP 和 Function Calling 的区别", ["09-mcp#0002"], "MCP", 2),
    ("一个好的工具定义应该怎么写", ["09-mcp#0003"], "MCP", 1),
    ("MCP 接入时的安全边界", ["09-mcp#0004"], "MCP", 2),
    ("如何做结构化输出", ["10-prompt-engineering#0001"], "Prompt", 1),
    ("few-shot 示例怎么用", ["10-prompt-engineering#0002"], "Prompt", 1),
    ("系统提示词怎么分层", ["10-prompt-engineering#0003"], "Prompt", 1),
    ("提示注入怎么防御", ["10-prompt-engineering#0004", "12-interview#0010"], "Prompt", 2),
    ("提示词和状态机是什么关系", ["10-prompt-engineering#0005"], "Prompt", 2),
    ("为什么用显式状态机", ["11-state-machine-engineering#0001"], "状态机", 2),
    ("三类中断语义的区别", ["11-state-machine-engineering#0002"], "状态机", 2),
    ("怎么测试状态机", ["11-state-machine-engineering#0003"], "状态机", 2),
    ("可观测性要记录什么", ["11-state-machine-engineering#0004"], "状态机", 1),
    ("依赖版本为什么要固定", ["11-state-machine-engineering#0005"], "状态机", 1),
    ("为什么用 RAG 而不是微调", ["12-interview#0001"], "面试题", 1),
    ("为什么用向量数据库", ["12-interview#0002"], "面试题", 1),
    ("怎么评测 RAG", ["12-interview#0008"], "面试题", 1),
    ("为什么不使用智能路由", ["12-interview#0009"], "面试题", 1),
    ("提示注入怎么防", ["12-interview#0010"], "面试题", 1),
    ("并发用异步还是多线程", ["12-interview#0011"], "面试题", 1),
    ("list.insert(0, x) 的复杂度", ["13-coding-practice#0001"], "编码", 1),
    ("Python 自定义排序 key 怎么写", ["13-coding-practice#0002"], "编码", 1),
    ("虚拟环境和依赖管理怎么做", ["13-coding-practice#0003"], "工程", 1),
    ("临时目录怎么用", ["13-coding-practice#0004"], "工程", 1),
    ("日志级别怎么选", ["13-coding-practice#0005"], "工程", 1),
    ("闭包和循环的典型错误", ["13-coding-practice#0006"], "编码", 1),
    ("可变默认参数的典型错误", ["13-coding-practice#0007"], "编码", 1),
    ("RAG 评测集怎么造", ["14-retrieval-eval-design#0001"], "评测", 2),
    ("消融实验怎么控制变量", ["14-retrieval-eval-design#0002"], "评测", 2),
    ("生成评测和检索评测为什么要分开", ["14-retrieval-eval-design#0003"], "评测", 2),
    ("延迟统计要报哪些口径", ["14-retrieval-eval-design#0004"], "评测", 2),
    ("检索评测常见错误", ["14-retrieval-eval-design#0005"], "评测", 2),
    ("Python 类型注解有什么用", ["15-python-engineering#0001"], "工程", 1),
    ("Python 测试策略怎么设计", ["15-python-engineering#0002"], "工程", 2),
    ("配置管理应该怎么做", ["15-python-engineering#0003"], "工程", 1),
    ("FastAPI 里同步阻塞操作怎么处理", ["15-python-engineering#0004"], "工程", 2),
    ("SSE 流式响应格式是什么", ["15-python-engineering#0004"], "工程", 1),
    ("可复现性要记录哪些信息", ["15-python-engineering#0005"], "工程", 2),
    ("项目安全清单有哪些", ["15-python-engineering#0006"], "工程", 1),
    ("可观测性怎么落地", ["15-python-engineering#0007"], "工程", 1),
    ("这套知识库覆盖哪些范围", ["00-overview#0002"], "总纲", 1),
    ("这份知识库怎么使用", ["00-overview#0003"], "总纲", 1),
    ("这份知识库的总纲是什么", ["00-overview#0001"], "总纲", 1),
]


def main() -> None:
    import sys

    chunks = {json.loads(line)["id"] for line in (ROOT / "data" / "index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (question, gold, topic, diff) in enumerate(RAW, 1):
        missing = [g for g in gold if g not in chunks]
        if missing:
            raise SystemExit(f"missing gold {missing} for {question}")
        rows.append({"id": f"qa_{i:03d}", "question": question, "gold_chunk_ids": gold, "topic": topic,
                     "difficulty": diff, "split": "dev"})
    if len(rows) != 100:
        raise SystemExit(f"expected 100 questions, got {len(rows)}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print("wrote", len(rows), "questions ->", OUT)


if __name__ == "__main__":
    main()
