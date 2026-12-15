"""Frozen held-out retrieval evaluation set (36 questions).

Authored *after* retrieval tuning on the 100-question dev set and never used to
choose chunking/embedding/rerank settings.  It is still built from the same
knowledge base (unavoidable for gold chunk ids) and by the same author; treat it
as a cleaner generalization check, not as an external human benchmark.

Do NOT tune on these questions.  If a question's gold id becomes invalid after
a knowledge-base rewrite, mark it rather than silently dropping it.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "qa_heldout.jsonl"

HELDOUT = [
    ("默认参数写成空列表为什么会被多次调用共享？", ["13-coding-practice#0007"], "编码", 1),
    ("用 copy.copy 复制二维列表，改里层为什么原列表也变了？", ["01-python-basics#0002"], "Python 基础", 2),
    ("读写文本文件时为什么建议明确写 encoding='utf-8'？", ["01-python-basics#0003"], "Python 基础", 1),
    ("生成一百万个数平方时，生成器表达式为什么省内存？", ["01-python-basics#0004"], "Python 基础", 1),
    ("nonlocal 只能用在什么样的外层变量上？", ["02-python-functions#0001"], "函数与作用域", 2),
    ("for 循环里创建多个闭包，为什么调用时看到的都是最后一个值？", ["02-python-functions#0003"], "函数与作用域", 2),
    ("装饰器没加 functools.wraps 时，被包装函数会丢什么信息？", ["02-python-functions#0005"], "函数与作用域", 2),
    ("@property 常拿来做哪类校验或兼容？", ["03-python-oop-exceptions#0001"], "面向对象", 1),
    ("dataclass 的 frozen=True 为什么仍不能保证字段内容不可变？", ["03-python-oop-exceptions#0002"], "面向对象", 2),
    ("try/except 后面的 else 和 finally 分别在什么时候执行？", ["03-python-oop-exceptions#0003"], "异常", 2),
    ("用 @contextmanager 写事务时，__exit__ 返回真值会有什么后果？", ["03-python-oop-exceptions#0005"], "上下文管理器", 2),
    ("多进程、多线程、asyncio 分别更适合什么任务？", ["04-python-async#0001"], "并发", 2),
    ("协程函数调用后不会立刻执行，asyncio.run 负责哪些事情？", ["04-python-async#0002"], "异步", 1),
    ("在协程里直接调用同步 HTTP 或文件 IO 会阻塞什么？怎么处理？", ["04-python-async#0003"], "异步", 2),
    ("asyncio.wait_for 超时和 TaskGroup 子任务失败时的行为有什么不同？", ["04-python-async#0004"], "异步", 2),
    ("gather(return_exceptions=True) 里怎么区分普通异常和 CancelledError？", ["04-python-async#0005"], "异步", 2),
    ("LangChain 的 Chain 和 Agent 最根本的流程控制差异是什么？", ["05-langchain-agent#0001"], "LangChain", 1),
    ("ReAct 和 Plan-and-Execute 分别适合什么长度的任务？", ["05-langchain-agent#0002"], "LangChain", 2),
    ("模型返回多个 tool_calls 时客户端要怎样执行并回传？", ["05-langchain-agent#0004"], "LangChain", 2),
    ("Agent 循环调用同一工具、幻觉工具参数分别怎么兜底？", ["05-langchain-agent#0005"], "LangChain", 2),
    ("add_conditional_edges 的路由函数返回值如何映射到下一个节点？", ["06-langgraph-core#0003"], "LangGraph", 1),
    ("interrupt 恢复时为什么包含它的节点会重新执行？副作用要注意什么？", ["06-langgraph-core#0005"], "LangGraph", 2),
    ("子图作为父图节点时，从子图跳回父图要传什么命令？", ["06-langgraph-core#0007"], "LangGraph", 2),
    ("RRF 为什么不需要校准 dense 与 sparse 两路分数的量纲？", ["07-rag-hybrid#0003"], "RAG", 1),
    ("Cross-encoder rerank 为什么不能像 embedding 一样离线建索引？", ["07-rag-hybrid#0004"], "RAG", 2),
    ("语料只有 100 个 chunk 时为什么不上向量数据库？", ["07-rag-hybrid#0005"], "RAG", 2),
    ("查询改写多了一次 LLM 调用，应该用什么指标判断要不要保留？", ["08-rag-evaluation#0001"], "RAG", 2),
    ("模型回答里引用了检索集合之外的编号，后处理怎么拦？", ["08-rag-evaluation#0002"], "RAG", 2),
    ("MCP 的 Host、Client、Server 三个角色分别负责什么？", ["09-mcp#0001"], "MCP", 1),
    ("设计一个好用的工具定义时，名字和描述要注意什么？", ["09-mcp#0003"], "MCP", 1),
    ("要求模型输出 JSON 之后，代码还需要做哪些校验？", ["10-prompt-engineering#0001"], "Prompt", 1),
    ("为什么系统提示词不能当作防提示注入的安全边界？", ["10-prompt-engineering#0003"], "Prompt", 2),
    ("显式状态机相比隐式 Agent 循环解决了哪些工程问题？", ["11-state-machine-engineering#0001"], "状态机", 2),
    ("审批型 interrupt 和等待输入型 interrupt 的恢复载荷有什么不同？", ["11-state-machine-engineering#0002"], "状态机", 2),
    ("检索评测中把 gold 为空的题算进分母会带来什么问题？", ["14-retrieval-eval-design#0005"], "评测", 2),
    ("执行不可信代码为什么不能只依赖 AST 黑名单？", ["15-python-engineering#0006"], "工程", 1),
]


def main() -> None:
    chunks = {
        json.loads(line)["id"]
        for line in (ROOT / "data" / "index" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = []
    for i, (question, gold, topic, diff) in enumerate(HELDOUT, 1):
        missing = [g for g in gold if g not in chunks]
        if missing:
            raise SystemExit(f"missing gold {missing} for {question}")
        rows.append({
            "id": f"ho_{i:03d}", "question": question, "gold_chunk_ids": gold,
            "topic": topic, "difficulty": diff, "split": "heldout",
        })
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    meta = {
        "split": "heldout",
        "count": len(rows),
        "frozen": True,
        "note": "Authored after tuning; never used to choose retrieval settings. Same knowledge base and author as dev.",
    }
    (OUT.parent / "qa_heldout.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", len(rows), "questions ->", OUT)


if __name__ == "__main__":
    main()
