# LangGraph 核心概念

## StateGraph 与状态

`StateGraph(State)` 定义一个图，`State` 是 TypedDict 或 Pydantic 模型。节点是普通函数，接收当前状态、返回要更新的字段；字段上的 reducer（如 `add_messages`）决定如何合并。未在 State 中声明的键会被**静默丢弃**，这会让新加的字段看起来"没写进去"却没有任何报错。

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str
    hint_level: int

def router(state: State) -> dict:
    return {"intent": "concept_qa"}

def answer(state: State) -> dict:
    return {"messages": [{"role": "assistant", "content": "..."}]}

g = StateGraph(State)
g.add_node("router", router)
g.add_node("answer", answer)
g.add_edge(START, "router")
g.add_edge("router", "answer")
g.add_edge("answer", END)
graph = g.compile()
```

## 条件边

`add_conditional_edges(src, fn, mapping)` 让 `fn(state)` 返回一个键，再映射到目标节点。条件边是"状态机"的核心：控制流由代码和状态字段决定，而不是让模型输出一个字符串然后由 prompt 约束它。典型用法是意图分流：`quiz` 走等待作答，其他意图直接结束。

## Checkpointer 与线程

编译图时传 `checkpointer`，每次 `invoke` 带 `config={"configurable": {"thread_id": "..."}}`。每个 thread 的状态按 `(thread_id, checkpoint_ns, checkpoint_id)` 持久化。`SqliteSaver` 使用本地 SQLite；并发写同一库要设置 `check_same_thread=False` 并注意事务。

`MemorySaver` 只适合测试，进程退出即丢。生产环境要选持久化 checkpointer，并考虑清理策略。

## Interrupt 与恢复

`interrupt(payload)` 在节点内暂停当前线程，把 payload 暴露给调用方；调用方以 `Command(resume=value)` 继续同一 thread。**恢复时，包含 interrupt 的节点会从头重新执行**，所以 interrupt 之前的副作用不能重复执行（例如写数据库），而 `interrupt()` 的返回值必须由节点写入 state。

```python
from langgraph.types import interrupt, Command

def wait_for_answer(state):
    answer = interrupt({"quiz_id": state["quiz"]["quiz_id"]})
    return {"student_answer": answer, "messages": [{"role": "user", "content": answer}]}
```

不要把 interrupt 放在"所有意图"的主干上：如果学生在做概念问答却停在等待输入节点，会话会卡住。只有出题类意图才需要等待。

## Send 并行分支

`Send(node, arg)` 可以从一个节点派出多个并行任务，每个分支有自己的状态子集和 interrupt namespace。恢复时需要用 interrupt id 映射多个答案，或把复习题改为顺序执行。并行分支的结果合并依赖 reducer，未声明 reducer 的字段会以"最后写入"为准，这是常见 bug 来源。

## 子图

把一组节点编译成子图，再作为父图的一个节点加入。子图可以有独立的 State；父图传 `Command(graph=Command.PARENT, ...)` 可以从子图跳回父节点。子图适合封装"可复用子流程"，例如代码静态检查子图、检索子图。调试时要看每个子图自己的状态，而不是只看父图。

## 流式输出

`graph.stream(..., stream_mode="updates")` 每个节点完成后产出增量状态；`"messages"` 产出 LLM token 流；`"custom"` 产出节点里 `get_stream_writer()` 写入的事件。注意：token 是生成过程中就发出的，如果后面还有确定性 guard 需要改写输出，就不能直接把 token 发给前端，否则 guard 拦截前内容已经泄漏。这种情况下应缓冲后发 `message` 事件。
