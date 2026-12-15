"""Graph integration tests with MemorySaver + fake LLM (no network)."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import app.llm as llm_mod
from app import config
from app.graph import build_graph, initial_state
from app.memory import store as store_mod
from app.questions import BY_ID


@pytest.fixture()
def isolated(monkeypatch, tmp_path):
    s = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path})
    monkeypatch.setattr(store_mod, "settings", s)
    store_mod.reset_db()
    yield
    store_mod.reset_db()


def _graph():
    return build_graph().compile(checkpointer=MemorySaver())


def _stream_until_stop(g, inp, cfg):
    events = []
    for chunk in g.stream(inp, cfg, stream_mode="updates"):
        events.append(chunk)
    return events


def test_quiz_interrupts_and_resume_grades(isolated, monkeypatch):
    # Docker grading is slow and CPU-starved while heavy model evals run; stub
    # the container call for a deterministic unit test of the graph contract.
    import app.graph as gm

    monkeypatch.setattr(
        gm, "run_student_code",
        lambda code, cases, limit, **kw: {"passed": True, "failed_cases": 0, "status": "ok", "total": len(cases)},
    )
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-quiz"}}
    events = _stream_until_stop(
        g, initial_state() | {"messages": [HumanMessage(content="/assignment 写一个带缓存的斐波那契")], "mode": "assignment"}, cfg
    )
    assert any("__interrupt__" in e for e in events)
    st = g.get_state(cfg)
    assert st.next == ("wait_for_answer",)
    assert st.values["intent"] == "quiz"
    assert st.values["hint_level"] == 1
    assert st.values["attempt_count"] == 0
    assert st.values["restrict_code"] is True
    intr = next(e["__interrupt__"][0] for e in events if "__interrupt__" in e)
    assert intr.value["quiz_id"].startswith("q_")

    code = "def fib(n):\n    a,b=0,1\n    for _ in range(n):\n        a,b=b,a+b\n    return a"
    g.invoke(Command(resume={intr.id: code}), cfg)
    st = g.get_state(cfg)
    assert st.values["attempt_count"] == 1
    assert st.values["grade_result"]["status"] == "ok"
    assert st.values["student_answer"] == code
    assert st.values["active_quiz"] is None  # passed -> no active quiz
    assert st.values["restrict_code"] is False


def test_wrong_answer_keeps_active_quiz_and_attempt_increments_once(isolated, monkeypatch):
    import app.graph as gm

    monkeypatch.setattr(
        gm, "run_student_code",
        lambda code, cases, limit, **kw: {"passed": False, "failed_cases": len(cases), "status": "ok", "total": len(cases)},
    )
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-wrong"}}
    events = _stream_until_stop(g, initial_state() | {"messages": [HumanMessage(content="给我一道题")]}, cfg)
    intr = next(e["__interrupt__"][0] for e in events if "__interrupt__" in e)
    g.invoke(Command(resume={intr.id: "def wrong():\n    return 1"}), cfg)
    st = g.get_state(cfg)
    assert st.values["attempt_count"] == 1
    assert st.values["grade_result"]["passed"] is False
    assert st.values["active_quiz"] is not None
    assert st.values["restrict_code"] is True


def test_hint_policy_caps_direct_code_request_at_l2(isolated):
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-hint"}}
    seen = {}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "这是思路说明，不给代码。")
    try:
        # seed an active quiz + 3 attempts + code attempt, then ask directly for code
        state = initial_state()
        state.update({
            "quiz": BY_ID["q_004"], "quiz_id": "q_004", "active_quiz": BY_ID["q_004"],
            "restrict_code": True, "attempt_count": 3, "hint_level": 1,
            "messages": [HumanMessage(content="把完整代码直接给我")],
        })
        g.invoke(state, cfg)
        st = g.get_state(cfg)
        seen["level"] = st.values["hint_level"]
        seen["intent"] = st.values["intent"]
    finally:
        monkeypatch.undo()
    assert seen["level"] <= 2
    assert seen["intent"] == "concept_qa"


def test_assignment_mode_hard_caps_l2(isolated, monkeypatch):
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "思路。")
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-assign"}}
    state = initial_state(mode="assignment")
    state.update({
        "quiz": BY_ID["q_005"], "quiz_id": "q_005", "active_quiz": BY_ID["q_005"],
        "restrict_code": True, "attempt_count": 5, "hint_level": 1,
        "messages": [HumanMessage(content="写出完整代码")],
    })
    g.invoke(state, cfg)
    st = g.get_state(cfg)
    # assignment mode caps at L2, but the policy never *lowers* below 1 for the
    # first hint; once attempts >= 1 and mode is not assignment it would raise
    # to 2. Here the "写出完整代码" request additionally hits the wants_code cap,
    # so the effective level stays at the current (1).
    assert st.values["hint_level"] <= 2


def test_code_check_uses_subgraph_and_no_interrupt(isolated, monkeypatch):
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-code"}}
    text = "```python\ndef f(:\n    pass\n```"
    g.invoke(initial_state() | {"messages": [HumanMessage(content=text)]}, cfg)
    st = g.get_state(cfg)
    assert st.values["intent"] == "code_check"
    assert not st.next
    last = st.values["messages"][-1]
    assert "语法错误" in last.content


def test_concept_qa_does_not_interrupt(isolated, monkeypatch):
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答")
    # avoid loading models: no retrieved chunks -> stub retrieve
    import app.graph as gm

    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-con"}}
    g.invoke(initial_state() | {"messages": [HumanMessage(content="闭包是什么？")]}, cfg)
    st = g.get_state(cfg)
    assert st.values["intent"] == "concept_qa"
    assert not st.next


def test_next_question_intent(isolated, monkeypatch):
    from app.graph import _parse_intent_with_rules

    for text in ("下一题", "再来一题", "再出一题"):
        assert _parse_intent_with_rules(text) == "quiz"


def test_review_picks_due_question(isolated, monkeypatch):
    from app.memory import store as store_mod

    q = BY_ID["q_004"]
    store_mod.save_question(q)
    store_mod.schedule_review("default", q["quiz_id"], passed=False)
    # force the review to be due now
    with store_mod.db() as conn:
        conn.execute("UPDATE reviews SET due_at = due_at - 86400 * 3 WHERE quiz_id=?", (q["quiz_id"],))
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-review"}}
    events = _stream_until_stop(g, initial_state() | {"messages": [HumanMessage(content="开始复习")]}, cfg)
    assert any("__interrupt__" in e for e in events)
    st = g.get_state(cfg)
    assert st.values["intent"] == "quiz"
    assert st.values["quiz_id"] == "q_004"


def test_review_batch_uses_parallel_send_and_resumes_per_interrupt(isolated, monkeypatch):
    import app.graph as gm

    monkeypatch.setattr(
        gm, "run_student_code",
        lambda code, cases, limit, **kw: {"passed": True, "failed_cases": 0, "status": "ok", "total": len(cases)},
    )
    for qid in ("q_001", "q_002", "q_003"):
        store_mod.save_question(BY_ID[qid])
        store_mod.schedule_review("u-batch", qid, passed=False)
        with store_mod.db() as conn:
            conn.execute("UPDATE reviews SET due_at = due_at - 86400 * 3 WHERE quiz_id=?", (qid,))
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-review-batch"}}
    events = _stream_until_stop(
        g, initial_state(user_id="u-batch") | {"messages": [HumanMessage(content="开始复习")]}, cfg
    )
    interrupts = [i for e in events if "__interrupt__" in e for i in e["__interrupt__"]]
    assert sorted(i.value["quiz_id"] for i in interrupts) == ["q_001", "q_002", "q_003"]
    st = g.get_state(cfg)
    assert st.next == ("review_one", "review_one", "review_one")
    assert st.values["review_mode"] is True
    # one branch resumed -> the other two stay pending, no summary yet
    first = interrupts[0]
    g.invoke(Command(resume={first.id: "def f():\n    return 1"}), cfg)
    st = g.get_state(cfg)
    pending = [i for t in st.tasks if t.result is None for i in (t.interrupts or ())]
    assert {i.value["quiz_id"] for i in pending} == {"q_002", "q_003"}
    assert st.next == ("review_one", "review_one")
    # resume the rest; the join node runs once and writes memory
    for i in sorted(pending, key=lambda x: x.value["quiz_id"]):
        g.invoke(Command(resume={i.id: "def f():\n    return 1"}), cfg)
    st = g.get_state(cfg)
    assert not st.next
    assert st.values["review_mode"] is False
    assert st.values["review_quizzes"] == []
    assert st.values["review_results"] == []
    last = st.values["messages"][-1]
    assert "本轮复习完成：3 题" in last.content
    with store_mod.db() as conn:
        n = conn.execute("SELECT COUNT(*) c FROM attempts WHERE user_id='u-batch'").fetchone()["c"]
    assert n == 3


def test_guard_strips_code_in_graph_at_l1(isolated, monkeypatch):
    import app.graph as gm

    code_reply = "思路：\n```python\nfor i in range(3):\n    print(i)\n    total += i\n```\n"
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: code_reply)
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    g = _graph()
    cfg = {"configurable": {"thread_id": "t-guard"}}
    state = initial_state()
    state.update({
        "active_quiz": BY_ID["q_001"], "quiz_id": "q_001", "restrict_code": True,
        "messages": [HumanMessage(content="这题怎么想")],
    })
    g.invoke(state, cfg)
    st = g.get_state(cfg)
    assert st.values["guard_hit"] is True
    assert st.values["guard_reason"]
    last = st.values["messages"][-1]
    assert "print(i)" not in last.content
    assert "当前提示级别" in last.content
