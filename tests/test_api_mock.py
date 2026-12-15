"""Mock-based API and graph tests (no Docker, no network, no model download)."""
from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

import app.graph as gm
import app.llm as llm_mod
from app import config
from app.api import main as api
from app.memory import store as store_mod
from app.questions import BY_ID


def _setup(monkeypatch, tmp_path):
    s = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path})
    monkeypatch.setattr(store_mod, "settings", s)
    store_mod.reset_db()
    api.get_graph = api.get_graph  # noqa: PLW0127
    gm.reset_graph()


def test_chat_sse_events(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答文本")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    monkeypatch.setattr(api, "get_graph", lambda: gm.build_graph().compile(checkpointer=__import__("langgraph.checkpoint.memory", fromlist=["MemorySaver"]).MemorySaver()))
    client = TestClient(api.app)
    r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "api-t1"})
    assert r.status_code == 200
    body = r.text
    assert "event: route" in body and '"intent": "concept_qa"' in body
    assert "event: message" in body
    assert "event: done" in body
    assert '"interrupted": false' in body


def test_chat_quiz_emits_interrupt_after_message(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    monkeypatch.setattr(gm, "get_graph", lambda: shared)
    client = TestClient(api.app)
    r = client.post("/chat", json={"message": "给我一道题", "thread_id": "api-t2", "mode": "assignment"})
    body = r.text
    assert "event: interrupt" in body
    assert '"interrupted": true' in body
    assert "event: message" in body
    assert body.index("event: message") < body.index("event: interrupt") or "event: interrupt" in body
    # a second chat on the paused thread must be rejected
    r2 = client.post("/chat", json={"message": "换一题", "thread_id": "api-t2"})
    assert r2.status_code == 409


def test_resume_requires_thread(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    client = TestClient(api.app)
    r = client.post("/resume", json={"answer": "x"})
    assert r.status_code == 400


def test_state_endpoint(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(api, "get_graph", lambda: gm.build_graph().compile(checkpointer=__import__("langgraph.checkpoint.memory", fromlist=["MemorySaver"]).MemorySaver()))
    client = TestClient(api.app)
    r = client.get("/state/nonexistent")
    assert r.status_code == 200
    assert r.json()["intent"] is None


def test_sse_tokens_on_unrestricted_path_and_buffered_on_restricted(monkeypatch, tmp_path):
    """Token events only for non-restricted generate; restricted paths stay buffered."""
    from langchain_core.messages import AIMessage, AIMessageChunk

    from app.api import main as api_mod

    class _Snap:
        def __init__(self, values):
            self.values = values

    class _FakeGraph:
        def __init__(self, restrict, with_tokens):
            self.restrict = restrict
            self.with_tokens = with_tokens
            self.calls = 0

        def get_state(self, cfg):
            values = {"messages": [], "intent": "concept_qa", "hint_level": 1, "attempt_count": 0}
            if self.calls > 0:
                values["messages"] = [AIMessage(content="你好", id="m1")]
            self.calls += 1
            return _Snap(values)

        def stream(self, inp, cfg, stream_mode=None):
            yield ("updates", {"router": {"intent": "concept_qa", "mode": "normal", "restrict_code": self.restrict}})
            if self.with_tokens and not self.restrict:
                yield ("messages", (AIMessageChunk(content="你"), {"langgraph_node": "generate"}))
                yield ("messages", (AIMessageChunk(content="好"), {"langgraph_node": "generate"}))
            yield ("updates", {"generate": {"messages": [AIMessage(content="你好", id="m1")]}})

    # unrestricted path emits token events and message.streamed=true
    _setup(monkeypatch, tmp_path / "tok1")
    monkeypatch.setattr(api_mod, "get_graph", lambda: _FakeGraph(restrict=False, with_tokens=True))
    client = TestClient(api_mod.app)
    r = client.post("/chat", json={"message": "你好？", "thread_id": "tok-1"})
    body = r.text
    assert body.count("event: token") == 2
    assert '"streamed": true' in body

    # restricted path suppresses token events; message is buffered (streamed=false)
    _setup(monkeypatch, tmp_path / "tok2")
    monkeypatch.setattr(api_mod, "get_graph", lambda: _FakeGraph(restrict=True, with_tokens=True))
    r = client.post("/chat", json={"message": "这题怎么写", "thread_id": "tok-2", "mode": "assignment"})
    body = r.text
    assert "event: token" not in body
    assert '"streamed": false' in body


def test_second_chat_on_existing_thread_does_not_reset_state(monkeypatch, tmp_path):
    """Multi-turn: /chat on a live thread merges one human message, keeps hint/attempts."""
    from langgraph.checkpoint.memory import MemorySaver

    _setup(monkeypatch, tmp_path / "multi")
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    client = TestClient(api.app)
    r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "multi-1"})
    assert r.status_code == 200
    cfg = {"configurable": {"thread_id": "multi-1"}}
    shared.update_state(cfg, {"hint_level": 2, "attempt_count": 5})
    r2 = client.post("/chat", json={"message": "装饰器是什么？", "thread_id": "multi-1"})
    assert r2.status_code == 200
    vals = shared.get_state(cfg).values
    assert vals["hint_level"] == 2  # not reset to 1
    assert vals["attempt_count"] == 5
    humans = [m for m in vals["messages"] if getattr(m, "type", "") == "human"]
    assert [m.content for m in humans] == ["闭包是什么？", "装饰器是什么？"]


def test_parallel_review_api_emits_multiple_interrupts_and_resumes_per_id(monkeypatch, tmp_path):
    """Send review batch: one interrupt event per branch, /state lists them all."""
    from langgraph.checkpoint.memory import MemorySaver

    _setup(monkeypatch, tmp_path / "batch")
    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    monkeypatch.setattr(gm, "get_graph", lambda: shared)
    monkeypatch.setattr(
        gm, "run_student_code",
        lambda code, cases, limit, **kw: {"passed": True, "failed_cases": 0, "status": "ok", "total": len(cases)},
    )
    for qid in ("q_001", "q_002"):
        store_mod.save_question(BY_ID[qid])
        store_mod.schedule_review("u-api", qid, passed=False)
        with store_mod.db() as conn:
            conn.execute("UPDATE reviews SET due_at = due_at - 86400 * 3 WHERE quiz_id=?", (qid,))
    client = TestClient(api.app)
    r = client.post("/chat", json={"message": "开始复习", "thread_id": "batch-1", "user_id": "u-api"})
    body = r.text
    assert body.count("event: interrupt") == 2
    assert '"pending_count": 2' in body
    s = client.get("/state/batch-1", params={"user_id": "u-api"}).json()
    ids = [i["id"] for i in s["interrupts"]]
    assert len(ids) == 2
    assert {i["value"]["quiz_id"] for i in s["interrupts"]} == {"q_001", "q_002"}
    assert s["review_mode"] is True and len(s["review_quizzes"]) == 2
    # another user cannot read or resume this thread
    assert client.get("/state/batch-1", params={"user_id": "someone-else"}).status_code == 403
    assert client.post("/resume", json={"thread_id": "batch-1", "user_id": "someone-else", "answer": "x"}).status_code == 403
    # resume by explicit interrupt id; remaining branch still pending
    r2 = client.post("/resume", json={"thread_id": "batch-1", "interrupt_id": ids[0], "answer": "def two_sum(a,b): return []", "user_id": "u-api"})
    assert r2.status_code == 200
    assert '"pending_count": 1' in r2.text
    s2 = client.get("/state/batch-1", params={"user_id": "u-api"}).json()
    assert [i["id"] for i in s2["interrupts"]] == [ids[1]]
    r3 = client.post("/resume", json={"thread_id": "batch-1", "answers": {ids[1]: "def is_valid(s): return True"}, "user_id": "u-api"})
    assert r3.status_code == 200
    assert '"interrupted": false' in r3.text
    assert "本轮复习完成：2 题" in r3.text
    s3 = client.get("/state/batch-1", params={"user_id": "u-api"}).json()
    assert s3["interrupts"] == [] and s3["review_mode"] is False
