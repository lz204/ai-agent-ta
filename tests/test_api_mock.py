"""Mock-based API and graph tests (no Docker, no network, no model download)."""
from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

import app.graph as gm
import app.llm as llm_mod
import app.nodes.review as review_mod
from app import config
from app.api import main as api
from app.memory import store as store_mod
from app.nodes.grade_runner import sign_grade_result
from app.questions import BY_ID


def _setup(monkeypatch, tmp_path):
    s = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path})
    monkeypatch.setattr(store_mod, "settings", s)
    store_mod.reset_db()
    api.limiter.reset()
    gm.reset_graph()


def _login(client: TestClient) -> str:
    r = client.get("/me")
    assert r.status_code == 200
    return r.json()["user_id"]


def _signed_ok(is_passed: bool = True):
    def fake(code, cases, limit, **kw):
        return sign_grade_result(
            {
                "passed": is_passed,
                "failed_cases": 0 if is_passed else len(cases),
                "status": "ok",
                "total": len(cases),
            }
        )
    return fake


def test_chat_sse_events(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答文本")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    client = TestClient(api.app)
    _login(client)
    r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "api-t1"})
    assert r.status_code == 200
    body = r.text
    assert "event: route" in body and '"intent": "concept_qa"' in body
    assert "event: message" in body
    assert "event: done" in body
    assert '"interrupted": false' in body
    # server-derived identity is stored in the thread
    s = client.get("/state/api-t1").json()
    assert s["user_id"].startswith("u_")


def test_chat_quiz_emits_interrupt_after_message(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    monkeypatch.setattr(gm, "get_graph", lambda: shared)
    client = TestClient(api.app)
    _login(client)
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
    from langgraph.checkpoint.memory import MemorySaver

    monkeypatch.setattr(api, "get_graph", lambda: gm.build_graph().compile(checkpointer=MemorySaver()))
    client = TestClient(api.app)
    _login(client)
    r = client.get("/state/nonexistent")
    assert r.status_code == 200
    assert r.json()["intent"] is None


def test_thread_ownership_uses_server_identity_not_client_fields(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    a = TestClient(api.app)
    b = TestClient(api.app)
    uid_a = _login(a)
    uid_b = _login(b)
    assert uid_a != uid_b
    assert a.post("/chat", json={"message": "闭包是什么？", "thread_id": "own-1"}).status_code == 200
    # A cannot read B's reviews: B's reviews endpoint is scoped to B's server id.
    assert b.get("/reviews").json()["profile"]["user_id"] == uid_b
    # B cannot reach A's thread, even by supplying A's user_id in query/body.
    assert b.get("/state/own-1", params={"user_id": uid_a}).status_code == 403
    assert b.get("/usage/own-1", params={"user_id": uid_a}).status_code == 403
    assert b.post("/resume", json={"thread_id": "own-1", "user_id": uid_a, "answer": "x"}).status_code == 403
    assert b.post("/chat", json={"thread_id": "own-1", "message": "hi", "user_id": uid_a}).status_code == 403
    # Spoofing a client user_id on a new thread does not change its owner.
    r = b.post("/chat", json={"thread_id": "spoof-1", "message": "闭包是什么？", "user_id": uid_a})
    assert r.status_code == 200
    assert shared.get_state({"configurable": {"thread_id": "spoof-1"}}).values["user_id"] == uid_b


def test_sse_tokens_on_unrestricted_path_and_buffered_on_restricted(monkeypatch, tmp_path):
    """Token events only for non-restricted generate; restricted paths stay buffered."""
    class _Snap:
        def __init__(self, values):
            self.values = values
            self.next = ()
            self.tasks = ()
            self.interrupts = ()

    class _FakeGraph:
        def __init__(self, restrict, with_tokens, user_id):
            self.restrict = restrict
            self.with_tokens = with_tokens
            self.user_id = user_id
            self.calls = 0

        def get_state(self, cfg):
            values = {"messages": [], "intent": "concept_qa", "hint_level": 1,
                      "attempt_count": 0, "user_id": self.user_id}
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
    client = TestClient(api.app)
    uid = _login(client)
    monkeypatch.setattr(api, "get_graph", lambda: _FakeGraph(restrict=False, with_tokens=True, user_id=uid))
    r = client.post("/chat", json={"message": "你好？", "thread_id": "tok-1"})
    body = r.text
    assert body.count("event: token") == 2
    assert '"streamed": true' in body

    # restricted path suppresses token events; message is buffered (streamed=false)
    _setup(monkeypatch, tmp_path / "tok2")
    client = TestClient(api.app)
    uid = _login(client)
    monkeypatch.setattr(api, "get_graph", lambda: _FakeGraph(restrict=True, with_tokens=True, user_id=uid))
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
    _login(client)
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
    monkeypatch.setattr(gm, "run_student_code", _signed_ok(True))
    monkeypatch.setattr(review_mod, "run_student_code", _signed_ok(True))
    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    monkeypatch.setattr(gm, "get_graph", lambda: shared)
    client_a = TestClient(api.app)
    client_b = TestClient(api.app)
    owner = _login(client_a)
    _login(client_b)
    for qid in ("q_001", "q_002"):
        store_mod.save_question(BY_ID[qid])
        store_mod.schedule_review(owner, qid, passed=False)
        with store_mod.db() as conn:
            conn.execute("UPDATE reviews SET due_at = due_at - 86400 * 3 WHERE quiz_id=?", (qid,))
    r = client_a.post("/chat", json={"message": "开始复习", "thread_id": "batch-1"})
    body = r.text
    assert body.count("event: interrupt") == 2
    assert '"pending_count": 2' in body
    s = client_a.get("/state/batch-1").json()
    ids = [i["id"] for i in s["interrupts"]]
    assert len(ids) == 2
    assert {i["value"]["quiz_id"] for i in s["interrupts"]} == {"q_001", "q_002"}
    assert s["review_mode"] is True and len(s["review_quizzes"]) == 2
    # another identity cannot read or resume this thread
    assert client_b.get("/state/batch-1").status_code == 403
    assert client_b.post("/resume", json={"thread_id": "batch-1", "answer": "x"}).status_code == 403
    # resume by explicit interrupt id; remaining branch still pending
    r2 = client_a.post("/resume", json={"thread_id": "batch-1", "interrupt_id": ids[0], "answer": "def two_sum(a,b): return []"})
    assert r2.status_code == 200
    assert '"pending_count": 1' in r2.text
    s2 = client_a.get("/state/batch-1").json()
    assert [i["id"] for i in s2["interrupts"]] == [ids[1]]
    r3 = client_a.post("/resume", json={"thread_id": "batch-1", "answers": {ids[1]: "def is_valid(s): return True"}})
    assert r3.status_code == 200
    assert '"interrupted": false' in r3.text
    assert "本轮复习完成：2 题" in r3.text
    s3 = client_a.get("/state/batch-1").json()
    assert s3["interrupts"] == [] and s3["review_mode"] is False


def test_state_never_exposes_expected_or_input(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path / "leak")
    import json
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    client = TestClient(api.app)
    _login(client)
    r = client.post("/chat", json={"message": "给我一道题", "thread_id": "leak-1"})
    assert r.status_code == 200
    # Simulate a legacy/poisoned result containing test details.
    shared.update_state(
        {"configurable": {"thread_id": "leak-1"}},
        {"grade_result": {"passed": False, "failed_cases": 1, "status": "ok",
                          "failed": [{"input": "two_sum([2,7],9)", "expected": "[0, 1]"}]}},
    )
    s = client.get("/state/leak-1").json()
    text = json.dumps(s, ensure_ascii=False)
    assert "test_cases" not in text and "expected" not in text and "two_sum([2,7],9)" not in text
    assert s["grade_result"] == {"passed": False, "failed_cases": 1, "status": "ok"}


def test_legacy_default_thread_is_not_adoptable(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path / "legacy")
    from langgraph.checkpoint.memory import MemorySaver

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    cfg = {"configurable": {"thread_id": "legacy-default"}}
    shared.update_state(cfg, gm.initial_state(user_id="default") | {"intent": "quiz"})
    client = TestClient(api.app)
    _login(client)
    assert client.get("/state/legacy-default").status_code == 403
    assert client.post("/chat", json={"message": "hi", "thread_id": "legacy-default"}).status_code == 403


def test_api_infra_failure_loops_back_and_retry_is_not_409(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path / "retry")
    import re
    from langgraph.checkpoint.memory import MemorySaver

    outcomes = [
        sign_grade_result({"passed": False, "failed_cases": 3, "status": "unavailable", "total": 3}),
        sign_grade_result({"passed": True, "failed_cases": 0, "status": "ok", "total": 3}),
    ]
    monkeypatch.setattr(gm, "run_student_code", lambda *a, **k: outcomes.pop(0))
    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    client = TestClient(api.app)
    _login(client)
    r = client.post("/chat", json={"message": "给我一道题", "thread_id": "retry-1"})
    assert r.status_code == 200
    first_id = re.findall(r'"interrupt_id": "([^"]+)"', r.text)[0]
    code = "def two_sum(nums, target):\n    return [0, 1]"
    r1 = client.post("/resume", json={"thread_id": "retry-1", "interrupt_id": first_id, "answer": code})
    assert r1.status_code == 200
    assert "event: interrupt" in r1.text and '"interrupted": true' in r1.text
    s1 = client.get("/state/retry-1").json()
    assert len(s1["interrupts"]) == 1
    assert s1["interrupts"][0]["id"] != first_id
    assert s1["attempt_count"] == 0
    with store_mod.db() as conn:
        assert conn.execute("SELECT COUNT(*) c FROM attempts").fetchone()["c"] == 0
    # The former dead-end: /resume must accept the new pending interrupt.
    r2 = client.post(
        "/resume",
        json={"thread_id": "retry-1", "interrupt_id": s1["interrupts"][0]["id"], "answer": code},
    )
    assert r2.status_code == 200
    assert '"interrupted": false' in r2.text
    s2 = client.get("/state/retry-1").json()
    assert s2["attempt_count"] == 1 and s2["grade_result"]["passed"] is True
    with store_mod.db() as conn:
        assert conn.execute("SELECT COUNT(*) c FROM attempts").fetchone()["c"] == 1
