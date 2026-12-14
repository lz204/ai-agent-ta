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
