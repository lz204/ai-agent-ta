"""Admission control, budget and readiness tests."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app import config
from app.api import main as api
from app.limits import LimitError, RuntimeLimiter
from app.memory import store as store_mod


def _settings(tmp_path, **overrides):
    return type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path, **overrides})


def _use(monkeypatch, tmp_path, **overrides):
    s = _settings(tmp_path, **overrides)
    monkeypatch.setattr(store_mod, "settings", s)
    monkeypatch.setattr(api, "settings", s)
    store_mod.reset_db()
    api.limiter.reset()
    return s


def test_runtime_limiter_rate_concurrency_and_thread_serial():
    lim = RuntimeLimiter()
    lim.check_rate("u1", 2)
    lim.check_rate("u1", 2)
    with pytest.raises(LimitError) as exc:
        lim.check_rate("u1", 2)
    assert exc.value.status_code == 429

    lim.acquire_stream("u2", 1)
    with pytest.raises(LimitError) as exc:
        lim.acquire_stream("u2", 1)
    assert exc.value.status_code == 429
    lim.release_stream("u2")
    lim.acquire_stream("u2", 1)
    lim.release_stream("u2")

    lock = lim.acquire_thread("t1")
    with pytest.raises(LimitError) as exc:
        lim.acquire_thread("t1")
    assert exc.value.status_code == 409
    lim.release_thread("t1", lock)
    lim.acquire_thread("t1")
    lim.release_thread("t1")


def test_lease_release_is_idempotent():
    lim = RuntimeLimiter()
    lease = lim.begin_request("u1", "t1", rate_limit=10, concurrency=1)
    assert lim.active_count("u1") == 1
    lease.release()
    lease.release()
    assert lim.active_count("u1") == 0
    lim.begin_request("u1", "t2", rate_limit=10, concurrency=1).release()


def test_user_rate_limit_returns_429(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path, rate_limit_per_minute=2)
    from langgraph.checkpoint.memory import MemorySaver
    import app.graph as gm
    import app.llm as llm_mod

    monkeypatch.setattr(llm_mod, "invoke_text", lambda *a, **k: "回答")
    monkeypatch.setattr(gm, "retrieve", lambda *a, **k: type("R", (), {"hits": []})())
    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    client = TestClient(api.app)
    assert client.get("/me").status_code == 200
    for i in range(2):
        r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": f"rl-{i}"})
        assert r.status_code == 200, r.text[:200]
    r3 = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "rl-3"})
    assert r3.status_code == 429


def test_token_budget_exhausted_returns_429(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path, token_budget_per_user=5)
    from langgraph.checkpoint.memory import MemorySaver
    import app.graph as gm

    shared = gm.build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(api, "get_graph", lambda: shared)
    client = TestClient(api.app)
    uid = client.get("/me").json()["user_id"]
    store_mod.record_usage([{"model": "m", "role": "generate", "prompt_tokens": 3,
                             "completion_tokens": 3, "latency_ms": 1}], "t", uid)
    assert store_mod.tokens_used_since(uid, time.time() - 86400) == 6
    r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "budget-1"})
    assert r.status_code == 429


def test_same_thread_concurrent_request_is_409(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path)

    class _Snap:
        def __init__(self, values):
            self.values = values
            self.next = ()
            self.tasks = ()
            self.interrupts = ()

    class _G:
        def __init__(self, uid):
            self.uid = uid

        def get_state(self, cfg):
            return _Snap({"user_id": self.uid, "messages": []})

    client = TestClient(api.app)
    uid = client.get("/me").json()["user_id"]
    monkeypatch.setattr(api, "get_graph", lambda: _G(uid))
    lease = api.limiter.begin_request(uid, "busy-1", rate_limit=100, concurrency=10)
    try:
        r = client.post("/chat", json={"message": "闭包是什么？", "thread_id": "busy-1"})
        assert r.status_code == 409
    finally:
        lease.release()


def test_ready_probe_reports_unwarmed_then_ready(monkeypatch, tmp_path):
    _use(monkeypatch, tmp_path)
    monkeypatch.setattr(api, "check_freshness", lambda: {"chunks": 92, "has_dense": True, "has_sparse": True})
    import app.rag.encoder as enc

    monkeypatch.setattr(enc, "encoder_loaded", lambda: False)
    client = TestClient(api.app)
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["checks"]["encoder_loaded"] is False
    monkeypatch.setattr(enc, "encoder_loaded", lambda: True)
    r2 = client.get("/ready")
    assert r2.status_code == 200 and r2.json()["status"] == "ready"


def test_usage_log_is_bounded():
    from app import llm

    assert llm._usage_log.maxlen == llm.MAX_USAGE_LOG
