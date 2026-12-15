"""FastAPI app: SSE chat/resume, quiz flow, review list, health, static UI."""
from __future__ import annotations

import json
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command

from app.config import ROOT, settings
from app.graph import get_graph, initial_state
from app.memory import store
from app.questions import public_quiz
from app.rag.corpus import check_freshness
from app.llm import usage_log

app = FastAPI(title="AI Agent 学习助教")
_graph_lock = threading.Lock()


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _interrupt_of(chunk: dict):
    val = chunk.get("__interrupt__")
    if not val:
        return None
    try:
        return val[0]
    except Exception:
        return None


def _run_stream(thread_id: str, payload, mode: str = "normal", user_id: str = "default", is_new: bool = True):
    """Generator yielding SSE strings; runs graph.stream inside a lock."""
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    yield _sse("status", {"node": "start", "thread_id": thread_id})

    try:
        usage_start = len(usage_log())
        restrict_code = mode == "assignment"
        if is_new:
            # Multi-turn safety: on an existing thread only merge the new user
            # message (and mode); do NOT re-send initial_state or it would reset
            # hint_level / attempt_count / active_quiz / learner_profile.
            try:
                existing = graph.get_state(cfg).values or {}
            except Exception:
                existing = {}
            if existing:
                restrict_code = bool(existing.get("restrict_code"))
                inp = {"messages": [HumanMessage(content=payload)], "mode": mode}
                if mode == "assignment":
                    inp["restrict_code"] = True
            else:
                state = initial_state(user_id=user_id, mode=mode)
                state["messages"] = [HumanMessage(content=payload)]
                state["mode"] = mode
                if mode == "assignment":
                    state["restrict_code"] = True
                inp = state
        else:
            inp = payload

        final_state = None
        interrupted = None
        emitted_tokens = False
        with _graph_lock:
            for item in graph.stream(inp, cfg, stream_mode=["updates", "messages"]):
                # LangGraph returns (mode, chunk) tuples when several modes are
                # requested. Accept a plain update dict too (tests / older
                # graph doubles) to keep the SSE handler easy to unit test.
                if isinstance(item, tuple) and len(item) == 2 and item[0] in ("updates", "messages"):
                    stream_kind, chunk = item
                else:
                    stream_kind, chunk = "updates", item

                if stream_kind == "messages":
                    msg, meta = chunk
                    node = (meta or {}).get("langgraph_node")
                    # Only stream the user-facing generation node. Router JSON
                    # classification and framework messages are never sent as
                    # tokens; restricted (guard) paths are buffered until the
                    # deterministic guard has run.
                    if (
                        node == "generate"
                        and not restrict_code
                        and isinstance(msg, AIMessageChunk)
                    ):
                        text = msg.content if isinstance(msg.content, str) else str(msg.content)
                        if text:
                            emitted_tokens = True
                            yield _sse("token", {"delta": text, "node": "generate"})
                    continue

                if "__interrupt__" in chunk:
                    # Emitted after the quiz prompt message below, so the UI shows
                    # the question before the answer box.
                    interrupted = _interrupt_of(chunk)
                    continue
                for node, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "router":
                        restrict_code = bool(update.get("restrict_code"))
                        yield _sse(
                            "route",
                            {
                                "intent": update.get("intent"),
                                "mode": update.get("mode"),
                                "restrict_code": update.get("restrict_code"),
                            },
                        )
                    elif node == "retrieve":
                        got = update.get("retrieved") or []
                        yield _sse(
                            "retrieved",
                            {
                                "hits": [
                                    {
                                        "id": r.get("id"),
                                        "title": r.get("title"),
                                        "score": r.get("score"),
                                        "snippet": str(r.get("text", ""))[:300],
                                    }
                                    for r in got
                                ]
                            },
                        )
                    elif node == "hint_policy":
                        yield _sse("hint", {"hint_level": update.get("hint_level")})
                    elif node == "output_guard":
                        yield _sse(
                            "guard",
                            {"hit": bool(update.get("guard_hit")), "reason": update.get("guard_reason", "")},
                        )
                    elif node == "grade":
                        gr = update.get("grade_result") or {}
                        yield _sse("grade", gr)
                    elif node == "memory_wr":
                        yield _sse("memory", {"status": "written"})
                    elif node in ("generate", "code_check", "quiz_gen", "wait_for_answer", "memory_wr"):
                        # final text is emitted once below from the checkpoint
                        pass
                    yield _sse("node", {"node": node})
            final_state = graph.get_state(cfg).values
            # persist usage rows collected by llm wrappers
            try:
                from app import llm

                rows = [
                    {
                        "model": u.model, "role": u.role, "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens, "latency_ms": u.latency_ms,
                    }
                    for u in llm.usage_log()[usage_start:]
                ]
                if rows:
                    store.record_usage(rows, thread_id)
            except Exception:
                pass

        if final_state:
            msgs = final_state.get("messages") or []
            last_ai = None
            for m in reversed(msgs):
                if getattr(m, "type", "") == "ai":
                    last_ai = m
                    break
            if last_ai is not None:
                yield _sse(
                    "message",
                    {
                        "content": last_ai.content,
                        "id": getattr(last_ai, "id", None),
                        "streamed": emitted_tokens,
                    },
                )
            if interrupted is not None:
                payload_data = interrupted.value if interrupted else {}
                yield _sse(
                    "interrupt",
                    {"interrupt_id": getattr(interrupted, "id", None), "payload": payload_data},
                )
            quiz = final_state.get("quiz") or final_state.get("active_quiz")
            if final_state.get("intent") == "quiz" and quiz:
                yield _sse("quiz", public_quiz(quiz))
        yield _sse(
            "done",
            {
                "thread_id": thread_id,
                "intent": (final_state or {}).get("intent"),
                "hint_level": (final_state or {}).get("hint_level"),
                "attempt_count": (final_state or {}).get("attempt_count"),
                "guard_hit": (final_state or {}).get("guard_hit"),
                "guard_reason": (final_state or {}).get("guard_reason", ""),
                "interrupted": bool(interrupted),
                "usage": store.usage_summary(thread_id),
            },
        )
    except Exception as exc:  # noqa: BLE001
        yield _sse("error", {"message": str(exc)})


@app.get("/", response_class=HTMLResponse)
async def index():
    html = ROOT / "static" / "index.html"
    if not html.exists():
        raise HTTPException(404, "static/index.html missing")
    return HTMLResponse(html.read_text(encoding="utf-8"))


@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    message = str(body.get("message") or body.get("query") or "").strip()
    if not message:
        raise HTTPException(400, "message is required")
    thread_id = str(body.get("thread_id") or uuid.uuid4().hex)
    mode = body.get("mode") or "normal"
    user_id = str(body.get("user_id") or "default")

    # If the thread is paused at an interrupt, a new /chat message is ambiguous.
    try:
        st = get_graph().get_state({"configurable": {"thread_id": thread_id}})
        if st.next:
            raise HTTPException(409, "thread is waiting for an answer; use /resume")
    except HTTPException:
        raise
    except Exception:
        pass

    return StreamingResponse(
        _run_stream(thread_id, message, mode=mode, user_id=user_id, is_new=True),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/resume")
async def resume(request: Request):
    body = await request.json()
    thread_id = str(body.get("thread_id") or "")
    answer = str(body.get("answer") or "")
    interrupt_id = body.get("interrupt_id")
    if not thread_id:
        raise HTTPException(400, "thread_id is required")
    resume_val = {interrupt_id: answer} if interrupt_id else answer
    return StreamingResponse(
        _run_stream(thread_id, Command(resume=resume_val), is_new=False),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/state/{thread_id}")
async def get_state(thread_id: str):
    st = get_graph().get_state({"configurable": {"thread_id": thread_id}})
    vals = st.values or {}
    interrupts = []
    for task in (st.tasks or []):
        for i in (getattr(task, "interrupts", ()) or ()):
            interrupts.append({"id": getattr(i, "id", None), "value": getattr(i, "value", None)})
    return {
        "thread_id": thread_id,
        "next": list(st.next or []),
        "interrupts": interrupts,
        "intent": vals.get("intent"),
        "mode": vals.get("mode"),
        "hint_level": vals.get("hint_level"),
        "attempt_count": vals.get("attempt_count"),
        "restrict_code": vals.get("restrict_code"),
        "quiz": public_quiz(vals.get("active_quiz") or {}) if vals.get("active_quiz") else None,
        "messages": [
            {"role": getattr(m, "type", "unknown"), "content": getattr(m, "content", "")}
            for m in (vals.get("messages") or [])[-12:]
        ],
        "grade_result": vals.get("grade_result"),
        "guard_hit": vals.get("guard_hit"),
        "citations": vals.get("citations"),
    }


@app.get("/reviews")
async def reviews(user_id: str = "default", limit: int = 5):
    due = store.due_reviews(user_id, limit=limit)
    items = []
    for qid in due:
        q = store.get_question(qid)
        if q:
            items.append(public_quiz(q))
    return {"due": due, "questions": items, "profile": store.get_profile(user_id)}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": settings.model_name,
        "index": check_freshness(),
        "docker": bool(__import__("shutil").which("docker")),
        "checks": {
            "api_key_set": bool(settings.api_key),
            "has_reranker": (settings.models_dir / settings.reranker_dir).exists(),
        },
    }


@app.get("/usage/{thread_id}")
async def usage(thread_id: str):
    return store.usage_summary(thread_id)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
