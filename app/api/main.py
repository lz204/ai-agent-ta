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


def _pending_interrupts(snapshot) -> list:
    """Interrupts on tasks that are still pending (not completed branches).

    ``snapshot.interrupts`` and completed tasks keep old interrupt records in
    LangGraph, so filter on ``task.result is None`` and dedupe by id.  A fake
    snapshot without ``tasks`` simply yields no pending interrupts.
    """
    out = []
    seen = set()
    try:
        tasks = getattr(snapshot, "tasks", None) or []
    except Exception:
        tasks = []
    for task in tasks:
        if getattr(task, "result", None) is not None:
            continue
        for i in (getattr(task, "interrupts", ()) or ()):
            iid = getattr(i, "id", None)
            if iid and iid not in seen:
                seen.add(iid)
                out.append(i)
    if not out:
        try:
            for i in (getattr(snapshot, "interrupts", None) or ()):
                iid = getattr(i, "id", None)
                if iid and iid not in seen:
                    seen.add(iid)
                    out.append(i)
        except Exception:
            pass
    return out


def _check_owner(vals: dict, requested: str | None) -> None:
    """Logical thread ownership check (no real authentication).

    Threads created before multi-user support carry ``default``; they may be
    adopted by the first explicit user id so old local history stays usable.
    """
    owner = str(vals.get("user_id") or "default")
    if requested and owner != "default" and requested != owner:
        raise HTTPException(403, "thread belongs to another user")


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
                # Adopt an old anonymous thread on the first explicit user id;
                # otherwise keep whatever owner the thread already has.
                if str(existing.get("user_id") or "default") != user_id:
                    inp["user_id"] = user_id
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
        pending = []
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
                                ],
                                "queries": [q for q in str(update.get("route_reason") or "").split("|") if q],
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
                    elif node == "review_one":
                        for res in (update.get("review_results") or []):
                            if isinstance(res, dict) and res.get("quiz_id"):
                                yield _sse("review_result", res)
                    elif node == "memory_wr":
                        yield _sse("memory", {"status": "written"})
                    elif node in ("generate", "code_check", "quiz_gen", "wait_for_answer", "memory_wr", "review_prepare", "review_summary"):
                        # final text is emitted once below from the checkpoint
                        pass
                    yield _sse("node", {"node": node})
            snap = graph.get_state(cfg)
            final_state = getattr(snap, "values", None) or {}
            pending = _pending_interrupts(snap)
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
            # One interrupt event per pending branch.  The UI queues them and
            # resumes each by its own interrupt id; for a single quiz this is
            # identical to the old behaviour.
            for i in pending:
                payload_data = getattr(i, "value", None) or {}
                yield _sse(
                    "interrupt",
                    {"interrupt_id": getattr(i, "id", None), "payload": payload_data},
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
                "interrupted": bool(pending),
                "pending_count": len(pending),
                "interrupt_ids": [getattr(i, "id", None) for i in pending],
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
    requested_user = body.get("user_id")
    owner = None

    # If the thread is paused at an interrupt, a new /chat message is ambiguous.
    try:
        st = get_graph().get_state({"configurable": {"thread_id": thread_id}})
        if st.next:
            raise HTTPException(409, "thread is waiting for an answer; use /resume")
        owner = (st.values or {}).get("user_id")
        if requested_user:
            _check_owner(st.values or {}, str(requested_user))
    except HTTPException:
        raise
    except Exception:
        pass
    # No explicit id keeps the thread's existing owner (legacy clients/tests);
    # an explicit id on a default-owned thread adopts it.
    user_id = str(requested_user or owner or "default")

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
    answers = body.get("answers")
    if not thread_id:
        raise HTTPException(400, "thread_id is required")
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        st = get_graph().get_state(cfg)
        vals = st.values or {}
        requested = body.get("user_id")
        if requested:
            _check_owner(vals, str(requested))
            # Do not call update_state here: on a paused graph it can clear the
            # pending interrupt.  Adoption of an anonymous thread happens on
            # the next /chat, which merges user_id as normal graph input.
    except HTTPException:
        raise
    except Exception:
        pass
    if isinstance(answers, dict) and answers:
        resume_val = {str(k): str(v) for k, v in answers.items()}
    elif interrupt_id:
        resume_val = {str(interrupt_id): answer}
    else:
        resume_val = answer
    return StreamingResponse(
        _run_stream(
            thread_id, Command(resume=resume_val),
            user_id=str(body.get("user_id") or "default"), is_new=False,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/state/{thread_id}")
async def get_state(thread_id: str, user_id: str | None = None):
    st = get_graph().get_state({"configurable": {"thread_id": thread_id}})
    vals = st.values or {}
    if user_id:
        try:
            _check_owner(vals, user_id)
        except HTTPException:
            raise
    interrupts = []
    for i in _pending_interrupts(st):
        interrupts.append({"id": getattr(i, "id", None), "value": getattr(i, "value", None)})
    review_quizzes = []
    for q in (vals.get("review_quizzes") or []):
        if isinstance(q, dict) and q.get("quiz_id"):
            review_quizzes.append(public_quiz(q))
    return {
        "thread_id": thread_id,
        "user_id": vals.get("user_id") or "default",
        "review_mode": bool(vals.get("review_mode")),
        "review_quizzes": review_quizzes,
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
async def usage(thread_id: str, user_id: str | None = None):
    if user_id:
        try:
            st = get_graph().get_state({"configurable": {"thread_id": thread_id}})
            _check_owner(st.values or {}, user_id)
        except HTTPException:
            raise
        except Exception:
            pass
    return store.usage_summary(thread_id)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
