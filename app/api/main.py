"""FastAPI app: SSE chat/resume, quiz flow, review list, health, static UI.

Security / concurrency model
----------------------------
* Identity is a server-issued, HMAC-signed session (cookie or bearer token).
  Client-supplied ``user_id`` fields are ignored; every endpoint checks thread
  ownership against the signed identity (legacy ``default`` threads are not
  adoptable).
* Long-running streams are serialized **per thread** (not with a process-wide
  graph lock) and admitted through per-user rate/concurrency/token-budget
  limits from :mod:`app.limits` and :mod:`app.llm`.
* Grade results exposed over HTTP are projected through
  :func:`app.nodes.grade_runner.public_grade_result`; test expectations and
  inputs never leave the host's grading path.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.types import Command
from starlette.background import BackgroundTask

import app.logging_setup  # noqa: F401  (configures the ta.* JSON logger at import)
from app import llm
from app.config import ROOT, settings
from app.graph import get_graph, initial_state
from app.limits import LimitError, limiter
from app.memory import store
from app.middleware import IdentityMiddleware
from app.nodes.grade_runner import public_grade_result
from app.questions import public_quiz
from app.rag.corpus import check_freshness

logger = logging.getLogger("ta.api")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if settings.warmup_models:
        try:
            await asyncio.to_thread(_warmup_models)
            logger.info("warmup_complete")
        except Exception:  # noqa: BLE001
            logger.exception("warmup_failed")
    yield


def _warmup_models() -> None:
    from app.rag.encoder import get_encoder
    from app.rag.retrieve import get_index

    get_index()
    get_encoder().encode(["warmup"], return_dense=True, return_sparse=True)
    if settings.rerank_enabled:
        from app.rag.reranker import get_reranker

        get_reranker()


app = FastAPI(title="AI Agent 学习助教", lifespan=_lifespan)
app.add_middleware(IdentityMiddleware)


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


def _identity(request: Request) -> str:
    uid = getattr(request.state, "user_id", None)
    if not uid:
        raise HTTPException(500, "server identity unavailable")
    return str(uid)


def _cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _owned_state(thread_id: str, user_id: str, *, allow_missing: bool = False):
    """Return (snapshot, values) for a thread owned by ``user_id``.

    Legacy threads owned by ``default`` (before server-issued identity) or by
    another user are rejected; missing threads are 404 unless allowed.
    """
    try:
        st = get_graph().get_state(_cfg(thread_id))
    except Exception as exc:  # noqa: BLE001
        if allow_missing:
            return None, {}
        raise HTTPException(404, "thread not found") from exc
    vals = st.values or {}
    if not vals:
        if allow_missing:
            return st, vals
        raise HTTPException(404, "thread not found")
    if str(vals.get("user_id") or "") != user_id:
        raise HTTPException(403, "thread belongs to another user")
    return st, vals


def _enforce_budget(user_id: str) -> int | None:
    """Return remaining rolling-24h token budget, or raise 429 if exhausted."""
    if settings.token_budget_per_user <= 0:
        return None
    used = store.tokens_used_since(user_id, time.time() - 86400)
    remaining = settings.token_budget_per_user - used
    if remaining <= 0:
        raise HTTPException(429, "token budget exhausted for this user")
    return remaining


def _admit(user_id: str, thread_id: str) -> tuple:
    """Apply rate/concurrency/session limits and token budget before streaming."""
    try:
        lease = limiter.begin_request(
            user_id, thread_id,
            rate_limit=settings.rate_limit_per_minute,
            concurrency=settings.max_concurrent_streams_per_user,
        )
    except LimitError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    try:
        remaining = _enforce_budget(user_id)
    except Exception:
        lease.release()
        raise
    return lease, remaining


def _persist_usage(records, thread_id: str, user_id: str) -> None:
    try:
        rows = [
            {
                "model": u.model, "role": u.role,
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "latency_ms": u.latency_ms,
            }
            for u in records
        ]
        if rows:
            store.record_usage(rows, thread_id, user_id)
    except Exception:  # noqa: BLE001
        logger.exception("usage_persist_failed", extra={"thread_id": thread_id, "user_id": user_id})


def _safe_error(exc: Exception) -> str:
    msg = str(exc) or type(exc).__name__
    # Never surface raw provider URLs or internal stack details to the browser.
    return msg[:300]


def _public_review_result(res: dict) -> dict:
    keys = (
        "review_run_id", "quiz_id", "title", "passed", "failed_cases", "status",
        "error", "recorded", "interval_days", "content",
    )
    return {k: res.get(k) for k in keys if k in res}


def _run_stream(
    thread_id: str,
    payload,
    mode: str = "normal",
    user_id: str = "default",
    is_new: bool = True,
    lease=None,
    budget_remaining: int | None = None,
):
    """Generator yielding SSE strings; runs graph.stream under a per-session lease."""
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    yield _sse("status", {"node": "start", "thread_id": thread_id})
    logger.info("stream_start", extra={"thread_id": thread_id, "user_id": user_id, "is_new": is_new})

    worker_started = False
    worker_thread = None
    try:
        restrict_code = mode == "assignment"
        if is_new:
            # Multi-turn safety: on an existing thread only merge the new user
            # message (and mode); do NOT re-send initial_state or it would reset
            # hint_level / attempt_count / active_quiz / learner_profile.
            existing = graph.get_state(cfg).values or {}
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

        events: queue.Queue = queue.Queue()

        def _graph_worker() -> None:
            # This dedicated thread owns the ContextVars for the whole graph
            # run, so usage capture and the token budget survive LangGraph's
            # context copies without ever resetting a ContextVar token from a
            # different context (sync generators can resume on another thread).
            captured_rows = []
            final_pair = None
            error = None
            persist_ok = True
            try:
                with llm.capture_usage() as cap:
                    try:
                        with llm.token_budget(budget_remaining):
                            for item in graph.stream(inp, cfg, stream_mode=["updates", "messages"]):
                                events.put(("item", item))
                            snap = graph.get_state(cfg)
                            final_pair = (getattr(snap, "values", None) or {}, _pending_interrupts(snap))
                    finally:
                        captured_rows = list(cap)
            except BaseException as exc:  # noqa: BLE001
                error = exc
            finally:
                _persist_usage(captured_rows, thread_id, user_id)
                events.put(("done", (final_pair, error)))
                if lease is not None:
                    lease.release()

        worker_started = True
        worker_thread = threading.Thread(
            target=_graph_worker, daemon=True, name=f"ta-stream-{thread_id[:8]}"
        )
        worker_thread.start()

        final_state = None
        pending = []
        emitted_tokens = False
        while True:
            kind, data = events.get()
            if kind == "done":
                final_pair, worker_error = data
                break
            item = data
            # LangGraph returns (mode, chunk) tuples when several modes are
            # requested. Accept a plain update dict too (tests / older graph
            # doubles) to keep the SSE handler easy to unit test.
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
                continue
            for node, update in chunk.items():
                if not isinstance(update, dict):
                    # e.g. output_guard returning {} becomes None in updates
                    yield _sse("node", {"node": node})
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
                    yield _sse("grade", public_grade_result(update.get("grade_result") or {}))
                elif node == "review_one":
                    for res in (update.get("review_results") or []):
                        if isinstance(res, dict) and res.get("quiz_id"):
                            yield _sse("review_result", _public_review_result(res))
                elif node == "memory_wr":
                    yield _sse("memory", {"status": "written"})
                yield _sse("node", {"node": node})

        if worker_thread is not None:
            worker_thread.join(timeout=2.0)
        if worker_error is not None:
            raise worker_error
        final_state, pending = final_pair or ({}, [])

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
        logger.info("stream_done", extra={"thread_id": thread_id, "user_id": user_id})
    except Exception as exc:  # noqa: BLE001
        logger.exception("stream_failed", extra={"thread_id": thread_id, "user_id": user_id})
        yield _sse("error", {"message": _safe_error(exc)})
    finally:
        # If the worker never started (preparation failed before spawn), release
        # here.  Otherwise the worker releases the lease after graph.stream ends,
        # even if the client disconnected mid-stream.
        if lease is not None and not worker_started:
            lease.release()


@app.get("/", response_class=HTMLResponse)
async def index():
    html = ROOT / "static" / "index.html"
    if not html.exists():
        raise HTTPException(404, "static/index.html missing")
    return HTMLResponse(html.read_text(encoding="utf-8"))


@app.get("/me")
async def me(request: Request):
    user_id = _identity(request)
    budget = settings.token_budget_per_user
    return {
        "user_id": user_id,
        "token_budget_24h": budget,
        "tokens_used_24h": store.tokens_used_since(user_id, time.time() - 86400) if budget > 0 else 0,
    }


@app.post("/chat")
async def chat(request: Request):
    user_id = _identity(request)
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, "invalid JSON body") from exc
    message = str(body.get("message") or body.get("query") or "").strip()
    if not message:
        raise HTTPException(400, "message is required")
    if len(message) > settings.max_message_chars:
        raise HTTPException(413, f"message too long (max {settings.max_message_chars} chars)")
    thread_id = str(body.get("thread_id") or uuid.uuid4().hex)
    mode = body.get("mode") or "normal"

    # Server-side identity only: body "user_id" is deliberately ignored.
    st = None
    try:
        st = get_graph().get_state(_cfg(thread_id))
        vals = st.values or {}
        if vals:
            if str(vals.get("user_id") or "") != user_id:
                raise HTTPException(403, "thread belongs to another user")
            if st.next:
                raise HTTPException(409, "thread is waiting for an answer; use /resume")
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        # Never treat a state-store error as a new thread: that could reset an
        # existing user's hint/attempt/quiz state.
        raise HTTPException(503, "thread state unavailable") from exc

    lease, remaining = _admit(user_id, thread_id)
    logger.info("chat_admitted", extra={"thread_id": thread_id, "user_id": user_id, "mode": mode})
    return StreamingResponse(
        _run_stream(
            thread_id, message, mode=mode, user_id=user_id, is_new=True,
            lease=lease, budget_remaining=remaining,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(lease.release),
    )


@app.post("/resume")
async def resume(request: Request):
    user_id = _identity(request)
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, "invalid JSON body") from exc
    thread_id = str(body.get("thread_id") or "")
    answer = str(body.get("answer") or "")
    interrupt_id = body.get("interrupt_id")
    answers = body.get("answers")
    if not thread_id:
        raise HTTPException(400, "thread_id is required")

    # Ownership is checked before reading any pending interrupts.
    st, _vals = _owned_state(thread_id, user_id)
    pending = _pending_interrupts(st)
    if not pending:
        raise HTTPException(409, "thread is not waiting for an answer")
    pending_ids = {getattr(i, "id", None) for i in pending}
    if isinstance(answers, dict) and answers:
        if len(answers) > settings.max_message_chars:
            raise HTTPException(413, "answer too long")
        unknown = [str(k) for k in answers if k not in pending_ids]
        if unknown:
            raise HTTPException(409, "stale or unknown interrupt_id")
        if any(len(str(v)) > settings.max_message_chars for v in answers.values()):
            raise HTTPException(413, "answer too long")
        resume_val = {str(k): str(v) for k, v in answers.items()}
    elif interrupt_id:
        if str(interrupt_id) not in pending_ids:
            raise HTTPException(409, "stale or unknown interrupt_id")
        if len(answer) > settings.max_message_chars:
            raise HTTPException(413, "answer too long")
        resume_val = {str(interrupt_id): answer}
    else:
        if len(pending) != 1:
            raise HTTPException(400, "interrupt_id is required when multiple questions are pending")
        if len(answer) > settings.max_message_chars:
            raise HTTPException(413, "answer too long")
        resume_val = {str(pending[0].id): answer}

    lease, remaining = _admit(user_id, thread_id)
    return StreamingResponse(
        _run_stream(
            thread_id, Command(resume=resume_val), user_id=user_id, is_new=False,
            lease=lease, budget_remaining=remaining,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(lease.release),
    )


@app.get("/state/{thread_id}")
async def get_state(thread_id: str, request: Request):
    user_id = _identity(request)
    # Missing threads stay a 200 empty snapshot (backward-compatible); an
    # existing thread owned by another identity is 403 inside _owned_state.
    st, vals = _owned_state(thread_id, user_id, allow_missing=True)
    interrupts = []
    for i in (_pending_interrupts(st) if st is not None else []):
        interrupts.append({"id": getattr(i, "id", None), "value": getattr(i, "value", None)})
    review_quizzes = []
    for q in (vals.get("review_quizzes") or []):
        if isinstance(q, dict) and q.get("quiz_id"):
            review_quizzes.append(public_quiz(q))
    return {
        "thread_id": thread_id,
        "user_id": vals.get("user_id") or user_id,
        "review_mode": bool(vals.get("review_mode")),
        "review_quizzes": review_quizzes,
        "next": list(getattr(st, "next", ()) or []),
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
        # Never expose inputs/expected/failed detail or internal signatures.
        "grade_result": public_grade_result(vals.get("grade_result") or {}) or None,
        "guard_hit": vals.get("guard_hit"),
        "citations": vals.get("citations"),
    }


@app.get("/reviews")
async def reviews(request: Request, limit: int = 5):
    user_id = _identity(request)
    limit = max(1, min(50, int(limit)))
    due = store.due_reviews(user_id, limit=limit)
    items = []
    for qid in due:
        q = store.get_question(qid)
        if q:
            items.append(public_quiz(q))
    return {"due": due, "questions": items, "profile": store.get_profile(user_id)}


@app.get("/ready")
async def ready():
    """Readiness probe: index present, API key configured, embedding model loaded."""
    from app.rag.encoder import encoder_loaded

    index = check_freshness()
    warm = encoder_loaded()
    checks = {
        "index": bool(index.get("chunks")) and bool(index.get("has_dense")) and bool(index.get("has_sparse")),
        "api_key_set": bool(settings.api_key),
        "encoder_loaded": warm,
        "models_dir": (settings.models_dir / settings.embedding_model).exists(),
        "docker": bool(__import__("shutil").which("docker")),
        "warmup_on_start": settings.warmup_models,
    }
    ok = checks["index"] and checks["api_key_set"] and checks["models_dir"] and checks["encoder_loaded"]
    return JSONResponse(status_code=200 if ok else 503, content={"status": "ready" if ok else "not_ready", "checks": checks})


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
async def usage(thread_id: str, request: Request):
    user_id = _identity(request)
    _owned_state(thread_id, user_id)
    return store.usage_summary(thread_id)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
