"""Review subgraph: one question = wait for answer -> grade -> update memory.

The parent graph fans out one instance of this subgraph per due question with
``Send``.  Each branch pauses at its own ``interrupt`` id; the API resumes them
one at a time as the learner submits answers.  Each branch returns a
``review_results`` entry and its own messages; both parent channels use
reducers, so a cached branch replay after a partial resume cannot duplicate
records or lose messages.
"""
from __future__ import annotations

import threading
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from app.memory import store
from app.nodes.code_check import extract_code
from app.nodes.grade_runner import (
    is_infra_failure,
    run_student_code,
    sign_grade_result,
    verify_grade_result,
)

# record_attempt does read-modify-write on the learner profile.  Parallel review
# branches run in threads, so serialize the memory update to avoid lost updates.
_MEMORY_LOCK = threading.Lock()


class ReviewState(TypedDict, total=False):
    # Private branch keys (rb_ = review branch): the parent TAState has keys
    # like quiz/student_answer/grade_result as single-value channels, and
    # parallel Send branches may not write those concurrently.  Only
    # review_results is returned to the parent, through a dedupe reducer.
    rb_quiz: dict
    # Also rb_-prefixed: any subgraph key that also exists in the parent
    # schema is written back, and two branches writing the same single-value
    # parent channel (e.g. user_id) would raise InvalidUpdateError.
    rb_user_id: str
    rb_run_id: str
    rb_answer: str
    rb_code: str
    rb_result: dict
    review_results: list[dict]
    # Branches write the shared transcript concurrently; add_messages is a
    # reducer, so no update is lost (order between branches is interleaved).
    messages: Annotated[list, add_messages]


def review_wait(state: ReviewState) -> dict:
    """Pause for this branch's answer; payload carries the public question."""
    q = state.get("rb_quiz") or {}
    payload = {
        "quiz_id": q.get("quiz_id"),
        "title": q.get("title"),
        "prompt": q.get("prompt"),
        "starter": q.get("starter", ""),
        "difficulty": q.get("difficulty"),
        "time_limit_ms": q.get("time_limit_ms"),
        "is_assignment": bool(q.get("is_assignment")),
        "review_run_id": state.get("rb_run_id"),
    }
    answer = interrupt(payload)
    if isinstance(answer, dict) and "answer" in answer:
        answer = answer["answer"]
    answer = str(answer or "")
    return {
        "rb_answer": answer,
        "rb_code": extract_code(answer),
        "messages": [HumanMessage(content=answer)],
    }


def review_grade(state: ReviewState) -> dict:
    q = state.get("rb_quiz") or {}
    code = state.get("rb_code") or ""
    if not code.strip():
        result = sign_grade_result({
            "passed": False,
            "failed_cases": len(q.get("test_cases", [])),
            "total": len(q.get("test_cases", [])),
            "status": "no_code",
            "error": "没有提交可执行代码",
        })
    else:
        result = run_student_code(code, q.get("test_cases", []), int(q.get("time_limit_ms", 1000)))
    if not verify_grade_result(result):
        result = sign_grade_result({
            "passed": False,
            "failed_cases": len(q.get("test_cases", [])),
            "total": len(q.get("test_cases", [])),
            "status": "protocol_error",
            "error": "判分结果签名校验失败，已拒绝",
        })
    result = dict(result)
    result["status"] = result.get("status", "ok")
    result["passed"] = bool(result.get("passed")) and result.get("status") in {"ok", "ok_unsafe_subprocess"}
    return {"rb_result": result}


def _result_text(result: dict, interval_days: float | None) -> str:
    status = result.get("status")
    if status in {"unavailable", "error", "invalid", "infra_timeout", "output_limit", "protocol_error"}:
        text = f"判分未完成（{result.get('error') or status}），本次不计入学习记录。"
    elif status == "timeout":
        text = "判分超时：代码可能进入了死循环或复杂度过高。"
    elif status == "student_error":
        text = f"学生代码执行失败：{result.get('error', '')}"
    elif status in {"rejected", "no_code"}:
        text = f"判分前检查未通过：{result.get('error', '')}"
    elif result.get("passed"):
        text = "判分通过"
        if result.get("total"):
            text += f"（{result.get('total')} 个用例全部通过）"
    else:
        text = "判分未通过"
        if result.get("failed_cases"):
            text += f"（失败用例数：{result.get('failed_cases')}）"
        if result.get("error"):
            text += f"；错误：{result.get('error')}"
        else:
            text += "；请检查边界情况与返回格式。"
    return text


def review_memory(state: ReviewState) -> dict:
    """Persist this question's attempt and SM-2 schedule, serialized with siblings."""
    q = state.get("rb_quiz") or {}
    result = state.get("rb_result") or {}
    user_id = state.get("rb_user_id") or "default"
    passed = bool(result.get("passed"))
    infra = is_infra_failure(result)
    rev = None
    if not infra:
        with _MEMORY_LOCK:
            store.record_attempt(
                user_id,
                q,
                passed,
                int(result.get("failed_cases", 0) or 0),
                str(result.get("error") or ""),
                state.get("rb_code") or "",
                topic=q.get("topic") or "general",
            )
            rev = store.schedule_review(user_id, q.get("quiz_id", ""), passed)
    interval = rev["interval_days"] if rev else None
    content = _result_text(result, interval)
    suffix = f"（下次复习：{interval} 天后）" if interval is not None else "（未计入复习计划）"
    return {
        "messages": [AIMessage(
            content=f"【{q.get('title') or q.get('quiz_id')}】{content}{suffix}",
            id=f"rv-{uuid.uuid4().hex[:10]}",
        )],
        "review_results": [
            {
                "review_run_id": state.get("rb_run_id"),
                "quiz_id": q.get("quiz_id"),
                "title": q.get("title"),
                "passed": passed,
                "failed_cases": int(result.get("failed_cases", 0) or 0),
                "status": result.get("status", ""),
                "error": str(result.get("error") or ""),
                "recorded": not infra,
                "interval_days": interval,
                "content": content,
            }
        ]
    }


def build_review_subgraph():
    g = StateGraph(ReviewState)
    g.add_node("review_wait", review_wait)
    g.add_node("review_grade", review_grade)
    g.add_node("review_memory", review_memory)
    g.add_edge(START, "review_wait")
    g.add_edge("review_wait", "review_grade")
    g.add_edge("review_grade", "review_memory")
    g.add_edge("review_memory", END)
    return g.compile()
