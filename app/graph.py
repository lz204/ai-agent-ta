"""TA state machine (LangGraph).  Explicit nodes + conditional edges + interrupt.

Graph (happy paths):
  START -> router -> [quiz_gen | retrieve] -> hint_policy -> generate -> output_guard
        -> (intent == quiz) wait_for_answer -> grade -> memory_wr -> END
        -> (other) END
  START -> router -> (code_check) -> code_check subgraph -> END
  START -> router -> (chitchat) -> generate (no retrieval) -> output_guard -> END

Security/constraint rules:
- ``restrict_code`` is computed by router: assignment mode or an active quiz.
- hint_policy is the only place hint_level changes; output_guard is deterministic.
- attempt_count: reset on a new quiz; +1 for a new "还是不会/没思路" message on an
  active quiz (router) and +1 for every non-infrastructure grade attempt;
  never in wait_for_answer and never for infrastructure failures.
- Infrastructure grade failures loop back to wait_for_answer (after an
  explanatory message) so the user can retry by resubmitting code; no learning
  record is written for the failed attempt.
"""
from __future__ import annotations

import re
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send, interrupt

from app.config import settings
from app.memory import store
from app.nodes.code_check import build_code_check_subgraph, extract_code
from app.nodes.grade_runner import (
    is_infra_failure,
    run_student_code,
    sign_grade_result,
    validate_quiz,
    verify_grade_result,
)
from app.nodes.output_guard import output_guard
from app.nodes.review import build_review_subgraph
from app.questions import BY_ID, pick_question, public_quiz
from app.rag.retrieve import retrieve

INTENTS = {"code_check", "error_explain", "concept_qa", "quiz", "chitchat"}

SYSTEM_BASE = (
    "你是 AI Agent 学习助教。回答必须基于给定的检索上下文或学生输入，不要编造事实；"
    "如果上下文不足，明确说不知道。回答简洁、结构清晰。"
)
HINT_DIRECTIVE = {
    1: "当前为 L1（思路级）：只指出涉及的知识点与出问题的步骤，不得给出可直接运行的完整代码。",
    2: "当前为 L2（伪代码级）：可以给出伪代码或结构性步骤，不得给出可直接运行的完整代码。",
    3: "当前为 L3（代码级）：可以给出完整代码并逐行讲解。",
}


def _review_results_reducer(left: list[dict], right: list[dict]) -> list[dict]:
    """Merge per-question review records without duplicates (cached re-runs safe).

    A ``{"__reset__": True}`` marker clears the accumulated list; it is consumed
    by the reducer and never stored in state.
    """
    out = list(left or [])
    seen = {(r.get("review_run_id"), r.get("quiz_id")) for r in out if isinstance(r, dict)}
    for r in right or []:
        if not isinstance(r, dict):
            continue
        if r.get("__reset__"):
            out = []
            seen = set()
            continue
        key = (r.get("review_run_id"), r.get("quiz_id"))
        if key not in seen:
            out.append(r)
            seen.add(key)
    return out


class TAState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    user_query: str
    intent: str
    mode: str
    hint_level: int
    quiz_id: str
    attempt_count: int
    retrieved: list[dict]
    citations: list[str]
    learner_profile: dict
    quiz: dict
    active_quiz: dict | None
    restrict_code: bool
    student_answer: str
    student_code: str
    guard_hit: bool
    guard_reason: str
    grade_result: dict
    user_id: str
    route_reason: str
    review_mode: bool
    review_run_id: str
    review_quizzes: list[dict]
    review_results: Annotated[list, _review_results_reducer]


def _last_human_text(state: dict) -> str:
    for m in reversed(state.get("messages") or []):
        if getattr(m, "type", "human"):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _current_query(state: dict) -> str:
    return str(state.get("user_query") or _last_human_text(state))


def _parse_intent_with_rules(text: str) -> str:
    """Deterministic keyword rules; LLM only used when ambiguous."""
    from app.llm import invoke_json

    raw = text.strip()
    if raw.startswith("/assignment"):
        return "quiz"
    if raw.startswith("/review") or raw.startswith("开始复习"):
        return "quiz"
    low = raw.lower()
    has_python = bool(re.search(r"```(?:python)?", raw)) or "def " in raw or "import " in raw
    if re.search(r"(报错|异常|traceback|error|错误|为什么.*错)", low):
        return "error_explain"
    if has_python:
        return "code_check"
    if re.search(r"(为什么|是什么|区别|解释|原理|怎么理解|如何理解|怎么用|什么是)", raw):
        return "concept_qa"
    if re.search(r"(给我|直接给|写出|写个|写一个|答案|完整代码|代码)", raw) and re.search(r"(实现|写|答案|代码)", raw):
        return "quiz"
    if re.search(r"(出.*题|来一道|来道题|给我.*题|练习|刷题|考考我|下一题|再来一题|再一题)", raw):
        return "quiz"
    if len(raw) <= 12 and re.search(r"(你好|hi|hello|嗨|在吗|谢谢)", low):
        return "chitchat"
    try:
        data = invoke_json(
            "你是意图分类器。把学生消息分类为以下之一：code_check（贴了代码求检查）、"
            "error_explain（问报错）、concept_qa（问知识点/原理解释）、quiz（要题目/要答案/要代码）、"
            "chitchat（寒暄）。",
            f"消息：{raw}\n只返回 JSON：{{\"intent\": \"...\"}}",
            role="router",
        )
        intent = data.get("intent")
        if intent in INTENTS:
            return intent
    except Exception:
        pass
    return "concept_qa"


def router(state: TAState) -> dict:
    """Classify intent, resolve mode, and determine whether code is restricted."""
    text = _last_human_text(state)
    mode = state.get("mode", "normal") or "normal"
    if text.strip().startswith("/assignment"):
        mode = "assignment"
        text = text.strip()[len("/assignment"):].strip()
    is_review = text.strip().startswith("/review") or text.strip().startswith("开始复习")
    intent = _parse_intent_with_rules(text)
    active_quiz = state.get("active_quiz")
    asks_for_material = bool(re.search(r"(完整代码|代码|答案|思路|伪代码|提示|实现|写法|边写边讲)", text))
    wants_new_quiz = bool(
        re.search(
            r"(出.*题|来一道|来道题|给我.*题|练习|刷题|考考我|换一道|新题|再做一题|再出一题|下一题|再来一题|再一题|"
            r"写(一个|个)|实现(一个|个))",
            text,
        )
    )
    # Starting a review always begins a fresh quiz turn, even if a normal quiz
    # is currently active.  A review batch is fanned out later with Send.
    if is_review:
        wants_new_quiz = True
    due = store.due_reviews(state.get("user_id") or "default", limit=settings.review_batch_size) if is_review else []
    # A batch only makes sense with at least two due questions; a single due
    # question keeps the original sequential quiz flow.
    review_mode = is_review and len(due) >= 2
    if intent == "quiz":
        if active_quiz and not wants_new_quiz and not text.strip().startswith("/assignment"):
            # Follow-up on the *current* question (asking for code/a hint/an answer).
            # Must not generate a new question: hint_policy caps the level instead.
            intent = "concept_qa"
        else:
            active_quiz = None
    attempt = int(state.get("attempt_count", 0) or 0)
    # "还是不会" without a code submission counts as one attempt per distinct message.
    if (
        active_quiz
        and re.search(r"(还是不会|还是不懂|没有思路|没思路|不会做|想不出来)", text)
        and text != state.get("user_query")
    ):
        attempt += 1
    restrict = (mode == "assignment") or bool(active_quiz)
    return {
        "mode": mode,
        "user_query": text,
        "intent": intent,
        "attempt_count": attempt,
        "active_quiz": active_quiz,
        "restrict_code": restrict,
        "user_id": state.get("user_id") or "default",
        "learner_profile": state.get("learner_profile") or {},
        "review_mode": review_mode,
    }


def _route_after_router(state: TAState) -> str:
    intent = state.get("intent")
    if intent == "quiz":
        if state.get("review_mode"):
            return "review_prepare"
        return "quiz_gen"
    if intent == "code_check":
        return "code_check"
    if intent in {"concept_qa", "error_explain"}:
        return "retrieve"
    return "generate"


def _route_after_guard(state: TAState) -> str:
    if state.get("intent") == "quiz":
        return "wait_for_answer"
    return END


def _route_after_memory(state: TAState) -> str:
    """Close the turn, except infrastructure failures retry the same quiz.

    A retry must re-enter wait_for_answer, otherwise the graph has ended while
    active_quiz is still set: the next chat request goes to code_check and
    /resume returns 409.  Normal pass/fail and non-quiz paths still END.
    """
    if is_infra_failure(state.get("grade_result") or {}) and (
        state.get("active_quiz") or state.get("quiz")
    ):
        return "wait_for_answer"
    return END


def retrieve_node(state: TAState) -> dict:
    text = _current_query(state)
    if state.get("intent") == "quiz":
        return {}
    result = retrieve(text)
    retrieved = [
        {"id": h.id, "title": h.chunk.title_path, "score": h.rerank_score if h.rerank_score is not None else h.score,
         "text": h.chunk.text, "doc": h.chunk.doc, "rrf": h.score}
        for h in result.hits
    ]
    cites = [h.id for h in result.hits]
    # The rewritten variants are echoed for observability; the answer still
    # cites only the fused top-k chunks.
    queries = list(getattr(result, "queries", None) or [text])
    return {"retrieved": retrieved, "citations": cites, "route_reason": "|".join(queries)}


def quiz_gen(state: TAState) -> dict:
    """Pick a question from the curated bank and reset per-question state."""
    text = _current_query(state)
    user_id = state.get("user_id") or "default"
    if text.strip().startswith("/review") or text.strip().startswith("开始复习"):
        # Review flow: pick the earliest-due question from the SM-2 queue;
        # fall back to a normal pick when nothing is due.
        due = store.due_reviews(user_id, limit=1)
        q = store.get_question(due[0]) if due else None
        if not q:
            q = pick_question(text, user_id=user_id)
    else:
        q = pick_question(text, user_id=user_id)
    errs = validate_quiz(q)
    if errs:
        raise ValueError(f"invalid quiz definition: {errs}")
    store.save_question(q)
    # A fresh question must reset hint/attempt/student-answer state.
    return {
        "quiz": q,
        "quiz_id": q["quiz_id"],
        "active_quiz": q,
        "attempt_count": 0,
        "hint_level": 1,
        "student_answer": "",
        "student_code": "",
        "grade_result": {},
        "guard_hit": False,
        "guard_reason": "",
        "restrict_code": True,
        "retrieved": [],
        "citations": q.get("source_chunk_ids", []),
    }


def review_prepare(state: TAState) -> dict:
    """Load up to review_batch_size due questions for one parallel batch.

    Called only when the router saw at least two due questions and chose
    review_mode.  All per-question state is reset here; each branch keeps its
    own state inside the review subgraph and returns only results.
    """
    text = _current_query(state)
    user_id = state.get("user_id") or "default"
    due = store.due_reviews(user_id, limit=settings.review_batch_size)
    quizzes: list[dict] = []
    for qid in due:
        q = store.get_question(qid) or BY_ID.get(qid)
        if not q or validate_quiz(q):
            continue
        store.save_question(q)
        quizzes.append(q)
    if not quizzes:
        q = pick_question(text, user_id=user_id)
        store.save_question(q)
        quizzes = [q]
    return {
        "review_quizzes": quizzes,
        "review_results": [{"__reset__": True}],
        "review_run_id": uuid.uuid4().hex[:10],
        "quiz": {},
        "active_quiz": None,
        "quiz_id": "",
        "attempt_count": 0,
        "hint_level": 1,
        "student_answer": "",
        "student_code": "",
        "grade_result": {},
        "guard_hit": False,
        "guard_reason": "",
        "restrict_code": True,
        "retrieved": [],
        "citations": [],
    }


def _fanout_reviews(state: TAState):
    """Send one review subgraph branch per due question (true parallel Send)."""
    return [
        Send(
            "review_one",
            {
                "rb_quiz": q,
                "rb_user_id": state.get("user_id") or "default",
                "rb_run_id": state.get("review_run_id"),
            },
        )
        for q in (state.get("review_quizzes") or [])
    ]


def review_summary(state: TAState) -> dict:
    """Join: every branch finished; aggregate results into one message."""
    user_id = state.get("user_id") or "default"
    run_id = state.get("review_run_id")
    results = [
        r
        for r in (state.get("review_results") or [])
        if isinstance(r, dict) and r.get("review_run_id") == run_id and r.get("quiz_id")
    ]
    order = {q.get("quiz_id"): i for i, q in enumerate(state.get("review_quizzes") or [])}
    results.sort(key=lambda r: order.get(r.get("quiz_id"), 99))
    recorded = [r for r in results if r.get("recorded", True)]
    skipped = len(results) - len(recorded)
    passed_n = sum(1 for r in recorded if r.get("passed"))
    lines = [f"本轮复习完成：{len(results)} 题，通过 {passed_n} 题。" + (
        f"（其中 {skipped} 题因判分未完成，未计入学习记录）" if skipped else ""
    )]
    for i, r in enumerate(results, 1):
        if r.get("recorded", True):
            tag = "通过" if r.get("passed") else "未通过"
            tail = f"下次复习：{r.get('interval_days', 1)} 天后。"
        else:
            tag = "未完成判分，未计入学习记录"
            tail = ""
        lines.append(
            f"{i}. {r.get('title') or r.get('quiz_id')}（{r.get('quiz_id')}）：{tag}；"
            f"{r.get('content', '')}；{tail}"
        )
    if not results:
        lines.append("没有收到已提交的作答，未写入复习记录。")
    return {
        "messages": [AIMessage(content="\n".join(lines), id=f"review-{uuid.uuid4().hex[:10]}")],
        "learner_profile": store.get_profile(user_id),
        "review_mode": False,
        "review_quizzes": [],
        "review_results": [{"__reset__": True}],
        "review_run_id": "",
        "quiz": {},
        "active_quiz": None,
        "quiz_id": "",
        "student_answer": "",
        "student_code": "",
        "grade_result": {},
        "restrict_code": False,
    }


def hint_policy(state: TAState) -> dict:
    """Single decision point for hint_level. LLM cannot skip levels."""
    level = int(state.get("hint_level", 1) or 1)
    mode = state.get("mode", "normal")
    text = _current_query(state)
    wants_code = bool(re.search(r"(直接给.*代码|给我代码|写出完整|完整代码|告诉我答案|直接给答案|show me the code)", text, re.I))
    attempt = int(state.get("attempt_count", 0) or 0)
    if mode == "assignment":
        return {"hint_level": min(level, 2)}
    if wants_code:
        return {"hint_level": min(level, 2)}
    if attempt >= 3 and state.get("student_code"):
        return {"hint_level": 3}
    if attempt >= 1:
        return {"hint_level": max(2, min(level, 3))}
    return {"hint_level": max(1, min(level, 3))}


def generate(state: TAState) -> dict:
    """LLM generation for explanation, chitchat or quiz prompt.

    For quiz intents the question text comes from the curated bank (no LLM), so
    the interrupt payload is deterministic and test cases cannot drift.
    """
    intent = state.get("intent", "concept_qa")
    if intent == "quiz":
        q = state.get("quiz") or state.get("active_quiz")
        if not q:
            raise ValueError("quiz intent reached generate without a quiz")
        content = (
            f"练习题：{q['title']}\n\n{q['prompt']}\n\n"
            f"难度：{q.get('difficulty')}；时间上限：{q.get('time_limit_ms', 1000)}ms。\n"
            "把你的实现代码作为回复提交。"
        )
        return {"messages": [AIMessage(content=content, id=f"quiz-{q['quiz_id']}-{uuid.uuid4().hex[:8]}")]}

    from app.llm import invoke_text

    level = int(state.get("hint_level", 1) or 1)
    profile = state.get("learner_profile") or {}
    retrieved = state.get("retrieved") or []
    context = "\n\n".join(
        f"[{r['id']}] {r['title']}\n{r['text']}" for r in retrieved
    ) or "（无检索上下文）"
    active_q = state.get("active_quiz") or state.get("quiz") or {}
    quiz_note = ""
    if state.get("restrict_code") and active_q:
        if level >= 3:
            level_note = "当前提示级别为 L3（代码级），可以给出完整代码并逐行讲解。"
        else:
            level_note = (
                f"当前提示级别为 L{level}（{'作业模式封顶 L2' if state.get('mode') == 'assignment' else '尚未到 L3'}），"
                "不得给出可直接运行的完整代码。"
            )
        quiz_note = (
            f"\n当前正在做的题目（{active_q.get('quiz_id')}）：{active_q.get('title')}\n"
            f"{active_q.get('prompt')}\n学生需要提交的是函数实现。{level_note}"
        )
    weak = "、".join(profile.get("weak_topics", [])[:5])
    system = (
        SYSTEM_BASE
        + "\n"
        + (HINT_DIRECTIVE.get(level, HINT_DIRECTIVE[1]) if state.get("restrict_code") else "本轮不限制给出示例代码。")
        + (f"\n学生近期薄弱点：{weak}" if weak else "")
        + quiz_note
        + "\n引用检索片段时使用 [chunk_id] 标注来源。"
    )
    user = f"学生问题：{_current_query(state)}\n\n检索上下文：\n{context}"
    text = invoke_text(system, user, role="generate")
    return {"messages": [AIMessage(content=text, id=f"ans-{uuid.uuid4().hex[:12]}")]}


def code_check_node(state: TAState) -> dict:
    code = extract_code(_current_query(state))
    sub = build_code_check_subgraph().invoke({"code": code, "messages": []})
    msgs = sub.get("messages") or []
    return {"messages": msgs, "citations": []}


def wait_for_answer(state: TAState) -> dict:
    """Pause node; on resume this node re-runs from the top. Must write resume value."""
    payload = {
        "quiz_id": state.get("quiz", {}).get("quiz_id") or state.get("quiz_id"),
        "title": state.get("quiz", {}).get("title"),
        "prompt": state.get("quiz", {}).get("prompt"),
        "starter": state.get("quiz", {}).get("starter", ""),
        "difficulty": state.get("quiz", {}).get("difficulty"),
        "time_limit_ms": state.get("quiz", {}).get("time_limit_ms"),
    }
    answer = interrupt(payload)
    if isinstance(answer, dict) and "answer" in answer:
        answer = answer["answer"]
    answer = str(answer or "")
    return {
        "student_answer": answer,
        "student_code": extract_code(answer),
        "messages": [HumanMessage(content=answer)],
    }


def grade(state: TAState) -> dict:
    q = state.get("quiz") or state.get("active_quiz") or {}
    code = state.get("student_code") or ""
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
    passed = bool(result.get("passed")) and result.get("status") in {"ok", "ok_unsafe_subprocess"}
    result["passed"] = passed
    # Infrastructure failures must not consume an attempt or unlock hints.
    attempt = int(state.get("attempt_count", 0) or 0)
    if not is_infra_failure(result):
        attempt += 1
    return {"grade_result": result, "attempt_count": attempt}


def memory_wr(state: TAState) -> dict:
    q = state.get("quiz") or state.get("active_quiz") or {}
    result = state.get("grade_result") or {}
    passed = bool(result.get("passed")) and result.get("status") in {"ok", "ok_unsafe_subprocess"}
    user_id = state.get("user_id") or "default"
    profile = state.get("learner_profile") or store.get_profile(user_id)
    if is_infra_failure(result):
        # Docker unavailable / grader failure / protocol error: do not pollute
        # attempts, mistakes or the SM-2 schedule.
        reason = result.get("error") or result.get("status") or "未知错误"
        content = (
            f"判分未完成（{reason}）。这是判分环境问题，**本次不计入尝试、错题与复习计划**。\n"
            "你的当前题目仍在，系统会重新等待你的作答；判分环境恢复后直接重新提交代码即可。"
            "如要放弃当前题，请点击顶部「新会话」。"
        )
        return {
            "messages": [AIMessage(content=content, id=f"grade-{uuid.uuid4().hex[:10]}")],
            "learner_profile": profile,
            "active_quiz": state.get("active_quiz"),
            "restrict_code": state.get("restrict_code", False),
        }
    store.record_attempt(
        user_id, q, passed, int(result.get("failed_cases", 0) or 0),
        str(result.get("error") or ""), state.get("student_code") or "",
        topic=q.get("topic") or "general",
    )
    rev = store.schedule_review(user_id, q.get("quiz_id", ""), passed)
    profile = store.get_profile(user_id)
    if passed:
        content = "判分通过 ✅ " + (
            f"（{result.get('total', '')} 个用例全部通过）" if result.get("total") else ""
        )
    else:
        status = result.get("status")
        if status == "timeout":
            content = "判分超时：你的代码可能进入了死循环或复杂度过高。"
        elif status == "rejected":
            content = f"判分前检查未通过：{result.get('error', '')}"
        elif status == "student_error":
            content = f"学生代码执行失败：{result.get('error', '')}"
        elif status == "no_code":
            content = "没有提交可执行代码。"
        else:
            content = "判分未通过 ❌ " + (
                f"失败用例数：{result.get('failed_cases', 0)}；" if result.get("failed_cases") else ""
            ) + (f"错误：{result.get('error')}" if result.get("error") else "请检查边界情况与返回格式。")
    content += f"\n下次复习间隔：{rev['interval_days']} 天。"
    return {
        "messages": [AIMessage(content=content, id=f"grade-{uuid.uuid4().hex[:10]}")],
        "learner_profile": profile,
        "active_quiz": None if passed else state.get("active_quiz"),
        "restrict_code": False if passed else state.get("restrict_code", False),
    }


def build_graph():
    """Build the TA graph. Uses SqliteSaver via build_graph_with_checkpointer if needed."""
    g = StateGraph(TAState)
    g.add_node("router", router)
    g.add_node("quiz_gen", quiz_gen)
    g.add_node("retrieve", retrieve_node)
    g.add_node("hint_policy", hint_policy)
    g.add_node("generate", generate)
    g.add_node("output_guard", output_guard)
    g.add_node("code_check", code_check_node)
    g.add_node("wait_for_answer", wait_for_answer)
    g.add_node("grade", grade)
    g.add_node("memory_wr", memory_wr)
    g.add_node("review_prepare", review_prepare)
    g.add_node("review_one", build_review_subgraph())
    g.add_node("review_summary", review_summary)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", _route_after_router,
        {
            "quiz_gen": "quiz_gen", "code_check": "code_check", "retrieve": "retrieve",
            "generate": "generate", "review_prepare": "review_prepare",
        },
    )
    g.add_edge("code_check", END)
    g.add_edge("quiz_gen", "hint_policy")
    g.add_edge("retrieve", "hint_policy")
    g.add_edge("hint_policy", "generate")
    g.add_edge("generate", "output_guard")
    g.add_conditional_edges("output_guard", _route_after_guard, {"wait_for_answer": "wait_for_answer", END: END})
    g.add_edge("wait_for_answer", "grade")
    g.add_edge("grade", "memory_wr")
    g.add_conditional_edges(
        "memory_wr", _route_after_memory,
        {"wait_for_answer": "wait_for_answer", END: END},
    )
    g.add_conditional_edges("review_prepare", _fanout_reviews, ["review_one"])
    g.add_edge("review_one", "review_summary")
    g.add_edge("review_summary", END)
    return g


_compiled = None
_pg_stack = None


def get_graph():
    """Compiled graph (process-wide). SQLite checkpointer by default.

    SQLite is for a single process.  For multi-worker deployments set
    ``CHECKPOINT_BACKEND=postgres`` + ``POSTGRES_URI`` and install
    ``langgraph-checkpoint-postgres`` / ``psycopg[binary]`` (the memory store
    also needs a shared database; see README multi-process notes).
    """
    global _compiled, _pg_stack
    if _compiled is None:
        settings.ensure_dirs()
        if settings.checkpoint_backend.lower() == "postgres":
            from contextlib import ExitStack

            if not settings.postgres_uri:
                raise RuntimeError("CHECKPOINT_BACKEND=postgres requires POSTGRES_URI")
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "Postgres checkpoint backend requires langgraph-checkpoint-postgres and psycopg[binary]"
                ) from exc
            stack = ExitStack()
            saver = stack.enter_context(PostgresSaver.from_conn_string(settings.postgres_uri))
            try:
                saver.setup()
            except Exception:
                stack.close()
                raise
            _pg_stack = stack
            _compiled = build_graph().compile(checkpointer=saver)
        else:
            import sqlite3

            from langgraph.checkpoint.sqlite import SqliteSaver

            conn = sqlite3.connect(str(settings.checkpoint_path), check_same_thread=False, timeout=15.0)
            conn.execute("PRAGMA busy_timeout=15000")
            saver = SqliteSaver(conn)
            _compiled = build_graph().compile(checkpointer=saver)
    return _compiled


def reset_graph() -> None:
    global _compiled, _pg_stack
    if _pg_stack is not None:
        try:
            _pg_stack.close()
        except Exception:
            pass
        _pg_stack = None
    _compiled = None


def initial_state(user_id: str = "default", mode: str = "normal") -> dict:
    return {
        "messages": [],
        "intent": "",
        "mode": mode,
        "hint_level": 1,
        "quiz_id": "",
        "attempt_count": 0,
        "retrieved": [],
        "citations": [],
        "learner_profile": store.get_profile(user_id),
        "quiz": {},
        "active_quiz": None,
        "restrict_code": mode == "assignment",
        "student_answer": "",
        "student_code": "",
        "guard_hit": False,
        "guard_reason": "",
        "grade_result": {},
        "user_id": user_id,
        "review_mode": False,
        "review_run_id": "",
        "review_quizzes": [],
        "review_results": [],
    }
