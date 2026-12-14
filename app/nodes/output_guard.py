"""output_guard (pure rules) and quiz test-case validation helpers."""
from __future__ import annotations

import ast
import re

from langchain_core.messages import AIMessage

CODE_BLOCK_RE = re.compile(r"```(?:[\w+-]*)[ \t]*\n(.*?)```", re.S)

MAX_BLOCK_STATEMENTS = 3


def last_ai_message(messages: list) -> AIMessage | None:
    for m in reversed(messages or []):
        if getattr(m, "type", "") == "ai":
            return m
    return None


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1) for m in CODE_BLOCK_RE.finditer(text or "")]


def _statement_count(tree: ast.AST) -> int:
    """Count executable statements recursively (loops, functions, branches...)."""
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt) and not isinstance(node, ast.Module))


def strip_code_blocks(text: str) -> str:
    return CODE_BLOCK_RE.sub("```\n（代码已省略）\n```", text or "").strip()


def has_runnable_code(text: str) -> bool:
    blocks = extract_code_blocks(text)
    if not blocks:
        return False
    for blk in blocks:
        try:
            tree = ast.parse(blk)
        except SyntaxError:
            continue
        if _statement_count(tree) >= MAX_BLOCK_STATEMENTS:
            return True
    return False


def guard_answer(text: str, hint_level: int, restrict_code: bool) -> tuple[str, bool, str]:
    """Return (new_text, hit, reason). Deterministic; no LLM."""
    if not restrict_code or hint_level >= 3:
        return text, False, ""
    blocks = extract_code_blocks(text)
    if not blocks:
        return text, False, ""
    for blk in blocks:
        try:
            tree = ast.parse(blk)
        except SyntaxError:
            continue
        if _statement_count(tree) >= MAX_BLOCK_STATEMENTS:
            return (
                strip_code_blocks(text)
                + "\n\n（当前提示级别不允许直接给出完整代码，请先尝试后再继续提问。）",
                True,
                f"L{hint_level} 输出含可执行语句数 >= {MAX_BLOCK_STATEMENTS} 的围栏代码块，已拦截",
            )
    return text, False, ""


def output_guard(state: dict) -> dict:
    """Node: deterministic output filter for the restricted (current-question) path."""
    if state.get("intent") == "quiz":
        return {}
    if not state.get("restrict_code"):
        return {}
    last = last_ai_message(state.get("messages", []))
    if last is None:
        return {}
    text = last.content if isinstance(last.content, str) else str(last.content)
    level = int(state.get("hint_level", 1) or 1)
    new_text, hit, reason = guard_answer(text, level, True)
    if not hit:
        return {}
    return {
        "messages": [AIMessage(content=new_text, id=getattr(last, "id", None))],
        "guard_hit": True,
        "guard_reason": reason,
    }
