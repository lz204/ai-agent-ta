"""output_guard (pure rules) and quiz test-case validation helpers.

The fenced-code parser accepts CommonMark-style fences: 3+ backticks or
tildes, up to 3 leading spaces, optional spaces between the fence and the info
string, CRLF line endings, and a closing fence at least as long as the opening
one.  This closes trivial bypasses such as `~~~python` or CRLF fences.
"""
from __future__ import annotations

import ast
import re

from langchain_core.messages import AIMessage

MAX_BLOCK_STATEMENTS = 3
_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*(.*?)[ \t]*$")
_FENCE_CLOSE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$")


def last_ai_message(messages: list) -> AIMessage | None:
    for m in reversed(messages or []):
        if getattr(m, "type", "") == "ai":
            return m
    return None


def _iter_fenced_blocks(text: str) -> list[tuple[int, int, str, str]]:
    """Return [(start, end, code, info)] spans for closed fenced code blocks."""
    src = text or ""
    lines = src.splitlines(keepends=True)
    blocks: list[tuple[int, int, str, str]] = []
    pos = 0
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip("\r\n")
        m = _FENCE_OPEN.match(line)
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
            ch, length = fence[0], len(fence)
            info = m.group(2).strip()
            start = pos
            code_start = pos + len(raw)
            j = i + 1
            cpos = code_start
            code_parts: list[str] = []
            close_end = None
            while j < len(lines):
                lraw = lines[j]
                lline = lraw.rstrip("\r\n")
                cm = _FENCE_CLOSE.match(lline)
                if cm and cm.group(1)[0] == ch and len(cm.group(1)) >= length:
                    close_end = cpos + len(lraw)
                    break
                code_parts.append(lraw)
                cpos += len(lraw)
                j += 1
            if close_end is not None:
                blocks.append((start, close_end, "".join(code_parts), info))
                pos = close_end
                i = j + 1
                continue
            # Unterminated fence (e.g. output truncated): treat the rest as code
            # so a missing closing fence is not a free way around the guard.
            blocks.append((start, len(src), "".join(code_parts), info))
            break
        pos += len(raw)
        i += 1
    return blocks


def extract_code_blocks(text: str) -> list[str]:
    return [code for _, _, code, _ in _iter_fenced_blocks(text)]


def _statement_count(tree: ast.AST) -> int:
    """Count executable statements recursively (loops, functions, branches...)."""
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt) and not isinstance(node, ast.Module))


def strip_code_blocks(text: str) -> str:
    src = text or ""
    blocks = _iter_fenced_blocks(src)
    if not blocks:
        return src.strip()
    out: list[str] = []
    last = 0
    for start, end, _code, _info in blocks:
        out.append(src[last:start])
        out.append("```\n（代码已省略）\n```\n")
        last = end
    out.append(src[last:])
    return "".join(out).strip()


def has_runnable_code(text: str) -> bool:
    for blk in extract_code_blocks(text):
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
