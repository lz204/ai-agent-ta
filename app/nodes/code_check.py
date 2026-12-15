"""Static code-check subgraph: syntax via AST + deterministic lint rules + LLM advice.

The subgraph is reusable on its own and mounted in the parent graph as the
``code_check`` node.
"""
from __future__ import annotations

import ast
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class CodeCheckState(TypedDict, total=False):
    code: str
    messages: Annotated[list, add_messages]
    syntax_ok: bool
    issues: list[dict]
    advice: str


def extract_code(text: str) -> str:
    from app.nodes.output_guard import extract_code_blocks

    blocks = extract_code_blocks(text)
    if blocks:
        return blocks[0]
    return text


def syntax_check(state: CodeCheckState) -> dict:
    code = state.get("code", "")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        issue = {
            "line": exc.lineno,
            "column": exc.offset,
            "rule": "syntax",
            "message": f"语法错误：{exc.msg}",
            "hint": (exc.text or "").rstrip(),
        }
        return {"syntax_ok": False, "issues": [issue]}
    return {"syntax_ok": True, "issues": [], "code": ast.unparse(tree) if False else code}


def lint_rules(state: CodeCheckState) -> dict:
    """Deterministic checks that don't need to execute the code."""
    issues = list(state.get("issues") or [])
    if not state.get("syntax_ok"):
        return {"issues": issues}
    try:
        tree = ast.parse(state.get("code", ""))
    except SyntaxError:
        return {"issues": issues}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in {"eval", "exec", "compile", "__import__"}:
                issues.append({
                    "line": getattr(node, "lineno", 0),
                    "rule": "dangerous-call",
                    "message": f"调用了 {name}()：在不信任的输入上执行任意代码风险高",
                })
            if isinstance(func, ast.Attribute) and func.attr == "system" and getattr(func.value, "id", "") == "os":
                issues.append({
                    "line": getattr(node, "lineno", 0),
                    "rule": "os-system",
                    "message": "调用 os.system() 容易受命令注入影响",
                })
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append({
                "line": getattr(node, "lineno", 0),
                "rule": "bare-except",
                "message": "裸 except 会吞掉 KeyboardInterrupt/SystemExit，建议指明异常类型",
            })
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append({
                        "line": getattr(node, "lineno", 0),
                        "rule": "mutable-default",
                        "message": "可变默认参数会在多次调用间共享，建议用 None 并在函数体内初始化",
                    })
    return {"issues": issues}


def advise(state: CodeCheckState) -> dict:
    """Turn deterministic findings into a natural-language reply (no new facts invented)."""
    issues = state.get("issues") or []
    code = state.get("code", "")
    if state.get("syntax_ok") and not issues:
        content = "语法检查通过，没有发现明显的静态问题。可以继续检查逻辑或用小样例运行验证。"
    else:
        lines = ["检查结果："]
        for it in issues:
            loc = f"第 {it.get('line')} 行" if it.get("line") else "代码"
            lines.append(f"- {loc}：{it.get('message')}")
        if not state.get("syntax_ok"):
            lines.append("先修复语法错误，再重新提交代码。")
        content = "\n".join(lines)
    return {"messages": [AIMessage(content=content)]}


def build_code_check_subgraph():
    g = StateGraph(CodeCheckState)
    g.add_node("syntax", syntax_check)
    g.add_node("lint", lint_rules)
    g.add_node("advise", advise)
    g.add_edge(START, "syntax")
    g.add_edge("syntax", "lint")
    g.add_edge("lint", "advise")
    g.add_edge("advise", END)
    return g.compile()
