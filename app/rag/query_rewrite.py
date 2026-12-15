"""Optional multi-query rewriting: one LLM call -> 3 retrieval variants.

The original query is always kept first; failures fall back to the original
query only, so retrieval never fails because the rewriter is unavailable.
"""
from __future__ import annotations

import re


def _dedupe(queries: list[str], original: str) -> list[str]:
    out = [original]
    seen = {original.strip().lower()}
    for q in queries:
        q = str(q or "").strip()
        if not q or len(q) > 200:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= 4:  # original + 3 variants
            break
    return out


def expand_queries(query: str, n: int = 3) -> list[str]:
    """Return [original, variant...] (at most n variants); fail open."""
    original = str(query or "").strip()
    if not original:
        return []
    try:
        from app.llm import invoke_json

        data = invoke_json(
            "你是检索查询改写器。把学生的问题改写成若干语义等价、更适合检索的短查询："
            "保留专有名词、代码标识符和限定词；不要回答问题。"
            f"只返回 JSON 对象：{{\"queries\": [\"变体1\", ...]}}，不超过 {n} 个变体。",
            f"原问题：{original}\n只返回 JSON，不要解释。",
            role="query_rewrite",
            schema_hint='{"queries": ["...", "..."]}',
        )
        raw = data.get("queries") if isinstance(data, dict) else None
        if isinstance(raw, str):
            raw = re.split(r"[\n；;]+", raw)
        if not isinstance(raw, list):
            return [original]
        variants = [str(x) for x in raw if isinstance(x, (str, int, float))]
        return _dedupe(variants, original)[: n + 1]
    except Exception:
        return [original]
