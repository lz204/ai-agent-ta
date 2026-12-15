"""LLM wrapper (OpenAI-compatible) with usage accounting and eval-mode temperature lock."""
from __future__ import annotations

import json
import os
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from app.config import settings


@dataclass
class Usage:
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    role: str = "default"


MAX_USAGE_LOG = int(os.getenv("USAGE_LOG_MAX", "2000"))
# Bounded process-wide diagnostic log.  Per-request accounting uses
# ``capture_usage`` below so concurrent streams never cross-attribute tokens.
_usage_log: deque[Usage] = deque(maxlen=MAX_USAGE_LOG)
_capture_ctx: ContextVar[list[Usage] | None] = ContextVar("ta_usage_capture", default=None)
_budget_ctx: ContextVar[dict | None] = ContextVar("ta_token_budget", default=None)


class BudgetExceeded(RuntimeError):
    """Raised before an LLM call once the per-user token budget is exhausted."""


def usage_log() -> list[Usage]:
    return list(_usage_log)


def clear_usage() -> None:
    _usage_log.clear()


@contextmanager
def capture_usage():
    """Collect usage records for the current request (propagates to Send nodes)."""
    buf: list[Usage] = []
    token = _capture_ctx.set(buf)
    try:
        yield buf
    finally:
        _capture_ctx.reset(token)


@contextmanager
def token_budget(remaining_tokens: int | None):
    """Attach a remaining-token budget to this request context."""
    state = {"remaining": None if remaining_tokens is None else max(0, int(remaining_tokens))}
    token = _budget_ctx.set(state)
    try:
        yield state
    finally:
        _budget_ctx.reset(token)


def _ensure_budget() -> None:
    state = _budget_ctx.get()
    if state is not None and state["remaining"] is not None and state["remaining"] <= 0:
        raise BudgetExceeded("token budget exhausted for this user")


def resolve_temperature() -> float:
    if os.getenv("EVAL_MODE") == "1" or settings.eval_mode:
        return 0.0
    return settings.temperature


def get_llm(role: str = "default", temperature: float | None = None) -> ChatOpenAI:
    """Return a ChatOpenAI configured for the configured OpenAI-compatible endpoint.

    ``role`` is recorded for cost/usage breakdown only; model routing is a
    per-deployment concern and defaults to MODEL_NAME.
    """
    model = os.getenv(f"MODEL_{role.upper()}", settings.model_name)
    temp = resolve_temperature() if temperature is None else temperature
    if not settings.api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; copy .env.example to .env and fill it")
    return ChatOpenAI(
        model=model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        temperature=temp,
        timeout=60,
        max_retries=2,
    )


def _record(resp, role: str, elapsed_ms: float) -> None:
    meta = getattr(resp, "usage_metadata", None) or {}
    model = getattr(resp, "response_metadata", {}).get("model_name") or settings.model_name
    usage = Usage(
        model=str(model),
        prompt_tokens=int(meta.get("input_tokens", 0) or 0),
        completion_tokens=int(meta.get("output_tokens", 0) or 0),
        latency_ms=elapsed_ms,
        role=role,
    )
    _usage_log.append(usage)
    buf = _capture_ctx.get()
    if buf is not None:
        buf.append(usage)
    state = _budget_ctx.get()
    if state is not None and state["remaining"] is not None:
        state["remaining"] -= usage.prompt_tokens + usage.completion_tokens


def invoke_json(
    system: str,
    user: str,
    role: str = "default",
    schema_hint: str = "",
    retries: int = 1,
) -> dict:
    """Call the LLM, require a JSON object, validate it parses; one retry with feedback."""
    llm = get_llm(role=role)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    if schema_hint:
        messages[0]["content"] += "\n\n输出必须是 JSON，格式：\n" + schema_hint
    last_err = None
    for attempt in range(retries + 1):
        _ensure_budget()
        t0 = time.perf_counter()
        msg = llm.invoke(messages)
        _record(msg, role, (time.perf_counter() - t0) * 1000)
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        try:
            data = extract_json(text)
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object")
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                messages.append({"role": "assistant", "content": text[:2000]})
                messages.append(
                    {
                        "role": "user",
                        "content": f"上一次输出无法解析为 JSON 对象：{exc}。请只输出一个合法 JSON 对象，不要解释。",
                    }
                )
    raise ValueError(f"LLM did not return valid JSON: {last_err}")


def invoke_text(system: str, user: str, role: str = "default", model: str | None = None) -> str:
    llm = get_llm(role=role)
    _ensure_budget()
    t0 = time.perf_counter()
    msg = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": user}])
    _record(msg, role, (time.perf_counter() - t0) * 1000)
    return msg.content if isinstance(msg.content, str) else str(msg.content)


def extract_json(text: str) -> dict:
    """Parse a JSON object out of text, tolerating ```json fences and leading prose."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def response_model_name(resp: BaseMessage) -> str:
    return str(getattr(resp, "response_metadata", {}).get("model_name") or settings.model_name)
