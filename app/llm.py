"""LLM wrapper (OpenAI-compatible) with usage accounting and eval-mode temperature lock."""
from __future__ import annotations

import json
import os
import time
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


_usage_log: list[Usage] = []


def usage_log() -> list[Usage]:
    return _usage_log


def clear_usage() -> None:
    _usage_log.clear()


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
    _usage_log.append(
        Usage(
            model=str(model),
            prompt_tokens=int(meta.get("input_tokens", 0) or 0),
            completion_tokens=int(meta.get("output_tokens", 0) or 0),
            latency_ms=elapsed_ms,
            role=role,
        )
    )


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
