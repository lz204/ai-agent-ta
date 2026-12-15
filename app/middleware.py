"""ASGI middleware: server-issued identity cookie + structured request log.

The user id is taken from a server-signed cookie (or signed bearer token) and
never from a client-supplied field.  A missing/invalid identity is replaced by
a fresh server-generated one so that even an unauthenticated caller gets *an*
identity, while access to another identity's thread is denied by the endpoint
ownership check.
"""
from __future__ import annotations

import logging
import time
import uuid
from http.cookies import CookieError, SimpleCookie

from app.config import settings
from app.security import SESSION_COOKIE, SESSION_TTL_SECONDS, issue_session, verify_session

logger = logging.getLogger("ta.http")


class IdentityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        token = None
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        if not token:
            token = headers.get("x-ta-session", "").strip() or None
        if not token:
            raw_cookie = headers.get("cookie", "")
            if raw_cookie:
                try:
                    jar = SimpleCookie()
                    jar.load(raw_cookie)
                    if SESSION_COOKIE in jar:
                        token = jar[SESSION_COOKIE].value
                except CookieError:
                    pass
        user_id = verify_session(token) if token else None
        set_cookie = None
        if not user_id:
            user_id, new_token = issue_session()
            secure = "; Secure" if settings.cookie_secure else ""
            set_cookie = (
                f"{SESSION_COOKIE}={new_token}; HttpOnly; SameSite=Lax; Path=/; "
                f"Max-Age={SESSION_TTL_SECONDS}{secure}"
            )
        request_id = headers.get("x-request-id") or uuid.uuid4().hex[:16]
        state = scope.setdefault("state", {})
        state["user_id"] = user_id
        state["request_id"] = request_id
        started = time.perf_counter()
        status_code = {"code": 0}

        async def send_wrapper(message):
            if message.get("type") == "http.response.start":
                status_code["code"] = message.get("status", 0)
                raw_headers = list(message.get("headers") or [])
                if set_cookie:
                    raw_headers.append((b"set-cookie", set_cookie.encode("latin-1")))
                raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            logger.info(
                "http_request",
                extra={
                    "request_id": request_id,
                    "user_id": user_id,
                    "method": scope.get("method"),
                    "path": scope.get("path"),
                    "status": status_code["code"],
                    "duration_ms": duration_ms,
                },
            )
