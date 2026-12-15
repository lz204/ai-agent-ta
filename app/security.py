"""Server-issued, HMAC-signed anonymous session identity.

There is no password/login in this demo.  The server creates a random user id
and signs it into an opaque cookie (or ``Authorization: Bearer <token>`` for
scripted clients).  Clients can no longer choose or override ``user_id``.

Set ``SESSION_SECRET`` in production (multi-worker/restarts) so sessions stay
verifiable.  Without it a random per-process secret is used, which means a
restart/another worker invalidates old cookies (they are simply re-issued as a
new identity).  This is anonymous identity, not a full account system.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time

SESSION_COOKIE = "ta_session"
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(30 * 86400)))
_SECRET = os.getenv("SESSION_SECRET", "") or secrets.token_hex(32)


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def issue_session(now: int | None = None) -> tuple[str, str]:
    """Return (server_generated_user_id, signed_token)."""
    user_id = "u_" + secrets.token_hex(12)
    exp = int(now if now is not None else time.time()) + SESSION_TTL_SECONDS
    payload = _b64e(json.dumps({"uid": user_id, "exp": exp}, separators=(",", ":")).encode("utf-8"))
    sig = _b64e(hmac.new(_SECRET.encode("utf-8"), payload.encode("ascii"), hashlib.sha256).digest())
    return user_id, f"{payload}.{sig}"


def verify_session(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    payload, _, sig = token.rpartition(".")
    expected = _b64e(hmac.new(_SECRET.encode("utf-8"), payload.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(_b64d(payload))
    except Exception:
        return None
    uid = data.get("uid")
    exp = data.get("exp")
    if not isinstance(uid, str) or not uid.startswith("u_") or len(uid) < 8:
        return None
    if not isinstance(exp, int) or exp < time.time():
        return None
    return uid
