"""In-process admission control: per-user rate limit, concurrency quota and
per-session exclusivity.

SQLite-backed checkpoint/user data is single-process in this project, so these
limits are intentionally in-memory.  For multi-worker deployments move them to
a shared store (Redis) together with the Postgres checkpointer.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class LimitError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class SessionLease:
    """Idempotent release token for a per-thread lock + per-user concurrency slot."""

    def __init__(self, limiter: "RuntimeLimiter", user_id: str, thread_id: str, lock: threading.Lock, slot: bool):
        self._limiter = limiter
        self.user_id = user_id
        self.thread_id = thread_id
        self._lock = lock
        self._slot = slot
        self._released = False
        self._guard = threading.Lock()

    def release(self) -> None:
        with self._guard:
            if self._released:
                return
            self._released = True
        if self._lock is not None:
            self._limiter.release_thread(self.thread_id, self._lock)
        if self._slot:
            self._limiter.release_stream(self.user_id)


class RuntimeLimiter:
    def __init__(self):
        self._guard = threading.Lock()
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._active: dict[str, int] = defaultdict(int)
        self._locks: dict[str, threading.Lock] = {}

    def reset(self) -> None:
        with self._guard:
            self._requests.clear()
            self._active.clear()
            self._locks.clear()

    # ---- rate limit -----------------------------------------------------
    def check_rate(self, user_id: str, limit: int, window: float = 60.0) -> None:
        if limit <= 0:
            return
        now = time.monotonic()
        with self._guard:
            q = self._requests[user_id]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                raise LimitError(429, f"rate limit exceeded ({limit} requests/{int(window)}s)")
            q.append(now)

    # ---- concurrency quota ---------------------------------------------
    def acquire_stream(self, user_id: str, limit: int) -> None:
        if limit <= 0:
            return
        with self._guard:
            if self._active[user_id] >= limit:
                raise LimitError(429, f"too many concurrent streams for this user (limit {limit})")
            self._active[user_id] += 1

    def release_stream(self, user_id: str) -> None:
        with self._guard:
            self._active[user_id] = max(0, self._active.get(user_id, 0) - 1)

    def active_count(self, user_id: str) -> int:
        with self._guard:
            return self._active.get(user_id, 0)

    # ---- per-session exclusivity ---------------------------------------
    def _thread_lock(self, thread_id: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[thread_id] = lock
            return lock

    def acquire_thread(self, thread_id: str) -> threading.Lock:
        lock = self._thread_lock(thread_id)
        if not lock.acquire(blocking=False):
            raise LimitError(409, "this session already has an active request")
        return lock

    def release_thread(self, thread_id: str, lock: threading.Lock | None = None) -> None:
        lock = lock or self._locks.get(thread_id)
        if lock is not None:
            try:
                lock.release()
            except RuntimeError:
                pass

    def begin_request(self, user_id: str, thread_id: str, *, rate_limit: int, concurrency: int) -> SessionLease:
        self.check_rate(user_id, rate_limit)
        self.acquire_stream(user_id, concurrency)
        try:
            lock = self.acquire_thread(thread_id)
        except Exception:
            self.release_stream(user_id)
            raise
        return SessionLease(self, user_id, thread_id, lock, slot=True)


limiter = RuntimeLimiter()
