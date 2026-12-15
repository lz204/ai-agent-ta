"""SQLite-backed learner profile, question bank, mistakes and SM-2 review queue."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS learner_profile (
    user_id TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    quiz_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    topic TEXT NOT NULL,
    difficulty INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    starter TEXT,
    test_cases_json TEXT NOT NULL,
    time_limit_ms INTEGER NOT NULL,
    is_assignment INTEGER NOT NULL DEFAULT 0,
    source_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS questions_archive (
    quiz_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    topic TEXT NOT NULL,
    difficulty INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    starter TEXT,
    test_cases_json TEXT NOT NULL,
    time_limit_ms INTEGER NOT NULL,
    is_assignment INTEGER NOT NULL DEFAULT 0,
    source_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    quiz_id TEXT NOT NULL,
    quiz_title TEXT,
    passed INTEGER NOT NULL,
    failed_cases INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    code TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    user_id TEXT NOT NULL,
    quiz_id TEXT NOT NULL,
    due_at REAL NOT NULL,
    interval_days REAL NOT NULL DEFAULT 1,
    ease REAL NOT NULL DEFAULT 2.5,
    repetitions INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    last_reviewed_at REAL,
    PRIMARY KEY (user_id, quiz_id)
);
CREATE TABLE IF NOT EXISTS mistakes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    quiz_id TEXT NOT NULL,
    error TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT,
    role TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms REAL,
    thread_id TEXT,
    user_id TEXT,
    created_at REAL NOT NULL
);
"""


_local = threading.local()
_open_lock = threading.Lock()
_schema_lock = threading.Lock()
_open_conns: "set[sqlite3.Connection]" = set()


def _conn() -> sqlite3.Connection:
    settings.ensure_dirs()
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(str(settings.db_path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        # Schema/index creation must be serialized: several threads can open
        # the same old DB at once, and CREATE INDEX on a column that only
        # _migrate() adds would fail on the old schema.
        with _schema_lock:
            conn.executescript(SCHEMA)
            _migrate(conn)
        _local.conn = conn
        with _open_lock:
            _open_conns.add(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive migrations for databases created before a schema change.

    The secondary index on token_usage(user_id, created_at) is created *here*,
    after the column exists.  Keeping it out of SCHEMA avoids the old-DB
    failure ``no such column: user_id`` (SCHEMA runs before this function).
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(token_usage)")}
    if "user_id" not in cols:
        conn.execute("ALTER TABLE token_usage ADD COLUMN user_id TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_token_usage_user_created ON token_usage(user_id, created_at)")
    conn.commit()


@contextmanager
def db():
    conn = _conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def reset_db() -> None:
    # Parallel Send branches open per-thread connections; close every one of
    # them so the SQLite file can be removed/replaced (important on Windows).
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
        _local.conn = None
    with _open_lock:
        for c in list(_open_conns):
            try:
                c.close()
            except Exception:
                pass
        _open_conns.clear()
    if settings.db_path.exists():
        try:
            settings.db_path.unlink()
        except PermissionError:
            pass


def default_profile() -> dict:
    return {
        "user_id": "default",
        "weak_topics": [],
        "strong_topics": [],
        "mastered_topics": [],
        "error_patterns": [],
        "questions_seen": 0,
        "questions_passed": 0,
        "updated_at": time.time(),
    }


def get_profile(user_id: str = "default") -> dict:
    with db() as conn:
        row = conn.execute("SELECT profile_json FROM learner_profile WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        return default_profile() | {"user_id": user_id}
    data = json.loads(row["profile_json"])
    data.setdefault("user_id", user_id)
    return data


def save_profile(profile: dict) -> None:
    user_id = profile.get("user_id", "default")
    profile["updated_at"] = time.time()
    with db() as conn:
        conn.execute(
            "INSERT INTO learner_profile(user_id, profile_json, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(user_id) DO UPDATE SET profile_json=excluded.profile_json, updated_at=excluded.updated_at",
            (user_id, json.dumps(profile, ensure_ascii=False), profile["updated_at"]),
        )


def record_attempt(
    user_id: str,
    quiz: dict,
    passed: bool,
    failed_cases: int,
    error: str,
    code: str,
    topic: str = "",
) -> None:
    """Persist an attempt and update profile weak/strong topics."""
    now = time.time()
    profile = get_profile(user_id)
    profile["questions_seen"] = int(profile.get("questions_seen", 0)) + 1
    if passed:
        profile["questions_passed"] = int(profile.get("questions_passed", 0)) + 1
    topic = topic or quiz.get("topic") or "general"
    weak = list(profile.get("weak_topics", []))
    strong = list(profile.get("strong_topics", []))
    if passed:
        if topic in weak:
            weak.remove(topic)
        if topic not in strong:
            strong.append(topic)
        if int(profile.get("questions_passed", 0)) >= 3 and topic not in profile.get("mastered_topics", []):
            profile.setdefault("mastered_topics", []).append(topic)
    else:
        if topic not in weak:
            weak.append(topic)
        if topic in strong:
            strong.remove(topic)
        profile.setdefault("error_patterns", [])
        if error and error not in profile["error_patterns"]:
            profile["error_patterns"].append(error[:200])
            profile["error_patterns"] = profile["error_patterns"][-20:]
    profile["weak_topics"] = weak
    profile["strong_topics"] = strong
    save_profile(profile)
    with db() as conn:
        conn.execute(
            "INSERT INTO attempts(user_id, quiz_id, quiz_title, passed, failed_cases, error, code, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (user_id, quiz.get("quiz_id", ""), quiz.get("title", ""), int(passed), failed_cases, error, code, now),
        )
        if not passed:
            conn.execute(
                "INSERT INTO mistakes(user_id, quiz_id, error, created_at) VALUES (?,?,?,?)",
                (user_id, quiz.get("quiz_id", ""), error, now),
            )


def get_review(user_id: str, quiz_id: str) -> dict | None:
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM reviews WHERE user_id=? AND quiz_id=?", (user_id, quiz_id)
        ).fetchone()
    return dict(row) if row else None


def schedule_review(user_id: str, quiz_id: str, passed: bool, quality: int | None = None) -> dict:
    """Simplified SM-2: quality 0-5; pass defaults to 4, fail to 1."""
    q = quality if quality is not None else (4 if passed else 1)
    q = max(0, min(5, q))
    rec = get_review(user_id, quiz_id)
    now = time.time()
    if rec is None:
        ease = 2.5
        reps = 0
        lapses = 0
        interval = 1.0
    else:
        ease = float(rec["ease"])
        reps = int(rec["repetitions"])
        lapses = int(rec["lapses"])
        interval = float(rec["interval_days"])
    if q < 3:
        reps = 0
        lapses += 1
        interval = 1.0
    else:
        reps += 1
        if reps == 1:
            interval = 1.0
        elif reps == 2:
            interval = 3.0
        else:
            interval = round(interval * ease, 2)
    ease = max(1.3, ease + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
    due = now + interval * 86400
    with db() as conn:
        conn.execute(
            "INSERT INTO reviews(user_id, quiz_id, due_at, interval_days, ease, repetitions, lapses, last_reviewed_at) "
            "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(user_id, quiz_id) DO UPDATE SET "
            "due_at=excluded.due_at, interval_days=excluded.interval_days, ease=excluded.ease, "
            "repetitions=excluded.repetitions, lapses=excluded.lapses, last_reviewed_at=excluded.last_reviewed_at",
            (user_id, quiz_id, due, interval, ease, reps, lapses, now),
        )
    return {"due_at": due, "interval_days": interval, "ease": ease, "repetitions": reps, "lapses": lapses}


def due_reviews(user_id: str = "default", now: float | None = None, limit: int = 3) -> list[str]:
    now = now or time.time()
    with db() as conn:
        rows = conn.execute(
            "SELECT quiz_id FROM reviews WHERE user_id=? AND due_at<=? ORDER BY due_at ASC LIMIT ?",
            (user_id, now, limit),
        ).fetchall()
    return [r["quiz_id"] for r in rows]


def save_question(q: dict) -> None:
    now = time.time()
    with db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO questions(quiz_id, title, topic, difficulty, prompt, starter, test_cases_json, "
            "time_limit_ms, is_assignment, source_chunk_ids_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                q["quiz_id"], q.get("title", ""), q.get("topic", "general"), int(q.get("difficulty", 2)),
                q.get("prompt", ""), q.get("starter", ""), json.dumps(q.get("test_cases", []), ensure_ascii=False),
                int(q.get("time_limit_ms", 1000)), int(bool(q.get("is_assignment", False))),
                json.dumps(q.get("source_chunk_ids", []), ensure_ascii=False), now,
            ),
        )


def get_question(quiz_id: str) -> dict | None:
    with db() as conn:
        row = conn.execute("SELECT * FROM questions WHERE quiz_id=?", (quiz_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["test_cases"] = json.loads(d.pop("test_cases_json"))
    d["source_chunk_ids"] = json.loads(d.pop("source_chunk_ids_json"))
    d["is_assignment"] = bool(d["is_assignment"])
    return d


def record_usage(rows: list[dict], thread_id: str = "", user_id: str = "") -> None:
    now = time.time()
    with db() as conn:
        conn.executemany(
            "INSERT INTO token_usage(model, role, prompt_tokens, completion_tokens, latency_ms, thread_id, user_id, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [
                (
                    r.get("model", ""), r.get("role", ""), int(r.get("prompt_tokens", 0)),
                    int(r.get("completion_tokens", 0)), float(r.get("latency_ms", 0.0)),
                    thread_id, user_id, now,
                )
                for r in rows
            ],
        )


def tokens_used_since(user_id: str, since: float) -> int:
    """Total prompt+completion tokens for one user since a unix timestamp."""
    with db() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens),0) + COALESCE(SUM(completion_tokens),0) AS t "
            "FROM token_usage WHERE user_id=? AND created_at>=?",
            (user_id, since),
        ).fetchone()
    return int(row["t"] or 0)


def usage_summary(thread_id: str | None = None) -> dict:
    with db() as conn:
        if thread_id:
            row = conn.execute(
                "SELECT COUNT(*) n, SUM(prompt_tokens) p, SUM(completion_tokens) c FROM token_usage WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) n, SUM(prompt_tokens) p, SUM(completion_tokens) c FROM token_usage"
            ).fetchone()
    return {"calls": row["n"] or 0, "prompt_tokens": row["p"] or 0, "completion_tokens": row["c"] or 0}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
