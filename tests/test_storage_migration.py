"""Old-database migration regression tests.

The pre-user_id token_usage table is the schema shipped before this round:
SCHEMA used to create idx_token_usage_user_created before _migrate() added the
column, so opening a real old data/ta.sqlite crashed with
``no such column: user_id``.  This test builds that old schema and upgrades it.
"""
from __future__ import annotations

import sqlite3
import time

from app import config
from app.memory import store as store_mod

OLD_SCHEMA = """
CREATE TABLE token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT,
    role TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms REAL,
    thread_id TEXT,
    created_at REAL NOT NULL
);
"""


def _old_db(path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO token_usage(model, role, prompt_tokens, completion_tokens, latency_ms, thread_id, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        ("old-model", "generate", 5, 7, 1.0, "old-thread", time.time()),
    )
    conn.commit()
    conn.close()


def test_old_token_usage_table_is_upgraded_before_index(monkeypatch, tmp_path):
    s = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path})
    monkeypatch.setattr(store_mod, "settings", s)
    store_mod.reset_db()  # close any connection cached from a previous test; no DB yet
    _old_db(tmp_path / "ta.sqlite")
    try:
        # First store access runs SCHEMA (now index-free) and then _migrate(),
        # which adds user_id and only afterwards creates the index.
        store_mod.record_usage(
            [{"model": "new-model", "role": "generate", "prompt_tokens": 3,
              "completion_tokens": 4, "latency_ms": 2.0}],
            thread_id="new-thread", user_id="u_migrated",
        )
        assert store_mod.tokens_used_since("u_migrated", time.time() - 3600) == 7
        with sqlite3.connect(tmp_path / "ta.sqlite") as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(token_usage)")}
            assert "user_id" in cols
            idx = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_token_usage_user_created'"
            ).fetchone()
            assert idx is not None
            # The pre-migration row remains readable and has NULL user_id.
            old_user = conn.execute(
                "SELECT user_id FROM token_usage WHERE thread_id='old-thread'"
            ).fetchone()[0]
            assert old_user is None
    finally:
        store_mod.reset_db()
