"""Maintenance helpers: checkpoint/usage pruning."""
from __future__ import annotations

import sqlite3
from datetime import datetime


def _parse_ts(value) -> float | None:
    if not value:
        return None
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        return datetime.fromisoformat(value).timestamp()
    except Exception:
        return None


def latest_checkpoint_times(conn: sqlite3.Connection) -> dict[str, float]:
    """Return {thread_id: latest checkpoint timestamp (unix)}.

    LangGraph stores the timestamp inside the serialized checkpoint blob, so we
    deserialize with the same serde used by SqliteSaver.
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    old_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        saver = SqliteSaver(conn)
        latest: dict[str, float] = {}
        rows = conn.execute(
            "SELECT thread_id, type, checkpoint FROM checkpoints ORDER BY checkpoint_id"
        ).fetchall()
        for row in rows:
            try:
                cp = saver.serde.loads_typed((row["type"], row["checkpoint"]))
            except Exception:
                continue
            ts = _parse_ts(cp.get("ts"))
            if ts is None:
                continue
            if ts > latest.get(row["thread_id"], 0.0):
                latest[row["thread_id"]] = ts
        return latest
    finally:
        conn.row_factory = old_factory


def prune_checkpoints(conn: sqlite3.Connection, cutoff: float, *, dry_run: bool = False) -> list[str]:
    latest = latest_checkpoint_times(conn)
    stale = sorted(tid for tid, ts in latest.items() if ts < cutoff)
    if not stale:
        return []
    if dry_run:
        return stale
    for tid in stale:
        conn.execute("DELETE FROM writes WHERE thread_id=?", (tid,))
        conn.execute("DELETE FROM checkpoints WHERE thread_id=?", (tid,))
    conn.commit()
    return stale


def purge_old_usage(conn: sqlite3.Connection, cutoff: float, *, dry_run: bool = False) -> int:
    n = conn.execute("SELECT COUNT(*) c FROM token_usage WHERE created_at < ?", (cutoff,)).fetchone()["c"]
    if n and not dry_run:
        conn.execute("DELETE FROM token_usage WHERE created_at < ?", (cutoff,))
        conn.commit()
    return int(n or 0)
