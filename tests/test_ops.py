"""Ops checks: checkpoint pruning, pinned image, readiness helpers."""
from __future__ import annotations

import sqlite3
import time
from typing import TypedDict

from app import config
from app.maintenance import latest_checkpoint_times, prune_checkpoints
from app.rag import encoder as encoder_mod


class _S(TypedDict, total=False):
    x: int


def _tiny_checkpoint_graph(path):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph

    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    g = StateGraph(_S)
    g.add_node("n", lambda s: {"x": 1})
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(checkpointer=saver), conn


def test_checkpoint_prune_removes_old_threads(tmp_path):
    cp = tmp_path / "checkpoints.sqlite"
    graph, conn = _tiny_checkpoint_graph(cp)
    graph.invoke({}, {"configurable": {"thread_id": "old-thread"}})
    graph.invoke({}, {"configurable": {"thread_id": "new-thread"}})
    latest = latest_checkpoint_times(conn)
    assert {"old-thread", "new-thread"} <= set(latest)
    cutoff = max(latest.values()) + 1000  # everything is "old" relative to far future
    dry = prune_checkpoints(conn, cutoff, dry_run=True)
    assert set(dry) >= {"old-thread", "new-thread"}
    removed = prune_checkpoints(conn, cutoff)
    assert {"old-thread", "new-thread"} <= set(removed)
    assert conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM writes").fetchone()[0] == 0
    conn.close()


def test_grade_image_is_pinned_by_digest():
    assert "@sha256:" in config.settings.grade_image


def test_encoder_loaded_flag():
    assert isinstance(encoder_mod.encoder_loaded(), bool)
