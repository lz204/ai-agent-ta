"""Reverse-engineer/verify the 4 defects in the legacy project (regression documentation)."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT.parent / "7.Python助教机器人_项目源码" / "Agent-Based-Python-TA" / "基于Agent的Python助教机器人"


def test_legacy_defects_are_real():
    """The design doc lists 4 defects; assert the legacy source still shows them.

    Skipped automatically if the legacy tree was removed from the workspace.
    """
    main = LEGACY / "main.py"
    if not main.exists():
        pytest.skip("legacy source tree is not present in this workspace")
    src = main.read_text(encoding="utf-8")
    assert "initialize_agent" in src and "AgentType.OPENAI_FUNCTIONS" in src
    assert "conversation_history = ChatMessageHistory()" in src
    assert "eval(expression)" in src
    assert "retriever.invoke(query)" in src and 'rag_chain.invoke({' in src
    kb = (LEGACY / "build_knowledge_base.py").read_text(encoding="utf-8")
    assert "chunk_size=150" in kb and 'separators=["\\n"]' in kb
    assert 'search_kwargs={"k": 1}' in src
