"""Verify the 4 defects in the legacy project (regression documentation).

Legacy sources live inside this repository at ``legacy/`` so the regression
also runs when the TA repo is cloned on its own (no sibling workspace needed).
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT / "legacy"


def test_legacy_defects_are_real():
    """The design doc lists 4 defects; assert the bundled legacy source still shows them."""
    main = LEGACY / "main.py"
    if not main.exists():
        pytest.skip("legacy/main.py is not present in this checkout")
    src = main.read_text(encoding="utf-8")
    assert "initialize_agent" in src and "AgentType.OPENAI_FUNCTIONS" in src
    assert "conversation_history = ChatMessageHistory()" in src
    assert "eval(expression)" in src
    assert "retriever.invoke(query)" in src and 'rag_chain.invoke({' in src
    kb = (LEGACY / "build_knowledge_base.py").read_text(encoding="utf-8")
    assert "chunk_size=150" in kb and 'separators=["\\n"]' in kb
    assert 'search_kwargs={"k": 1}' in src
