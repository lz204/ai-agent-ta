"""Shared test safety net.

Unit tests must be deterministic and must not launch real grading containers.
Tests that need a grader verdict should mock ``run_student_code`` (or use
``_grade_process(..., unsafe_subprocess=True)`` for the local harness).
"""
from __future__ import annotations

import shutil

import pytest


@pytest.fixture(autouse=True)
def _no_real_docker(monkeypatch):
    import app.nodes.grade_runner as gr

    real_which = shutil.which

    def fake_which(name, *args, **kwargs):
        if name == "docker":
            return None
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(gr.shutil, "which", fake_which)
