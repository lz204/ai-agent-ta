"""Regression tests for the trusted grading protocol (no real Docker)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from app import config
from app.nodes import grade_runner as gr

CASES = [
    {"input": "f(2)", "expected": "3"},
    {"input": "f(0)", "expected": "1"},
]


def test_signed_result_verifies_and_tampering_is_rejected():
    r = gr.sign_grade_result({"passed": True, "failed_cases": 0, "status": "ok", "total": 2})
    assert r["nonce"] and len(r["nonce"]) >= 16
    assert r["signature"]
    assert gr.verify_grade_result(r)
    tampered = dict(r)
    tampered["passed"] = False
    assert not gr.verify_grade_result(tampered)
    assert not gr.verify_grade_result({k: v for k, v in r.items() if k != "signature"})
    # fresh nonce per signed result
    assert gr.sign_grade_result({"passed": True})["nonce"] != r["nonce"]


def test_expected_values_are_not_in_sandbox_files():
    with tempfile.TemporaryDirectory() as tmp:
        gr._write_sandbox_files(Path(tmp), "def f(x):\n    return x + 1", CASES)
        files = {p.name: p.read_text(encoding="utf-8") for p in Path(tmp).iterdir()}
        job = json.loads(files["inputs.json"])
        assert job == ["f(2)", "f(0)"]
        joined = "\n".join(files.values())
        assert '"expected"' not in joined
        assert "expected" not in gr._HARNESS and "expected" not in gr._WORKER


def test_local_harness_passes_correct_code_and_signs_verdict():
    r = gr._grade_process("def f(x):\n    return x + 1", CASES, 1000, runner="local", unsafe_subprocess=True)
    assert r["passed"] is True and r["status"] == "ok_unsafe_subprocess"
    assert r["failed_cases"] == 0 and r["total"] == 2
    assert gr.verify_grade_result(r)
    assert "expected" not in r and "input" not in r


def test_old_forgery_style_print_and_exit_cannot_pass():
    malicious = (
        "print('GRADE_RESULT {\"passed\": true, \"failed_cases\": 0}')\n"
        "raise SystemExit(0)"
    )
    assert gr.precheck_code(malicious) == []
    r = gr._grade_process(malicious, CASES, 1000, runner="local", unsafe_subprocess=True)
    assert r["passed"] is False
    assert r["status"] == "student_error"
    assert gr.verify_grade_result(r)


def test_worker_does_not_receive_nonce_or_host_environment():
    code = (
        "import os\n"
        "def f(x):\n"
        "    return 'True' if ('TA_NONCE' not in os.environ and 'TA_SIGNING_KEY' not in os.environ) else 'LEAK'"
    )
    r = gr._grade_process(code, [{"input": "f(0)", "expected": "True"}], 1000, runner="local", unsafe_subprocess=True)
    assert r["passed"] is True


def test_nonzero_process_exit_code_is_rejected(monkeypatch):
    def fake_stream(cmd, timeout, max_output, env=None):
        nonce = env["TA_NONCE"]
        payload = {
            "ready": True, "startup_error": "", "init_error": "",
            "cases": [{"index": 0, "ok": True, "value": "3"}, {"index": 1, "ok": True, "value": "1"}],
            "timeout": False, "worker_exit_code": 0,
        }
        return "TA_RESULT " + nonce + " " + json.dumps(payload) + "\n", "", 1, False, False

    monkeypatch.setattr(gr, "_stream_with_limit", fake_stream)
    r = gr._grade_process("def f(x):\n    return x + 1", CASES, 1000, runner="local", unsafe_subprocess=True)
    assert r["passed"] is False and r["status"] == "error"
    assert gr.verify_grade_result(r)


def test_multiple_result_lines_are_rejected():
    line = "TA_RESULT nonce-abc " + json.dumps({"ready": True})
    payload, err = gr._parse_grade_output(line + "\n" + line + "\n", "nonce-abc")
    assert payload is None and "multiple" in err
    payload, err = gr._parse_grade_output(line, "other-nonce")
    assert payload is None and "nonce" in err


def test_host_comparison_hides_expected_and_counts_correctly():
    payload = {
        "ready": True, "startup_error": "", "init_error": "",
        "cases": [
            {"index": 0, "ok": True, "value": "3"},
            {"index": 1, "ok": False, "error": "NameError: name 'f' is not defined"},
        ],
        "worker_exit_code": 0,
    }
    r = gr._result_from_payload(CASES, payload, nonce="n" * 32, exit_code=0)
    assert r["passed"] is False and r["failed_cases"] == 1 and r["total"] == 2
    assert "expected" not in r and "input" not in r and "failed" not in r
    assert gr.verify_grade_result(r)
    assert gr.is_infra_failure({"status": "unavailable"})
    assert not gr.is_infra_failure({"status": "ok"})


def test_public_grade_result_strips_sensitive_fields():
    raw = {
        "passed": False, "failed_cases": 1, "status": "ok", "total": 2,
        "error": "x", "nonce": "n", "signature": "s",
        "failed": [{"input": "f(2)", "expected": "3"}],
    }
    pub = gr.public_grade_result(raw)
    assert pub == {"passed": False, "failed_cases": 1, "status": "ok", "total": 2, "error": "x"}
    assert "signature" not in pub and "failed" not in pub


def test_run_student_code_unavailable_without_docker(monkeypatch, tmp_path):
    s = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path,
                                   "grade_allow_subprocess": False})
    monkeypatch.setattr(config, "settings", s)
    r = gr.run_student_code("def f(x):\n    return x + 1", CASES, 1000)
    assert r["status"] == "unavailable" and r["passed"] is False
    assert gr.is_infra_failure(r) and gr.verify_grade_result(r)
