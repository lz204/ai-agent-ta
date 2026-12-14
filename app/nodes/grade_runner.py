"""Student-code grading in a disposable restricted Docker container.

Security boundary is the container, not AST blacklists.  AST pre-check is only a
fast reject layer.  Without Docker we do NOT silently fall back to subprocess:
grading returns status="unavailable" unless GRADE_ALLOW_SUBPROCESS=1 (marked
insecure, for local demo only).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MAX_OUTPUT_BYTES = 64 * 1024
FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "multiprocessing"}


def precheck_code(code: str) -> list[str]:
    import ast

    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"语法错误：{exc.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    errors.append(f"禁止导入模块：{a.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                errors.append(f"禁止导入模块：{node.module}")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in {"eval", "exec", "compile", "__import__", "open", "input"}:
                errors.append(f"禁止调用：{f.id}()")
    return errors


def _build_runner(code: str, test_cases: list[dict], time_limit_ms: int) -> str:
    """Embed student code + trusted tests in one self-contained script."""
    tests = json.dumps(test_cases, ensure_ascii=False)
    return f'''import json, signal, sys

STUDENT_CODE = {code!r}
TESTS = json.loads({tests!r})

class _Timeout(Exception):
    pass

def _alarm(signum, frame):
    raise _Timeout()

def _arm(seconds):
    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    except Exception:
        pass

def _disarm():
    try:
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception:
        pass

_limit = {time_limit_ms}/1000.0
ns = {{"__name__": "student"}}
_arm(_limit)
try:
    exec(compile(STUDENT_CODE, "<student>", "exec"), ns)
except Exception as exc:
    _disarm()
    print("GRADE_RESULT " + json.dumps({{"passed": False, "failed_cases": len(TESTS), "error": "student code raised: " + repr(exc)}}, ensure_ascii=False))
    sys.exit(0)
finally:
    _disarm()

safe_builtins = {{"__builtins__": {{}}}}
failed = []
for idx, tc in enumerate(TESTS):
    _arm(_limit)
    try:
        value = eval(tc["input"], safe_builtins, ns)
        actual = str(value)
        expected = str(tc["expected"])
        if actual != expected:
            failed.append({{"case": idx, "input": tc["input"], "expected": expected, "actual": actual}})
    except Exception as exc:
        failed.append({{"case": idx, "input": tc.get("input"), "error": repr(exc)}})
    finally:
        _disarm()

result = {{"passed": len(failed) == 0, "failed_cases": len(failed), "failed": failed, "total": len(TESTS)}}
print("GRADE_RESULT " + json.dumps(result, ensure_ascii=False))
'''


def _parse_grade_output(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("GRADE_RESULT "):
            data = json.loads(line[len("GRADE_RESULT "):])
            data.setdefault("status", "ok")
            return data
    return {"passed": False, "failed_cases": 0, "status": "error", "error": "no GRADE_RESULT from runner"}


def _stream_with_limit(cmd: list[str], timeout: float, max_output: int) -> tuple[str, str, int, bool, bool]:
    """Return (stdout, stderr, returncode, output_truncated, timed_out)."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    )
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    state = {"out": 0, "err": 0, "truncated": False, "timed_out": False}

    def reader(pipe, chunks, key):
        try:
            while True:
                ch = pipe.readline(1024)
                if not ch:
                    break
                remaining = max_output - state[key]
                if remaining <= 0:
                    state["truncated"] = True
                    break
                if len(ch) > remaining:
                    chunks.append(ch[:remaining])
                    state[key] += remaining
                    state["truncated"] = True
                    break
                chunks.append(ch)
                state[key] += len(ch)
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t_out = threading.Thread(target=reader, args=(proc.stdout, out_chunks, "out"), daemon=True)
    t_err = threading.Thread(target=reader, args=(proc.stderr, err_chunks, "err"), daemon=True)
    t_out.start()
    t_err.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        state["timed_out"] = True
        proc.kill()
        proc.wait(timeout=5)
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    return "".join(out_chunks), "".join(err_chunks), proc.returncode or 0, state["truncated"], state["timed_out"]


def run_student_code(code: str, test_cases: list[dict], time_limit_ms: int = 1000, image: str | None = None) -> dict:
    """Grade student code. Returns dict with passed/failed_cases/status."""
    if not test_cases:
        return {"passed": False, "failed_cases": 0, "status": "invalid", "error": "quiz has no test_cases"}
    pre = precheck_code(code)
    if pre:
        return {"passed": False, "failed_cases": len(test_cases), "status": "rejected", "error": "; ".join(pre)}
    from app.config import settings

    runner = _build_runner(code, test_cases, time_limit_ms)
    with tempfile.TemporaryDirectory() as tmp:
        run_py = Path(tmp) / "run.py"
        run_py.write_text(runner, encoding="utf-8")
        if shutil.which("docker"):
            cname = f"ta-grade-{os.getpid()}-{int(time.time() * 1000)}"
            cmd = [
                "docker", "run", "--rm", "--name", cname,
                "--network", "none",
                "--read-only",
                "--tmpfs", "/tmp:rw,size=64m",
                "--memory", "256m", "--memory-swap", "256m",
                "--pids-limit", "64", "--cpus", "0.5",
                "--user", "65534:65534",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "-v", f"{tmp}:/work:ro",
                image or settings.grade_image,
                "python", "-I", "-S", "/work/run.py",
            ]
            # Container cold start can take 10-20s on a busy CPU. The student
            # code itself is bounded by the in-container SIGALRM, so the outer
            # timeout only needs to cover image start + in-container limit.
            timeout = max(40.0, time_limit_ms / 1000.0 + 30.0)

            def kill_container():
                try:
                    subprocess.run(["docker", "kill", cname], capture_output=True, timeout=5)
                except Exception:
                    pass

            try:
                stdout, stderr, rc, truncated, timed_out = _stream_with_limit(cmd, timeout=timeout, max_output=MAX_OUTPUT_BYTES * 2)
            except Exception as exc:
                return {"passed": False, "failed_cases": len(test_cases), "status": "error", "error": f"docker failed: {exc}"}
            if truncated:
                kill_container()
                return {"passed": False, "failed_cases": len(test_cases), "status": "output_limit", "error": "输出超过上限，已中止"}
            if timed_out:
                kill_container()
                return {"passed": False, "failed_cases": len(test_cases), "status": "timeout", "error": "执行超时，已中止"}
            result = _parse_grade_output(stdout)
            if result.get("status") == "error" and stderr:
                result["stderr"] = stderr[-1000:]
            return result

        if settings.grade_allow_subprocess:
            cmd = [sys.executable, "-I", str(run_py)]
            stdout, stderr, rc, truncated, timed_out = _stream_with_limit(cmd, timeout=max(2.0, time_limit_ms / 1000.0 + 5), max_output=MAX_OUTPUT_BYTES * 2)
            if timed_out:
                return {"passed": False, "failed_cases": len(test_cases), "status": "timeout", "error": "执行超时（非安全本地演示）"}
            if truncated:
                return {"passed": False, "failed_cases": len(test_cases), "status": "output_limit", "error": "输出超过上限（非安全本地演示）"}
            result = _parse_grade_output(stdout)
            result["status"] = "ok_unsafe_subprocess"
            result["warning"] = "graded via subprocess without container isolation"
            return result

        return {
            "passed": False,
            "failed_cases": len(test_cases),
            "status": "unavailable",
            "error": "Docker 不可用，判分未执行；未执行不判为通过",
        }


def validate_quiz(quiz: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(quiz.get("quiz_id"), str) or not quiz["quiz_id"].startswith("q_"):
        errs.append("quiz_id must start with q_")
    if not quiz.get("title"):
        errs.append("missing title")
    if not quiz.get("prompt"):
        errs.append("missing prompt")
    tcs = quiz.get("test_cases")
    if not isinstance(tcs, list) or not tcs:
        errs.append("test_cases must be a non-empty list")
    else:
        for i, tc in enumerate(tcs):
            if not isinstance(tc, dict) or "input" not in tc or "expected" not in tc:
                errs.append(f"test_case[{i}] must have input/expected")
    try:
        tl = int(quiz.get("time_limit_ms", 1000))
        if not (50 <= tl <= 10000):
            errs.append("time_limit_ms must be 50..10000")
    except Exception:
        errs.append("time_limit_ms must be int")
    return errs
