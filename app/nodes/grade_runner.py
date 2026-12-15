"""Student-code grading: isolated worker + host-side comparison + signed verdict.

Threat model / design
---------------------
* **Student code never sees expected values.**  Only the test *inputs* are
  written into the disposable container (``/work/inputs.json``).  The trusted
  Python runner inside the container executes the student code in a *separate
  worker process* and returns the raw observed values; the comparison with
  ``expected`` happens on the host, where the quiz bank lives.
* **Student code cannot forge the verdict.**  The container only reports raw
  values, never ``passed``.  The signed verdict is produced by the host after
  comparing values.  The worker's stdout/stderr are discarded; the protocol
  runs over separate file descriptors.
* **The container is the security boundary.**  The container has no network,
  a read-only root FS, a small tmpfs, pids/memory/CPU limits and only
  SETUID/SETGID capabilities.  The trusted harness (root) drops to uid 65534
  for the student worker, so the worker cannot read the harness environment or
  write to its stdout.  AST pre-check is only a fast reject layer, never a
  security boundary.
* **Result integrity**: each result carries a random per-job nonce and an
  HMAC-SHA256 signature; the container exit code and worker exit code are
  validated.  Without Docker we do NOT silently fall back to subprocess:
  grading returns ``status="unavailable"`` unless ``GRADE_ALLOW_SUBPROCESS=1``
  (explicitly insecure local demo only; the same harness/worker protocol is
  used, but process isolation is weaker).
* **Infrastructure failures vs student failures**: Docker missing, grader
  process errors, outer timeouts and malformed protocol output are
  infrastructure failures (``INFRA_STATUSES``); callers must not write
  attempts/reviews for those.  Wrong answers, syntax/pre-check rejects and
  per-case timeouts of the student worker are student failures.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MAX_OUTPUT_BYTES = 64 * 1024
FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "multiprocessing"}

#: Statuses caused by the grading infrastructure, not by the student's code.
#: Callers must NOT record an attempt / update SM-2 for these.
INFRA_STATUSES = frozenset({"invalid", "unavailable", "error", "infra_timeout", "output_limit", "protocol_error"})
#: Statuses where the code was actually executed and graded.
PASS_STATUSES = frozenset({"ok", "ok_unsafe_subprocess"})

# Process-wide fallback key.  Set GRADE_SIGNING_KEY in production so results
# stay verifiable across workers/restarts.
_GRADE_KEY = (
    os.getenv("GRADE_SIGNING_KEY", "").encode("utf-8")
    or secrets.token_bytes(32)
)


def _canonical(result: dict) -> bytes:
    data = {k: v for k, v in result.items() if k != "signature"}
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _signature(result: dict) -> str:
    return hmac.new(_GRADE_KEY, _canonical(result), hashlib.sha256).hexdigest()


def sign_grade_result(result: dict, nonce: str | None = None) -> dict:
    """Return a copy with a fresh random nonce (unless given) and HMAC signature."""
    signed = {k: v for k, v in result.items() if k != "signature"}
    signed["nonce"] = nonce or secrets.token_hex(16)
    signed["signature"] = _signature(signed)
    return signed


def verify_grade_result(result: dict | None) -> bool:
    if not isinstance(result, dict):
        return False
    nonce = result.get("nonce")
    sig = result.get("signature")
    if not isinstance(nonce, str) or len(nonce) < 16 or not isinstance(sig, str):
        return False
    expected = _signature(result)
    return hmac.compare_digest(sig, expected)


def is_infra_failure(result: dict | None) -> bool:
    """True when grading did not produce a trustworthy student verdict."""
    return str((result or {}).get("status") or "") in INFRA_STATUSES


def is_grade_pass(result: dict | None) -> bool:
    r = result or {}
    return bool(r.get("passed")) and str(r.get("status")) in PASS_STATUSES and verify_grade_result(r)


def public_grade_result(result: dict | None) -> dict:
    """Safe projection for SSE / HTTP responses (no inputs, expected, or signature)."""
    r = result or {}
    return {
        k: r.get(k)
        for k in ("passed", "failed_cases", "status", "total", "error", "warning")
        if k in r
    }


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


# ---------------------------------------------------------------------------
# Trusted scripts placed in the grading sandbox
# ---------------------------------------------------------------------------

# The harness runs trusted Python as the container's initial process.  It
# spawns the worker with dropped privileges, sends it *inputs only* over a
# dedicated pipe, enforces per-case timeouts and emits one raw-results line.
_HARNESS = r'''import json, os, sys, queue, threading, time, subprocess

def main():
    inputs_path, student_path, worker_path = sys.argv[1], sys.argv[2], sys.argv[3]
    nonce = os.environ.get("TA_NONCE", "")
    with open(inputs_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    child_env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in ("SYSTEMROOT", "TEMP", "TMP"):
        if k in os.environ:
            child_env[k] = os.environ[k]
    drop = None
    if hasattr(os, "geteuid") and os.geteuid() == 0 and os.environ.get("TA_DROP_WORKER", "1") == "1":
        def drop():
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", worker_path, student_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=child_env, preexec_fn=drop,
        )
    except Exception as exc:
        print("TA_RESULT %s %s" % (nonce, json.dumps({"startup_error": "worker spawn failed: %r" % (exc,)})), flush=True)
        sys.exit(1)

    lines = queue.Queue()

    def _reader():
        try:
            for line in proc.stdout:
                lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    def next_line(timeout):
        try:
            return lines.get(timeout=max(0.05, timeout))
        except queue.Empty:
            return "\x00TIMEOUT"

    payload = {
        "ready": False,
        "startup_error": "",
        "init_error": "",
        "cases": [],
        "timeout": False,
        "worker_exit_code": None,
    }
    line = next_line(15.0)
    if line == "\x00TIMEOUT":
        payload["startup_error"] = "worker did not become ready in time"
    elif line is None:
        payload["startup_error"] = "worker exited before ready"
    else:
        try:
            payload["ready"] = bool(json.loads(line).get("ready"))
        except Exception:
            payload["startup_error"] = "bad worker handshake"
    if not payload["ready"]:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass
        print("TA_RESULT %s %s" % (nonce, json.dumps(payload)), flush=True)
        sys.exit(1)

    per_case = max(0.05, float(os.environ.get("TA_TIME_LIMIT_S", "1.0")))
    for idx, expr in enumerate(tests):
        try:
            proc.stdin.write(json.dumps({"index": idx, "input": expr}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except Exception:
            payload["init_error"] = "could not send test input to worker"
            break
        line = next_line(per_case)
        if line == "\x00TIMEOUT":
            payload["timeout"] = True
            payload["cases"].append({"index": idx, "ok": False, "error": "case timed out"})
            break
        if line is None:
            break
        try:
            payload["cases"].append(json.loads(line))
        except Exception:
            payload["init_error"] = "bad worker response"
            break
    try:
        proc.stdin.close()
    except Exception:
        pass
    try:
        payload["worker_exit_code"] = proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            payload["worker_exit_code"] = proc.wait(timeout=2.0)
        except Exception:
            payload["worker_exit_code"] = None
    if not payload["init_error"]:
        for c in payload["cases"]:
            if c.get("init_error"):
                payload["init_error"] = str(c.get("error") or "student code failed during init")
                break
    print("TA_RESULT %s %s" % (nonce, json.dumps(payload, ensure_ascii=False)), flush=True)

main()
'''

_WORKER = r'''import json, os, sys, contextlib

def main():
    student_path = sys.argv[1]
    protocol_in = sys.stdin
    protocol_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    _dumps = json.dumps
    _loads = json.loads
    devnull = open(os.devnull, "w")
    sys.stdout = devnull
    sys.stderr = devnull
    try:
        protocol_out.write(_dumps({"ready": True}) + "\n")
        protocol_out.flush()
    except Exception:
        return

    unsafe_globals = {"__name__": "student"}
    init_error = ""
    try:
        with open(student_path, "r", encoding="utf-8") as f:
            source = f.read()
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            exec(compile(source, "<student>", "exec"), unsafe_globals)
    except BaseException as exc:
        init_error = "%s: %s" % (type(exc).__name__, str(exc)[:240])

    for line in protocol_in:
        line = line.strip()
        if not line:
            continue
        try:
            req = _loads(line)
        except Exception:
            break
        idx = req.get("index")
        if init_error:
            resp = {"index": idx, "ok": False, "init_error": True,
                    "error": "student code failed during init: " + init_error}
        else:
            try:
                with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    value = eval(req["input"], {"__builtins__": {}}, unsafe_globals)
                resp = {"index": idx, "ok": True, "value": str(value)}
            except BaseException as exc:
                resp = {"index": idx, "ok": False,
                        "error": "%s: %s" % (type(exc).__name__, str(exc)[:240])}
        try:
            protocol_out.write(_dumps(resp, ensure_ascii=False) + "\n")
            protocol_out.flush()
        except Exception:
            break

main()
'''


def _write_sandbox_files(tmp: Path, code: str, test_cases: list[dict]) -> tuple[Path, Path, Path, Path]:
    """Write only the student code, the worker/harness and test *inputs*.

    Expected values deliberately never appear in these files.
    """
    inputs = [{"input": tc["input"]} for tc in test_cases]
    inputs_path = tmp / "inputs.json"
    inputs_path.write_text(json.dumps([t["input"] for t in inputs], ensure_ascii=False), encoding="utf-8")
    student_path = tmp / "student.py"
    student_path.write_text(code, encoding="utf-8")
    worker_path = tmp / "worker.py"
    worker_path.write_text(_WORKER, encoding="utf-8")
    harness_path = tmp / "harness.py"
    harness_path.write_text(_HARNESS, encoding="utf-8")
    for p in tmp.iterdir():
        try:
            p.chmod(0o644)
        except OSError:
            pass
    try:
        tmp.chmod(0o755)
    except OSError:
        pass
    return harness_path, student_path, worker_path, inputs_path


def _parse_grade_output(stdout: str, expected_nonce: str) -> tuple[dict | None, str | None]:
    """Parse exactly one nonce-tagged harness result. Returns (payload, error)."""
    lines = [line for line in stdout.splitlines() if line.startswith("TA_RESULT ")]
    if not lines:
        return None, "no TA_RESULT from grader"
    if len(lines) != 1:
        return None, "grader protocol violation: multiple results"
    parts = lines[0].split(" ", 2)
    if len(parts) != 3:
        return None, "malformed grader result line"
    _, nonce, raw = parts
    if not hmac.compare_digest(nonce, expected_nonce):
        return None, "grader nonce mismatch"
    try:
        payload = json.loads(raw)
    except Exception as exc:
        return None, f"malformed grader payload: {exc}"
    if not isinstance(payload, dict):
        return None, "malformed grader payload"
    return payload, None


def _result_from_payload(
    test_cases: list[dict],
    payload: dict,
    *,
    nonce: str,
    exit_code: int,
    status: str | None = None,
) -> dict:
    """Host-side comparison of raw worker values against trusted expected values."""
    total = len(test_cases)
    if payload.get("startup_error"):
        return sign_grade_result(
            {"passed": False, "failed_cases": total, "total": total, "status": "error",
             "error": "判分器启动失败：" + str(payload["startup_error"]), "exit_code": exit_code},
            nonce=nonce,
        )
    if payload.get("init_error"):
        return sign_grade_result(
            {"passed": False, "failed_cases": total, "total": total, "status": "student_error",
             "error": "学生代码初始化失败：" + str(payload["init_error"]), "exit_code": exit_code,
             "worker_exit_code": payload.get("worker_exit_code")},
            nonce=nonce,
        )
    cases = payload.get("cases") or []
    by_index: dict[int, dict] = {}
    for c in cases:
        if not isinstance(c, dict) or not isinstance(c.get("index"), int):
            continue
        by_index.setdefault(c["index"], c)
    correct = 0
    errors: list[str] = []
    for idx, tc in enumerate(test_cases):
        c = by_index.get(idx)
        if c is None:
            continue
        if c.get("ok") and str(c.get("value")) == str(tc["expected"]):
            correct += 1
        elif c.get("error"):
            errors.append(f"第 {idx + 1} 个用例：{str(c.get('error'))[:160]}")
    failed_cases = total - correct
    if status is None:
        if payload.get("timeout"):
            status = "timeout"
        elif len(by_index) < total:
            status = "student_error"
        elif payload.get("worker_exit_code") not in (None, 0):
            status = "student_error"
        else:
            status = "ok"
    passed = status == "ok" and failed_cases == 0
    result = {
        "passed": passed,
        "failed_cases": failed_cases,
        "total": total,
        "status": status,
        "exit_code": exit_code,
    }
    if payload.get("worker_exit_code") is not None:
        result["worker_exit_code"] = payload.get("worker_exit_code")
    if errors:
        result["error"] = "；".join(errors[:3])
    elif status == "student_error":
        result["error"] = "学生代码提前退出，未完成全部用例"
    elif status == "timeout":
        result["error"] = "学生代码执行超时"
    return sign_grade_result(result, nonce=nonce)


def _stream_with_limit(cmd: list[str], timeout: float, max_output: int, *, env: dict | None = None) -> tuple[str, str, int, bool, bool]:
    """Return (stdout, stderr, returncode, output_truncated, timed_out)."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        env=env,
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
    return "".join(out_chunks), "".join(err_chunks), proc.returncode if proc.returncode is not None else 0, state["truncated"], state["timed_out"]


def _grade_process(
    code: str,
    test_cases: list[dict],
    time_limit_ms: int,
    *,
    runner: str,
    image: str | None = None,
    unsafe_subprocess: bool = False,
) -> dict:
    """Run the harness (Docker or explicit local demo) and build the signed verdict."""
    from app.config import settings

    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        harness, student, worker, inputs = _write_sandbox_files(tmp, code, test_cases)
        env = dict(os.environ)
        env["TA_NONCE"] = nonce
        env["TA_TIME_LIMIT_S"] = str(max(0.05, time_limit_ms / 1000.0))
        env["TA_DROP_WORKER"] = "1"
        if unsafe_subprocess:
            cmd = [sys.executable, "-I", "-S", str(harness), str(inputs), str(student), str(worker)]
            timeout = max(5.0, time_limit_ms / 1000.0 * max(1, len(test_cases)) + 10.0)
            proc_env = env
        else:
            cname = f"ta-grade-{os.getpid()}-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
            cmd = [
                "docker", "run", "--rm", "--name", cname,
                "--network", "none",
                "--read-only",
                "--tmpfs", "/tmp:rw,size=64m",
                "--memory", "256m", "--memory-swap", "256m",
                "--pids-limit", "64", "--cpus", "0.5",
                "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID",
                "--security-opt", "no-new-privileges",
                "-e", f"TA_NONCE={nonce}",
                "-e", f"TA_TIME_LIMIT_S={env['TA_TIME_LIMIT_S']}",
                "-v", f"{tmp}:/work:ro",
                image or settings.grade_image,
                "python", "-I", "-S", "/work/harness.py", "/work/inputs.json", "/work/student.py", "/work/worker.py",
            ]
            timeout = max(40.0, time_limit_ms / 1000.0 * max(1, len(test_cases)) + 30.0)
            proc_env = None

        def kill_container():
            if unsafe_subprocess:
                return
            try:
                subprocess.run(["docker", "kill", cname], capture_output=True, timeout=5)
            except Exception:
                pass

        try:
            stdout, stderr, rc, truncated, timed_out = _stream_with_limit(
                cmd, timeout=timeout, max_output=MAX_OUTPUT_BYTES * 2, env=proc_env
            )
        except Exception as exc:
            return sign_grade_result(
                {"passed": False, "failed_cases": len(test_cases), "total": len(test_cases),
                 "status": "error", "error": f"grader failed to start: {exc}"}, nonce=nonce,
            )
        if truncated:
            kill_container()
            return sign_grade_result(
                {"passed": False, "failed_cases": len(test_cases), "total": len(test_cases),
                 "status": "output_limit", "error": "判分器输出超过上限，已中止"}, nonce=nonce,
            )
        if timed_out:
            kill_container()
            return sign_grade_result(
                {"passed": False, "failed_cases": len(test_cases), "total": len(test_cases),
                 "status": "infra_timeout", "error": "判分环境执行超时，未完成判分"}, nonce=nonce,
            )
        if rc != 0:
            return sign_grade_result(
                {"passed": False, "failed_cases": len(test_cases), "total": len(test_cases),
                 "status": "error", "error": f"grader process exited with code {rc}"}, nonce=nonce,
            )
        payload, parse_error = _parse_grade_output(stdout, nonce)
        if parse_error is not None:
            return sign_grade_result(
                {"passed": False, "failed_cases": len(test_cases), "total": len(test_cases),
                 "status": "protocol_error", "error": parse_error}, nonce=nonce,
            )
        result = _result_from_payload(test_cases, payload, nonce=nonce, exit_code=rc)
        if unsafe_subprocess:
            # Mark the explicit insecure demo mode; the verdict still came from
            # the host-side comparison and retains its signature.
            result = dict(result)
            result.pop("signature", None)
            result["status"] = "ok_unsafe_subprocess" if result.get("status") == "ok" else result.get("status")
            result["warning"] = "graded via subprocess without container isolation"
            result = sign_grade_result(result, nonce=nonce)
        return result


def run_student_code(code: str, test_cases: list[dict], time_limit_ms: int = 1000, image: str | None = None) -> dict:
    """Grade student code. Returns a signed verdict dict with passed/status."""
    from app.config import settings

    if not test_cases:
        return sign_grade_result({"passed": False, "failed_cases": 0, "total": 0, "status": "invalid",
                                  "error": "quiz has no test_cases"})
    total = len(test_cases)
    pre = precheck_code(code)
    if pre:
        return sign_grade_result({"passed": False, "failed_cases": total, "total": total, "status": "rejected",
                                  "error": "; ".join(pre)})
    if shutil.which("docker"):
        result = _grade_process(code, test_cases, time_limit_ms, runner="docker", image=image, unsafe_subprocess=False)
    elif settings.grade_allow_subprocess:
        result = _grade_process(code, test_cases, time_limit_ms, runner="local", unsafe_subprocess=True)
    else:
        return sign_grade_result({
            "passed": False, "failed_cases": total, "total": total, "status": "unavailable",
            "error": "Docker 不可用，判分未执行；未执行不判为通过",
        })
    if not verify_grade_result(result):
        return sign_grade_result({"passed": False, "failed_cases": total, "total": total, "status": "protocol_error",
                                  "error": "判分结果签名校验失败"})
    return result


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
