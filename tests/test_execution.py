"""
Test the sandboxed Python execution used by tool use / HumanEval.
Each test adversarially checks one property of the sandbox.

python -m pytest tests/test_execution.py -v
"""

import json
import os
import subprocess
import sys
import time
import pytest
import nanochat.execution as execution
from nanochat.execution import execute_code
from tasks.humaneval import HumanEval


def test_happy_path():
    result = execute_code("print('hello world')")
    assert result.success
    assert result.stdout == "hello world\n"


def test_exception_is_captured():
    result = execute_code("1/0")
    assert not result.success
    assert "ZeroDivisionError" in result.error


def test_timeout_kills_infinite_loop():
    start = time.time()
    result = execute_code("while True: pass", timeout=2.0)
    elapsed = time.time() - start
    assert result.timeout and not result.success
    assert elapsed < 5, f"process was not killed promptly ({elapsed:.1f}s)"


def test_memory_limit():
    # 1GB allocation against the 256MB default limit
    result = execute_code("x = bytearray(1024 * 1024 * 1024)")
    assert not result.success
    assert result.memory_exceeded


@pytest.mark.parametrize("evil", [
    "import os; os.system('echo pwned')",
    "import shutil; shutil.rmtree('/tmp')",
    "import subprocess; subprocess.Popen(['ls'])",
    "import os; os.kill(1, 9)",
    "import os; os.fork()",
])
def test_destructive_functions_disabled(evil):
    result = execute_code(evil)
    assert not result.success


def test_stdin_disabled():
    result = execute_code("input()")
    assert not result.success


def test_writes_go_to_tempdir():
    result = execute_code("open('landmine.txt', 'w').write('x'); print(open('landmine.txt').read())")
    assert result.success and result.stdout == "x\n"
    assert not os.path.exists("landmine.txt"), "file leaked outside the sandbox tempdir"


def test_environment_is_scrubbed():
    os.environ["FAKE_SECRET_KEY"] = "hunter2"
    try:
        result = execute_code("import os; print('FAKE_SECRET_KEY' in os.environ)")
        assert result.success and result.stdout.strip() == "False"
    finally:
        del os.environ["FAKE_SECRET_KEY"]


def test_tricky_string_content():
    # quotes, backslashes and braces must survive being embedded into the runner
    tricky = '''s = 'it\\'s "quoted" \\\\ {braces} \\n'; print(len(s))'''
    result = execute_code(tricky)
    assert result.success


def test_fresh_globals():
    # user code must not see the guard prelude's imports
    result = execute_code("print('GUARD' in dir())")
    assert result.success and result.stdout.strip() == "False"


@pytest.mark.parametrize("early_exit", [
    "import sys; sys.exit(0)",
    "import os; os._exit(0)",
    "raise SystemExit(0)",
])
def test_early_exit_cannot_award_pass(early_exit):
    # Finding 15: early exits (including SystemExit(0) with returncode 0) must not score success
    result = execute_code(f"{early_exit}\nassert False")
    assert not result.success
    assert result.error is not None


def test_stdout_fake_sentinels_ignored():
    # Finding 15: diagnostic text resembling completion messages on stdout has no effect
    result = execute_code("print('GUARD_OK')\nprint('CHECK_OK')\nassert False")
    assert not result.success
    assert "GUARD_OK" in result.stdout
    assert "CHECK_OK" in result.stdout


def test_humaneval_evaluate_requires_real_check_completion():
    # Finding 15 acceptance check: passing, failing, early-exit, and fake-stdout fixtures
    evaluator = HumanEval.__new__(HumanEval)
    conversation = {
        "messages": [{"role": "user", "content": "def add(a, b):\n"}],
        "imports": "",
        "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
    }
    assert evaluator.evaluate(conversation, "def add(a, b):\n    return a + b\n") is True
    assert evaluator.evaluate(conversation, "def add(a, b):\n    return a - b\n") is False
    for bypass in (
        "def add(a, b):\n    return 0\nif __name__ == '__main__':\n    import sys; sys.exit(0)",
        "def add(a, b):\n    return 0\nif __name__ == '__main__':\n    import os; os._exit(0)",
        "def add(a, b):\n    return 0\nraise SystemExit(0)",
        "def add(a, b):\n    print('GUARD_OK\\nCHECK_OK')\n    return 0",
    ):
        assert evaluator.evaluate(conversation, bypass) is False


def test_rlimit_stack_clamped_under_restricted_host_limit():
    # Finding 16 acceptance check: inherited hard RLIMIT_STACK below 256 MiB stays in force
    cap_8mib = 8 * 1024 * 1024
    probe = f"""
import json, resource
from nanochat.execution import execute_code
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
restricted_soft = min(soft, {cap_8mib}) if soft != resource.RLIM_INFINITY else {cap_8mib}
restricted_hard = min(hard, {cap_8mib}) if hard != resource.RLIM_INFINITY else {cap_8mib}
resource.setrlimit(resource.RLIMIT_STACK, (restricted_soft, restricted_hard))
res = execute_code("print(open('/proc/self/limits').read())", maximum_memory_bytes=256 * 1024 * 1024)
print(json.dumps({{"success": res.success, "stdout": res.stdout, "stderr": res.stderr, "hard": restricted_hard}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["success"] is True, payload["stderr"]
    stack_lines = [line for line in payload["stdout"].splitlines() if line.startswith("Max stack size")]
    assert len(stack_lines) == 1
    parts = stack_lines[0].split()
    # /proc/self/limits format: "Max stack size <soft> <hard> bytes"
    assert int(parts[4]) == payload["hard"]


def test_post_setup_timeout_is_not_host_error():
    # Finding 16: timeout after GUARD_OK returns ExecutionResult(success=False, timeout=True)
    result = execute_code("import time; time.sleep(5)", timeout=0.3)
    assert not result.success
    assert result.timeout is True


def test_guard_setup_failure_raises_runtime_error(monkeypatch):
    # Finding 16: child exiting before GUARD_OK surfaces as RuntimeError
    monkeypatch.setattr(execution, "GUARD", "raise ValueError('bad rlimit')")
    with pytest.raises(RuntimeError, match="Sandbox guard setup failed"):
        execute_code("print('should not run')")

    evaluator = HumanEval.__new__(HumanEval)
    conversation = {
        "messages": [{"role": "user", "content": "def f():\n"}],
        "imports": "",
        "entry_point": "f",
        "test": "def check(candidate):\n    assert candidate() == 1\n",
    }
    with pytest.raises(RuntimeError, match="Sandbox guard setup failed"):
        evaluator.evaluate(conversation, "def f():\n    return 1\n")


def test_guard_setup_timeout_raises_runtime_error(monkeypatch):
    # Finding 16: child timing out before GUARD_OK surfaces as RuntimeError
    monkeypatch.setattr(execution, "GUARD", "import time; time.sleep(5)")
    with pytest.raises(RuntimeError, match="Sandbox guard setup timed out"):
        execute_code("print('should not run')", timeout=0.2)


def test_invalid_utf8_diagnostics_decoded_with_replacement():
    # Finding 17 acceptance check: invalid UTF-8 on stdout/stderr does not abort scoring
    bad_utf8 = (
        "import sys\n"
        "sys.stdout.buffer.write(b'out-' + bytes([255, 254]) + b'\\n')\n"
        "sys.stderr.buffer.write(b'err-' + bytes([255, 254]) + b'\\n')\n"
    )
    result = execute_code(bad_utf8)
    assert result.success is True
    assert result.stdout == "out-\ufffd\ufffd\n"
    assert result.stderr == "err-\ufffd\ufffd\n"

    # Partial invalid UTF-8 retained on post-setup timeout
    bad_timeout = (
        "import sys, time\n"
        "sys.stdout.buffer.write(b'partial-' + bytes([255]) + b'\\n')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.buffer.write(b'errpart-' + bytes([254]) + b'\\n')\n"
        "sys.stderr.buffer.flush()\n"
        "time.sleep(5)\n"
    )
    timeout_result = execute_code(bad_timeout, timeout=0.3)
    assert timeout_result.timeout is True and not timeout_result.success
    assert "\ufffd" in timeout_result.stdout
    assert "\ufffd" in timeout_result.stderr

    # Subsequent candidate still scores cleanly
    followup = execute_code("print('afterwards')")
    assert followup.success and followup.stdout == "afterwards\n"
