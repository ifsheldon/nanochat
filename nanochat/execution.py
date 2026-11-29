"""
Sandboxed execution utilities for running Python code that comes out of an LLM.
Inspired by the OpenAI HumanEval code:
https://github.com/openai/human-eval/blob/master/human_eval/execution.py

The code runs in a fresh Python subprocess. What is covered:
- Each execution runs in its own process (killed hard by the parent on timeout)
- A fresh interpreter: no access to the parent process memory, and a scrubbed environment
- Memory limits are enforced via rlimits (256MB by default)
- stdout and stderr are captured, stdin is disabled
- Code runs in a temporary directory that is deleted afterwards
- Destructive functions are disabled (examples: os.system, os.kill, shutil.rmtree, subprocess.Popen)

What is not covered:
- Not a true security sandbox
- Network access is not blocked (e.g. sockets could be opened)
- Python's dynamic features (e.g. ctypes) could bypass restrictions
- No kernel-level isolation (no seccomp, no containers, no virtualization)

Overall this sandbox is good for evaluation of generated code and protects against
accidental destructive behavior, but it is not safe against malicious adversarial code.
"""

import os
import secrets
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Optional

# -----------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """Result of executing Python code in a sandbox."""
    success: bool
    stdout: str
    stderr: str
    error: Optional[str] = None
    timeout: bool = False
    memory_exceeded: bool = False


# The guard runs in the subprocess before the untrusted code. It applies the
# resource limits and disables destructive functions to protect against
# accidents (a fork bomb, deleting files, killing other processes, ...).
# It is trivially bypassable by adversarial code, see docstring above.
GUARD = r"""
import faulthandler, builtins, os, shutil, subprocess, sys
maximum_memory_bytes = {maximum_memory_bytes}
if maximum_memory_bytes is not None and sys.platform != "darwin":
    # (the resource limit calls seem to fail on macOS, skip them there)
    import resource
    def _clamp_limit(cap, current):
        return cap if current == resource.RLIM_INFINITY else min(cap, current)
    for _limit in (resource.RLIMIT_AS, resource.RLIMIT_DATA, resource.RLIMIT_STACK):
        _cur_soft, _cur_hard = resource.getrlimit(_limit)
        _new_hard = _clamp_limit(maximum_memory_bytes, _cur_hard)
        _new_soft = _clamp_limit(_new_hard, _cur_soft)
        resource.setrlimit(_limit, (_new_soft, _new_hard))
faulthandler.disable()
builtins.exit = None
builtins.quit = None
builtins.help = None
sys.exit = None
os._exit = None
os.environ["OMP_NUM_THREADS"] = "1"
for name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
             "setuid", "fork", "forkpty", "killpg", "rename", "renames", "truncate",
             "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
             "lchflags", "lchmod", "lchown", "getcwd", "chdir"):
    setattr(os, name, None)
for name in ("rmtree", "move", "chown"):
    setattr(shutil, name, None)
subprocess.Popen = None
for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
    sys.modules[name] = None
"""

_RUNNER_TEMPLATE = """\
def _nanochat_exec(code, status_fd, guard_nonce, check_nonce):
    import os
    _os_write = os.write
    _os_close = os.close
    try:
{indented_guard}
        _os_write(status_fd, guard_nonce.encode("ascii") + b"\\n")
        exec(compile(code, "<llm>", "exec"), {{"__name__": "__main__"}})
        _os_write(status_fd, check_nonce.encode("ascii") + b"\\n")
    finally:
        try:
            _os_close(status_fd)
        except OSError:
            pass

_nanochat_exec({code!r}, {status_fd}, {guard_nonce!r}, {check_nonce!r})
"""


def _read_all_fd(fd: int) -> bytes:
    """Read all bytes from a pipe file descriptor until EOF."""
    chunks = []
    while True:
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def execute_code(
    code: str,
    timeout: float = 5.0, # 5 seconds default
    maximum_memory_bytes: Optional[int] = 256 * 1024 * 1024, # 256MB default
) -> ExecutionResult:
    """
    Execute Python code in a sandboxed environment.

    Args:
        code: Python code to execute as a string
        timeout: Maximum execution time in seconds (default: 5.0)
        maximum_memory_bytes: Memory limit in bytes (default: 256MB, None to disable)

    Returns:
        ExecutionResult with success status, stdout/stderr, and error information

    Example:
        >>> result = execute_code("print('hello world')")
        >>> result.success
        True
        >>> result.stdout
        'hello world\\n'
    """
    # the guard runs first, then the untrusted code (with fresh globals, as a repr'd literal)
    guard_nonce = secrets.token_hex(16)
    check_nonce = secrets.token_hex(16)
    guard = GUARD.format(maximum_memory_bytes=maximum_memory_bytes)

    read_fd, write_fd = os.pipe()
    write_fd_open = True
    try:
        program = _RUNNER_TEMPLATE.format(
            indented_guard=textwrap.indent(guard.strip("\n"), "        "),
            code=code,
            status_fd=write_fd,
            guard_nonce=guard_nonce,
            check_nonce=check_nonce,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with subprocess.Popen(
                [sys.executable, "-c", program],
                cwd=tmpdir, # writes land in the tempdir, deleted afterwards
                env={"PATH": "/usr/bin:/bin"}, # scrub the environment
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(write_fd,),
            ) as process:
                os.close(write_fd)
                write_fd_open = False
                try:
                    stdout_bytes, stderr_bytes = process.communicate(timeout=timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout_bytes, stderr_bytes = process.communicate()
                    timed_out = True
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
        status_bytes = _read_all_fd(read_fd)
    finally:
        if write_fd_open:
            os.close(write_fd)
        os.close(read_fd)

    stdout = (stdout_bytes or b"").decode("utf-8", errors="replace")
    stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")
    status_lines = status_bytes.decode("ascii", errors="replace").splitlines()
    guard_ok = guard_nonce in status_lines
    check_ok = guard_ok and (check_nonce in status_lines)

    if not guard_ok:
        if timed_out:
            raise RuntimeError(f"Sandbox guard setup timed out after {timeout}s")
        detail = stderr.strip().splitlines()[-1] if stderr.strip() else f"returncode={process.returncode}"
        raise RuntimeError(f"Sandbox guard setup failed: {detail}")

    if timed_out:
        return ExecutionResult(
            success=False,
            stdout=stdout,
            stderr=stderr,
            error="Execution timed out (process killed)",
            timeout=True,
        )

    success = check_ok and process.returncode == 0
    if success:
        error = None
    elif stderr.strip():
        # the last line of the traceback identifies the exception, e.g. "TypeError: ..."
        error = stderr.strip().splitlines()[-1]
    elif not check_ok:
        error = "Execution exited before completion"
    else:
        error = "Execution failed"
    memory_exceeded = "MemoryError" in stderr
    return ExecutionResult(
        success=success,
        stdout=stdout,
        stderr=stderr,
        error=error,
        memory_exceeded=memory_exceeded,
    )
