"""Restricted Python execution for program-of-thought math.

What this enforces (and all it claims):
  1. A static AST allowlist: only imports of math, fractions, decimal, statistics, itertools and
     functools; no dunder attributes; no exec/eval/open/compile/__import__/getattr and friends.
     Code that names a socket, file or OS module is rejected before it runs.
  2. Execution in a separate, isolated interpreter (``python -I``) with an empty environment, a
     temporary working directory and a wall-clock timeout (2 s by default). The child is killed on
     timeout, and output is truncated.
  3. On POSIX only, CPU-time and address-space rlimits are also applied.
It is NOT an OS-level sandbox (no seccomp/containers on Windows): the AST allowlist is the
security boundary, and the subprocess and timeout contain bugs and runaway loops.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ALLOWED_IMPORTS = {"math", "fractions", "decimal", "statistics", "itertools", "functools"}
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "help",
    "exit",
    "quit",
    "memoryview",
    "object",
    "type",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "__builtins__",
}
MAX_CODE_CHARS = 4000


class SandboxViolation(ValueError):
    pass


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    error: str = ""
    timed_out: bool = False


def check_code(code: str) -> None:
    """Raise :class:`SandboxViolation` if the code uses anything outside the allowlist."""
    if len(code) > MAX_CODE_CHARS:
        raise SandboxViolation("code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxViolation(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxViolation(f"import of {alias.name!r} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise SandboxViolation(f"import from {node.module!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise SandboxViolation(f"name {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxViolation(f"attribute {node.attr!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise SandboxViolation(f"{type(node).__name__} is not allowed")


def _limits() -> None:  # pragma: no cover - POSIX only, runs in the child
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def run_python(code: str, timeout_s: float = 2.0, max_output: int = 2000) -> SandboxResult:
    try:
        check_code(code)
    except SandboxViolation as exc:
        return SandboxResult(ok=False, stdout="", error=f"rejected: {exc}")
    with tempfile.TemporaryDirectory(prefix="nr_sbx_") as tmp:
        env = {"PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":  # Windows needs SYSTEMROOT for the interpreter to start
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", code],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                preexec_fn=_limits if os.name == "posix" else None,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(ok=False, stdout="", error="timed out", timed_out=True)
    out = proc.stdout[:max_output].strip()
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        return SandboxResult(ok=False, stdout=out, error=err[-1][:300] if err else "failed")
    return SandboxResult(ok=True, stdout=out)
