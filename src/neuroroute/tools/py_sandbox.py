"""Restricted Python execution for program-of-thought math.

What this enforces (and all it claims):
  1. A static AST check: only imports of the modules in ``ALLOWED_IMPORTS``; no dunder names
     except ``__name__``; no attribute starting with ``_``; no frame or code-object attributes
     (``gi_frame``, ``f_globals``, ...); no attribute that names a module reachable from an
     allowed one but not itself allowed (``fractions.sys``, ``statistics.random``, ...); no
     exec/eval/open/compile/getattr and friends. Code that reaches for a file, socket or OS
     module this way is rejected before it runs.
  2. Execution in a separate, isolated interpreter (``python -I -S``) with an empty environment, a
     temporary working directory and a wall-clock timeout (2 s by default). The program runs with
     ``open``, ``exec``, ``eval`` and the other names above removed from its builtins, and with an
     import hook that admits only ``ALLOWED_IMPORTS``. The child is killed on timeout, and output
     is truncated.
  3. On POSIX only, CPU-time, address-space and file-size rlimits are also applied.
It is NOT an OS-level sandbox (no seccomp/containers on Windows): the AST check and the restricted
builtins are the security boundary, and the subprocess and timeout contain bugs and runaway loops.
"""

from __future__ import annotations

import ast
import importlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from dataclasses import dataclass

ALLOWED_IMPORTS = {
    "math",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "datetime",
    "calendar",
}
ALLOWED_DUNDER_NAMES = {"__name__"}  # for ``if __name__ == "__main__":``
# Frame, code and traceback attributes: from any generator, coroutine or traceback they lead to a
# frame's globals, and from there to the real builtins.
FRAME_ATTRS = {
    "gi_frame",
    "gi_code",
    "gi_yieldfrom",
    "cr_frame",
    "cr_code",
    "cr_await",
    "ag_frame",
    "ag_code",
    "ag_await",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "tb_frame",
    "tb_next",
}


def _reachable_module_attrs(allowed: set[str]) -> set[str]:
    """Public attribute names that hold a module on an allowed module (``fractions.sys``,
    ``calendar.datetime``, ...), followed through allowed modules. Those naming a module that is
    not itself allowed are blocked: ``sys`` alone leads to ``sys.modules`` and every module."""
    blocked: set[str] = set()
    seen: set[str] = set()
    todo = sorted(allowed)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        mod = importlib.import_module(name)
        for attr in dir(mod):
            value = getattr(mod, attr, None)
            if attr.startswith("_") or not isinstance(value, types.ModuleType):
                continue
            if attr in allowed and value.__name__ == attr:
                todo.append(attr)
            else:
                blocked.add(attr)
    return blocked


MODULE_ATTRS = _reachable_module_attrs(ALLOWED_IMPORTS)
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
_FORMAT_FIELD_WALK = re.compile(r"\{[^{}:!]*[.\[]")


# The server runs in 512 MB next to the parent (~260 MB), so a child must stay well below that,
# and only one runs at a time.
CHILD_AS_BYTES = 256 * 1024 * 1024
_ONE_CHILD = threading.Semaphore(1)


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
        elif isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_NAMES
            or (node.id.startswith("__") and node.id not in ALLOWED_DUNDER_NAMES)
        ):
            raise SandboxViolation(f"name {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in FRAME_ATTRS or node.attr in MODULE_ATTRS
        ):
            raise SandboxViolation(f"attribute {node.attr!r} is not allowed")
        elif isinstance(
            node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Match)
        ):
            # match/case class patterns read attributes by name (``case C(__globals__=g)``)
            # without an ast.Attribute node, so the attribute rules above would not see them.
            raise SandboxViolation(f"{type(node).__name__} is not allowed")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _FORMAT_FIELD_WALK.search(node.value)
        ):
            # "{0.__class__}".format(x) walks attributes inside the string.
            raise SandboxViolation("format fields with attribute or index access are not allowed")


def _limits() -> None:  # pragma: no cover - POSIX only, runs in the child
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS_BYTES, CHILD_AS_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


# Runs in the child: the program is read from stdin and executed with restricted builtins and an
# import hook limited to the allowlist. Module code imported from there keeps the real builtins,
# so allowed modules work normally; the program itself cannot name ``open``, ``exec`` and so on.
_RUNNER = """
import builtins, sys
allowed = set(sys.argv[1].split(","))
removed = set(sys.argv[2].split(","))
real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in allowed:
        raise ImportError("import of %r is not allowed" % name)
    return real_import(name, globals, locals, fromlist, level)

safe = {k: v for k, v in vars(builtins).items() if k not in removed}
safe["__import__"] = guarded_import
program = compile(sys.stdin.read(), "<program>", "exec")
exec(program, {"__builtins__": safe, "__name__": "__main__"})
"""


def run_python(code: str, timeout_s: float = 2.0, max_output: int = 2000) -> SandboxResult:
    try:
        check_code(code)
    except SandboxViolation as exc:
        return SandboxResult(ok=False, stdout="", error=f"rejected: {exc}")
    with tempfile.TemporaryDirectory(prefix="nr_sbx_") as tmp:
        env = {"PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":  # Windows needs SYSTEMROOT for the interpreter to start
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        args = [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _RUNNER,
            ",".join(sorted(ALLOWED_IMPORTS)),
            ",".join(sorted(FORBIDDEN_NAMES - {"__builtins__", "__import__"})),
        ]
        with _ONE_CHILD:
            code_rc, out_b, err_b, timed_out = _run_bounded(
                args, code, tmp, env, timeout_s, max_output
            )
    if timed_out:
        return SandboxResult(ok=False, stdout="", error="timed out", timed_out=True)
    out = out_b.decode("utf-8", "replace")[:max_output].strip()
    if code_rc != 0:
        err = err_b.decode("utf-8", "replace").strip().splitlines()
        return SandboxResult(ok=False, stdout=out, error=err[-1][:300] if err else "failed")
    return SandboxResult(ok=True, stdout=out)


def _run_bounded(args, code, cwd, env, timeout_s, max_output):
    """Run the child, keeping at most a few KB of its output: the rest is read and dropped,
    so a program that prints in a loop cannot fill the parent's memory."""
    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        preexec_fn=_limits if os.name == "posix" else None,
    )
    keep = max_output * 4 + 4096
    bufs = {"out": bytearray(), "err": bytearray()}

    def pump(stream, buf):
        while chunk := stream.read(65536):
            if len(buf) < keep:
                buf.extend(chunk[: keep - len(buf)])

    threads = [
        threading.Thread(target=pump, args=(proc.stdout, bufs["out"]), daemon=True),
        threading.Thread(target=pump, args=(proc.stderr, bufs["err"]), daemon=True),
    ]
    for t in threads:
        t.start()
    try:
        proc.stdin.write(code.encode("utf-8"))
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait()
    for t in threads:
        t.join(timeout=2)
    return proc.returncode, bytes(bufs["out"]), bytes(bufs["err"]), timed_out
