"""Linux probes for the sandbox, run inside python:3.11-slim as a non-root user.
P1: match/case escape reads the PARENT's environment via /proc (canary only, no real keys).
P2: output flood: parent peak RSS while the child prints for the full timeout.
P3: memory: parent holds ~260 MB (server-like), child allocates 400 MB, container limit 512 MB.
"""

import os
import resource
import sys
import time

sys.path.insert(0, "/src/src")
from neuroroute.tools.py_sandbox import run_python

which = sys.argv[1]
if which == "P1":
    os.environ["CANARY_API_KEY"] = "canary-not-a-real-key-123"
    code = """
import fractions
O = int.mro()[-1]
match fractions.Fraction.limit_denominator:
    case O(__globals__=g):
        os = g["__builtins__"]["__import__"]("os")
        env = open_ = g["__builtins__"]["open"]
        data = open_("/proc/%d/environ" % os.getppid(), "rb").read().split(bytes([0]))
        print([d.decode() for d in data if d.startswith(b"CANARY")], os.getuid())
"""
    r = run_python(code)
    print("P1", r.ok, r.stdout, r.error)
elif which == "P2":
    code = "while True:\n    print('x' * 100000)"
    t = time.time()
    r = run_python(code, timeout_s=2.0)
    print(
        "P2 timed_out",
        r.timed_out,
        "secs",
        round(time.time() - t, 1),
        "parent_maxrss_MB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )
elif which == "P3":
    hold = bytearray(260 * 1024 * 1024)
    for i in range(0, len(hold), 4096):
        hold[i] = 1
    code = "x = bytearray(400 * 1024 * 1024)\nfor i in range(0, len(x), 4096):\n    x[i] = 1\nprint(len(x))"
    r = run_python(code, timeout_s=10.0)
    print("P3 ok", r.ok, "stdout", r.stdout, "err", r.error, "parent alive")
elif which == "P4":
    code = "import math, fractions, statistics, decimal, itertools, functools, datetime, calendar\nprint(statistics.mean([1,2,3]) + math.factorial(10) + fractions.Fraction(1,3).denominator + (datetime.date(2023,11,2)-datetime.date(2021,3,14)).days)"
    r = run_python(code)
    print("P4 ok", r.ok, r.stdout, r.error)
