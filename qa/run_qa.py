"""QA runner: runs the whole /qa suite, then re-runs every failing test two more times so each
failure is reproduced 3x (CONFIRMED) or labelled FLAKY with its rate.

    uv run --with hypothesis python qa/run_qa.py
Writes qa/evidence/results.json and qa/evidence/junit_run{1,2,3}.xml.
"""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

QA = Path(__file__).resolve().parent
EV = QA / "evidence"


def run(args: list[str], junit: Path) -> dict[str, str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        f"--junitxml={junit}",
        *args,
    ]
    subprocess.run(cmd, cwd=QA.parent, check=False)
    out: dict[str, str] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        if case.find("failure") is not None or case.find("error") is not None:
            out[name] = "fail"
        elif case.find("skipped") is not None:
            out[name] = "skip"
        else:
            out[name] = "pass"
    return out


def nodeid(name: str) -> str:
    cls, test = name.split("::", 1)
    return cls.replace(".", "/") + ".py::" + test


def main() -> None:
    first = run(["qa/tests"], EV / "junit_run1.xml")
    failing = [n for n, s in first.items() if s == "fail"]
    reruns: dict[str, list[str]] = {n: ["fail"] for n in failing}
    for i in (2, 3):
        if not failing:
            break
        res = run([nodeid(n) for n in failing], EV / f"junit_run{i}.xml")
        for n in failing:
            reruns[n].append(res.get(n, "missing"))
    results = {}
    for n, s in first.items():
        if s != "fail":
            results[n] = {"status": s.upper()}
            continue
        fails = reruns[n].count("fail")
        results[n] = {
            "status": "CONFIRMED_FAIL" if fails == 3 else "FLAKY",
            "fail_rate": f"{fails}/3",
            "runs": reruns[n],
        }
    counts: dict[str, int] = {}
    for r in results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    (EV / "results.json").write_text(
        json.dumps({"counts": counts, "tests": results}, indent=2), encoding="utf-8"
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
