"""QA fixtures. Every QA test runs with the network guard on and no API keys in the
environment, so nothing can reach a real provider by accident."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pytest

QA = Path(__file__).resolve().parents[1]
if str(QA) not in sys.path:
    sys.path.insert(0, str(QA))

from harness import guard  # noqa: E402
from harness.build import hosted_settings  # noqa: E402

EVIDENCE = QA / "evidence" / "tests"
EVIDENCE.mkdir(parents=True, exist_ok=True)

guard.strip_secrets_from_env()
guard.install_network_guard()


@pytest.fixture
def hosted(tmp_path):
    return hosted_settings(tmp_path)


@pytest.fixture
def evidence(request):
    """A dict the test fills; written to qa/evidence/tests/<test name>.json (redacted) with the
    outcome, whether the test passed or failed."""
    rec: dict = {"test": request.node.nodeid, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    yield rec
    rep = getattr(request.node, "rep_call", None)
    rec["outcome"] = rep.outcome if rep else "unknown"
    name = re.sub(r"[^\w.-]+", "_", request.node.name)[:150]
    (EVIDENCE / f"{name}.json").write_text(
        json.dumps(guard.redact(rec), indent=2, default=str), encoding="utf-8"
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call":
        item.rep_call = rep


def events_of(sse_text: str) -> list[dict]:
    out = []
    for block in sse_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out
