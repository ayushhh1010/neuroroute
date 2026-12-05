"""Turning raw model output into a final answer, and comparing answers for self-consistency."""

from __future__ import annotations

import re
from collections import Counter

from neuroroute.scoring import extract_final_number, normalize_answer
from neuroroute.tools.calc import format_number

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_PREFIX = re.compile(r"^(?:final\s+)?answer\s*[:\-]\s*", re.I)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def clean_short_answer(text: str) -> str:
    """First non-empty line, minus 'Answer:' prefixes, quotes and a trailing full stop."""
    text = _THINK.sub("", text).strip()
    for line in text.splitlines():
        line = _PREFIX.sub("", line.strip().strip("*").strip())
        if line:
            line = line.strip().strip('"').strip("'").strip()
            return line[:-1] if line.endswith(".") and not line[-2:-1].isdigit() else line
    return ""


def extract_code(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1).strip()
    # Some small models omit the fence; accept the raw text if it looks like Python.
    return _THINK.sub("", text).strip().strip("`")


def math_answer(text: str) -> str:
    num = extract_final_number(text)
    return format_number(num) if num is not None else ""


def answer_key(answer: str, task: str) -> str:
    """Canonical form used to decide whether two sampled answers agree."""
    if task == "math":
        num = extract_final_number(answer)
        return format_number(num) if num is not None else ""
    return normalize_answer(answer)


def agreement(answers: list[str], task: str) -> tuple[str, float]:
    """(majority answer, fraction of samples that agree with it). Empty answers never agree."""
    keys = [answer_key(a, task) for a in answers]
    counts = Counter(k for k in keys if k)
    if not counts:
        return (answers[0] if answers else ""), 0.0
    top_key, n = counts.most_common(1)[0]
    majority = next(a for a, k in zip(answers, keys, strict=True) if k == top_key)
    return majority, n / len(answers)


_PROB = re.compile(r"p\s*\(\s*correct\s*\)\s*[=:]\s*([01](?:\.\d+)?|\.\d+)", re.I)
_ANY_PROB = re.compile(r"\b(0(?:\.\d+)?|1(?:\.0+)?|\.\d+)\b")


def parse_probability(text: str) -> float | None:
    m = _PROB.search(text)
    if not m:
        # Only a reply that is just a number counts; prose numbers ("Step 1", "1 error") don't.
        bare = text.strip().rstrip(".")
        nums = [bare] if _ANY_PROB.fullmatch(bare) else []
        if not nums:
            low = text.lower()
            if "incorrect" in low or low.strip().startswith("no"):
                return 0.1
            if "correct" in low or low.strip().startswith("yes"):
                return 0.9
            return None
        value = nums[-1]
    else:
        value = m.group(1)
    try:
        return min(1.0, max(0.0, float(value)))
    except ValueError:
        return None
