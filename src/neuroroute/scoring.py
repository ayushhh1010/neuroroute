"""Answer scoring: SQuAD-style exact match and token F1 for QA, numeric match for math.

These functions decide every accuracy number NeuroRoute reports, so they are pure, small and
unit-tested on hand-checked cases.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from fractions import Fraction

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")
_FINAL_MARKERS = re.compile(r"(?:####|final answer\s*[:=]?|answer\s*[:=])", re.I)


def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace (SQuAD v1.1)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def f1_score(prediction: str, golds: list[str]) -> float:
    def single(pred: str, gold: str) -> float:
        p_toks = normalize_answer(pred).split()
        g_toks = normalize_answer(gold).split()
        if not p_toks or not g_toks:
            return float(p_toks == g_toks)
        common = Counter(p_toks) & Counter(g_toks)
        overlap = sum(common.values())
        if overlap == 0:
            return 0.0
        precision = overlap / len(p_toks)
        recall = overlap / len(g_toks)
        return 2 * precision * recall / (precision + recall)

    return max((single(prediction, g) for g in golds), default=0.0)


def contains_match(prediction: str, golds: list[str]) -> float:
    """1 if a normalised gold answer appears inside the normalised prediction.

    Reported alongside EM because short-answer models often wrap the answer in a phrase.
    """
    pred = f" {normalize_answer(prediction)} "
    return float(any(f" {normalize_answer(g)} " in pred for g in golds if normalize_answer(g)))


def _to_number(token: str) -> Fraction | None:
    token = token.replace(",", "").strip()
    if not token or token in {"-", "."}:
        return None
    try:
        if "/" in token:
            num, den = token.split("/", 1)
            if float(den) == 0:
                return None
            return Fraction(num) / Fraction(den)
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def extract_final_number(text: str) -> Fraction | None:
    """The number a model committed to: after a final-answer marker if present, else the last."""
    if not text:
        return None
    marker = None
    for m in _FINAL_MARKERS.finditer(text):
        marker = m
    tail = text[marker.end() :] if marker else text
    nums = _NUMBER.findall(tail)
    if marker and nums:
        return _to_number(nums[0])
    nums = _NUMBER.findall(text)
    return _to_number(nums[-1]) if nums else None


def numeric_match(prediction: str, golds: list[str], tol: float = 1e-6) -> float:
    pred = extract_final_number(prediction)
    if pred is None:
        return 0.0
    for g in golds:
        gold = extract_final_number(g)
        if gold is not None and abs(float(pred) - float(gold)) <= tol * max(1.0, abs(float(gold))):
            return 1.0
    return 0.0


def score(slice_: str, prediction: str, golds: list[str] | None) -> dict[str, float]:
    """All metrics for one prediction. ``correct`` is the headline binary used everywhere."""
    if not golds:
        return {}
    if slice_ == "math":
        nm = numeric_match(prediction, golds)
        return {"correct": nm, "numeric": nm}
    em = exact_match(prediction, golds)
    f1 = f1_score(prediction, golds)
    cm = contains_match(prediction, golds)
    # Headline correctness for QA = EM or containment: the prompt asks for a short answer, but a
    # model that answers "Canberra, Australia" for "Canberra" should not be marked wrong.
    return {"correct": max(em, cm), "em": em, "f1": f1, "contains": cm}
