"""Complexity estimator: query -> Scores in a few milliseconds, with no model call.

Two parts:
  * hand-written features (length, numbers, operators, question words, capitalised entities,
    comparison words, risk keywords), and
  * a TF-IDF + multinomial logistic-regression task classifier (fact / multihop / math), trained
    by ``eval/train_estimator.py`` on public train/validation rows that are disjoint from every
    eval question. Its labels are weak (the task type of the source dataset), which is cheap and
    needs no human annotation.
If the trained model file is missing, a keyword heuristic stands in so the system still runs.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from neuroroute.core.types import Query, Scores
from neuroroute.tools.calc import as_arithmetic

TASKS = ("fact", "multihop", "math")

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_OPS = re.compile(r"[+\-*/×÷^%=]")
_CAP = re.compile(r"\b[A-Z][a-zA-Z'\-]+")
_MATH_WORDS = re.compile(
    r"\b(how many|how much|total|each|per|percent|average|sum|difference|twice|half|times|"
    r"remaining|left|cost|costs|price|dollars?|cents?|hours?|minutes?|miles?|profit|ratio)\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(both|which (?:one|of)|older|younger|first|earlier|later|same|also|and the|"
    r"compared|more|less|larger|smaller)\b",
    re.I,
)
_RISK = re.compile(
    r"\b(dose|dosage|medication|diagnos\w*|symptom\w*|overdose|lawsuit|legal|illegal|tax|"
    r"invest\w*|loan|mortgage|suicide|emergency|poison\w*|pregnan\w*)\b",
    re.I,
)
_WH = ("who", "what", "when", "where", "which", "why", "how")


def features(text: str) -> dict[str, float]:
    words = text.split()
    lower = text.lower()
    nums = _NUM.findall(text)
    first = words[0].lower() if words else ""
    caps = [c for i, c in enumerate(_CAP.findall(text)) if i > 0 or not text.startswith(c)]
    return {
        "n_chars": float(len(text)),
        "n_words": float(len(words)),
        "n_numbers": float(len(nums)),
        "n_ops": float(len(_OPS.findall(text))),
        "n_math_words": float(len(_MATH_WORDS.findall(text))),
        "n_compare": float(len(_COMPARE.findall(text))),
        "n_capitalized": float(len(caps)),
        "n_sentences": float(max(1, len(re.findall(r"[.?!](?:\s|$)", text)))),
        "risk_hits": float(len(_RISK.findall(text))),
        "arithmetic_only": float(as_arithmetic(text) is not None),
        **{f"wh_{w}": float(first == w or lower.startswith(w + " ")) for w in _WH},
    }


class TaskClassifier:
    """TF-IDF + logistic regression over (fact, multihop, math), loaded from disk."""

    def __init__(self, model: Any) -> None:
        self.model = model

    @classmethod
    def load(cls, path: Path) -> TaskClassifier | None:
        if not path.exists():
            return None
        import joblib  # scikit-learn dependency; the file is produced by our own training script

        return cls(joblib.load(path))

    def predict(self, text: str) -> dict[str, float]:
        probs = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        return {t: float(probs[classes.index(t)]) if t in classes else 0.0 for t in TASKS}


def _heuristic_task_probs(f: dict[str, float]) -> dict[str, float]:
    math = min(1.0, 0.15 * f["n_numbers"] + 0.2 * f["n_math_words"] + 0.3 * f["n_ops"])
    multihop = min(1.0, 0.1 * f["n_capitalized"] + 0.2 * f["n_compare"] + 0.01 * f["n_words"])
    fact = max(0.05, 1.0 - max(math, multihop))
    z = math + multihop + fact
    return {"fact": fact / z, "multihop": multihop / z, "math": math / z}


class Estimator:
    def __init__(self, classifier: TaskClassifier | None = None) -> None:
        self.classifier = classifier

    @classmethod
    def from_dir(cls, models_dir: Path) -> Estimator:
        return cls(TaskClassifier.load(models_dir / "estimator.joblib"))

    def score(self, q: Query) -> Scores:
        t0 = time.perf_counter()
        f = features(q.text)
        probs = self.classifier.predict(q.text) if self.classifier else _heuristic_task_probs(f)
        task = max(probs, key=lambda k: probs[k])
        arithmetic = f["arithmetic_only"] > 0

        needs_tool = 1.0 if arithmetic else probs["math"]
        needs_retrieval = 0.0 if arithmetic else probs["multihop"]
        if q.context:  # the query ships its own passages, so retrieval is possible and cheap
            needs_retrieval = max(needs_retrieval, 0.5)

        # Difficulty: a prior per task, nudged by length and by how many quantities or entities
        # must be combined. Calibrated against dev outcomes in eval/tune.py.
        prior = {"fact": 0.3, "multihop": 0.6, "math": 0.55}[task]
        load = 0.04 * max(0.0, f["n_numbers"] - 2) + 0.03 * max(0.0, f["n_capitalized"] - 2)
        length = 0.002 * max(0.0, f["n_words"] - 12)
        difficulty = 0.0 if arithmetic else float(np.clip(prior + load + length, 0.0, 1.0))
        risk = float(min(1.0, 0.5 * f["risk_hits"]))

        f.update({f"p_{k}": v for k, v in probs.items()})
        return Scores(
            difficulty=round(difficulty, 4),
            needs_retrieval=round(needs_retrieval, 4),
            needs_tool=round(needs_tool, 4),
            risk=round(risk, 4),
            modality=q.modality,
            task="math" if arithmetic else task,  # type: ignore[arg-type]
            features=f,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
