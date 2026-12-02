"""Train the estimator's task classifier (fact / multihop / math).

Data: data/estimator_train.jsonl (built by build_sets.py; disjoint from all 300 eval questions).
Model: TF-IDF (word 1-2 grams + char 3-5 grams) -> multinomial logistic regression.
Reports 5-fold CV accuracy on the training data, then accuracy on the 100 dev questions (whose
slice gives the true task). Test questions are never touched here.

Run:  uv run python eval/train_estimator.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
SLICE_TO_TASK = {"easy": "fact", "multihop": "multihop", "math": "math"}


def build_model() -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
                ),
            ),
        ]
    )
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=42)
    return Pipeline([("features", feats), ("clf", clf)])


def main() -> None:
    rows = [
        json.loads(line) for line in (ROOT / "data/estimator_train.jsonl").open(encoding="utf-8")
    ]
    texts = [r["text"] for r in rows]
    labels = [r["task"] for r in rows]
    model = build_model()
    cv = cross_val_score(model, texts, labels, cv=5, scoring="accuracy")
    print(f"5-fold CV accuracy on {len(rows)} training rows: {cv.mean():.3f} +/- {cv.std():.3f}")

    model.fit(texts, labels)
    split = json.loads((ROOT / "data/split_ids.json").read_text(encoding="utf-8"))
    dev_ids = set(split["dev"])
    dev = [
        q
        for q in map(json.loads, (ROOT / "data/questions.jsonl").open(encoding="utf-8"))
        if q["id"] in dev_ids
    ]
    preds = model.predict([q["text"] for q in dev])
    correct = sum(p == SLICE_TO_TASK[q["slice"]] for p, q in zip(preds, dev, strict=True))
    t0 = time.perf_counter()
    for q in dev:
        model.predict_proba([q["text"]])
    per_query_ms = (time.perf_counter() - t0) * 1000 / len(dev)
    print(f"dev task accuracy: {correct}/{len(dev)}   predict latency: {per_query_ms:.2f} ms/query")

    out = ROOT / "models/estimator.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
