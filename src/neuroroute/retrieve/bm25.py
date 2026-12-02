"""Sparse BM25 over the pooled paragraph corpus.

Implemented on a scikit-learn term-count matrix so a query over ~66k paragraphs is a handful of
sparse column operations (milliseconds), not a Python loop per document.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


@dataclass
class Passage:
    title: str
    text: str
    score: float

    def render(self, max_chars: int) -> str:
        body = (
            self.text
            if len(self.text) <= max_chars
            else self.text[:max_chars].rsplit(" ", 1)[0] + " ..."
        )
        return f"{self.title}: {body}"


class BM25Index:
    def __init__(self, titles: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        if not texts:
            raise ValueError("empty corpus")
        self.titles = titles
        self.texts = texts
        self.vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        docs = [f"{t} {t} {x}" for t, x in zip(titles, texts, strict=True)]  # titles count twice
        tf = self.vectorizer.fit_transform(docs).tocsc().astype(np.float32)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(doc_len.mean())
        df = np.diff(tf.indptr)
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # Precompute the BM25 term weight for every nonzero (doc, term) entry.
        norm = k1 * (1 - b + b * doc_len / avgdl)
        rows = tf.indices
        data = tf.data
        tf.data = (data * (k1 + 1) / (data + norm[rows])).astype(np.float32)
        self.weights = tf  # CSC: column j = BM25 tf-part for term j over all docs
        self.vocab = self.vectorizer.vocabulary_

    @classmethod
    def from_jsonl(cls, path: Path) -> BM25Index:
        titles, texts = [], []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                titles.append(row["title"])
                texts.append(row["text"])
        return cls(titles, texts)

    def search(self, query: str, k: int = 4) -> list[Passage]:
        cols = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not cols:
            return []
        sub = self.weights[:, cols]
        scores = np.asarray(sub @ self.idf[cols]).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            Passage(self.titles[i], self.texts[i], float(scores[i])) for i in top if scores[i] > 0
        ]

    def search_two_hop(
        self, query: str, k: int = 5, first_k: int = 3, expand: int = 2
    ) -> list[Passage]:
        """Two-round retrieval for bridge questions.

        Round 1 retrieves ``first_k`` passages. Round 2 re-queries with the question plus the
        opening of each of the top ``expand`` passages, which surfaces the bridge entity's own
        page. Chosen on the dev split (both hops found for 14/33 vs 13/33 single-round).
        """
        first = self.search(query, k=first_k)
        seen = {p.title for p in first}
        extra: list[Passage] = []
        for p in first[:expand]:
            for r in self.search(f"{query} {p.text[:300]}", k=3):
                if r.title not in seen:
                    seen.add(r.title)
                    extra.append(r)
        return (first + sorted(extra, key=lambda p: -p.score))[:k]


_INDEX: BM25Index | None = None
_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index_cache_path(corpus: Path) -> Path:
    return corpus.with_name(corpus.stem + ".bm25.joblib")


def save_index(index: BM25Index, corpus: Path) -> Path:
    """Write a prebuilt index next to the corpus, keyed by the corpus hash.

    A small host (e.g. 0.1 CPU) then loads the index in seconds instead of rebuilding it, and
    skips the build's memory peak.
    """
    import joblib  # scikit-learn dependency

    out = index_cache_path(corpus)
    payload = {
        "corpus_sha256": _sha256(corpus),
        "titles": index.titles,
        "texts": index.texts,
        "vocab": index.vocab,
        "idf": index.idf,
        "weights": index.weights,
    }
    joblib.dump(payload, out)
    return out


def load_index(corpus: Path) -> BM25Index | None:
    """The prebuilt index for this exact corpus, or None if absent or built from another file."""
    cached = index_cache_path(corpus)
    if not cached.exists():
        return None
    import joblib  # the file is produced by save_index in our own build, never downloaded

    payload = joblib.load(cached)
    if payload.get("corpus_sha256") != _sha256(corpus):
        return None
    index = BM25Index.__new__(BM25Index)
    index.titles = payload["titles"]
    index.texts = payload["texts"]
    index.vocab = payload["vocab"]
    index.idf = payload["idf"]
    index.weights = payload["weights"]
    return index


def get_index(path: Path) -> BM25Index:
    """Process-wide singleton: a matching prebuilt index if present, else a fresh build."""
    global _INDEX
    with _LOCK:
        if _INDEX is None:
            _INDEX = load_index(path) or BM25Index.from_jsonl(path)
        return _INDEX


if __name__ == "__main__":
    # python -m neuroroute.retrieve.bm25 data/corpus.jsonl  -> data/corpus.bm25.joblib
    import sys

    corpus = Path(sys.argv[1])
    print(save_index(BM25Index.from_jsonl(corpus), corpus))
