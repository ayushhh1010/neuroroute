import json
from pathlib import Path

from neuroroute.retrieve.bm25 import BM25Index, index_cache_path, load_index, save_index

ROWS = [
    {"title": "Paris", "text": "Paris is the capital and largest city of France."},
    {"title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"title": "Seine", "text": "The Seine is a river that flows through Paris."},
]


def _corpus(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_prebuilt_index_matches_fresh_build(tmp_path):
    corpus = _corpus(tmp_path, ROWS)
    fresh = BM25Index.from_jsonl(corpus)
    assert save_index(fresh, corpus) == index_cache_path(corpus)
    loaded = load_index(corpus)
    assert loaded is not None
    for q in ["capital of France", "river through Paris", "Germany"]:
        assert [(p.title, round(p.score, 5)) for p in loaded.search(q, k=3)] == [
            (p.title, round(p.score, 5)) for p in fresh.search(q, k=3)
        ]
    assert loaded.search_two_hop("Which river flows through the capital of France?")


def test_prebuilt_index_ignored_when_corpus_changes(tmp_path):
    corpus = _corpus(tmp_path, ROWS)
    save_index(BM25Index.from_jsonl(corpus), corpus)
    _corpus(tmp_path, ROWS[:2])  # rewrite the corpus: the cached index no longer matches
    assert load_index(corpus) is None


def test_no_prebuilt_index(tmp_path):
    assert load_index(_corpus(tmp_path, ROWS)) is None
