"""Build and freeze the evaluation sets.

Outputs (all under data/):
  questions.jsonl      300 eval questions: 100 NQ-Open (easy facts), 100 HotpotQA distractor
                       (multi-hop), 100 GSM8K (math). Stratified, seed-fixed.
  split_ids.json       frozen ids: 100 dev / 200 test. Committed to git; never regenerated.
  corpus.jsonl         BM25 corpus: every paragraph of the HotpotQA *validation* set, deduplicated
                       by title. Pooled: a question's gold paragraphs compete with ~66k others.
  estimator_train.jsonl  weak-label training data for the estimator, drawn ONLY from rows that are
                       not in questions.jsonl (GSM8K train split; the unused NQ/HotpotQA validation
                       rows). Labels = task type of the source dataset.

Run:  uv run --group eval python eval/build_sets.py
      uv run --group eval python eval/build_sets.py --corpus-only   (corpus only, hash-checked)
Refuses to overwrite an existing split_ids.json unless --force is given, so the test split stays
frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42
PER_SLICE = 100
DEV_PER_SLICE = {"easy": 33, "multihop": 33, "math": 34}  # 100 dev, 200 test
EST_PER_TASK = 1500


def _gsm8k_gold(answer: str) -> str:
    m = re.search(r"####\s*([-\d,\.]+)", answer)
    if not m:
        raise ValueError(f"GSM8K answer without #### marker: {answer[-80:]!r}")
    return m.group(1).replace(",", "").strip()


def _hotpot_paragraphs(ctx: dict) -> list[tuple[str, str]]:
    return [
        (title, "".join(sents).strip())
        for title, sents in zip(ctx["title"], ctx["sentences"], strict=True)
    ]


def write_corpus(hp) -> None:
    """Pooled BM25 corpus over all HotpotQA validation paragraphs, deduplicated by title."""
    seen: dict[str, str] = {}
    for row in hp:
        for title, text in _hotpot_paragraphs(row["context"]):
            if title not in seen and text:
                seen[title] = text
    with (DATA / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for title, text in seen.items():
            fh.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
    print(f"corpus.jsonl: {len(seen)} paragraphs")


def build_corpus_only() -> None:
    """Rebuild only corpus.jsonl (e.g. inside the Docker image) and check it is byte-identical
    to the corpus the evaluation used, whose hash is committed in data/corpus.sha256."""
    from datasets import load_dataset  # eval-only dependency

    DATA.mkdir(exist_ok=True)
    write_corpus(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))
    expected_path = DATA / "corpus.sha256"
    if expected_path.exists():
        expected = expected_path.read_text(encoding="utf-8").split()[0]
        # Hash with LF line endings: Windows writes CRLF, Linux LF; json.dumps escapes any \r
        # inside the text, so raw CR bytes can only come from line endings.
        raw = (DATA / "corpus.jsonl").read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            sys.exit(f"corpus.jsonl sha256 {actual} != evaluated corpus {expected}")
        print("corpus.jsonl matches the evaluated corpus (sha256)")


def build(force: bool = False) -> None:
    from datasets import load_dataset  # eval-only dependency

    split_path = DATA / "split_ids.json"
    if split_path.exists() and not force:
        sys.exit(f"{split_path} exists; the split is frozen. Use --force only if you mean it.")
    DATA.mkdir(exist_ok=True)
    rng = random.Random(SEED)

    print("loading datasets ...")
    nq = load_dataset("google-research-datasets/nq_open", split="validation")
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")

    nq_idx = sorted(rng.sample(range(len(nq)), PER_SLICE))
    hp_idx = sorted(rng.sample(range(len(hp)), PER_SLICE))
    gsm_idx = sorted(rng.sample(range(len(gsm_test)), PER_SLICE))

    questions: list[dict] = []
    for i in nq_idx:
        row = nq[i]
        questions.append(
            {
                "id": f"nq_{i:05d}",
                "slice": "easy",
                "text": row["question"].strip() + "?",
                "gold": list(row["answer"]),
                "context": None,
            }
        )
    for i in hp_idx:
        row = hp[i]
        paras = [f"{t}: {p}" for t, p in _hotpot_paragraphs(row["context"])]
        questions.append(
            {
                "id": f"hotpot_{i:05d}",
                "slice": "multihop",
                "text": row["question"].strip(),
                "gold": [row["answer"]],
                "context": paras,
                "meta": {
                    "type": row["type"],
                    "level": row["level"],
                    "supporting_titles": sorted(set(row["supporting_facts"]["title"])),
                },
            }
        )
    for i in gsm_idx:
        row = gsm_test[i]
        questions.append(
            {
                "id": f"gsm8k_{i:05d}",
                "slice": "math",
                "text": row["question"].strip(),
                "gold": [_gsm8k_gold(row["answer"])],
                "context": None,
            }
        )

    # Stratified dev/test split, seed-fixed.
    dev: list[str] = []
    test: list[str] = []
    for slice_, n_dev in DEV_PER_SLICE.items():
        ids = [q["id"] for q in questions if q["slice"] == slice_]
        rng.shuffle(ids)
        dev += sorted(ids[:n_dev])
        test += sorted(ids[n_dev:])
    assert len(dev) == 100 and len(test) == 200 and not set(dev) & set(test)

    with (DATA / "questions.jsonl").open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    split_path.write_text(
        json.dumps({"seed": SEED, "dev": dev, "test": test}, indent=1), encoding="utf-8"
    )
    print(f"questions.jsonl: {len(questions)}  dev={len(dev)} test={len(test)}")

    write_corpus(hp)

    # Estimator training data, disjoint from every eval question.
    used_nq, used_hp = set(nq_idx), set(hp_idx)
    nq_pool = [i for i in range(len(nq)) if i not in used_nq]
    hp_pool = [i for i in range(len(hp)) if i not in used_hp]
    est: list[dict] = []
    for i in rng.sample(nq_pool, EST_PER_TASK):
        est.append({"text": nq[i]["question"].strip() + "?", "task": "fact"})
    for i in rng.sample(hp_pool, EST_PER_TASK):
        est.append({"text": hp[i]["question"].strip(), "task": "multihop"})
    for i in rng.sample(range(len(gsm_train)), EST_PER_TASK):
        est.append({"text": gsm_train[i]["question"].strip(), "task": "math"})
    rng.shuffle(est)
    with (DATA / "estimator_train.jsonl").open("w", encoding="utf-8") as fh:
        for row in est:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"estimator_train.jsonl: {len(est)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="overwrite a frozen split")
    ap.add_argument(
        "--corpus-only", action="store_true", help="rebuild only corpus.jsonl and verify its hash"
    )
    args = ap.parse_args()
    if args.corpus_only:
        build_corpus_only()
    else:
        build(args.force)
