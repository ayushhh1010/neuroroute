"""Every prompt NeuroRoute sends, in one place so they can be reviewed and versioned.

Changing any string here changes cache keys, so results files record PROMPT_VERSION.
"""

from __future__ import annotations

from neuroroute.llm.base import Message

PROMPT_VERSION = "v1"

SHORT_ANSWER = (
    "You answer questions with the shortest correct answer: a name, number, date, yes/no or "
    "short phrase. Do not explain. Do not write a full sentence."
)

FIXED_PIPELINE = (
    "Answer the user's question. If it is a math word problem, reason step by step briefly and "
    "end with a line 'Final answer: <number>'. Otherwise reply with only the short answer (a "
    "name, number, date, yes/no or short phrase) and no explanation."
)

RAG = (
    "Answer the question using the passages. The answer may need facts from two passages. "
    "Reply with only the short answer (a name, number, date, yes/no or short phrase), no "
    "explanation. If the passages do not contain it, answer from your own knowledge."
)

PROGRAM_OF_THOUGHT = (
    "Solve the math word problem by writing a short Python 3 program that computes the answer "
    "and prints only the final numeric answer. Use plain arithmetic (the math module is "
    "allowed). Do not read input or files. Reply with only the code in one ```python block."
)

CHAIN_OF_THOUGHT_MATH = (
    "Solve the math word problem. Reason step by step concisely, then end with a final line "
    "exactly of the form 'Final answer: <number>' with no units."
)

VERIFY = (
    "You are a strict answer checker. Judge whether the proposed answer to the question is "
    "correct. Use the passages if given, and your own knowledge. For math, re-solve the problem "
    "yourself and compare. Reply with one line only: 'P(correct) = <number between 0 and 1>'."
)

VISION = (
    "Look at the image and answer the user's question about it. Be concise: give the answer "
    "first in one short sentence. If the question is empty, describe the image in one sentence."
)


def fixed_pipeline(question: str) -> list[Message]:
    return [Message(role="system", content=FIXED_PIPELINE), Message(role="user", content=question)]


def closed_book(question: str) -> list[Message]:
    return [Message(role="system", content=SHORT_ANSWER), Message(role="user", content=question)]


def rag(question: str, passages: list[str]) -> list[Message]:
    ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return [
        Message(role="system", content=RAG),
        Message(role="user", content=f"Passages:\n{ctx}\n\nQuestion: {question}"),
    ]


def program_of_thought(question: str) -> list[Message]:
    return [
        Message(role="system", content=PROGRAM_OF_THOUGHT),
        Message(role="user", content=question),
    ]


def chain_of_thought_math(question: str) -> list[Message]:
    return [
        Message(role="system", content=CHAIN_OF_THOUGHT_MATH),
        Message(role="user", content=question),
    ]


def verify(question: str, answer: str, passages: list[str] | None = None) -> list[Message]:
    parts = []
    if passages:
        parts.append("Passages:\n" + "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages)))
    parts.append(f"Question: {question}")
    parts.append(f"Proposed answer: {answer}")
    return [
        Message(role="system", content=VERIFY),
        Message(role="user", content="\n\n".join(parts)),
    ]


def vision(question: str) -> list[Message]:
    return [Message(role="system", content=VISION), Message(role="user", content=question or "")]
