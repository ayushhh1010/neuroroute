from fractions import Fraction

import pytest

from neuroroute.scoring import (
    contains_match,
    exact_match,
    extract_final_number,
    f1_score,
    normalize_answer,
    numeric_match,
    score,
)


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("The Eiffel Tower!", "eiffel tower"),
        ("  A   cat ", "cat"),
        ("U.S.A.", "usa"),
        ("an Apple, a day", "apple day"),
    ],
)
def test_normalize(raw: str, norm: str) -> None:
    assert normalize_answer(raw) == norm


def test_exact_match_aliases() -> None:
    assert exact_match("Canberra", ["canberra"]) == 1.0
    assert exact_match("the Canberra.", ["Canberra"]) == 1.0
    assert exact_match("Sydney", ["Canberra", "ACT"]) == 0.0
    assert exact_match("ACT", ["Canberra", "ACT"]) == 1.0


def test_f1_partial_overlap() -> None:
    assert f1_score("Barack Obama", ["Barack Hussein Obama"]) == pytest.approx(0.8)
    assert f1_score("nothing", ["something else"]) == 0.0
    assert f1_score("", [""]) == 1.0


def test_contains_match_respects_word_boundaries() -> None:
    assert contains_match("It is Canberra, Australia.", ["Canberra"]) == 1.0
    assert contains_match("Canberran politics", ["Canberra"]) == 0.0


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The answer is 42.", Fraction(42)),
        ("We get 3,600 dollars", Fraction(3600)),
        ("Step 1: 5 + 7 = 12. Step 2: 12 * 2 = 24", Fraction(24)),
        ("#### 18", Fraction(18)),
        ("Final answer: 7. Check: 7 * 3 = 21", Fraction(7)),
        ("x = -3.5", Fraction(-7, 2)),
        ("half is 1/2", Fraction(1, 2)),
        ("no numbers here", None),
    ],
)
def test_extract_final_number(text: str, value: Fraction | None) -> None:
    assert extract_final_number(text) == value


def test_numeric_match() -> None:
    assert numeric_match("so she earns $18 every day", ["18"]) == 1.0
    assert numeric_match("18.0", ["18"]) == 1.0
    assert numeric_match("17", ["18"]) == 0.0
    assert numeric_match("", ["18"]) == 0.0


def test_score_dispatch() -> None:
    assert score("math", "#### 5", ["5"])["correct"] == 1.0
    qa = score("easy", "Canberra", ["Canberra"])
    assert qa["correct"] == 1.0 and qa["em"] == 1.0
    assert score("easy", "x", None) == {}
