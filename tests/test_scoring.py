"""Scoring should forgive formatting, never wording."""
import csv
import json
from pathlib import Path

import pytest

from src.scoring import is_correct, normalise

EVAL = Path(__file__).resolve().parent.parent / "eval"


@pytest.mark.parametrize("text", ["25%", "25 %", "25\u202f%", "**25\u00a0%**"])
def test_percent_formats_are_equal(text):
    assert normalise(text) == "25%"


def test_different_wording_is_still_a_miss():
    test = {"answerable": True, "keywords": ["not covered"]}
    assert not is_correct(test, "Childbirth is excluded.", escalated=False)


def test_every_keyword_is_required():
    test = {"answerable": True, "keywords": ["18", "65"]}
    assert is_correct(test, "18 to 65 years", escalated=False)
    assert not is_correct(test, "from 18 years", escalated=False)


def test_handing_off():
    assert is_correct({"answerable": False}, "", escalated=True)
    assert not is_correct({"answerable": False}, "A guess", escalated=False)
    assert not is_correct({"answerable": True, "keywords": ["18"]}, "18", escalated=True)


def test_published_metrics_match_the_saved_answers():
    tests = {t["id"]: t for t in json.loads((EVAL / "test_set.json").read_text(encoding="utf-8"))}
    with open(EVAL / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok = {r["id"]: is_correct(tests[r["id"]], r["answer"], r["escalated"] == "True") for r in rows}
    answerable = [i for i in ok if tests[i]["answerable"]]
    metrics = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["answer_accuracy"] == pytest.approx(sum(ok[i] for i in answerable) / len(answerable))
    assert metrics["task_completion"] == pytest.approx(sum(ok.values()) / len(ok))
