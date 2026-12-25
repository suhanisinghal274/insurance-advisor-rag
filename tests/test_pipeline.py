"""End-to-end checks with offline embeddings and a mock model (EMBEDDING_BACKEND=tfidf LLM_BACKEND=mock)."""
import json

import pytest

from src import config
from src.ingest import load_sections
from src.rag import AdvisorAssistant


@pytest.fixture(scope="module")
def bot():
    if config.EMBEDDING_BACKEND != "tfidf" or config.LLM_BACKEND != "mock":
        pytest.skip("needs EMBEDDING_BACKEND=tfidf and LLM_BACKEND=mock")
    return AdvisorAssistant(persist=False)


def test_every_expected_section_exists():
    ids = {c["id"] for c in load_sections()}
    tests = json.loads(config.TEST_SET.read_text(encoding="utf-8"))
    assert {t["expected_section"] for t in tests if t["answerable"]} <= ids


def test_answers_from_the_right_section(bot):
    out = bot.answer("What is the entry age range for TermShield term life?")
    assert not out["escalated"]
    assert "term_life::2. Eligibility" in [s["id"] for s in out["sources"]]


def test_low_confidence_goes_to_a_person(bot, monkeypatch):
    hit = {"id": "x", "policy": "P", "section": "S", "text": "t", "score": 0.01}
    monkeypatch.setattr(bot, "retrieve", lambda question: [hit])
    monkeypatch.setattr(type(bot.llm), "__call__", lambda self, prompt: pytest.fail("the model must not be called"))
    assert bot.answer("anything")["escalated"]
