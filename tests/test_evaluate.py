import json

import pytest

from scripts import evaluate
from scripts.config import ROOT

QUESTIONS = evaluate.load_questions()
DOCUMENTS = {
    r["id"]: r["document"]
    for r in json.loads((ROOT / "records.json").read_text(encoding="utf-8"))
}


def test_there_are_50_different_questions():
    assert len(QUESTIONS) == 50
    assert len({q["id"] for q in QUESTIONS}) == len({q["question"] for q in QUESTIONS}) == 50


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_question_can_be_answered_from_the_text(question):
    for fact in question["facts"]:
        assert evaluate.has_fact(question["answer"], fact)
        for source in question["sources"]:                # each source is enough on its own
            assert evaluate.has_fact(DOCUMENTS[source], fact), (source, fact)
    # Repeating the question back must not count as a correct answer.
    assert not evaluate.correct({"answer": question["question"]}, question)


@pytest.mark.parametrize(("text", "wordings", "expected"), [
    ("He blew the Pāñchajanya!", ["Panchajanya"], True),
    ("It lasts 1,000 yugas.", ["thousand", "1000"], True),
    ("Fruits and flowers", ["fruit"], True),
    ("sunlight", ["sun"], False),
    ("windless", ["wind"], False),
])
def test_has_fact(text, wordings, expected):
    assert evaluate.has_fact(text, wordings) is expected


def test_scores():
    reference = {"facts": [["lust"], ["anger"], ["greed"]], "sources": ["16.21"]}
    partial = {"answer": "Lust and anger.", "context": "before\n\nthe verse\n\nafter"}
    assert evaluate.fact_recall(partial, reference) == pytest.approx(2 / 3)
    assert evaluate.correct(partial, reference) == 0
    assert evaluate.correct({"answer": "Lust, anger and greed."}, reference) == 1
    assert evaluate.correct({}, reference) == 0           # the app failed, so there is no answer
    assert evaluate.make_retrieval_score({"16.21": "the verse"})(partial, reference) == 1
    assert evaluate.make_retrieval_score({"16.21": "missing"})(partial, reference) == 0
