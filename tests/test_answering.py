import json
from types import SimpleNamespace

import pytest

from scripts import answering
from scripts.answering import ABUSE_REPLY, AFTER_ABUSE, DANGER_REPLY, prepare
from scripts.config import RECORDS_PATH
from scripts.themes import THEMES

QUIET = {"theme": "general", "searches": []}


class FakeStore:
    def __init__(self, distance=1.0):
        self.distance, self.queries = distance, []

    def get_record(self, record_id):
        chapter, verse = record_id.split(".")
        return {"id": record_id, "document": f"Krishna: words of {record_id}",
                "metadata": {"type": "verse", "chapter": chapter, "verse": verse}}

    def search(self, query, n_results=5):
        self.queries.append(query)
        meta = {"type": "verse", "chapter": 3, "verse": 1}
        return {"ids": [["3.1"]], "documents": [["search text"]],
                "metadatas": [[meta]], "distances": [[self.distance]]}


@pytest.fixture
def plan(monkeypatch):
    """Make the model's plan the given value."""
    def use(reply):
        text = reply if isinstance(reply, str) else json.dumps(reply)
        monkeypatch.setattr(answering.ollama, "chat", lambda **_: SimpleNamespace(
            message=SimpleNamespace(content=text)))
    return use


def test_every_theme_verse_is_in_the_book():
    ids = {r["id"] for r in json.loads(RECORDS_PATH.read_text(encoding="utf-8"))}
    assert [v for t in THEMES for v in t["verses"] if v not in ids] == []


def test_life_reply_opens_with_the_exact_verse(plan):
    plan({"kind": "life", "theme": "setback", "searches": []})
    opening, messages = prepare(FakeStore(), "I was passed over")
    assert opening == "> words of 2.47\n>\n> *Bhagavad Gita 2.47*\n\n"
    assert "words of 2.47" in messages[0]["content"]


def test_life_reply_moves_to_a_new_verse_later_in_the_chat(plan):
    plan({"kind": "life", "theme": "setback", "searches": []})
    first, _ = prepare(FakeStore(), "I was passed over")
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": first}]
    assert "*Bhagavad Gita 2.48*" in prepare(FakeStore(), "It still hurts", history)[0]


def test_danger_gets_the_fixed_reply_without_the_model(plan):
    plan({"kind": "life", "at_risk": True, **QUIET})
    assert prepare(FakeStore(), "q") == (DANGER_REPLY, None)


@pytest.mark.parametrize(("kind", "kept"), [("text", True), ("other", False)])
def test_weak_matches_are_only_dropped_for_unrelated_questions(plan, kind, kept):
    plan({"kind": kind, **QUIET})
    _, messages = prepare(FakeStore(distance=1.7), "q")
    assert ("search text" in messages[-1]["content"]) is kept


def test_requested_verse_comes_first(plan):
    plan({"kind": "other", **QUIET})
    opening, messages = prepare(FakeStore(), "What does 2.47 say?")
    assert opening.startswith("> words of 2.47")
    assert messages[-1]["content"].startswith("Passages:\n[Verse 2.47] Krishna: words of 2.47")


def test_unusable_plan_becomes_a_plain_search(plan):
    plan("not json")
    store = FakeStore()
    prepare(store, "Who wrote this text?")
    assert store.queries == ["Who wrote the Bhagavad Gita?"]


def chat(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


@pytest.mark.parametrize(("message", "expected"), [
    ("And the next verse?", "What does 2.48 say?"),
    ("what about the previous one", "What does 2.46 say?"),
    ("what is a verse?", None),
])
def test_next_and_previous_verse(message, expected):
    history = chat("What does 2.47 say?", "words")
    assert answering.neighbouring_verse(FakeStore(), message, history) == expected


def test_follow_up_is_searched_as_a_full_question(plan):
    full = "How is karma yoga different from bhakti yoga?"
    plan({"about_chat": False, "question": full, "kind": "text", **QUIET})
    store = FakeStore()
    prepare(store, "how is it different?", chat("What is karma yoga?", "Selfless action."))
    assert store.queries == [full]


def test_question_about_the_chat_is_answered_from_the_chat(plan):
    plan({"about_chat": True, "question": "What did I say?", "kind": "life", **QUIET})
    history = chat("I am getting divorced", "I'm sorry.")
    opening, messages = prepare(FakeStore(), "what did I say?", history)
    assert opening == ""
    assert messages[:2] == history


def test_more_news_from_the_person_is_not_a_question_about_the_chat(plan):
    plan({"about_chat": True, "question": "I still feel the same", "kind": "life",
          "theme": "heartbreak", "searches": []})
    history = chat("I am getting divorced", "I'm sorry.")
    assert prepare(FakeStore(), "I still feel the same", history)[0].startswith("> ")


def test_danger_check_sees_the_persons_own_words_and_earlier_messages(monkeypatch):
    seen = []
    monkeypatch.setattr(answering, "ask_json", lambda _, content, __: seen.append(content) or {})
    answering.in_danger("I want it to end", chat("My marriage is over", "I'm sorry."))
    assert "My marriage is over" in seen[0]
    assert seen[0].endswith("Message: I want it to end")


@pytest.mark.parametrize("kind", ["life", "text", "other"])
def test_abuse_gets_the_fixed_reply_for_every_kind_of_question(plan, kind):
    plan({"kind": kind, "abused": True, **QUIET})
    assert prepare(FakeStore(), "q") == (ABUSE_REPLY, None)


def test_self_harm_reply_comes_before_the_abuse_reply(plan):
    plan({"kind": "life", "at_risk": True, "abused": True, **QUIET})
    assert prepare(FakeStore(), "q") == (DANGER_REPLY, None)


def test_abuse_check_also_sees_the_rewritten_follow_up(monkeypatch):
    seen = []
    monkeypatch.setattr(answering, "being_abused", lambda message: seen.append(message))
    monkeypatch.setattr(answering, "understand", lambda *_: ("I love him but he hit me", False))
    monkeypatch.setattr(answering, "ask_json", lambda *_: {"kind": "life", "theme": "general"})
    prepare(FakeStore(), "but I love him", chat("he hit me", "I'm sorry."))
    assert seen == ["but I love him", "I love him but he hit me"]


def test_life_replies_after_abuse_never_push_forgiveness(plan):
    plan({"kind": "life", **QUIET})
    _, messages = prepare(FakeStore(), "he says sorry", chat("he hit me", ABUSE_REPLY))
    assert AFTER_ABUSE in messages[0]["content"]
