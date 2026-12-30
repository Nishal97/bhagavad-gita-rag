import pytest

from scripts import index_documents
from scripts.retrieval import MAX_DISTANCE, NO_PASSAGES, extract_verse_reference, get_context


class FakeStore:
    def __init__(self, distance=1.0, count=0):
        self.distance, self._count = distance, count

    def count(self):
        return self._count

    def get_record(self, record_id):
        return {"id": record_id, "document": "exact text"} if record_id == "2.47" else None

    def search(self, query, n_results=5):
        return {"ids": [["3.1"]], "documents": [["search text"]], "distances": [[self.distance]]}


@pytest.mark.parametrize("question", [
    "What does 2.47 say?",
    "BG 2:47",
    "chapter 2 verse 47",
    "Chapter 2, verse 47",
    "chapter 2, v. 47",
    "ch. 2 v47",
    "Chapter 2 - Verse 47",
    "chapter 2 and verse 47",
    "chapter 2:47",
    "chapter 2 . 47",
    "verse 47 of chapter 2",
    "Verse 47, Chapter 2",
    "explain shloka 47 from chapter 2 please",
])
def test_verse_reference_formats(question):
    assert extract_verse_reference(question) == (2, 47)


@pytest.mark.parametrize("question", [
    "What is karma yoga?",
    "What does chapter 12 say about devotion?",
    "Compare chapter 2 and chapter 3",
    "In chapter 2, 3 ideas stand out",
])
def test_no_verse_reference(question):
    assert extract_verse_reference(question) is None


def test_weak_matches_are_dropped():
    assert get_context(FakeStore(MAX_DISTANCE + 0.1), "Best pizza in London?") == NO_PASSAGES


def test_good_matches_are_kept():
    assert get_context(FakeStore(), "What is duty?") == "search text"


def test_exact_verse_is_kept_when_search_is_weak():
    context = get_context(FakeStore(MAX_DISTANCE + 0.1), "chapter 2, verse 47")
    assert context == "[Exact verse 2.47] exact text"


@pytest.mark.parametrize(("count", "builds"), [(0, 1), (5, 0)])
def test_only_an_empty_index_is_built(monkeypatch, count, builds):
    calls = []
    monkeypatch.setattr(index_documents, "build_index", lambda s, r: calls.append(r) or len(r))
    index_documents.ensure_index(FakeStore(count=count))
    assert len(calls) == builds
