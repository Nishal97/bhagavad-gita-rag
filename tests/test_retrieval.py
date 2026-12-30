import pytest

from scripts import index_documents
from scripts.retrieval import MAX_DISTANCE, candidates, extract_verse_reference, format_passages


class FakeStore:
    """Returns a fixed ranking for each query: {query: [(id, distance), ...]}."""

    def __init__(self, rankings=None, count=0):
        self.rankings, self._count = rankings or {}, count

    def count(self):
        return self._count

    def search(self, query, n_results=5):
        rows = self.rankings.get(query, [])[:n_results]
        return {
            "ids": [[r for r, _ in rows]],
            "documents": [[f"text {r}" for r, _ in rows]],
            "metadatas": [[{"type": "verse", "chapter": 2, "verse": 47} for _ in rows]],
            "distances": [[d for _, d in rows]],
        }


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


def ids(passages):
    return [p["id"] for p in passages]


def test_weak_matches_are_kept_unless_strict():
    store = FakeStore({"q": [("near", 1.0), ("far", MAX_DISTANCE + 0.1)]})
    assert ids(candidates(store, "q")) == ["near", "far"]
    assert ids(candidates(store, "q", strict=True)) == ["near"]


def test_extra_searches_never_push_out_the_questions_own_matches():
    store = FakeStore({
        "q": [(f"own{n}", 1.0) for n in range(9)],
        "theme": [("own0", 0.1), ("new", 0.2), ("spare", 0.3)],
    })
    assert ids(candidates(store, "q", ["theme"])) == ["own0", "own1", "own2", "own3", "new"]


def test_passages_are_labelled_with_their_verse():
    store = FakeStore({"q": [("2.47", 1.0)]})
    assert format_passages(candidates(store, "q")) == "[Verse 2.47] text 2.47"


@pytest.mark.parametrize(("count", "builds"), [(0, 1), (5, 0)])
def test_only_an_empty_index_is_built(monkeypatch, count, builds):
    calls = []
    monkeypatch.setattr(index_documents, "build_index", lambda s, r: calls.append(r) or len(r))
    index_documents.ensure_index(FakeStore(count=count))
    assert len(calls) == builds
