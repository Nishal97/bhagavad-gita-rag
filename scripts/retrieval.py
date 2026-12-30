"""Find the passages that go into the prompt."""
import re

# Chroma distance: lower means a closer match. In a check of 48 questions, every question about
# the Gita had a match below 1.6 and most unrelated ones did not. The two groups overlap between
# about 1.4 and 1.6, so the system prompt also tells the model to say when the answer isn't there.
MAX_DISTANCE = 1.6

OWN_RESULTS = 4         # passages from searching the question itself
EXTRA_RESULTS = 2       # passages from each search phrase the model suggests

NO_PASSAGES = "(No relevant passages were found.)"

_CHAPTER = r"\b(?:chapter|ch\.?)\s*(?P<chapter>\d{1,2})\b"
_VERSE = r"\b(?:verses?|vv?\.?|shlokas?|slokas?)\s*(?P<verse>\d{1,3})\b"
_REFERENCE_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        rf"{_CHAPTER}[\s,;:.–-]*(?:and\s+)?{_VERSE}",                     # chapter 2, verse 47
        rf"{_VERSE}[\s,;:.–-]*(?:(?:of|in|from)\s+)?(?:the\s+)?{_CHAPTER}",  # verse 47 of chapter 2
        r"\b(?P<chapter>\d{1,2})\.(?P<verse>\d{1,3})\b",                  # 2.47
        r"\b(?P<chapter>\d{1,2})\s*:\s*(?P<verse>\d{1,3})\b",             # 2:47
        rf"{_CHAPTER}\s*[:.]\s*(?P<verse>\d{{1,3}})\b",                   # chapter 2 . 47
    )
)


def extract_verse_reference(question: str) -> tuple[int, int] | None:
    for pattern in _REFERENCE_PATTERNS:
        match = pattern.search(question)
        if match:
            return int(match["chapter"]), int(match["verse"])
    return None


def exact_verse(store, reference: tuple[int, int]) -> dict | None:
    chapter, verse = reference
    return store.get_record(f"{chapter}.{verse}")


def candidates(store, question: str, searches=(), strict=False) -> list[dict]:
    """Return the question's own closest passages, then the best new ones from each extra search.

    Weak matches are only dropped when strict is set, for questions that look unrelated to the Gita.
    """
    records: dict[str, dict] = {}
    for query, wanted in ((question, OWN_RESULTS), *((s, EXTRA_RESULTS) for s in searches)):
        results = store.search(query, n_results=wanted)
        for record_id, document, metadata, distance in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0],
            results["distances"][0],
        ):
            if not strict or distance <= MAX_DISTANCE:
                records.setdefault(
                    record_id, {"id": record_id, "document": document, "metadata": metadata})
    return list(records.values())


def label(passage: dict) -> str:
    """Say where a passage comes from, so that the model can name the verse it quotes."""
    meta = passage["metadata"]
    kind = meta.get("type")
    if kind == "verse":
        return f"Verse {meta['chapter']}.{meta['verse']}"
    if kind in ("commentary", "note"):
        return f"{kind.title()} on chapter {meta['chapter']}"
    return str(kind or "passage").title()


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{label(p)}] {p['document']}" for p in passages)
