"""Find the passages that go into the prompt."""
import re

# Chroma distance: lower means a closer match. In a check of 48 questions, every question about
# the Gita had a match below 1.6 and most unrelated ones did not. The two groups overlap between
# about 1.4 and 1.6, so the system prompt also tells the model to say when the answer isn't there.
MAX_DISTANCE = 1.6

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


def get_context(store, question: str) -> str:
    reference = extract_verse_reference(question)
    documents: list[str] = []
    seen_ids: set[str] = set()

    if reference:
        chapter, verse = reference
        record = store.get_record(f"{chapter}.{verse}")
        if record:
            seen_ids.add(record["id"])
            documents.append(f"[Exact verse {chapter}.{verse}] {record['document']}")

    results = store.search(question, n_results=4)
    for record_id, document, distance in zip(
        results["ids"][0], results["documents"][0], results["distances"][0]
    ):
        if record_id not in seen_ids and distance <= MAX_DISTANCE:
            seen_ids.add(record_id)
            documents.append(document)

    return "\n\n".join(documents) or NO_PASSAGES
