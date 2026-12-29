from scripts.gita_ingest import clean, parse_verses


def test_clean_normalizes_unicode_and_adds_spacing():
    assert clean("selﬂess,Krishna") == "selfless, Krishna"


def test_parse_verses_returns_structured_records():
    records = parse_verses(2, "Self-Realization", ["KRISHNA", "1 Verse text"])

    assert records[0]["id"] == "2.1"
    assert records[0]["metadata"]["chapter"] == 2
    assert records[0]["metadata"]["speaker"] == "Krishna"
