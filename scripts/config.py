"""Shared paths and names. Every script imports these, so they can't drift apart."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # the folder that contains scripts/ and data/
RAW_PDF = ROOT / "data" / "raw" / "gita_raw_source_file.pdf"
LOCAL_RECORDS_PATH = ROOT / "data" / "processed" / "records.json"   # output of gita_ingest.py
# A fresh clone has no data/ folder, so fall back to the copy committed in the repo.
RECORDS_PATH = LOCAL_RECORDS_PATH if LOCAL_RECORDS_PATH.exists() else ROOT / "records.json"
DB_PATH = ROOT / "data" / "chroma_db"                          # the Chroma database folder
COLLECTION = "gita"
QUESTIONS_PATH = ROOT / "evals" / "questions.json"             # used by evaluate.py
