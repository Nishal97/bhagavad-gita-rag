"""Index data/processed/records.json into Chroma. Rebuilds the collection from scratch each run."""
import json

try:
    from .config import COLLECTION, DB_PATH, RECORDS_PATH
    from .datastore import ChromaVectorStore
except ImportError:
    from config import COLLECTION, DB_PATH, RECORDS_PATH
    from datastore import ChromaVectorStore

BATCH = 200


def build_index(store, records):
    try:                                              # start clean so the index always matches records.json
        store.client.delete_collection(store.collection.name)
    except Exception:
        pass
    store.collection = store.client.get_or_create_collection(name=COLLECTION)
    for i in range(0, len(records), BATCH):
        batch = records[i:i + BATCH]
        store.upsert_documents(
            documents=[r["document"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
            ids=[r["id"] for r in batch],
        )
    return store.count()


if __name__ == "__main__":
    if not RECORDS_PATH.exists():
        raise SystemExit(f"{RECORDS_PATH} not found. Run gita_ingest.py first.")
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    store = ChromaVectorStore(collection_name=COLLECTION, persist_directory=str(DB_PATH))
    n = build_index(store, records)
    print(f"indexed {n} of {len(records)} records into '{COLLECTION}' at {DB_PATH}")