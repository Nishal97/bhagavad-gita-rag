"""Index records.json into Chroma. Rebuilds the collection from scratch each run."""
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


def load_records():
    if not RECORDS_PATH.exists():
        raise SystemExit(f"{RECORDS_PATH} not found. Run gita_ingest.py first.")
    return json.loads(RECORDS_PATH.read_text(encoding="utf-8"))


def ensure_index(store):
    """Build the index if it is empty. An existing index is never replaced here."""
    count = store.count()
    if count == 0:
        records = load_records()
        print(f"No index yet. Building it from {RECORDS_PATH}; this can take a minute or two...")
        print(f"indexed {build_index(store, records)} records")
    elif RECORDS_PATH.exists() and count != len(records := load_records()):
        print(f"WARNING: the index has {count} records but {RECORDS_PATH} has {len(records)}. "
              "Run index_documents.py to rebuild it.")


if __name__ == "__main__":
    records = load_records()
    store = ChromaVectorStore(collection_name=COLLECTION, persist_directory=str(DB_PATH))
    n = build_index(store, records)
    print(f"indexed {n} of {len(records)} records into '{COLLECTION}' at {DB_PATH}")