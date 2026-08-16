from pathlib import Path

import chromadb

DATA_DIR = Path(__file__).resolve().parent / "data"
CHROMA_PATH = str(DATA_DIR / "chroma_db")
COLLECTION_NAME = "comprehensive_rules"

_client = None


def get_client():
    global _client
    if _client is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_collection():
    return get_client().get_or_create_collection(name=COLLECTION_NAME)


def build_database(chunks, embeddings, metadata):
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    chunk_ids = [f"chunk_{index}" for index in range(len(chunks))]

    batch = 1000
    for start in range(0, len(chunks), batch):
        end = start + batch
        collection.add(
            ids=chunk_ids[start:end],
            documents=chunks[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadata[start:end],
        )
    return collection


def database_ready():
    try:
        return get_collection().count() > 0
    except Exception:
        return False
