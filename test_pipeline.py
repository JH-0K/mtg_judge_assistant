"""Offline sanity tests: chunking, metadata, ChromaDB storage/retrieval, cards.

Uses hash-based stand-in embeddings so the tests run without downloading the
sentence-transformers model. The real app uses all-MiniLM-L6-v2.
"""
import json
import hashlib
from pathlib import Path

import rag
import database
import cards


def fake_embed(texts):
    """Deterministic stand-in embeddings: hashed bag-of-words, stopwords dropped."""
    vectors = []
    for text in texts:
        vector = [0.0] * 512
        for word in text.lower().split():
            word = word.strip(".,")
            if len(word) <= 3:
                continue  # skip stopword-ish tokens
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        vectors.append([v / norm for v in vector])
    return vectors


def test_chunking():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = rag.split_text_into_chunks(text, chunk_size=300, overlap=50)
    assert all(len(c.split()) <= 300 for c in chunks)
    # Overlap: end of chunk 0 appears at start of chunk 1
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]
    print(f"chunking ok — {len(chunks)} chunks with overlap")


def test_metadata():
    sample = "601.2. To cast a spell is to take it from where it is. 601.2a A player first moves the card."
    chunks, metadata = rag.chunk_documents(sample)
    assert "601.2" in metadata[0]["rules"] and "601.2a" in metadata[0]["rules"]
    assert metadata[0]["source"] == "MTG Comprehensive Rules"
    print("metadata ok —", metadata[0]["rules"])


def test_database_roundtrip():
    docs = [
        "601.2. To cast a spell is to take it from where it is and put it on the stack.",
        "The library is open until midnight during the semester.",
        "506.4. A permanent is removed from combat if it leaves the battlefield.",
    ]
    metas = [{"source": "test", "chunk_number": i, "rules": ""} for i in range(len(docs))]
    database.build_database(docs, fake_embed(docs), metas)
    assert database.database_ready()
    results = database.get_collection().query(
        query_embeddings=fake_embed(["how do I cast a spell onto the stack"]),
        n_results=2,
    )
    assert "cast a spell" in results["documents"][0][0]
    print("chromadb ok — top result:", results["documents"][0][0][:50], "…")


def test_cards(tmp=Path("data")):
    tmp.mkdir(exist_ok=True)
    sample = [
        {"name": "Lightning Bolt", "mana_cost": "{R}", "type_line": "Instant",
         "oracle_text": "Lightning Bolt deals 3 damage to any target."},
        {"name": "Fable of the Mirror-Breaker // Reflection of Kiki-Jiki",
         "type_line": "Enchantment — Saga // Creature", "oracle_text": "..."},
    ]
    cards.CARD_INDEX_FILE.write_text(json.dumps(sample))
    assert cards.load_cards()
    assert cards.get_card("lightning bolt")["name"] == "Lightning Bolt"
    assert cards.get_card("lightnig bolt") is not None          # fuzzy
    assert cards.get_card("Fable of the Mirror-Breaker") is not None  # front face
    found, missing = cards.extract_referenced("[[Lightning Bolt]] vs [[Fake Card XYZ]]")
    assert len(found) == 1 and missing == ["Fake Card XYZ"]
    print("cards ok —", cards.format_card(found[0]).splitlines()[0])


if __name__ == "__main__":
    test_chunking()
    test_metadata()
    test_database_roundtrip()
    test_cards()
    print("ALL TESTS PASSED")
