"""Embedding utilities.

Uses the same sentence embedding model as class (all-MiniLM-L6-v2 via
sentence-transformers). The model is loaded lazily and cached so the
Streamlit app doesn't reload it on every rerun.
"""

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None


def get_embedding_model():
    """Load the sentence embedding model once and reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def create_embeddings(texts):
    """Generate embeddings for a list of texts.

    Returns a list of vectors (list[list[float]]) ready for ChromaDB.
    """
    model = get_embedding_model()
    return model.encode(texts, show_progress_bar=True).tolist()


def embed_question(question):
    """Generate a single embedding for a user question."""
    model = get_embedding_model()
    return model.encode(question).tolist()
