"""Test vector store operations (requires Sentence-Transformers)."""
import pytest
from app.vector_store import VectorStore


def test_vector_store_init():
    """Test VectorStore initialization."""
    vs = VectorStore(persist_dir="./storage/chroma/test_init")
    assert vs is not None
    assert vs.collection is not None


def test_vector_store_ingest_and_query():
    """Test ingesting texts and querying."""
    vs = VectorStore(persist_dir="./storage/chroma/test_query")
    texts = [
        "Premium Plan includes Priority Support.",
        "Premium Plan costs $99/month.",
        "Business Plan costs $199/month.",
    ]
    vs.ingest(texts)
    results = vs.query("What does Premium Plan cost?", top_k=2)
    assert results is not None
    assert len(results["documents"][0]) > 0