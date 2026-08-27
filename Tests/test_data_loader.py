"""Test data loader with MultiHopRAG dataset."""
import pytest
from app.data_loader import load_multi_hop_rag_dataset, prepare_vector_data, prepare_graph_triples, sample_rag_pipeline


def test_load_dataset():
    """Test that dataset loads without error."""
    corpus_df, queries_df = load_multi_hop_rag_dataset()
    assert corpus_df is not None
    assert queries_df is not None
    assert len(corpus_df) > 0
    assert len(queries_df) > 0


def test_prepare_vector_data():
    """Test vector data preparation."""
    corpus_df, queries_df = load_multi_hop_rag_dataset()
    vector_data = prepare_vector_data(queries_df, corpus_df)
    assert len(vector_data) > 0
    for text, metadata in vector_data[:3]:
        assert isinstance(text, str)
        assert isinstance(metadata, dict)


def test_prepare_graph_triples():
    """Test graph triple extraction."""
    corpus_df, queries_df = load_multi_hop_rag_dataset()
    triples = prepare_graph_triples(queries_df)
    assert len(triples) > 0
    for source, relation, attrs in triples[:3]:
        assert isinstance(source, str)
        assert isinstance(relation, str)
        assert isinstance(attrs, dict)


def test_sample_pipeline():
    """Test sample pipeline extraction."""
    samples = sample_rag_pipeline(n_samples=3)
    assert len(samples) == 3
    for sample in samples:
        assert "query" in sample
        assert "answer" in sample
        assert "question_type" in sample