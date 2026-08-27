"""Test graph store operations."""
import pytest
from app.graph_store import GraphStore


def test_graph_store_init():
    """Test GraphStore initialization."""
    gs = GraphStore()
    assert gs is not None
    assert gs.graph is not None


def test_graph_store_add_triples():
    """Test adding triples to graph."""
    gs = GraphStore()
    triples = [
        ("Premium Plan", "includes", {"target": "Priority Support"}),
        ("Priority Support", "response_time", {"value": "4 hours"}),
    ]
    gs.add_triples(triples)
    assert gs.graph.number_of_nodes() > 0
    assert gs.graph.number_of_edges() > 0


def test_graph_store_traverse():
    """Test graph traversal."""
    gs = GraphStore()
    triples = [
        ("Premium Plan", "includes", {"target": "Priority Support"}),
        ("Priority Support", "response_time", {"value": "4 hours"}),
    ]
    gs.add_triples(triples)
    results = gs.traverse("Premium Plan", max_hops=2)
    assert len(results) > 0
    assert any("Premium Plan" in r.get("path", "") for r in results)