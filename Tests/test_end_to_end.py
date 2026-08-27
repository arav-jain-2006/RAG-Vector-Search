"""End-to-end test with sample documents."""
import tempfile
import os
from pathlib import Path
from app.config import settings
from app.vector_store import VectorStore
from app.graph_store import GraphStore
from app.ingestion import ingest_documents
from app.retriever import retrieve_hybrid, merge_context
from app.router import RouterOutput


def test_full_pipeline():
    """Test the full RAG pipeline with sample data."""
    # Create sample document
    doc_text = """Premium Plan includes Priority Support.
Premium Plan costs $99/month.
Priority Support provides responses within 4 hours.
Business Plan costs $199/month."""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(doc_text)
        tmp_path = f.name
    
    try:
        # Initialize stores
        vs = VectorStore(persist_dir="./storage/chroma/test_e2e")
        gs = GraphStore()
        
        # Ingest to vector store
        vs.ingest([doc_text])
        
        # Ingest to graph store
        graph_texts, gs = ingest_documents([tmp_path], gs)
        
        # Router output (simulated)
        router_output = RouterOutput(
            mode="hybrid",
            entities=["Premium Plan", "Priority Support"],
            top_k=3,
            max_hops=2,
        )
        
        # Retrieve from both
        vector_results, graph_results = retrieve_hybrid(vs, gs, "What support do I get with Premium Plan?", router_output)
        
        # Merge context
        context = merge_context(vector_results, graph_results, router_output)
        assert context is not None
        assert "Premium Plan" in context
        assert "Priority Support" in context
        
        # Generate answer
        from app.generator import generate_answer
        question = "What support do I get with the Premium Plan and how much does it cost?"
        answer = generate_answer(context, question)
        assert answer is not None
        assert len(answer) > 0
        
        print(f"Answer: {answer}")
        
    finally:
        os.unlink(tmp_path)