import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from .config import settings
from .vector_store import VectorStore
from .graph_store import GraphStore
from .router import RouterOutput
from .retriever import retrieve_hybrid, merge_context
from .generator import generate_answer

import gradio as gr
from .ui import create_ui

app = FastAPI(
    title="Hybrid RAG API",
    description="Hybrid RAG system combining Vector Search (ChromaDB) and Knowledge Graph (NetworkX) with Gemini",
    version="0.1.0",
)

# Mount Gradio UI at /ui
app = gr.mount_gradio_app(app, create_ui(), path="/ui")

_vector_store: Optional[VectorStore] = None
_graph_store: Optional[GraphStore] = None

def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(persist_dir=settings.chroma_persist_dir)
    return _vector_store


def get_graph_store() -> GraphStore:
    global _graph_store
    if _graph_store is None:
        _graph_store = GraphStore()
    return _graph_store


class QueryRequest(BaseModel):
    query: str = Field(..., description="User query text")
    mode: Optional[str] = Field(None, description="Optional override: vector | graph | hybrid. If omitted, LLM router automatically selects mode and extracts entities.")
    top_k: Optional[int] = Field(None, ge=1, le=20)
    max_hops: Optional[int] = Field(None, ge=1, le=5)


class QueryResponse(BaseModel):
    query: str
    mode: str
    context: str
    answer: str


class IngestRequest(BaseModel):
    documents: List[str] = Field(..., description="List of document texts to ingest")


@app.get("/")
def read_root():
    return {"message": "Welcome to Hybrid RAG API", "status": "online"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "environment": settings.environment}


@app.post("/ingest")
def ingest_data(request: IngestRequest):
    """Ingest text documents into vector store and extract triples for graph store."""
    try:
        from .ingestion import extract_entities_and_relations

        vs = get_vector_store()
        gs = get_graph_store()

        vs.ingest(request.documents)

        triples_added = 0
        for doc in request.documents:
            entities, triples = extract_entities_and_relations(doc)
            if triples:
                gs.add_triples(triples)
                triples_added += len(triples)

        return {
            "status": "success",
            "ingested_documents": len(request.documents),
            "triples_added": triples_added,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/load-dataset")
def load_dataset(limit: int = 50):
    """Load MultiHopRAG dataset documents into vector store and graph store."""
    try:
        from .data_loader import ingest_dataset_into_stores

        result = ingest_dataset_into_stores(
            vector_store=get_vector_store(),
            graph_store=get_graph_store(),
            limit=limit,
        )
        return {
            "status": "success",
            "dataset": "MultiHopRAG",
            **result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/seed-sample-data")
def seed_sample_data(limit: int = 50):
    """Seed MultiHopRAG dataset documents into vector and graph stores."""
    return load_dataset(limit=limit)


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    try:
        from .router import route_query

        # Dynamically route query using Gemini LLM Router
        router_output = route_query(request.query)

        # Apply optional user overrides if provided
        if request.mode:
            router_output.mode = request.mode
        if request.top_k:
            router_output.top_k = request.top_k
        if request.max_hops:
            router_output.max_hops = request.max_hops

        vector_results, graph_results = retrieve_hybrid(
            vector_store=get_vector_store(),
            graph_store=get_graph_store(),
            query=request.query,
            router_output=router_output,
            top_k=router_output.top_k,
        )

        context = merge_context(vector_results, graph_results, router_output)
        answer = generate_answer(context=context, question=request.query)

        return QueryResponse(
            query=request.query,
            mode=router_output.mode,
            context=context,
            answer=answer,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def main():
    """CLI entrypoint for running the server."""
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()