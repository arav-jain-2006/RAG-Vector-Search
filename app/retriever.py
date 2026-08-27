from typing import List, Dict, Any, Tuple
from .vector_store import VectorStore
from .graph_store import GraphStore


def _to_dict(router_output: Any) -> dict:
    if isinstance(router_output, dict):
        return router_output
    if hasattr(router_output, "model_dump"):
        return router_output.model_dump()
    if hasattr(router_output, "dict"):
        return router_output.dict()
    return {}


def retrieve_hybrid(
    vector_store: VectorStore,
    graph_store: GraphStore,
    query: str,
    router_output: Any,
    top_k: int = 5,
) -> Tuple[List[dict], List[dict]]:
    """Retrieve from both vector and graph stores, return (vector_results, graph_results)."""
    router_dict = _to_dict(router_output)

    # Vector retrieval
    vector_results = vector_store.query(query, top_k=router_dict.get("top_k", top_k))

    # Graph retrieval
    entities = router_dict.get("entities", [])
    max_hops = router_dict.get("max_hops", 2)
    graph_results = []
    for entity in entities:
        traversals = graph_store.traverse(entity, max_hops=max_hops)
        graph_results.extend(traversals)

    return vector_results, graph_results


def merge_context(
    vector_results: List[dict],
    graph_results: List[dict],
    router_output: Any,
) -> str:
    """Merge vector and graph results into context string for LLM."""
    router_dict = _to_dict(router_output)
    mode = router_dict.get("mode", "hybrid")
    entities = router_dict.get("entities", [])

    context_parts = [f"=== Query: Router mode={mode}, entities={entities} ==="]

    # Vector results
    if vector_results:
        context_parts.append("\n[Vector Search Results]")
        for i, result in enumerate(vector_results.get("documents", [[]])[0]):
            context_parts.append(f"  {i+1}. {result}")

    # Graph results
    if graph_results:
        context_parts.append("\n[Graph Traversal Results]")
        for result in graph_results[:5]:
            context_parts.append(f"  {result.get('path', 'path')}")

    return "\n".join(context_parts)