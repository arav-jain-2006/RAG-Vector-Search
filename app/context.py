from typing import List, Dict, Any


def format_context(vector_results: List[dict], graph_results: List[dict], router_output: dict) -> str:
    """Format combined context for Gemini prompt."""
    mode = router_output.get("mode", "hybrid")
    entities = router_output.get("entities", [])

    lines = [f"Query mode: {mode}"]
    if entities:
        lines.append(f"Extracted entities: {', '.join(entities)}")

    lines.append("")
    lines.append("--- Vector Search Results ---")
    for i, doc in enumerate(vector_results):
        lines.append(f"{i+1}. {doc}")

    lines.append("")
    lines.append("--- Graph Traversal Results ---")
    for i, path in enumerate(graph_results):
        lines.append(f"{i+1}. {path}")

    return "\n".join(lines)