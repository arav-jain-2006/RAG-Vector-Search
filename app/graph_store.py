import networkx as nx
from typing import List, Dict, Any, Optional


class GraphStore:
    def __init__(self):
        self.graph = nx.DiGraph()

    def add_triples(self, triples: List[tuple]):
        """Add (source, relation, target_attrs) triples to the graph."""
        for source, relation, attrs in triples:
            self.graph.add_node(source)
            if isinstance(relation, tuple) and len(relation) == 2:
                target, target_attrs = relation
                self.graph.add_node(target)
                self.graph.add_edge(source, target, **target_attrs)
            elif isinstance(relation, str):
                self.graph.add_node(relation)
                self.graph.add_edge(source, relation, **(attrs if isinstance(attrs, dict) else {}))

    def _find_matching_nodes(self, entity: str) -> List[str]:
        """Case-insensitive and substring matching for entity nodes."""
        entity_lower = str(entity).lower().strip()
        if not entity_lower:
            return []

        # 1. Exact match
        if self.graph.has_node(entity):
            return [entity]

        # 2. Case-insensitive & substring match
        matches = []
        for node in self.graph.nodes():
            node_str = str(node).lower().strip()
            if entity_lower == node_str or entity_lower in node_str or node_str in entity_lower:
                matches.append(node)
        return matches

    def traverse(self, start_entity: str, max_hops: int = 2) -> List[dict]:
        """BFS traversal from start_entity up to max_hops with fuzzy matching."""
        matching_start_nodes = self._find_matching_nodes(start_entity)
        if not matching_start_nodes:
            return []

        visited = set()
        results = []
        queue = [(start_node, 0) for start_node in matching_start_nodes]

        while queue:
            node, hops = queue.pop(0)
            if node in visited or hops >= max_hops:
                continue
            visited.add(node)

            if not self.graph.has_node(node):
                continue

            for neighbor in self.graph.successors(node):
                edge_data = self.graph.get_edge_data(node, neighbor)
                rel_label = list(edge_data.keys())[0] if edge_data else "rel"
                results.append({
                    "path": f"{node} --({rel_label})--> {neighbor}",
                    "hops": hops + 1
                })
                queue.append((neighbor, hops + 1))

        return results

    def query_by_pattern(self, pattern: str) -> List[dict]:
        """Simple pattern matching on edge attributes."""
        results = []
        pattern_lower = str(pattern).lower()
        for u, v, d in self.graph.edges(data=True):
            if pattern_lower in str(u).lower() or pattern_lower in str(v).lower() or pattern_lower in str(d).lower():
                results.append({"source": u, "target": v, "attrs": d})
        return results