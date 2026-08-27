import re
from typing import List, Tuple, Dict, Any
from .graph_store import GraphStore


def extract_entities_and_relations(text: str) -> Tuple[List[str], List[tuple]]:
    """Simple entity/relation extraction from text.
    
    Returns (entities, triples) where triples are (source, target, attrs).
    """
    entities = []
    triples = []

    # Extract potential entities (capitalized phrases, simple heuristic)
    sentences = re.split(r'[.!?]', text)
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # Pattern: "X includes Y" or "X provides Y"
        match = re.match(r'(.+?)\s+(?:includes|provides|offers|contains)\s+(.+?)[\.!]?$', sentence, re.IGNORECASE)
        if match:
            source = match.group(1).strip()
            target = match.group(2).strip()
            if source and target and source not in entities:
                entities.append(source)
            if target and target not in entities:
                entities.append(target)
            triples.append((source, "includes", {"target": target}))

        # Pattern: "X --response_time--> Y"
        match2 = re.match(r'(.+?)\s+--(.+?)-->\s+(.+?)[\.!]?$', sentence)
        if match2:
            source = match2.group(1).strip()
            relation = match2.group(2).strip()
            target = match2.group(3).strip()
            if source and target:
                if source not in entities:
                    entities.append(source)
                if target not in entities:
                    entities.append(target)
                triples.append((source, relation, {"target": target}))

    return entities, triples


def ingest_documents(file_paths: List[str], graph_store: GraphStore) -> Tuple[List[str], GraphStore]:
    """Read documents and populate graph store."""
    all_texts = []
    for filepath in file_paths:
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        all_texts.append(text)
        entities, triples = extract_entities_and_relations(text)
        graph_store.add_triples(triples)
    return all_texts, graph_store