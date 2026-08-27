import re
import pandas as pd
from typing import List, Dict, Any, Tuple
from pathlib import Path


def load_multi_hop_rag_dataset():
    """Load the MultiHopRAG dataset from Hugging Face via pandas.
    
    Returns:
        corpus_df: DataFrame with document bodies and metadata
        queries_df: DataFrame with queries, answers, and evidence
    """
    corpus_df = pd.read_json("hf://datasets/FQAJ/MultiHopRAG/corpus.json")
    queries_df = pd.read_json("hf://datasets/FQAJ/MultiHopRAG/MultiHopRAG.json")
    
    return corpus_df, queries_df


def prepare_vector_data(corpus_df_or_queries: pd.DataFrame, corpus_df: pd.DataFrame = None, limit: int = 100) -> List[Tuple[str, Dict[str, Any]]]:
    """Prepare texts and metadatas for vector store ingestion."""
    target_df = corpus_df if corpus_df is not None else corpus_df_or_queries

    texts = []
    metadatas = []
    
    sub_df = target_df.head(limit) if limit else target_df
    for _, row in sub_df.iterrows():
        title = str(row.get("title", row.get("query", ""))).strip()
        body = str(row.get("body", row.get("answer", ""))).strip()
        
        text = f"Title: {title}\n\n{body}" if title else body
        if not text:
            continue

        metadata = {
            "title": title[:100],
            "category": str(row.get("category", row.get("question_type", "general"))),
            "source": str(row.get("source", "MultiHopRAG")),
        }
        texts.append(text)
        metadatas.append(metadata)
        
    return list(zip(texts, metadatas))


def extract_entity_from_text(text: str) -> str:
    """Extract entity name from text (last capitalized phrase or last word)."""
    words = text.strip().split()
    if not words:
        return text
    if len(words) >= 2:
        return words[-1]
    return words[0] if words else text


def prepare_graph_triples(queries_df: pd.DataFrame, corpus_df: pd.DataFrame = None, limit: int = 100) -> List[tuple]:
    """Extract entity-relationship triples from queries and corpus for graph construction."""
    triples = []
    
    # Extract triples from corpus (title -> category, title -> source)
    if corpus_df is not None:
        sub_corpus = corpus_df.head(limit) if limit else corpus_df
        for _, row in sub_corpus.iterrows():
            title = str(row.get("title", "")).strip()
            category = str(row.get("category", "")).strip()
            source = str(row.get("source", "")).strip()
            
            if title and category:
                triples.append((title, "category", {"target": category}))
            if title and source:
                triples.append((title, "published_by", {"target": source}))

    # Extract triples from queries & evidence
    if queries_df is not None:
        sub_queries = queries_df.head(limit) if limit else queries_df
        for _, row in sub_queries.iterrows():
            question = str(row.get("query", ""))
            answer = str(row.get("answer", ""))
            evidence = row.get("evidence_list", [])
            
            answer_entity = extract_entity_from_text(answer)
            if answer_entity:
                triples.append((answer_entity, "answer_for", {"query": question[:50]}))
            
            capitalized = re.findall(r'[A-Z][a-z]+(?:[\s-][A-Z][a-z]+)*', question)
            for entity in capitalized[:2]:
                triples.append((entity, "mentioned_in", {"source": "query"}))
            
            if evidence and isinstance(evidence, list):
                for ev in evidence[:1]:
                    title = ev.get("title", "")
                    if title:
                        ev_entity = extract_entity_from_text(title)
                        if ev_entity and ev_entity != answer_entity:
                            triples.append((ev_entity, "supports", {"target": answer_entity}))
    
    return triples


def ingest_dataset_into_stores(vector_store, graph_store, limit: int = 50) -> Dict[str, int]:
    """Load MultiHopRAG dataset and ingest into VectorStore and GraphStore."""
    corpus_df, queries_df = load_multi_hop_rag_dataset()

    vector_pairs = prepare_vector_data(corpus_df, limit=limit)
    if vector_pairs:
        texts = [p[0] for p in vector_pairs]
        metadatas = [p[1] for p in vector_pairs]
        vector_store.ingest(texts, metadatas)

    triples = prepare_graph_triples(queries_df, corpus_df, limit=limit)
    if triples:
        graph_store.add_triples(triples)

    return {
        "vector_documents_ingested": len(vector_pairs),
        "graph_triples_ingested": len(triples),
    }


def sample_rag_pipeline(n_samples: int = 10):
    """Run a sample pipeline using the MultiHopRAG dataset."""
    _, queries_df = load_multi_hop_rag_dataset()
    
    samples = []
    for _, row in queries_df.head(n_samples).iterrows():
        samples.append({
            "query": row.get("query", ""),
            "answer": row.get("answer", ""),
            "evidence": row.get("evidence_list", []),
            "question_type": row.get("question_type", "unknown"),
        })
    
    return samples