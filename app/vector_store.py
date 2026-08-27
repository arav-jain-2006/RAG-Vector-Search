import chromadb
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self, persist_dir: str = "./storage/chroma", model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="hybrid_rag",
            metadata={"hnsw_space": "cosine"}
        )

    def ingest(self, texts: list[str], metadatas: list[dict] | None = None):
        embeddings = self.model.encode(texts).tolist()
        if metadatas is None:
            metadatas = [{"source": "ingest"} for _ in texts]
        else:
            metadatas = [m if m else {"source": "ingest"} for m in metadatas]

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=[f"doc_{i}" for i in range(len(texts))]
        )

    def query(self, text: str, top_k: int = 5):
        query_embedding = self.model.encode([text]).tolist()[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results