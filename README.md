# ⚡ Hybrid RAG & Vector Search

A production-ready Hybrid RAG system combining **Vector Search (ChromaDB)**, **Knowledge Graph Traversal (NetworkX)**, **Dynamic LLM Query Routing**, and an interactive **Plotly 3D Web UI (Gradio)** powered by **Google Gemini 2.5-Flash**.

---

## 🌟 Key Features

- 🧠 **Dynamic LLM Router**: Automatically routes queries into `vector`, `graph`, or `hybrid` mode using Gemini Structured Outputs.
- 📄 **Vector Store (ChromaDB)**: Dense semantic search using sentence transformer embeddings.
- 🕸️ **Knowledge Graph Store (NetworkX)**: Multi-hop graph traversal with fuzzy/case-insensitive entity matching.
- 🌌 **Plotly 3D Orbit Space Visualizer**: Real-time 3D visualizer for Knowledge Graph traversals and PCA-projected vector embeddings.
- 📊 **MultiHopRAG Ingestion**: Directly ingests benchmark news and Q&A corpora from HuggingFace.
- 🎨 **Gradio Web Interface + FastAPI REST API**: Combined API and UI on a single server.

---

## 🚀 Quick Start

### 1. Prerequisites & Installation

Clone the repository and set up a virtual environment:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -e .
```

### 2. Environment Setup

Copy `.env.example` to `.env` and add your Google Gemini API Key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key
```

### 3. Run the Server & UI

Start the combined FastAPI + Gradio server:
```bash
uvicorn app.main:app --reload
```

Open in browser:
- 🎨 **Gradio Web UI**: [http://localhost:8000/ui](http://localhost:8000/ui)
- 📑 **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📁 Repository Structure

```text
├── app/
│   ├── main.py          # FastAPI application & Gradio mount
│   ├── ui.py            # Gradio Web UI & Plotly 3D visualizers
│   ├── router.py        # Gemini LLM Query Router
│   ├── retriever.py     # Hybrid vector + graph retrieval logic
│   ├── generator.py     # Gemini answer synthesizer
│   ├── vector_store.py  # ChromaDB persistent store wrapper
│   ├── graph_store.py   # NetworkX graph store & traversal
│   ├── data_loader.py   # MultiHopRAG dataset loader
│   └── config.py        # Pydantic environment configuration
├── Tests/               # Automated pytest suite
├── pyproject.toml       # Project metadata & dependencies
├── .env.example         # Template for environment variables
└── README.md
```
