import gradio as gr
import plotly.graph_objects as go
import numpy as np
import networkx as nx
from sklearn.decomposition import PCA
from typing import Tuple, List, Dict, Any

from .config import settings
from .vector_store import VectorStore
from .graph_store import GraphStore
from .router import route_query, RouterOutput
from .retriever import retrieve_hybrid, merge_context
from .generator import generate_answer
from .data_loader import ingest_dataset_into_stores, prepare_vector_data, prepare_graph_triples, extract_entity_from_text
from .ingestion import extract_entities_and_relations

# Lazy stores
_vector_store = None
_graph_store = None
_cached_3d_pos = {}


def get_vs() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(persist_dir=settings.chroma_persist_dir)
    return _vector_store


def get_gs() -> GraphStore:
    global _graph_store
    if _graph_store is None:
        _graph_store = GraphStore()
    return _graph_store


# Custom CSS for rich modern dark aesthetic
CUSTOM_CSS = """
body, .gradio-container {
    background-color: #0f172a !important;
    color: #f8fafc !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.header-box {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4338ca 100%);
    padding: 24px;
    border-radius: 16px;
    margin-bottom: 20px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.1);
}
.header-box h1 {
    color: #ffffff !important;
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    margin-bottom: 8px !important;
}
.header-box p {
    color: #c7d2fe !important;
    font-size: 1.05rem !important;
}
.badge-tag {
    display: inline-block;
    background: rgba(99, 102, 241, 0.2);
    color: #818cf8;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-right: 8px;
    border: 1px solid rgba(99, 102, 241, 0.3);
}
.card-box {
    background-color: #1e293b !important;
    border-radius: 12px !important;
    border: 1px solid #334155 !important;
    padding: 16px !important;
}
"""


def process_query(
    user_query: str,
    selected_mode: str,
    top_k_val: int,
    max_hops_val: int,
) -> Tuple[str, str, str, str]:
    """Fast execution of RAG pipeline without blocking UI rendering."""
    if not user_query.strip():
        return "Please enter a question.", "{}", "No context retrieved.", "[]"

    vs = get_vs()
    gs = get_gs()

    # 1. Router decision
    router_output = route_query(user_query)

    # 2. Manual overrides if selected
    if selected_mode and selected_mode != "Auto-Detect (LLM Router)":
        router_output.mode = selected_mode
    if top_k_val > 0:
        router_output.top_k = top_k_val
    if max_hops_val > 0:
        router_output.max_hops = max_hops_val

    # 3. Retrieve
    vector_results, graph_results = retrieve_hybrid(
        vector_store=vs,
        graph_store=gs,
        query=user_query,
        router_output=router_output,
        top_k=router_output.top_k,
    )

    # 4. Merge context & generate answer
    context_str = merge_context(vector_results, graph_results, router_output)
    answer = generate_answer(context=context_str, question=user_query)

    # Router metadata JSON format
    router_json = (
        f"{{\n"
        f'  "mode": "{router_output.mode}",\n'
        f'  "entities": {router_output.entities},\n'
        f'  "top_k": {router_output.top_k},\n'
        f'  "max_hops": {router_output.max_hops}\n'
        f"}}"
    )

    # Format vector results preview
    vector_docs = vector_results.get("documents", [[]])[0] if vector_results else []
    vec_formatted = "\n\n".join([f"**Result {i+1}:** {doc}" for i, doc in enumerate(vector_docs)]) if vector_docs else "No vector matches found."

    # Format graph results preview
    graph_formatted = "\n".join([f"• `{res.get('path')}`" for res in graph_results]) if graph_results else "No graph paths traversed."

    return answer, router_json, vec_formatted, graph_formatted


def load_dataset_ui(limit_count: int) -> str:
    """Load MultiHopRAG dataset into stores."""
    vs = get_vs()
    gs = get_gs()

    result = ingest_dataset_into_stores(vs, gs, limit=int(limit_count))
    return (
        f"✅ Successfully loaded **MultiHopRAG** dataset!\n\n"
        f"• **Vector Documents Ingested:** `{result['vector_documents_ingested']}`\n"
        f"• **Graph Triples Ingested:** `{result['graph_triples_ingested']}`"
    )


def ingest_custom_doc(doc_text: str) -> str:
    """Ingest custom document text into stores."""
    if not doc_text.strip():
        return "⚠️ Document text cannot be empty."

    vs = get_vs()
    gs = get_gs()

    vs.ingest([doc_text])
    entities, triples = extract_entities_and_relations(doc_text)
    if triples:
        gs.add_triples(triples)

    return (
        f"✅ Ingested custom document!\n"
        f"• Extracted Entities: `{entities}`\n"
        f"• Created Graph Triples: `{len(triples)}`"
    )


def explore_graph_entity(entity_name: str, hops: int) -> str:
    """Explore connections for an entity in the graph."""
    if not entity_name.strip():
        return "Please enter an entity name."

    gs = get_gs()
    results = gs.traverse(start_entity=entity_name, max_hops=int(hops))

    if not results:
        return f"No graph connections found for entity: **'{entity_name}'**."

    paths = [f"{i+1}. `{res['path']}` (Hop {res['hops']})" for i, res in enumerate(results)]
    return f"### Graph Connections for '{entity_name}':\n\n" + "\n".join(paths)


def render_3d_graph(entity_query: str = "", max_hops: int = 2) -> go.Figure:
    """Ultra-fast 3D Knowledge Graph renderer with node sampling and fast layout."""
    gs = get_gs()
    G = gs.graph

    if G.number_of_nodes() == 0:
        fig = go.Figure()
        fig.update_layout(
            title="Knowledge Graph is empty. Load dataset or ingest documents first.",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            font=dict(color="#f8fafc"),
        )
        return fig

    # Find traversed nodes & edges
    traversed_edges = set()
    traversed_nodes = set()
    if entity_query.strip():
        results = gs.traverse(entity_query, max_hops=max_hops)
        for res in results:
            parts = res["path"].split(" --> ")
            if len(parts) == 2:
                left, right = parts[0], parts[1]
                node_a = left.split(" --(")[0].strip()
                node_b = right.strip()
                traversed_nodes.add(node_a)
                traversed_nodes.add(node_b)
                traversed_edges.add((node_a, node_b))

    # Subsample graph if node count > 60 to prevent browser freeze
    if G.number_of_nodes() > 60:
        important_nodes = set(list(traversed_nodes)[:30])
        # Add high degree nodes
        degrees = sorted(G.degree(), key=lambda x: x[1], reverse=True)
        for node, _ in degrees[:30]:
            important_nodes.add(node)
        sub_G = G.subgraph(list(important_nodes))
    else:
        sub_G = G

    # Fast 3D layout computation (20 iterations for speed)
    pos_3d = nx.spring_layout(sub_G, dim=3, iterations=20, seed=42)

    # 3D Edge Lines
    edge_x, edge_y, edge_z = [], [], []
    highlight_edge_x, highlight_edge_y, highlight_edge_z = [], [], []

    for u, v in sub_G.edges():
        if u in pos_3d and v in pos_3d:
            x0, y0, z0 = pos_3d[u]
            x1, y1, z1 = pos_3d[v]
            if (u, v) in traversed_edges or (v, u) in traversed_edges:
                highlight_edge_x.extend([x0, x1, None])
                highlight_edge_y.extend([y0, y1, None])
                highlight_edge_z.extend([z0, z1, None])
            else:
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
                edge_z.extend([z0, z1, None])

    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode="lines",
        line=dict(color="rgba(100, 116, 139, 0.4)", width=2),
        hoverinfo="none",
        name="Graph Edges",
    )

    highlight_edge_trace = go.Scatter3d(
        x=highlight_edge_x, y=highlight_edge_y, z=highlight_edge_z,
        mode="lines",
        line=dict(color="#00f2fe", width=6),
        hoverinfo="none",
        name="Traversal Path",
    )

    # 3D Nodes
    node_x, node_y, node_z, node_text, node_color, node_size = [], [], [], [], [], []
    for node in sub_G.nodes():
        if node in pos_3d:
            x, y, z = pos_3d[node]
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            node_text.append(str(node))

            if node in traversed_nodes:
                node_color.append("#ff007f") # Glowing Neon Pink for traversed entities
                node_size.append(10)
            else:
                node_color.append("#6366f1") # Indigo for standard nodes
                node_size.append(5)

    node_trace = go.Scatter3d(
        x=node_x, y=node_y, z=node_z,
        mode="markers+text",
        text=node_text,
        textposition="top center",
        textfont=dict(color="#f8fafc", size=9),
        marker=dict(
            symbol="circle",
            size=node_size,
            color=node_color,
            line=dict(color="#ffffff", width=0.5),
        ),
        hoverinfo="text",
        name="Entity Nodes",
    )

    fig = go.Figure(data=[edge_trace, highlight_edge_trace, node_trace])
    fig.update_layout(
        title=f"3D Knowledge Graph Traversal Space ({sub_G.number_of_nodes()} Visible Nodes)",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#f8fafc"),
        scene=dict(
            xaxis=dict(showbackground=False, visible=False),
            yaxis=dict(showbackground=False, visible=False),
            zaxis=dict(showbackground=False, visible=False),
            bgcolor="#0f172a",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def render_3d_vector_space(query_text: str = "") -> go.Figure:
    """Fast 3D Vector Embedding Scatter Plot via PCA."""
    vs = get_vs()
    collection = vs.collection
    data = collection.get(include=["embeddings", "documents", "metadatas"])

    embeddings = data.get("embeddings")
    documents = data.get("documents")
    metadatas = data.get("metadatas")

    if embeddings is None or len(embeddings) == 0:
        fig = go.Figure()
        fig.update_layout(
            title="Vector Store is empty. Load dataset or ingest documents first.",
            paper_bgcolor="#0f172a",
            plot_bgcolor="#0f172a",
            font=dict(color="#f8fafc"),
        )
        return fig

    embeddings_arr = np.array(embeddings)
    n_samples = len(embeddings_arr)

    # Subsample if sample count > 100 for zero UI latency
    if n_samples > 100:
        indices = np.random.choice(n_samples, 100, replace=False)
        embeddings_sub = embeddings_arr[indices]
        documents_sub = [documents[i] for i in indices]
        metadatas_sub = [metadatas[i] if metadatas and i < len(metadatas) else {} for i in indices]
    else:
        embeddings_sub = embeddings_arr
        documents_sub = documents
        metadatas_sub = metadatas or []

    n_sub = len(embeddings_sub)
    n_components = min(3, n_sub)
    pca = PCA(n_components=n_components)
    coords_3d = pca.fit_transform(embeddings_sub)

    if coords_3d.shape[1] < 3:
        padding = np.zeros((n_sub, 3 - coords_3d.shape[1]))
        coords_3d = np.hstack([coords_3d, padding])

    # Find Top-K nearest neighbors
    top_indices = set()
    if query_text.strip():
        q_res = vs.query(query_text, top_k=5)
        top_docs = q_res.get("documents", [[]])[0] if q_res else []
        for i, doc in enumerate(documents_sub):
            if doc in top_docs:
                top_indices.add(i)

    x_vals, y_vals, z_vals, hover_texts, colors, sizes = [], [], [], [], [], []
    for i in range(n_sub):
        x_vals.append(coords_3d[i, 0])
        y_vals.append(coords_3d[i, 1])
        z_vals.append(coords_3d[i, 2])

        doc_snippet = documents_sub[i][:100] if documents_sub[i] else ""
        meta = metadatas_sub[i] if i < len(metadatas_sub) else {}
        hover_texts.append(f"<b>Doc {i+1}</b><br>{meta.get('title', 'Text')}<br><i>{doc_snippet}...</i>")

        if i in top_indices:
            colors.append("#fbbf24") # Glowing Gold for retrieved matches
            sizes.append(10)
        else:
            colors.append("#38bdf8") # Cyan for vector corpus
            sizes.append(4)

    scatter_trace = go.Scatter3d(
        x=x_vals, y=y_vals, z=z_vals,
        mode="markers",
        hoverinfo="text",
        text=hover_texts,
        marker=dict(
            size=sizes,
            color=colors,
            opacity=0.8,
            line=dict(color="#ffffff", width=0.5),
        ),
        name="Document Vectors",
    )

    fig = go.Figure(data=[scatter_trace])
    fig.update_layout(
        title=f"3D Vector Embedding Space ({n_sub} Subsampled Vectors via PCA)",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#f8fafc"),
        scene=dict(
            xaxis=dict(title="PCA 1", backgroundcolor="#0f172a", gridcolor="#1e293b"),
            yaxis=dict(title="PCA 2", backgroundcolor="#0f172a", gridcolor="#1e293b"),
            zaxis=dict(title="PCA 3", backgroundcolor="#0f172a", gridcolor="#1e293b"),
            bgcolor="#0f172a",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def create_ui() -> gr.Blocks:
    """Build Gradio interface."""
    with gr.Blocks(title="Hybrid RAG Explorer") as demo:
        gr.HTML(
            """
            <div class="header-box">
                <h1>⚡ Hybrid RAG Explorer</h1>
                <p>Vector Search (ChromaDB) + Knowledge Graph (NetworkX) + Gemini 2.5-Flash Router & Generator</p>
                <div style="margin-top: 12px;">
                    <span class="badge-tag">FastAPI</span>
                    <span class="badge-tag">ChromaDB</span>
                    <span class="badge-tag">NetworkX</span>
                    <span class="badge-tag">Plotly 3D</span>
                    <span class="badge-tag">Google GenAI</span>
                    <span class="badge-tag">MultiHopRAG</span>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # Tab 1: Chat / Query Interface
            with gr.TabItem("💬 Query & Answer"):
                with gr.Row():
                    with gr.Column(scale=3):
                        query_input = gr.Textbox(
                            label="Your Question",
                            placeholder="e.g. What support do I get with the Premium Plan and how much does it cost?",
                            lines=3,
                        )

                        with gr.Accordion("⚙️ Retrieval Parameters & Overrides", open=False):
                            mode_dropdown = gr.Dropdown(
                                choices=["Auto-Detect (LLM Router)", "hybrid", "vector", "graph"],
                                value="Auto-Detect (LLM Router)",
                                label="Retrieval Mode",
                            )
                            top_k_slider = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="Top K Vector Results")
                            max_hops_slider = gr.Slider(minimum=1, maximum=5, value=2, step=1, label="Max Graph Hops")

                        submit_btn = gr.Button("🔍 Submit Query", variant="primary", size="lg")

                    with gr.Column(scale=4):
                        answer_output = gr.Markdown(label="Synthesized Gemini Answer", elem_classes=["card-box"])

                with gr.Row():
                    with gr.Column(scale=3):
                        router_json_output = gr.Code(label="🤖 Gemini LLM Router Decisions", language="json")
                    with gr.Column(scale=4):
                        with gr.Tab("📄 Vector Passages"):
                            vec_output = gr.Markdown("Vector search results will appear here.")
                        with gr.Tab("🕸️ Graph Traversal Paths"):
                            graph_output = gr.Markdown("Graph traversal paths will appear here.")

                submit_btn.click(
                    fn=process_query,
                    inputs=[query_input, mode_dropdown, top_k_slider, max_hops_slider],
                    outputs=[answer_output, router_json_output, vec_output, graph_output],
                )

            # Tab 2: 🌌 3D Space Visualizer (Vector & Knowledge Graph Traversal)
            with gr.TabItem("🌌 3D Space Visualizer"):
                gr.Markdown("### Interactive 3D Orbit Visualizer (Knowledge Graph Traversal & Vector Space)")
                with gr.Row():
                    refresh_3d_btn = gr.Button("🔄 Render / Refresh 3D Space", variant="primary")

                with gr.Tabs():
                    with gr.TabItem("🕸️ 3D Knowledge Graph Traversal"):
                        plot_3d_graph = gr.Plot(label="3D Knowledge Graph Traversal Space")
                    with gr.TabItem("🌐 3D Vector Embedding Space"):
                        plot_3d_vector = gr.Plot(label="3D Vector Embedding Space (PCA)")

                refresh_3d_btn.click(
                    fn=lambda: (render_3d_graph(), render_3d_vector_space()),
                    inputs=[],
                    outputs=[plot_3d_graph, plot_3d_vector],
                )

            # Tab 3: Dataset & Ingestion Manager
            with gr.TabItem("📦 Dataset & Ingestion"):
                gr.Markdown("### Load Dataset or Custom Documents")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Load MultiHopRAG Benchmark Dataset")
                        dataset_limit = gr.Slider(minimum=10, maximum=500, value=50, step=10, label="Records Limit")
                        load_ds_btn = gr.Button("🚀 Load Dataset into Stores", variant="secondary")
                        ds_status = gr.Markdown()

                        load_ds_btn.click(
                            fn=load_dataset_ui,
                            inputs=[dataset_limit],
                            outputs=[ds_status],
                        )

                    with gr.Column():
                        gr.Markdown("#### Ingest Custom Text Document")
                        custom_doc_input = gr.Textbox(
                            label="Document Text",
                            placeholder="e.g. Enterprise Plan costs $499/month and includes 24/7 Phone Support.",
                            lines=4,
                        )
                        ingest_custom_btn = gr.Button("➕ Ingest Document", variant="secondary")
                        custom_status = gr.Markdown()

                        ingest_custom_btn.click(
                            fn=ingest_custom_doc,
                            inputs=[custom_doc_input],
                            outputs=[custom_status],
                        )

            # Tab 4: Knowledge Graph Explorer
            with gr.TabItem("🕸️ Knowledge Graph Explorer"):
                gr.Markdown("### Traverse & Inspect Entity Connections")
                with gr.Row():
                    with gr.Column(scale=1):
                        entity_input = gr.Textbox(
                            label="Entity Name",
                            placeholder="e.g. Premium Plan, ChatGPT, Meta",
                        )
                        hops_input = gr.Slider(minimum=1, maximum=5, value=2, step=1, label="Graph Traversal Hops")
                        explore_btn = gr.Button("🔍 Explore Graph", variant="primary")

                    with gr.Column(scale=2):
                        graph_explore_output = gr.Markdown("Enter an entity to explore connections.")

                explore_btn.click(
                    fn=explore_graph_entity,
                    inputs=[entity_input, hops_input],
                    outputs=[graph_explore_output],
                )

        return demo


def launch_ui():
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    launch_ui()
