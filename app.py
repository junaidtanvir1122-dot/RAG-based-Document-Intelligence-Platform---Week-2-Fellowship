"""
Enterprise Document Intelligence Platform — app entry point.

A multi-document RAG assistant: upload PDF/TXT/Markdown files, they get
chunked and embedded into ChromaDB, and questions are answered using
retrieved context with source citations, hybrid search, and a tuning
studio for chunking, prompts, and embedding models.
"""
import streamlit as st

import config  # noqa: F401  (sets up .env, API client, page config)
from src.embeddings import load_embedding_model
from src.vectordb import get_vector_db

from ui.sidebar import render_sidebar
from ui.uploader import render_uploader
from ui.similarity_ui import render_tuning_studio
from ui.chat import render_chat


def init_session_state():
    if "doc_registry" not in st.session_state:
        st.session_state.doc_registry = {}

    # Parallel plain-text corpus for keyword (BM25) search. ChromaDB holds
    # vectors; BM25 needs raw tokenized text, so it's kept alongside.
    if "bm25_corpus" not in st.session_state:
        st.session_state.bm25_corpus = []

    # Running token usage counters for the usage dashboard.
    if "token_stats" not in st.session_state:
        st.session_state.token_stats = {"prompt": 0, "completion": 0, "total": 0}

    # Holds a question selected from "Suggested Questions" so the chat loop
    # can process it the same way as typed input.
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def apply_dark_mode():
    # Optional dark theme override. Streamlit's native theming lives in
    # .streamlit/config.toml and needs a restart to change, so this CSS
    # injection is used instead to make it toggleable at runtime.
    if st.session_state.get("dark_mode_on", False):
        st.markdown("""
            <style>
            .stApp { background-color: #0e1117; color: #fafafa; }
            .stApp, .stApp p, .stApp span, .stApp label { color: #fafafa !important; }
            div[data-testid="stMetric"] { background-color: #1c1f26; padding: 8px; border-radius: 8px; }
            </style>
        """, unsafe_allow_html=True)


def main():
    init_session_state()
    apply_dark_mode()

    st.title("🤖 AI Workspace & Document Intelligence")

    model_engine = load_embedding_model()
    vector_collection = get_vector_db()

    settings = render_sidebar(vector_collection)

    render_uploader(
        model_engine, vector_collection,
        settings["chunk_size"], settings["chunk_overlap"], settings["model"]
    )

    render_tuning_studio(
        model_engine, vector_collection,
        settings["chunk_size"], settings["chunk_overlap"], settings["model"]
    )

    render_chat(model_engine, vector_collection, settings)


if __name__ == "__main__":
    main()
