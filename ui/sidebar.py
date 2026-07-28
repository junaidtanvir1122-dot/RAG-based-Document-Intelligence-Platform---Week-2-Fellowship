"""
Sidebar: model settings, prompt config, retrieval mode, chunking settings,
dark mode toggle, DB stats, token usage, and reset/wipe actions.
"""
import streamlit as st

from config import MODEL_PRICING
from src.prompt import templates, DEFAULT_SYSTEM_PROMPT
from src.vectordb import wipe_database


def render_sidebar(vector_collection):
    with st.sidebar:
        st.header("⚙️ Model Settings")

        model = st.selectbox("Choose Model", options=list(MODEL_PRICING.keys()))

        st.markdown("---")
        st.subheader("🎭 System Prompt")
        system_prompt = st.text_area(
            "Define AI behavior",
            value=DEFAULT_SYSTEM_PROMPT,
            height=100
        )

        st.markdown("---")
        st.subheader("🌡️ Temperature")
        temperature = st.slider("", 0.0, 1.0, 0.2, 0.1, key="temp_slider")

        st.subheader("📏 Max Tokens")
        max_tokens = st.slider("", 100, 4096, 1200, 100, key="max_tok_slider")

        st.markdown("---")
        st.subheader("📝 Templates")
        selected_template = st.selectbox("Quick Templates", list(templates.keys()))

        st.markdown("---")
        st.subheader("🔎 Retrieval Mode")
        use_hybrid = st.checkbox("Enable Hybrid Search (Semantic + Keyword)", value=False)

        st.markdown("---")
        st.subheader("✂️ Chunking Settings")
        chunk_size = st.select_slider(
            "Chunk Size", options=[300, 500, 1000], value=500,
            help="Size of each text chunk in characters. Affects chunk count and retrieval precision."
        )
        chunk_overlap = st.slider(
            "Chunk Overlap", min_value=0, max_value=300, value=75, step=25,
            help="Overlap between consecutive chunks. Higher overlap improves context continuity at the cost of redundant storage."
        )

        st.markdown("---")
        st.checkbox("🌙 Dark Mode", key="dark_mode_on")

        st.markdown("---")
        st.subheader("📊 Database Stats")
        try:
            total_chunks_stored = vector_collection.count()
            st.metric(label="Total Chunks in DB", value=total_chunks_stored)
            st.metric(label="Total Documents", value=len(st.session_state.doc_registry))
        except Exception:
            st.write("DB Status: Initialization Pending")

        st.markdown("---")
        st.subheader("🧮 Token Usage")
        ts = st.session_state.token_stats
        st.metric("Prompt Tokens", ts["prompt"])
        st.metric("Completion Tokens", ts["completion"])
        st.metric("Total Tokens", ts["total"])
        price_in, price_out = MODEL_PRICING.get(model, (0.0, 0.0))
        est_cost = (ts["prompt"] / 1_000_000 * price_in) + (ts["completion"] / 1_000_000 * price_out)
        st.metric("Estimated Cost (current model rate)", f"${est_cost:.4f}")
        st.caption("Estimate only — free-tier models show $0.")

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Reset Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col2:
            if st.button("🚨 Wipe DB", use_container_width=True):
                try:
                    wipe_database()
                    st.session_state.doc_registry = {}
                    st.session_state.bm25_corpus = []
                    st.success("Database completely wiped!")
                    st.rerun()
                except Exception:
                    st.error("Wipe failed.")

    return {
        "model": model,
        "system_prompt": system_prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "selected_template": selected_template,
        "use_hybrid": use_hybrid,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
