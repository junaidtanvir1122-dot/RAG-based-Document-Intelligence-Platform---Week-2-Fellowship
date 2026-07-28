"""
Retrieval Tuning Studio: lets the user test chunk size, chunk overlap,
prompt template, and embedding-model changes against an already-uploaded
document's raw text, without touching the live vector DB.
"""
import streamlit as st

from src.chunker import split_text_only
from src.embeddings import load_second_embedding_model
from src.similarity import compare_embedding_models
from src.llm import quick_llm_call
from src.prompt import templates
from src.vectordb import query_collection


def render_tuning_studio(model_engine, vector_collection, chunk_size, chunk_overlap, model):
    st.markdown("---")
    st.subheader("🧪 Retrieval Tuning Studio")
    st.caption("Tests configuration changes on an already-uploaded document's raw text — doesn't touch your live vector DB.")

    exp_docs = [d for d, m in st.session_state.doc_registry.items() if m.get("raw_text")]
    if not exp_docs:
        st.caption("Upload a document first to test configuration changes on it.")
        return

    exp_doc = st.selectbox("Document to test", exp_docs, key="exp_doc")
    exp_text = st.session_state.doc_registry[exp_doc]["raw_text"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Chunk Size", "Chunk Overlap", "Prompt Templates", "Embedding Models"
    ])

    with tab1:
        _render_chunk_size_tab(exp_text, chunk_overlap)

    with tab2:
        _render_chunk_overlap_tab(exp_text, chunk_size)

    with tab3:
        _render_prompt_template_tab(model_engine, vector_collection, model)

    with tab4:
        _render_embedding_model_tab(model_engine, exp_text, chunk_size, chunk_overlap)


def _render_chunk_size_tab(exp_text, chunk_overlap):
    st.write("Re-splits the same document text at three chunk sizes, fixed overlap, and compares the result.")
    if st.button("Run Chunk Size Comparison", key="run_exp1"):
        rows = []
        for size in [300, 500, 1000]:
            chunks = split_text_only(exp_text, chunk_size=size, chunk_overlap=chunk_overlap)
            avg_len = sum(len(c) for c in chunks) / len(chunks) if chunks else 0
            rows.append({
                "Chunk Size": size,
                "Total Chunks": len(chunks),
                "Avg Chunk Length (chars)": round(avg_len, 1),
            })
        st.table(rows)
        st.caption(
            "Smaller chunks (300) produce more, more precise pieces, but a single idea can be split "
            "across chunks and lose context. Larger chunks (1000) produce fewer pieces with more "
            "context each, but retrieval becomes less precise since irrelevant text rides along with "
            "the relevant part. 500 is usually the middle ground."
        )


def _render_chunk_overlap_tab(exp_text, chunk_size):
    st.write("Fixed chunk size (from the sidebar), varying overlap — compares resulting chunk counts.")
    if st.button("Run Chunk Overlap Comparison", key="run_exp2"):
        rows = []
        for overlap in [0, 50, 100, 150]:
            if overlap >= chunk_size:
                continue
            chunks = split_text_only(exp_text, chunk_size=chunk_size, chunk_overlap=overlap)
            rows.append({"Chunk Overlap": overlap, "Total Chunks": len(chunks)})
        st.table(rows)
        st.caption(
            "Zero overlap is the cheapest to store, but a sentence split right at a chunk boundary "
            "loses context on both sides. Higher overlap increases total chunk count (content repeats "
            "across boundaries) but reduces the chance of missing a fact that sits on a chunk edge."
        )


def _render_prompt_template_tab(model_engine, vector_collection, model):
    st.write("Runs the same question through multiple prompt templates and compares the answers side-by-side.")
    exp_question = st.text_input("Question to test", key="exp3_question")
    chosen_templates = st.multiselect(
        "Templates to compare", [t for t in templates.keys() if t != "-- Select --"],
        default=list(templates.keys())[1:3], key="exp3_templates"
    )
    if st.button("Run Prompt Template Comparison", key="run_exp3") and exp_question and chosen_templates:
        # A single shared retrieval pass keeps the comparison fair — every
        # template answers from the same context.
        q_vec = model_engine.encode([exp_question]).tolist()[0]
        res = query_collection(vector_collection, q_vec, n_results=3, include=["documents"])
        shared_context = "\n\n".join(res["documents"][0]) if res["documents"][0] else ""

        cols = st.columns(len(chosen_templates))
        for col, tname in zip(cols, chosen_templates):
            with col:
                st.markdown(f"**{tname}**")
                full_prompt = f"{templates[tname]}{exp_question}\n\nContext:\n{shared_context}"
                with st.spinner("Generating..."):
                    result = quick_llm_call(full_prompt, model, max_tok=250)
                st.write(result)


def _render_embedding_model_tab(model_engine, exp_text, chunk_size, chunk_overlap):
    st.write("Compares retrieval ranking between two different sentence-embedding models on the same query.")
    second_model_name = st.selectbox(
        "Second embedding model to compare against all-MiniLM-L6-v2",
        ["all-mpnet-base-v2", "paraphrase-MiniLM-L3-v2", "multi-qa-MiniLM-L6-cos-v1"],
        key="exp4_model"
    )
    exp4_query = st.text_input("Query to test", key="exp4_query")
    if st.button("Run Embedding Model Comparison", key="run_exp4") and exp4_query:
        with st.spinner(f"Loading {second_model_name} (first run downloads it)..."):
            model_b = load_second_embedding_model(second_model_name)

        # Same fixed-size chunking as the sidebar settings, so both
        # models rank the exact same set of candidate chunks.
        candidate_chunks = split_text_only(exp_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)[:20]

        top3_a, scores_a, top3_b, scores_b = compare_embedding_models(
            model_engine, model_b, exp4_query, candidate_chunks, top_k=3
        )

        colA, colB = st.columns(2)
        with colA:
            st.markdown("**all-MiniLM-L6-v2 (current model) — Top 3**")
            for i in top3_a:
                st.caption(f"score {scores_a[i]:.3f}")
                st.info(candidate_chunks[i][:300])
        with colB:
            st.markdown(f"**{second_model_name} — Top 3**")
            for i in top3_b:
                st.caption(f"score {scores_b[i]:.3f}")
                st.info(candidate_chunks[i][:300])

        agreement = len(set(top3_a) & set(top3_b))
        st.caption(f"**Overlap:** {agreement}/3 top chunks agree between the two models.")
