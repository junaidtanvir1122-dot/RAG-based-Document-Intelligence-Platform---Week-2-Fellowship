"""
Document upload & ingestion, the Document Library panel, and the
Document Comparison panel.
"""
import streamlit as st

from src.loader import load_file_pages
from src.chunker import split_into_chunks
from src.vectordb import add_chunks, delete_by_source, query_collection
from src.llm import generate_summary, generate_suggested_questions, quick_llm_call


def process_and_embed_file(uploaded_file, model_engine, vector_collection, chunk_size=500, chunk_overlap=75):
    """Reads a file, chunks it, embeds it, and stores it in ChromaDB with
    structured metadata (source filename, page number, file type).
    Returns (num_pages, num_chunks, combined_text)."""
    filename = uploaded_file.name
    ext = filename.split(".")[-1].lower()

    num_pages, page_blocks = load_file_pages(uploaded_file)
    if not page_blocks:
        return num_pages, 0, ""

    all_chunks, all_metadatas = split_into_chunks(
        page_blocks, filename, ext, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    combined_text = "\n".join(b["text"] for b in page_blocks)

    if not all_chunks:
        return num_pages, 0, combined_text

    calculated_embeddings = model_engine.encode(all_chunks, show_progress_bar=False).tolist()
    chunk_ids = [f"{filename}_chunk_{idx}" for idx in range(len(all_chunks))]

    add_chunks(vector_collection, chunk_ids, all_chunks, calculated_embeddings, all_metadatas)

    for cid, ctext, cmeta in zip(chunk_ids, all_chunks, all_metadatas):
        st.session_state.bm25_corpus.append({
            "id": cid, "text": ctext, "source": cmeta["source"], "page": cmeta["page"]
        })

    return num_pages, len(all_chunks), combined_text


def delete_document(filename, vector_collection):
    delete_by_source(vector_collection, filename)
    st.session_state.doc_registry.pop(filename, None)
    st.session_state.pop(f"processed_{filename}", None)
    st.session_state.bm25_corpus = [
        c for c in st.session_state.bm25_corpus if c["source"] != filename
    ]


def render_uploader(model_engine, vector_collection, chunk_size, chunk_overlap, model):
    st.subheader("📂 Document Management System")

    uploaded_files = st.file_uploader(
        "Upload technical enterprise assets (PDF, TXT & Markdown supported)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        # Every pending file is processed fully in this pass before the UI
        # refreshes, so a batch upload lands in the registry together.
        any_newly_processed = False

        for uploaded_file in uploaded_files:
            file_id_flag = f"processed_{uploaded_file.name}"
            if file_id_flag not in st.session_state:
                with st.spinner(f"Ingesting & Chunking {uploaded_file.name}..."):
                    num_pages, num_chunks, combined_text = process_and_embed_file(
                        uploaded_file, model_engine, vector_collection,
                        chunk_size=chunk_size, chunk_overlap=chunk_overlap
                    )

                    if num_chunks > 0:
                        st.session_state[file_id_flag] = True

                        with st.spinner(f"Generating summary & suggested questions for {uploaded_file.name}..."):
                            summary = generate_summary(combined_text, model)
                            questions = generate_suggested_questions(combined_text, model)

                        st.session_state.doc_registry[uploaded_file.name] = {
                            "pages": num_pages,
                            "chunks": num_chunks,
                            "status": "Processed ✅",
                            "type": uploaded_file.name.split(".")[-1].upper(),
                            "summary": summary,
                            "questions": questions,
                            # Raw text is kept so the tuning studio can re-run
                            # splitting/embedding on demand without re-reading the file.
                            "raw_text": combined_text,
                            "chunk_size_used": chunk_size,
                            "chunk_overlap_used": chunk_overlap,
                        }
                        st.success(f"Successfully vectorized {uploaded_file.name}! Created {num_chunks} semantic nodes.")
                        any_newly_processed = True
                    else:
                        # Failed files are still marked as seen so they aren't
                        # silently retried on every rerun.
                        st.session_state[file_id_flag] = True
                        st.session_state.doc_registry[uploaded_file.name] = {
                            "pages": num_pages, "chunks": 0, "status": "Failed ❌",
                            "type": uploaded_file.name.split(".")[-1].upper(),
                            "summary": "", "questions": [],
                            "raw_text": "", "chunk_size_used": chunk_size, "chunk_overlap_used": chunk_overlap,
                        }
                        any_newly_processed = True

        if any_newly_processed:
            st.rerun()

    _render_document_library(vector_collection)
    _render_document_comparison(model_engine, vector_collection, model)


def _render_document_library(vector_collection):
    st.markdown("---")
    st.subheader("📚 Document Library")

    if not st.session_state.doc_registry:
        st.caption("No documents uploaded yet.")
        return

    for fname, meta in list(st.session_state.doc_registry.items()):
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 2, 2])
            c1.markdown(f"**{fname}**  \n`{meta['type']}`")
            c2.metric("Pages", meta["pages"])
            c3.metric("Chunks", meta["chunks"])
            c4.write(meta["status"])

            action_col1, action_col2 = c5.columns(2)
            if action_col1.button("🗑️ Delete", key=f"del_{fname}"):
                delete_document(fname, vector_collection)
                st.rerun()
            if action_col2.button("♻️ Refresh", key=f"refresh_{fname}"):
                delete_by_source(vector_collection, fname)
                st.session_state.doc_registry.pop(fname, None)
                st.session_state.pop(f"processed_{fname}", None)
                st.session_state.bm25_corpus = [
                    c for c in st.session_state.bm25_corpus if c["source"] != fname
                ]
                st.info(f"Cleared embeddings for {fname}. Re-upload it above to re-embed.")
                st.rerun()

            if meta.get("summary"):
                st.caption("**Summary:** " + meta["summary"])

            if meta.get("questions"):
                st.caption("**Suggested Questions:**")
                q_cols = st.columns(len(meta["questions"]))
                for i, q in enumerate(meta["questions"]):
                    if q_cols[i].button(q, key=f"sugg_{fname}_{i}"):
                        st.session_state.pending_question = q
                        st.rerun()


def _render_document_comparison(model_engine, vector_collection, model):
    st.markdown("---")
    st.subheader("🆚 Document Comparison")
    doc_names = list(st.session_state.doc_registry.keys())
    if len(doc_names) < 2:
        st.caption("Upload at least 2 documents to compare them.")
        return

    comp_col1, comp_col2, comp_col3 = st.columns([2, 2, 1])
    doc_a = comp_col1.selectbox("Document A", doc_names, key="cmp_a")
    doc_b = comp_col2.selectbox("Document B", [d for d in doc_names if d != doc_a], key="cmp_b")
    if comp_col3.button("Compare", use_container_width=True):
        with st.spinner("Retrieving context from both documents..."):
            try:
                # Query vectors are computed with the same embedding model
                # used everywhere else in the app, rather than delegating to
                # ChromaDB's own default embedding function.
                query_a_vec = model_engine.encode([f"key points and main content of {doc_a}"]).tolist()[0]
                query_b_vec = model_engine.encode([f"key points and main content of {doc_b}"]).tolist()[0]

                res_a = query_collection(vector_collection, query_a_vec, n_results=4, where={"source": doc_a}, include=["documents"])
                res_b = query_collection(vector_collection, query_b_vec, n_results=4, where={"source": doc_b}, include=["documents"])

                context_a = "\n".join(res_a["documents"][0]) if res_a["documents"][0] else ""
                context_b = "\n".join(res_b["documents"][0]) if res_b["documents"][0] else ""

                compare_prompt = (
                    f"Compare the following two documents. Highlight key similarities, "
                    f"differences, and unique points of each.\n\n"
                    f"--- Document A: {doc_a} ---\n{context_a}\n\n"
                    f"--- Document B: {doc_b} ---\n{context_b}"
                )
                comparison_result = quick_llm_call(compare_prompt, model, max_tok=500)
                st.markdown(comparison_result)
            except Exception as e:
                st.error(f"Comparison failed: {e}")
