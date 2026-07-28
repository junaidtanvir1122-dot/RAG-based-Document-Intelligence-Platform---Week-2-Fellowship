"""
Contextual Intelligence Interface: the main chat loop, including RAG
retrieval, hybrid search dispatch, LLM call, and sources display.
"""
import streamlit as st

from src.retriever import hybrid_search
from src.exporter import export_chat_as_text
from src.prompt import templates, build_context_string, build_rag_system_prompt
from src.llm import run_chat_completion
from src.vectordb import query_collection


def render_chat(model_engine, vector_collection, settings):
    st.markdown("---")
    st.subheader("💬 Contextual Intelligence Interface")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.session_state.messages:
        st.download_button(
            "⬇️ Export Chat", data=export_chat_as_text(),
            file_name="chat_export.txt", mime="text/plain"
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_question = st.chat_input("Query documents or seek assistance...")

    question = st.session_state.pending_question or typed_question
    st.session_state.pending_question = None

    template_text = templates[settings["selected_template"]] if settings["selected_template"] != "-- Select --" else ""

    if not question:
        return

    final_input = template_text + question

    with st.chat_message("user"):
        st.markdown(final_input)

    st.session_state.messages.append({"role": "user", "content": final_input})

    with st.chat_message("assistant"):
        with st.spinner("Extracting parameters and running semantic retrieval query..."):

            context_string = ""
            retrieved_chunks = []
            retrieved_metadatas = []

            if vector_collection.count() > 0:
                previous_user_turns = [
                    m["content"] for m in st.session_state.messages[:-1] if m["role"] == "user"
                ]
                retrieval_query = (previous_user_turns[-1] + "\n" + final_input) if previous_user_turns else final_input
                query_vector = model_engine.encode([retrieval_query]).tolist()[0]

                if settings["use_hybrid"]:
                    retrieved_chunks, retrieved_metadatas = hybrid_search(
                        vector_collection, retrieval_query, query_vector, top_k=3
                    )
                else:
                    search_results = query_collection(vector_collection, query_vector, n_results=3)
                    if search_results and search_results['documents'][0]:
                        retrieved_chunks = search_results['documents'][0]
                        retrieved_metadatas = search_results['metadatas'][0]

                context_string = build_context_string(retrieved_chunks, retrieved_metadatas)

            rag_grounded_system_prompt = build_rag_system_prompt(settings["system_prompt"], context_string)

            try:
                messages_with_system = [{"role": "system", "content": rag_grounded_system_prompt}] + st.session_state.messages

                response = run_chat_completion(
                    messages_with_system, settings["model"], settings["temperature"], settings["max_tokens"]
                )

                answer = response.choices[0].message.content

                if getattr(response, "usage", None):
                    st.session_state.token_stats["prompt"] += response.usage.prompt_tokens
                    st.session_state.token_stats["completion"] += response.usage.completion_tokens
                    st.session_state.token_stats["total"] += response.usage.total_tokens

                st.markdown(answer)

                if retrieved_chunks:
                    with st.expander("🔍 Sources Used"):
                        for rank_id, (chunk_piece, meta) in enumerate(zip(retrieved_chunks, retrieved_metadatas)):
                            page_label = f"Page {meta['page']}" if meta.get("page", -1) != -1 else "N/A"
                            st.caption(f"**[{rank_id + 1}] {meta['source']} — {page_label}**")
                            st.info(chunk_piece)

                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.rerun()

            except Exception as e:
                error_msg = str(e)
                if "401" in error_msg:
                    st.error("❌ Invalid API Key!")
                elif "429" in error_msg:
                    st.error("⏳ Rate limit reached. Pause queries!")
                else:
                    st.error(f"❌ Error Engine Fault: {error_msg}")
