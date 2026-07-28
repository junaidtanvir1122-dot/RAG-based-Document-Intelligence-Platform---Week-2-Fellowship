"""
Prompt templates and system-prompt assembly.
"""

# Three prompt styles, all grounded in retrieved context only — they
# differ in output style, which is a useful variable to compare in the
# Prompt Templates tuning tab.
templates = {
    "-- Select --": "",
    "Grounded Q&A (strict)":
        "Using only the retrieved context below, answer the following question. "
        "If the context does not contain the answer, say so explicitly instead of guessing.\n\nQuestion: ",
    "Reasoning (step-by-step)":
        "Using only the retrieved context below, think through this step by step: "
        "first identify the relevant facts from the context, then reason toward the answer, "
        "then state your final answer with a citation.\n\nQuestion: ",
    "Concise (data only)":
        "Using only the retrieved context below, answer in the fewest words possible — "
        "just the key fact(s) and a citation. No explanation, no extra sentences.\n\nQuestion: ",
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise enterprise engineering assistant. Always ground your "
    "responses strictly inside the provided context. If context cannot solve "
    "the query, politely refuse to answer."
)


def build_context_string(retrieved_chunks, retrieved_metadatas):
    if not retrieved_chunks:
        return ""
    context_parts = []
    for chunk_text, meta in zip(retrieved_chunks, retrieved_metadatas):
        page_label = f"Page {meta['page']}" if meta.get("page", -1) != -1 else "N/A"
        context_parts.append(f"[Source: {meta['source']} | {page_label}]\n{chunk_text}")
    return "\n\n".join(context_parts)


def build_rag_system_prompt(base_system_prompt, context_string):
    return (
        f"{base_system_prompt}\n\n"
        f"Use the following verified context snippets extracted from the client documents to validate and compose your response. "
        f"Every point generated MUST cite its source document and page number when available.\n\n"
        f"Context Payload:\n{context_string}"
    )
