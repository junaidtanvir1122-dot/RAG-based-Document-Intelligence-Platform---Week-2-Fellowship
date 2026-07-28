"""
Hybrid search: fuses ChromaDB semantic results with BM25 keyword results
via Reciprocal Rank Fusion.
"""
import streamlit as st
from rank_bm25 import BM25Okapi


def build_bm25_index():
    if not st.session_state.bm25_corpus:
        return None
    tokenized = [c["text"].lower().split() for c in st.session_state.bm25_corpus]
    return BM25Okapi(tokenized)


def hybrid_search(vector_collection, query_text, query_embedding, top_k=3, rrf_k=60):
    semantic_results = vector_collection.query(
        query_embeddings=[query_embedding], n_results=min(10, vector_collection.count()),
        include=["documents", "metadatas"],
    )
    semantic_ids = semantic_results.get("ids", [[]])[0] if semantic_results.get("ids") else []
    if not semantic_ids and semantic_results["documents"][0]:
        semantic_ids = [f"sem_{i}" for i in range(len(semantic_results["documents"][0]))]

    bm25 = build_bm25_index()
    keyword_ranked_ids = []
    if bm25:
        tokenized_query = query_text.lower().split()
        scores = bm25.get_scores(tokenized_query)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:10]
        keyword_ranked_ids = [st.session_state.bm25_corpus[i]["id"] for i in ranked_idx]

    fused_scores = {}
    for rank, cid in enumerate(semantic_ids):
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (rrf_k + rank + 1)
    for rank, cid in enumerate(keyword_ranked_ids):
        fused_scores[cid] = fused_scores.get(cid, 0) + 1 / (rrf_k + rank + 1)

    top_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]

    lookup = {}
    if semantic_results["documents"][0]:
        for i, cid in enumerate(semantic_ids):
            lookup[cid] = (semantic_results["documents"][0][i], semantic_results["metadatas"][0][i])
    for c in st.session_state.bm25_corpus:
        if c["id"] not in lookup:
            lookup[c["id"]] = (c["text"], {"source": c["source"], "page": c["page"]})

    final_chunks, final_metas = [], []
    for cid in top_ids:
        if cid in lookup:
            t, m = lookup[cid]
            final_chunks.append(t)
            final_metas.append(m)
    return final_chunks, final_metas
