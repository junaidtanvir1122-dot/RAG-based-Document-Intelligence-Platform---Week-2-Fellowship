"""
Side-by-side embedding-model comparison used by the Retrieval Tuning
Studio's "Embedding Models" tab.
"""
import numpy as np
from sentence_transformers import util


def compare_embedding_models(model_a, model_b, query_text, candidate_chunks, top_k=3):
    """Encodes the query and candidate chunks with both models and returns
    the top_k indices + score arrays for each."""
    query_vec_a = model_a.encode(query_text, convert_to_tensor=True)
    query_vec_b = model_b.encode(query_text, convert_to_tensor=True)
    chunk_vecs_a = model_a.encode(candidate_chunks, convert_to_tensor=True)
    chunk_vecs_b = model_b.encode(candidate_chunks, convert_to_tensor=True)

    scores_a = util.cos_sim(query_vec_a, chunk_vecs_a)[0].cpu().numpy()
    scores_b = util.cos_sim(query_vec_b, chunk_vecs_b)[0].cpu().numpy()

    top_a = np.argsort(-scores_a)[:top_k]
    top_b = np.argsort(-scores_b)[:top_k]

    return top_a, scores_a, top_b, scores_b
