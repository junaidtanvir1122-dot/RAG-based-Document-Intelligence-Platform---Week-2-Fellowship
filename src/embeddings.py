"""
Embedding model loading and encoding helpers.
"""
import streamlit as st
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')


@st.cache_resource
def load_second_embedding_model(model_name):
    """Loads an alternate embedding model on demand for side-by-side
    comparison against the primary model."""
    return SentenceTransformer(model_name)
