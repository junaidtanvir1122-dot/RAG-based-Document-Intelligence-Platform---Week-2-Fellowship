"""
ChromaDB persistent vector store: collection access, add, delete, query.
"""
import streamlit as st
import chromadb

COLLECTION_NAME = "enterprise_rag_vault"
DB_PATH = "./chroma_db_storage"


@st.cache_resource
def get_vector_db():
    persistent_client = chromadb.PersistentClient(path=DB_PATH)
    return persistent_client.get_or_create_collection(COLLECTION_NAME)


def add_chunks(collection, chunk_ids, chunks, embeddings, metadatas):
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=chunk_ids,
    )


def delete_by_source(collection, filename):
    collection.delete(where={"source": filename})


def wipe_database():
    chromadb.PersistentClient(path=DB_PATH).delete_collection(COLLECTION_NAME)


def query_collection(collection, query_embedding, n_results=3, where=None, include=None):
    include = include or ["documents", "metadatas"]
    kwargs = {"query_embeddings": [query_embedding], "n_results": n_results, "include": include}
    if where:
        kwargs["where"] = where
    return collection.query(**kwargs)
