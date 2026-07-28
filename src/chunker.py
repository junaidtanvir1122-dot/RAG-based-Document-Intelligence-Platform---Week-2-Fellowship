"""
Text splitting: turns page blocks into (chunk_text, metadata) pairs.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_into_chunks(page_blocks, filename, ext, chunk_size=500, chunk_overlap=75):
    """Splits each page block's text and attaches source metadata.
    Returns (all_chunks, all_metadatas)."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_chunks = []
    all_metadatas = []
    for block in page_blocks:
        chunks_for_block = text_splitter.split_text(block["text"])
        for chunk_text in chunks_for_block:
            all_chunks.append(chunk_text)
            all_metadatas.append({
                "source": filename,
                "page": block["page"] if block["page"] is not None else -1,
                "file_type": ext,
            })

    return all_chunks, all_metadatas


def split_text_only(text, chunk_size=500, chunk_overlap=75):
    """Used by the Tuning Studio to re-split raw text without touching
    the live vector DB."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return text_splitter.split_text(text)
