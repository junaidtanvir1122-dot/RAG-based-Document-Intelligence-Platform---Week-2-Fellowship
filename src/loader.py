"""
File loading: turns an uploaded PDF/TXT/Markdown file into a list of
page-level text blocks ready for chunking.
"""
import streamlit as st
from pypdf import PdfReader


def load_file_pages(uploaded_file):
    """Returns (num_pages, page_blocks) where page_blocks is a list of
    {"text": ..., "page": ...} dicts. page is None for non-paginated files."""
    filename = uploaded_file.name
    ext = filename.split(".")[-1].lower()

    page_blocks = []

    if ext == "pdf":
        pdf_reader = PdfReader(uploaded_file)
        num_pages = len(pdf_reader.pages)
        for page_num, page_obj in enumerate(pdf_reader.pages):
            extracted_page_text = page_obj.extract_text()
            if extracted_page_text:
                page_blocks.append({"text": extracted_page_text, "page": page_num + 1})

    elif ext in ("txt", "md"):
        raw_text = uploaded_file.read().decode("utf-8")
        num_pages = 1
        page_blocks.append({"text": raw_text, "page": None})

    else:
        st.error(f"Unsupported file type: {filename}")
        return 0, []

    return num_pages, page_blocks
