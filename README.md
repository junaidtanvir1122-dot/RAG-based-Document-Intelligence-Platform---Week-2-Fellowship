# Enterprise Document Intelligence Platform

Multi-document RAG assistant built with Streamlit. Upload PDF/TXT/Markdown
files, they get chunked and embedded into ChromaDB, and questions are
answered using retrieved context with source citations, hybrid
(semantic + keyword) search, and a tuning studio for experimenting with
chunking, prompts, and embedding models.

Originally a single `app.py` file — this version is split into modules
for readability and maintainability.

## Project structure

```
enterprise_rag_system/
├── app.py                 # Entry point — wires everything together
├── config.py               # Env vars, API client, Streamlit page config, pricing table
├── requirements.txt
├── .env.example
├── src/                    # Core logic (no Streamlit UI code)
│   ├── loader.py            # Reads PDF/TXT/MD files into page-level text blocks
│   ├── chunker.py            # Splits text into chunks (RecursiveCharacterTextSplitter)
│   ├── embeddings.py          # Loads sentence-transformer embedding models
│   ├── vectordb.py            # ChromaDB collection: add / delete / query / wipe
│   ├── retriever.py            # Hybrid search (semantic + BM25, fused with RRF)
│   ├── similarity.py            # Side-by-side embedding-model comparison
│   ├── llm.py                    # OpenRouter/OpenAI chat completion calls
│   ├── prompt.py                   # Prompt templates + system-prompt assembly
│   └── exporter.py                  # Chat export to plain text
└── ui/                       # Streamlit UI rendering (calls into src/)
    ├── sidebar.py              # Model settings, chunking config, DB stats, token usage
    ├── uploader.py              # File upload, Document Library, Document Comparison
    ├── similarity_ui.py           # Retrieval Tuning Studio (4 tabs)
    └── chat.py                     # Main chat / RAG Q&A interface
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your OPENROUTER_API_KEY
streamlit run app.py
```

## Notes

- The vector database persists to `./chroma_db_storage` (created on first run).
- All functionality from the original single-file app is preserved —
  this is a structural refactor only, no behavior changes.
