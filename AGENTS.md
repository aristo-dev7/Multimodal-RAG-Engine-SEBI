# Project Rules: Multimodal Document RAG Engine
- Stack: Python 3.11, LangChain, LlamaParse, open-clip-torch (ViT-B-32), Qdrant (local disk `./qdrant_db`), PyMuPDF (fitz), pytest.
- Core Architecture:
  1. `src/ingest.py`: Parse SEBI filings into structured Markdown/JSON with `source_doc` and `page_number` metadata via LlamaParse; cache outputs to `data/parsed/` so API calls never repeat. Extract embedded figures/charts per page with PyMuPDF.
  2. `src/indexer.py`: Generate local CLIP (`ViT-B-32`) embeddings for charts and dense text embeddings for text/Markdown tables. Implement LangChain `MultiVectorRetriever` backed by local Qdrant and a local key-value docstore holding raw Markdown tables, text chunks, and image paths linked via `doc_id`.
  3. `src/retriever.py` & `src/generator.py`: Cross-document balanced retrieval across multiple filings + VLM/LLM synthesis enforcing strict inline `[Doc Name, Page N]` citations.
  4. `main.py` & `tests/test_pipeline.py`: CLI runner + mocked unit tests (`pytest -q`).
- Token-Saving Rules: Keep responses concise. Batch file edits. Never re-run LlamaParse on cached files. Use mocks in unit tests.
