# Multimodal RAG Engine — SEBI DRHP IPO Filings

## Overview & Architecture

End-to-end multimodal RAG pipeline for SEBI IPO (DRHP) filings. Three 500-page PDFs undergo **heuristic PyMuPDF page triage** (vector drawings, financial keywords) to filter ~1,500 raw pages down to high-signal chart and financial-statement pages (~15% reduction), eliminating legal boilerplate before LlamaParse. Parsed Markdown/JSON is split into text/table and chart blocks. Local **CLIP ViT-B-32** encodes chart images; **sentence-transformers** encode prose and pipe-delimited tables. Both live in one Qdrant collection with named vectors (`image`, `text`), backed by a local key-value docstore. A **LangChain Multi-Vector Retriever** implements per-document round-robin retrieval so cross-company comparisons are balanced. Answers are synthesized by **Gemini VLM** with strict `[Doc Name, Page N]` inline citations; a redaction refusal guardrail detects unpriced SEBI placeholders (`₹ [●]`) and returns zero-hallucination refusal.

## Key Engineering Highlights

- **Heuristic Page-Triage Pre-Filter**: PyMuPDF (`get_images`, vector drawings, financial keywords) filters ~1,500 raw pages across three ~500-page DRHPs down to high-signal chart/financial pages, cutting LlamaParse API usage by ~85% and eliminating legal boilerplate noise.

- **Balanced Multi-Document Retrieval**: Per-filing top-K retrieval across text/table and CLIP image vectors with round-robin round-robin interleaving and a hard per-document cap, so every filing is evenly represented in cross-company comparisons.

- **Redaction Refusal Guardrail**: Verified zero-hallucination refusal on legally unpriced SEBI DRHP placeholders (`₹ [●]`); the generator returns a fixed refusal string instead of inventing numbers.

## Evaluation Benchmark

| Metric | Value |
|---|---|
| Recall@5 | 0.5185 |
| MRR@5 | 0.5500 |
| 3-Doc Balance Rate | 1.0000 |
| Citation Precision | n/a (retrieval-only mode) |

9 answerable questions (single-doc table lookups + cross-document comparisons); 1 unanswerable placeholder-refusal question.

## Project Structure & Quickstart

```
sebi-rag-engine/
├── main.py          CLI entry point (ingest / index / stats / ask)
├── eval.py          Ground-truth evaluation harness
├── filter_drhps.py  Heuristic page-triage script
├── .gitignore
├── .env             LLAMA_CLOUD_API_KEY, GOOGLE_API_KEY, optional QDRANT_URL
├── src/
│   ├── ingest.py    LlamaParse + PyMuPDF parsing, figure extraction
│   ├── indexer.py   CLIP + sentence-transformer embeddings, Qdrant MultiVectorRetriever
│   ├── retriever.py Balanced cross-document retrieval, per-doc round-robin
│   └── generator.py Gemini VLM synthesis with citation enforcement
├── data/
│   ├── raw/         Source DRHP PDFs
│   ├── raw_unp/     Unfiltered PDF originals
│   ├── parsed/      LlamaParse JSON/Markdown cache
│   ├── figures/     Extracted chart PNGs + manifests
│   └── docstore/    Key-value page payloads
├── qdrant_db/       Local Qdrant vector database
└── eval_results.txt Evaluation metrics (see above)
```

### Quickstart

```bash
# 1. Set API keys in .env
echo "LLAMA_CLOUD_API_KEY=your_key" >> .env
echo "GOOGLE_API_KEY=your_key" >> .env

# 2. Create conda env (python 3.11)
conda create -n sebi-rag python=3.11 -y
conda activate sebi-rag
pip install -e .

# 3. Filter DRHPs (keeps high-signal pages only)
python filter_drhps.py

# 4. Ingest & index
python main.py ingest
python main.py index

# 5. Ask a question (global flags precede subcommand)
python main.py ask "What was the revenue from operations for Fiscal 2026 in filing_1.pdf?"

# 6. Run evaluation
python eval.py --retrieval-only
```

### CLI Flags (global, precede subcommands)

- `-v` / `--verbose` — debug logging
- `-q` / `--quiet` — warnings/errors only
- `--version` — print version