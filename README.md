# Multimodal RAG Engine for SEBI IPO Filings

A local-first multimodal retrieval-augmented generation (RAG) pipeline for analyzing SEBI Draft Red Herring Prospectuses (DRHPs). It combines text, tables, charts, and figures, supports balanced retrieval across multiple filings, and generates Gemini-backed answers with page-level citations.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: Not specified](https://img.shields.io/badge/license-not%20specified-lightgrey.svg)](#license)

## Highlights

- **Multimodal indexing:** Separately embeds prose/tables and chart images using sentence-transformers and CLIP ViT-B-32.
- **Local vector storage:** Stores named `text` and `image` vectors in local Qdrant and page payloads in a local key-value docstore.
- **Cross-document balance:** Uses round-robin retrieval and per-document limits so no single filing dominates a comparison.
- **Cited synthesis:** Sends retrieved context and chart images to Gemini and validates inline `[Document Name, Page N]` citations.
- **Redaction guardrail:** Refuses to invent values for legally unpriced SEBI placeholders such as `₹ [●]`.
- **Cost-conscious ingestion:** Heuristic PyMuPDF page triage can remove low-signal boilerplate before LlamaParse, reducing parsing workload.
- **Scriptable CLI:** Supports plain-text and JSON output, configurable retrieval limits, log levels, and exit codes.

## Evaluation

The included retrieval benchmark contains 9 answerable questions and 1 unanswerable redacted-value question.

| Metric | Score |
|---|---:|
| Recall@5 | 0.5185 |
| MRR@5 | 0.5500 |
| 3-document balance rate | 1.0000 |
| Retrieval-only citation precision | N/A |

Run the same benchmark with:

```bash
python eval.py --retrieval-only
```

`eval_results.txt` contains the recorded evaluation output. Metrics reflect the included fixture corpus and should not be treated as a universal benchmark for every filing or question type.

## Architecture

```text
SEBI PDF(s)
    |
    v
PyMuPDF page triage / figure extraction
    |
    v
LlamaParse -> cached Markdown / JSON pages
    |
    +--> Sentence-transformer (384-d text embeddings)
    |        \
    |         +--> Qdrant named text vectors
    +--> CLIP ViT-B-32 (512-d image embeddings)
             \
              +--> Qdrant named image vectors
                           |
                           v
            Local docstore + balanced retriever
                           |
                           v
              Gemini VLM / citation validation
```

## Repository Structure

```text
.
├── main.py              # CLI entry point
├── filter_drhps.py      # Optional heuristic PDF page triage
├── eval.py              # Ground-truth retrieval/evaluation harness
├── src/
│   ├── ingest.py        # PDF parsing, caching, and figure extraction
│   ├── indexer.py       # Embeddings, local Qdrant, and docstore
│   ├── retriever.py     # Balanced text/chart retrieval
│   └── generator.py     # Gemini synthesis and citation guardrails
├── tests/
│   ├── conftest.py
│   └── test_pipeline.py # Offline mocked pipeline tests
├── PLAN.md              # Implementation plan and project phases
├── AGENTS.md            # Project-specific contributor conventions
└── .gitignore
```

Runtime-generated paths such as `data/`, `qdrant_db/`, `.env`, and `.venv/` are intentionally excluded from Git.

## Requirements

- Python 3.11
- A LlamaParse / LlamaCloud API key for PDF ingestion
- A Gemini API key for answer synthesis
- Enough disk space for model downloads and the local Qdrant database
- Optional GPU support via PyTorch/CUDA; CPU is supported

The source PDFs themselves are not included in the public repository. Add your own PDFs to `data/raw/` before ingestion.

## Installation

```bash
git clone https://github.com/aristo-dev7/Multimodal-RAG-Engine-SEBI.git
cd Multimodal-RAG-Engine-SEBI

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install \
  requests pymupdf llama-cloud llama-parse \
  torch open-clip-torch sentence-transformers \
  langchain-core langchain langchain-classic langchain-qdrant \
  qdrant-client pytest
```

For Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Configuration

Create a `.env` file in the repository root:

```dotenv
LLAMA_CLOUD_API_KEY=your_llama_cloud_key
GOOGLE_API_KEY=your_gemini_key

# Optional overrides
SEBI_LLM_MODEL=gemini-flash-latest
SEBI_DEVICE=cpu                 # or cuda
SEBI_QDRANT_PATH=./qdrant_db
SEBI_DOCSTORE_PATH=./data/docstore
SEBI_COLLECTION=sebi_multimodal
SEBI_EMBED_BATCH_SIZE=32
```

Supported key aliases:

| Purpose | Primary variable | Alias |
|---|---|---|
| PDF parsing | `LLAMA_CLOUD_API_KEY` | — |
| Gemini | `GOOGLE_API_KEY` | `GEMINI_API_KEY`, `SEBI_LLM_API_KEY` |
| Synthesis model | `SEBI_LLM_MODEL` | `SEBI_VLM_MODEL` |
| Qdrant URL | `SEBI_QDRANT_URL` | `QDRANT_URL` |

The application loads `.env` where supported by the environment setup. Do not commit real API keys.

## Quick Start

```bash
mkdir -p data/raw
# Copy one or more DRHP PDF files into data/raw/

# Optional: pre-filter pages into data/raw_unp/
python filter_drhps.py

# Parse PDFs and extract figures
python main.py ingest

# Build or rebuild the local index
python main.py index --reset

# Check the index
python main.py stats

# Ask a question
python main.py ask "Compare the revenue growth across the filing documents" --sources
```

Global flags must precede the subcommand:

```bash
python main.py -v ask "What are the main risk factors?"
python main.py -q stats --json
python main.py --version
```

## CLI Reference

### `ingest`

Parses PDFs and writes cached results under `data/parsed/`.

```bash
python main.py ingest [--raw DIR] [--parsed DIR] [--figures DIR] [--json]
```

### `index`

Parses missing content as needed and builds the local Qdrant index.

```bash
python main.py index [--reset] [--raw DIR] [--parsed DIR] [--figures DIR] [--json]
```

### `stats`

Reports point and named-vector counts.

```bash
python main.py stats [--json]
```

### `ask`

Retrieves relevant passages and generates a grounded answer.

```bash
python main.py ask QUESTION \
  [--k N] [--per-document-k N] [--chart-k N] \
  [--no-charts] [--model NAME] [--sources] [--json]
```

Useful options:

- `--k`: total retrieval slots (default: 6)
- `--per-document-k`: maximum passages from one filing (default: 2)
- `--chart-k`: maximum chart passages added after text retrieval
- `--no-charts`: disable chart retrieval
- `--sources`: append validated source citations
- `--json`: emit a machine-readable answer object

## Testing

The test suite is designed to run offline using mocks rather than live API calls, model downloads, or Qdrant instances.

```bash
pytest -q
```

For a retrieval-only evaluation without LLM API calls:

```bash
python eval.py --retrieval-only
```

## Data, Security, and Reproducibility

- `.env`, source PDFs, parsed caches, extracted figures, local vectors, and model artifacts are excluded by `.gitignore`.
- Never commit API keys or private filing data.
- The pipeline caches parsed documents under `data/parsed/` to avoid repeated LlamaParse calls.
- Retrieval quality depends on document layout, OCR/parser behavior, embedding models, and question difficulty.
- Answers are grounded in retrieved context and validated citations, but they should still be reviewed against the original filing.

## Limitations

- SEBI filing PDFs may contain complex layouts that do not parse consistently.
- Image search requires extracted chart or figure content.
- Cross-document retrieval does not independently verify accounting definitions or reconciliation adjustments.
- Gemini availability and model aliases are subject to provider changes.
- Reported evaluation results are only an initial benchmark, not a compliance or investment-grade accuracy claim.

## Contributing

Contributions are welcome. Please:

1. Create a focused branch for each change.
2. Add or update tests for behavior changes.
3. Run `pytest -q` before submitting.
4. Keep API keys and document data out of commits.

## License

No license is currently specified. Until a license is added, the repository's code and assets should be treated as not explicitly granted for reuse, modification, or redistribution. Add a suitable `LICENSE` file before publishing source code or data under an open-source license.

## Disclaimer

This project is for research and document-analysis experimentation. It is not legal, financial, investment, or regulatory advice. Review all figures and conclusions against the source filings and seek appropriate professional guidance before making decisions.