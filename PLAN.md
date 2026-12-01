# Plan

## Phase 1 - ingestion (`src/ingest.py`) - done
## Phase 2 - multimodal indexing (`src/indexer.py`) - done

## Phase 3 - balanced retrieval + cited synthesis - in progress
1. `src/retriever.py`
   - `Passage` / `RetrievalResult` value objects with `[Doc, Page N]` citations.
   - `BalancedRetriever`: Qdrant text-vector search over child chunks, resolved to
     whole pages through the local docstore, plus CLIP chart search.
   - Round-robin cross-document balancing (`k`, `per_document_k`) with score-based
     overflow fill so no single filing dominates and no slot is wasted.
   - Context formatter with per-passage and total character budgets.
2. `src/generator.py`
   - `GeminiClient`: stdlib-free REST call (`requests`), retries with backoff,
     multimodal inline image parts, typed errors.
   - `Generator`: strict grounding prompt, inline citation extraction/validation,
     source appendix fallback, refusal when retrieval is empty.
3. Verification: offline mocked smoke check (fake Qdrant hits + fake LLM client)
   plus import/compile check of both modules.

## Phase 4 - CLI + mocked test suite - done
1. `main.py`
   - `argparse` CLI with `ingest`, `index`, `stats` and `ask` subcommands.
   - Shared flags: `-v/--verbose`, `-q/--quiet`, `--json`; per-command path
     overrides (`--raw`, `--parsed`, `--figures`), `--reset` for indexing, and
     retrieval/synthesis knobs (`--k`, `--per-document-k`, `--chart-k`,
     `--no-charts`, `--model`, `--sources`).
   - Typed exit codes (`0` ok, `1` pipeline error, `2` usage) with single-line
     stderr diagnostics; JSON stays on stdout so the CLI is scriptable.
2. `tests/test_pipeline.py` + `tests/conftest.py`
   - Fully offline: fake text embedder hits, fake docstore, fake LLM client,
     monkeypatched `requests.post`; no Qdrant, CLIP or Gemini calls.
   - Coverage: context budgeting, round-robin balancing + per-document cap +
     overflow fill, page attachment, chart fallback, citation validation and
     source-appendix fallback, refusal handling, Gemini retry/error paths,
     and CLI exit codes/JSON output.
3. Verification: `pytest -q`.

## Phase 5 - end-to-end verification - done
1. Env + imports: `.env` loads (`LLAMA_CLOUD_API_KEY`, `GOOGLE_API_KEY`), all
   `src/` modules and `main.py` import cleanly.
2. `pytest -q`: 52 passed.
3. Multimodal proof: real PDFs contain no chart figures (verified by fresh
   PyMuPDF extraction), so the multimodal path is proven on a synthetic chart
   fixture in a throwaway Qdrant/docstore: CLIP `ViT-B-32` -> 512-d normalised
   vectors, named vectors `text`(384)/`image`(512), chart payloads linked to
   docstore pages via `doc_id`, CLIP text->image chart search hits.
4. Live cross-document query through `main.py ask`: fixed retired default model
   (`gemini-2.5-flash` -> `gemini-flash-latest` alias) after an HTTP 404.
5. `git status`: `.env`, `data/`, `qdrant_db/` ignored.

## Phase 6 - ground-truth evaluation harness - done
1. `data/eval_set.json`: 10 questions grounded in the cached `data/parsed/`
   pages (single-document table lookups, cross-document comparisons, and one
   unanswerable `₹ [●]` DRHP placeholder query with `expected_sources: []`).
2. `eval.py`: reuse `BalancedRetriever` and `Generator` directly; compute
   Recall@5 / MRR@5 over `(source_doc, page_number)` tuples, parse inline
   `[Doc Name, Page N]` tags for citation precision, and support
   `--retrieval-only` with zero LLM API calls.
3. Run once against the existing local index and write `eval_results.txt`.

### Fixes found by Phase 5
- `src/generator.py`: default model was retired upstream (404); now the
  `gemini-flash-latest` alias, overridable with `SEBI_LLM_MODEL`.
- `src/retriever.py`: `_balanced_select` de-duplicated identical chunk text only,
  so one page could occupy 3 of 6 slots (identical rendered context). Now keeps
  the best-scoring chunk per `(document, doc_id)` page, charts still distinct by
  image path.
- `src/indexer.py`: `index_stats` reported `vectors: 0` because
  `collection.vectors_count` is unreliable for named-vector local collections;
  now counts points per named vector (`vectors_text`, `vectors_image`).
