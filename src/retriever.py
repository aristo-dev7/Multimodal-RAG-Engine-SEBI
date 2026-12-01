"""Phase 3 - cross-document balanced retrieval for SEBI filings.

Child chunks are matched against the local Qdrant ``text`` vector (and charts
against the CLIP ``image`` vector), then resolved back to whole pages through
the local docstore built in :mod:`src.indexer`.

The defining behaviour is *balance*: instead of letting one long filing fill
every retrieval slot, hits are bucketed per ``source_doc`` and selected
round-robin, with a hard per-document cap and a score-ordered overflow pass so
remaining slots are still used when the corpus is small.  Every passage keeps
``source_doc`` and ``page_number`` so downstream synthesis can emit exact
``[Document Name, Page N]`` citations.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from src.indexer import (
    TEXT_VECTOR,
    ClipEmbedder,
    IndexConfig,
    IndexerError,
    LocalDocStore,
    TextEmbedder,
    client_for,
    distinct_source_docs,
    search_charts,
    source_document_filter,
)

logger = logging.getLogger(__name__)

DEFAULT_K = 6
DEFAULT_PER_DOCUMENT_K = 3
DEFAULT_CHART_K = 2
DEFAULT_FETCH_MULTIPLIER = 6
CONTEXT_PASSAGE_CHARS = 2000
CONTEXT_TOTAL_CHARS = 12000

PassageKind = Literal["text", "table", "chart"]


class RetrieverError(RuntimeError):
    """Raised when the index cannot be queried or its payloads are malformed."""


# --------------------------------------------------------------------------- #
# Value objects
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Passage:
    """One retrieved chunk together with the page it belongs to."""

    doc_id: str
    source_doc: str
    page_number: int
    kind: PassageKind
    text: str
    score: float
    page_content: str = ""
    image_path: Path | None = None
    chunk_id: str = ""

    @property
    def citation(self) -> str:
        """Inline citation label, e.g. ``[company_a.pdf, Page 12]``."""
        return f"[{self.source_doc}, Page {self.page_number}]"

    @property
    def is_chart(self) -> bool:
        return self.kind == "chart"

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_doc": self.source_doc,
            "page_number": self.page_number,
            "kind": self.kind,
            "text": self.text,
            "score": self.score,
            "image_path": str(self.image_path) if self.image_path else None,
            "chunk_id": self.chunk_id,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Balanced retrieval output for one query."""

    query: str
    passages: tuple[Passage, ...] = ()
    per_document: dict[str, int] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.passages)

    def __len__(self) -> int:
        return len(self.passages)

    @property
    def documents(self) -> tuple[str, ...]:
        """Unique source documents in order of first appearance."""
        seen: dict[str, None] = {}
        for passage in self.passages:
            seen.setdefault(passage.source_doc, None)
        return tuple(seen)

    @property
    def charts(self) -> tuple[Passage, ...]:
        return tuple(passage for passage in self.passages if passage.is_chart)

    @property
    def citations(self) -> tuple[str, ...]:
        """Deduplicated citation labels in order of appearance."""
        seen: dict[str, None] = {}
        for passage in self.passages:
            seen.setdefault(passage.citation, None)
        return tuple(seen)


def format_context(
    result: RetrievalResult,
    *,
    max_chars: int = CONTEXT_TOTAL_CHARS,
    max_chars_per_passage: int = CONTEXT_PASSAGE_CHARS,
) -> str:
    """Render passages as a numbered context block for an LLM prompt.

    Each block starts with ``[n] [Document, Page N] (kind)`` so the model can
    copy the citation verbatim, and the whole block is capped at ``max_chars``.
    """
    if max_chars <= 0:
        raise RetrieverError(f"max_chars must be positive, got {max_chars}")
    if max_chars_per_passage <= 0:
        raise RetrieverError(
            f"max_chars_per_passage must be positive, got {max_chars_per_passage}"
        )

    blocks: list[str] = []
    used = 0
    for index, passage in enumerate(result.passages, start=1):
        body = _truncate(passage.page_content or passage.text, max_chars_per_passage)
        if not body:
            continue
        block = f"[{index}] {passage.citation} ({passage.kind})\n{body}"
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining].rstrip()
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


def _truncate(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "\u2026"


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


class BalancedRetriever:
    """Balanced multi-document retriever over the local hybrid index."""

    def __init__(
        self,
        *,
        config: IndexConfig | None = None,
        k: int = DEFAULT_K,
        per_document_k: int = DEFAULT_PER_DOCUMENT_K,
        chart_k: int = DEFAULT_CHART_K,
        fetch_multiplier: int = DEFAULT_FETCH_MULTIPLIER,
        min_score: float = 0.0,
        include_charts: bool = True,
        source_docs: Sequence[str] | None = None,
        discover_source_docs: bool = True,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ClipEmbedder | None = None,
    ) -> None:
        if k < 1:
            raise RetrieverError(f"k must be >= 1, got {k}")
        if per_document_k < 1:
            raise RetrieverError(f"per_document_k must be >= 1, got {per_document_k}")
        if chart_k < 0:
            raise RetrieverError(f"chart_k must be >= 0, got {chart_k}")
        if fetch_multiplier < 1:
            raise RetrieverError(f"fetch_multiplier must be >= 1, got {fetch_multiplier}")

        self.config = config or IndexConfig.from_env()
        self.k = k
        self.per_document_k = per_document_k
        self.chart_k = chart_k
        self.fetch_multiplier = fetch_multiplier
        self.min_score = float(min_score)
        self.include_charts = include_charts and chart_k > 0
        self.source_docs = _clean_documents(source_docs)
        self.discover_source_docs = discover_source_docs
        self._text_embedder = text_embedder
        self._image_embedder = image_embedder
        self._docstore: LocalDocStore | None = None
        self._collection_ready: bool | None = None
        self._known_documents: tuple[str, ...] | None = None

    # -- lazy collaborators ------------------------------------------------- #

    @property
    def text_embedder(self) -> TextEmbedder:
        if self._text_embedder is None:
            self._text_embedder = TextEmbedder(
                self.config.text_model, device=self.config.device
            )
        return self._text_embedder

    @property
    def image_embedder(self) -> ClipEmbedder:
        if self._image_embedder is None:
            self._image_embedder = ClipEmbedder(
                self.config.clip_model,
                pretrained=self.config.clip_pretrained,
                device=self.config.device,
            )
        return self._image_embedder

    @property
    def docstore(self) -> LocalDocStore:
        if self._docstore is None:
            self._docstore = LocalDocStore(self.config.docstore_path)
        return self._docstore

    # -- public API --------------------------------------------------------- #

    def known_documents(self) -> tuple[str, ...]:
        """Every ``source_doc`` present in the index (cached after first call).

        An explicit ``source_docs`` filter wins; otherwise the payloads stored
        in Qdrant are scrolled once to discover the filings.  Discovery
        failures degrade to an unfiltered search instead of breaking retrieval.
        """
        if self._known_documents is not None:
            return self._known_documents
        if self.source_docs:
            self._known_documents = self.source_docs
            return self._known_documents
        if not self.discover_source_docs:
            self._known_documents = ()
            return self._known_documents

        try:
            documents = distinct_source_docs(self.config)
        except IndexerError as exc:
            logger.warning("cannot list indexed documents (%s); searching all", exc)
            documents = []
        except Exception as exc:  # pragma: no cover - backend failure
            logger.warning("cannot list indexed documents (%s); searching all", exc)
            documents = []
        self._known_documents = tuple(documents)
        return self._known_documents

    def ensure_ready(self) -> None:
        """Fail fast when the collection is missing or empty."""
        if self._collection_ready:
            return
        try:
            client = client_for(self.config)
            names = {item.name for item in client.get_collections().collections}
        except IndexerError as exc:
            raise RetrieverError(f"cannot open Qdrant: {exc}") from exc
        except Exception as exc:  # pragma: no cover - backend failure
            raise RetrieverError(f"cannot open Qdrant: {exc}") from exc

        if self.config.collection not in names:
            raise RetrieverError(
                f"collection {self.config.collection!r} not found in "
                f"{self._backend_label()}; build the index first"
            )
        try:
            info = client.get_collection(self.config.collection)
        except Exception as exc:  # pragma: no cover - backend failure
            raise RetrieverError(
                f"cannot read collection {self.config.collection!r}: {exc}"
            ) from exc
        if not int(info.points_count or 0):
            raise RetrieverError(
                f"collection {self.config.collection!r} is empty; build the index first"
            )
        self._collection_ready = True

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        source_docs: Sequence[str] | None = None,
    ) -> RetrievalResult:
        """Return a balanced, cross-document set of passages for ``query``.

        ``top_k`` (default :attr:`per_document_k`, 3) chunks are fetched per
        filing from both the text/table and the CLIP image vectors, deduplicated
        by ``doc_id`` and interleaved so every filing is represented.  A query
        that names one filing boosts that filing while keeping the others as
        fallback evidence.
        """
        question = query.strip()
        if not question:
            raise RetrieverError("query must not be empty")

        per_document = self.per_document_k if top_k is None else int(top_k)
        if per_document < 1:
            raise RetrieverError(f"top_k must be >= 1, got {per_document}")

        self.ensure_ready()
        limit = max(self.k * self.fetch_multiplier, per_document * 4)

        requested = _clean_documents(source_docs)
        documents = requested or self.known_documents()
        priority = _named_document(question, documents)

        if documents:
            candidates = self._gather_passages(
                self._text_passages, question, limit, documents
            )
        else:
            candidates = list(self._text_passages(question, limit))

        chart_candidates: list[Passage] = []
        if self.include_charts:
            chart_limit = max(self.chart_k, per_document)
            if documents:
                chart_candidates = self._gather_passages(
                    self._chart_passages, question, chart_limit, documents
                )
            else:
                chart_candidates = list(self._chart_passages(question, chart_limit))

        passages = self._select_balanced(
            candidates, chart_candidates, per_document=per_document, priority=priority
        )
        passages = self._attach_page_content(passages)
        if not passages:
            logger.info("no passages matched query %r", question)

        per_document_counts: dict[str, int] = {}
        for passage in passages:
            per_document_counts[passage.source_doc] = (
                per_document_counts.get(passage.source_doc, 0) + 1
            )

        return RetrievalResult(
            query=question,
            passages=tuple(passages),
            per_document=per_document_counts,
        )

    # -- document selection ------------------------------------------------- #

    def _backend_label(self) -> str:
        return self.config.qdrant_url or str(self.config.qdrant_path)

    def _gather_passages(
        self,
        search: Any,
        query: str,
        limit: int,
        documents: Sequence[str],
    ) -> list[Passage]:
        """Run one filtered search per filing and keep only that filing's hits."""
        gathered: list[Passage] = []
        for document in documents:
            for passage in search(query, limit, source_doc=document):
                if passage.source_doc and passage.source_doc != document:
                    continue
                gathered.append(passage)
        return gathered

    def _select_balanced(
        self,
        candidates: Sequence[Passage],
        chart_candidates: Sequence[Passage],
        *,
        per_document: int,
        priority: str | None = None,
    ) -> list[Passage]:
        """Interleave documents, boost an explicitly named filing, fill with charts."""
        selected: list[Passage] = []

        if priority:
            # Boost the named filing without letting it exceed its per-document
            # cap, then keep the remaining filings as fallback evidence.
            boost_slots = max(1, min(per_document, self.k // 2 or 1))
            selected.extend(
                self._balanced_select(
                    [p for p in candidates if p.source_doc == priority],
                    boost_slots,
                    per_document_k=per_document,
                )
            )
        pool = [p for p in candidates if not priority or p.source_doc != priority]
        selected.extend(
            self._balanced_select(
                pool, self.k - len(selected), per_document_k=per_document
            )
        )

        if chart_candidates and len(selected) < self.k:
            remaining = self.k - len(selected)
            room = max(0, min(remaining, self.chart_k or remaining))
            if room:
                selected.extend(
                    self._balanced_select(
                        chart_candidates, room, per_document_k=per_document
                    )
                )
        return selected

    # -- backend queries ---------------------------------------------------- #

    def _text_passages(
        self, query: str, limit: int, *, source_doc: str | None = None
    ) -> list[Passage]:
        try:
            vector = self.text_embedder.embed_texts([query])[0]
        except IndexerError as exc:
            raise RetrieverError(f"query embedding failed: {exc}") from exc
        except Exception as exc:  # pragma: no cover - model failure
            raise RetrieverError(f"query embedding failed: {exc}") from exc

        client = client_for(self.config)
        try:
            hits = client.query_points(
                collection_name=self.config.collection,
                query=vector,
                using=TEXT_VECTOR,
                limit=max(1, limit),
                query_filter=source_document_filter([source_doc]) if source_doc else None,
                with_payload=True,
            ).points
        except Exception as exc:
            raise RetrieverError(f"Qdrant text search failed: {exc}") from exc

        passages: list[Passage] = []
        for hit in hits:
            passage = self._passage_from_hit(hit, default_kind="text")
            if passage is None:
                continue
            if passage.score < self.min_score:
                continue
            passages.append(passage)
        return passages

    def _chart_passages(
        self, query: str, limit: int, *, source_doc: str | None = None
    ) -> list[Passage]:
        try:
            documents = search_charts(
                query,
                k=max(1, limit),
                config=self.config,
                image_embedder=self._image_embedder,
                source_doc=source_doc,
            )
        except RetrieverError:
            raise
        except IndexerError as exc:
            logger.warning("chart search unavailable, continuing text-only: %s", exc)
            return []
        except Exception as exc:  # pragma: no cover - backend failure
            logger.warning("chart search failed, continuing text-only: %s", exc)
            return []

        passages: list[Passage] = []
        for document in documents:
            metadata = dict(document.metadata or {})
            score = float(metadata.get("score", 0.0))
            if score < self.min_score:
                continue
            image_path = metadata.get("image_path")
            passages.append(
                Passage(
                    doc_id=str(metadata.get("doc_id", "")),
                    source_doc=str(metadata.get("source_doc", "")) or "unknown",
                    page_number=_coerce_page(metadata.get("page_number")),
                    kind="chart",
                    text=str(document.page_content or "").strip(),
                    score=score,
                    image_path=Path(str(image_path)) if image_path else None,
                    chunk_id=str(metadata.get("chunk_id", "")),
                )
            )
        return passages

    def _passage_from_hit(self, hit: Any, *, default_kind: PassageKind) -> Passage | None:
        payload = getattr(hit, "payload", None) or {}
        if not isinstance(payload, dict):
            return None
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            return None

        source_doc = str(metadata.get("source_doc", "")).strip()
        if not source_doc:
            logger.warning("ignoring hit %s without source_doc", getattr(hit, "id", "?"))
            return None

        kind_raw = str(metadata.get("kind", default_kind))
        kind: PassageKind = "table" if kind_raw == "table" else "text"
        body = str(payload.get("page_content", "") or "").strip()
        if not body:
            return None

        return Passage(
            doc_id=str(metadata.get("doc_id", "")),
            source_doc=source_doc,
            page_number=_coerce_page(metadata.get("page_number")),
            kind=kind,
            text=body,
            score=float(getattr(hit, "score", 0.0) or 0.0),
            chunk_id=str(metadata.get("chunk_id", "")),
        )

    # -- balancing ---------------------------------------------------------- #

    def _balanced_select(
        self,
        candidates: Sequence[Passage],
        k: int,
        *,
        per_document_k: int | None = None,
    ) -> list[Passage]:
        """Round-robin across documents, capped per document, then overflow."""
        if k <= 0 or not candidates:
            return []

        cap = self.per_document_k if per_document_k is None else max(1, per_document_k)
        ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
        buckets: dict[str, deque[Passage]] = {}
        order: list[str] = []
        overflow: list[Passage] = []
        # Passages are resolved to whole pages, so several chunks of the same
        # page would render identical context.  Keep only the best-scoring
        # chunk per page (charts stay distinct through their image path).
        seen: set[tuple[str, str, str]] = set()

        for candidate in ordered:
            key = (
                candidate.source_doc,
                candidate.doc_id,
                str(candidate.image_path) if candidate.image_path else "",
            )
            if key in seen:
                continue
            seen.add(key)
            bucket = buckets.get(candidate.source_doc)
            if bucket is None:
                bucket = deque()
                buckets[candidate.source_doc] = bucket
                order.append(candidate.source_doc)
            if len(bucket) < cap:
                bucket.append(candidate)
            else:
                overflow.append(candidate)

        selected: list[Passage] = []
        while len(selected) < k:
            progressed = False
            for document in order:
                if not buckets[document]:
                    continue
                selected.append(buckets[document].popleft())
                progressed = True
                if len(selected) >= k:
                    break
            if not progressed:
                break

        if len(selected) < k and overflow:
            selected.extend(overflow[: k - len(selected)])
        return selected

    # -- page resolution ---------------------------------------------------- #

    def _attach_page_content(self, passages: Sequence[Passage]) -> list[Passage]:
        doc_ids = list(dict.fromkeys(p.doc_id for p in passages if p.doc_id))
        pages: dict[str, str] = {}
        page_images: dict[str, list[str]] = {}
        if doc_ids:
            try:
                documents = self.docstore.mget(doc_ids)
            except Exception as exc:  # pragma: no cover - corrupt docstore
                logger.warning("cannot read docstore pages (%s); using chunk text", exc)
                documents = []
            for doc_id, document in zip(doc_ids, documents):
                if document is None:
                    continue
                pages[doc_id] = document.page_content or ""
                images = (document.metadata or {}).get("image_paths") or []
                page_images[doc_id] = [str(item) for item in images if item]

        resolved: list[Passage] = []
        for passage in passages:
            image_path = passage.image_path
            if image_path is None:
                candidates = page_images.get(passage.doc_id) or []
                if candidates:
                    image_path = Path(candidates[0])
            resolved.append(
                Passage(
                    doc_id=passage.doc_id,
                    source_doc=passage.source_doc,
                    page_number=passage.page_number,
                    kind=passage.kind,
                    text=passage.text,
                    score=passage.score,
                    page_content=pages.get(passage.doc_id, "") or passage.text,
                    image_path=image_path,
                    chunk_id=passage.chunk_id,
                )
            )
        return resolved


def _coerce_page(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def _clean_documents(documents: Sequence[str] | None) -> tuple[str, ...]:
    """Normalise a ``source_docs`` filter, preserving order and dropping blanks."""
    cleaned: dict[str, None] = {}
    for document in documents or ():
        name = str(document).strip()
        if name:
            cleaned.setdefault(name, None)
    return tuple(cleaned)


def _document_aliases(source_doc: str) -> tuple[str, str]:
    """Full name plus stem, lowercased, for query/filing matching."""
    name = source_doc.strip().lower()
    stem = Path(source_doc).stem.strip().lower()
    return (name, stem) if stem and stem != name else (name,)


def _named_document(query: str, documents: Sequence[str]) -> str | None:
    """Return the single filing explicitly named in ``query``, if exactly one is."""
    lowered = query.lower()
    matches = [
        document
        for document in documents
        if any(alias and alias in lowered for alias in _document_aliases(document))
    ]
    return matches[0] if len(matches) == 1 else None


def retrieve(
    query: str,
    *,
    k: int = DEFAULT_K,
    per_document_k: int = DEFAULT_PER_DOCUMENT_K,
    chart_k: int = DEFAULT_CHART_K,
    config: IndexConfig | None = None,
    include_charts: bool = True,
    source_docs: Sequence[str] | None = None,
    top_k: int | None = None,
    text_embedder: TextEmbedder | None = None,
    image_embedder: ClipEmbedder | None = None,
) -> RetrievalResult:
    """Convenience wrapper around :class:`BalancedRetriever`."""
    return BalancedRetriever(
        config=config,
        k=k,
        per_document_k=per_document_k,
        chart_k=chart_k,
        include_charts=include_charts,
        source_docs=source_docs,
        text_embedder=text_embedder,
        image_embedder=image_embedder,
    ).retrieve(query, top_k=top_k)


__all__ = [
    "TEXT_VECTOR",
    "BalancedRetriever",
    "Passage",
    "RetrievalResult",
    "RetrieverError",
    "format_context",
    "retrieve",
]
