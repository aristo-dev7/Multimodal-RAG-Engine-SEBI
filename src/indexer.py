"""Phase 2 - multimodal indexing for SEBI filings.

Charts are embedded with a local CLIP ``ViT-B-32`` vision encoder; prose,
Markdown tables and HTML tables are embedded with a local sentence-transformer.
Both live in one Qdrant collection with named vectors (``image`` and ``text``),
while a local key-value docstore keeps the raw page payloads (Markdown tables,
prose, figure paths) keyed by the ``doc_id`` stored on every child chunk.
LangChain's :class:`MultiVectorRetriever` maps chunk-level hits back to whole
pages.

Everything is local by default: Qdrant runs in embedded mode on disk and no
pruning, embedding or storage step talks to a remote service.  Setting
``QDRANT_URL`` (e.g. ``http://localhost:6333``) in ``.env`` switches the same
code to a Qdrant server instead, without re-indexing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Sequence

logger = logging.getLogger(__name__)

QDRANT_DIR = Path("qdrant_db")
DOCSTORE_DIR = Path("data/docstore")
COLLECTION_NAME = "sebi_filings"
QDRANT_URL_ENV = "QDRANT_URL"

IMAGE_VECTOR = "image"
TEXT_VECTOR = "text"

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
CLIP_DIMENSION = 512
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CLIP_CONTEXT_LENGTH = 77
EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 128
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 80
CHART_CONTEXT_CHARS = 240

Kind = Literal["text", "table"]

_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_HTML_TABLE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_WHITESPACE = re.compile(r"[ \t]+")


class IndexerError(RuntimeError):
    """Raised when the index cannot be built, read or queried."""


try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.stores import BaseStore
except ImportError as _exc:  # pragma: no cover - environment failure
    raise IndexerError(
        "langchain-core is required: pip install langchain-core"
    ) from _exc


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IndexConfig:
    """Locations and model names for the local multimodal index.

    ``qdrant_url`` is optional: when set (e.g. ``http://localhost:6333``) a
    Qdrant server is used instead of the embedded on-disk database, so the same
    code serves both a laptop and a shared container.
    """

    qdrant_path: Path = QDRANT_DIR
    collection: str = COLLECTION_NAME
    docstore_path: Path = DOCSTORE_DIR
    clip_model: str = CLIP_MODEL
    clip_pretrained: str = CLIP_PRETRAINED
    text_model: str = TEXT_MODEL
    device: str | None = None
    batch_size: int = EMBED_BATCH_SIZE
    qdrant_url: str | None = None

    @property
    def uses_qdrant_server(self) -> bool:
        """True when a remote Qdrant server is configured."""
        return bool(self.qdrant_url)

    @classmethod
    def from_env(cls) -> "IndexConfig":
        """Build a config, honouring ``QDRANT_URL`` / ``SEBI_*`` overrides."""
        _load_env()
        device = os.environ.get("SEBI_DEVICE", "").strip() or None
        url = (
            os.environ.get(QDRANT_URL_ENV, "").strip()
            or os.environ.get("SEBI_QDRANT_URL", "").strip()
            or None
        )
        return cls(
            qdrant_path=Path(os.environ.get("SEBI_QDRANT_PATH", str(QDRANT_DIR))),
            collection=os.environ.get("SEBI_COLLECTION", COLLECTION_NAME),
            docstore_path=Path(os.environ.get("SEBI_DOCSTORE_PATH", str(DOCSTORE_DIR))),
            clip_model=os.environ.get("SEBI_CLIP_MODEL", CLIP_MODEL),
            clip_pretrained=os.environ.get("SEBI_CLIP_PRETRAINED", CLIP_PRETRAINED),
            text_model=os.environ.get("SEBI_TEXT_MODEL", TEXT_MODEL),
            device=device,
            batch_size=int(os.environ.get("SEBI_EMBED_BATCH_SIZE", str(EMBED_BATCH_SIZE))),
            qdrant_url=url,
        )


def _load_env() -> None:
    """Load ``.env`` when python-dotenv is available (never fatal)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(".env"), override=False)
    except Exception:  # dotenv is optional
        pass


# --------------------------------------------------------------------------- #
# Text splitting
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Chunk:
    """A child chunk that points at a parent page via ``doc_id``."""

    doc_id: str
    chunk_id: str
    source_doc: str
    page_number: int
    kind: Kind
    text: str
    ordinal: int

    def payload(self) -> dict[str, Any]:
        return {
            "page_content": self.text,
            "metadata": {
                "doc_id": self.doc_id,
                "chunk_id": self.chunk_id,
                "source_doc": self.source_doc,
                "page_number": self.page_number,
                "kind": self.kind,
                "ordinal": self.ordinal,
            },
        }


@dataclass(frozen=True)
class Chart:
    """A figure extracted from a page, embedded with CLIP."""

    doc_id: str
    chunk_id: str
    source_doc: str
    page_number: int
    image_path: Path
    context: str

    def payload(self) -> dict[str, Any]:
        return {
            "page_content": self.context,
            "metadata": {
                "doc_id": self.doc_id,
                "chunk_id": self.chunk_id,
                "source_doc": self.source_doc,
                "page_number": self.page_number,
                "kind": "chart",
                "image_path": str(self.image_path),
            },
        }


@dataclass
class IndexStats:
    """Summary of one indexing run."""

    collection: str
    qdrant_path: str
    documents: int
    text_chunks: int
    table_chunks: int
    charts: int
    skipped_charts: int
    reset: bool = False
    skipped_pages: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"{self.documents} pages, {self.text_chunks} text chunks, "
            f"{self.table_chunks} table chunks, {self.charts} charts "
            f"(skipped {self.skipped_charts} charts, {self.skipped_pages} pages)"
        )


def _batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    step = max(1, size)
    for start in range(0, len(items), step):
        yield items[start : start + step]


def _normalise_space(text: str) -> str:
    return _WHITESPACE.sub(" ", text.replace("\r\n", "\n")).strip()


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    step = max(1, size - overlap)
    pieces = [text[start : start + size] for start in range(0, len(text), step)]
    return [piece for piece in pieces if piece.strip()]


def _chunk_text(
    text: str,
    *,
    size: int = CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP,
    min_chars: int = MIN_CHUNK_CHARS,
) -> list[str]:
    """Split prose on paragraph boundaries into overlapping windows."""
    paragraphs = [_normalise_space(part) for part in re.split(r"\n\s*\n", text)]
    paragraphs = [part for part in paragraphs if part]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                chunks.append(current)
                current = ""
            pieces = _hard_split(paragraph, size, overlap)
            chunks.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:].lstrip()
        current = f"{tail}\n\n{paragraph}" if tail else paragraph

    if current:
        chunks.append(current)

    kept = [chunk for chunk in chunks if len(chunk) >= min_chars]
    if not kept and chunks:
        kept = [max(chunks, key=len)]
    return kept


def _split_html_tables(text: str) -> list[tuple[Kind, str]]:
    """Separate inline ``<table>`` blocks from surrounding prose."""
    blocks: list[tuple[Kind, str]] = []
    position = 0
    for match in _HTML_TABLE.finditer(text):
        before = text[position : match.start()].strip()
        blocks.extend(("text", chunk) for chunk in _chunk_text(before))
        table = match.group(0).strip()
        if table:
            blocks.append(("table", table))
        position = match.end()
    tail = text[position:].strip()
    blocks.extend(("text", chunk) for chunk in _chunk_text(tail))
    return blocks


def split_markdown(markdown: str) -> list[tuple[Kind, str]]:
    """Split page Markdown into ``("text"|"table", content)`` blocks.

    Pipe-delimited Markdown tables are emitted verbatim so their layout
    survives retrieval; surrounding prose is chunked into overlapping windows.
    """
    if not markdown or not markdown.strip():
        return []

    blocks: list[tuple[Kind, str]] = []
    prose: list[str] = []
    table: list[str] = []

    def flush_prose() -> None:
        if prose:
            blocks.extend(("text", chunk) for chunk in _chunk_text("\n".join(prose).strip()))
            prose.clear()

    def flush_table() -> None:
        if table:
            raw = "\n".join(table).strip()
            if raw:
                blocks.append(("table", raw))
            table.clear()

    for line in markdown.splitlines():
        if _TABLE_LINE.match(line):
            flush_prose()
            table.append(line)
        else:
            flush_table()
            prose.append(line)
    flush_table()
    flush_prose()

    expanded: list[tuple[Kind, str]] = []
    for kind, content in blocks:
        if kind == "table":
            expanded.append((kind, content))
        else:
            expanded.extend(_split_html_tables(content))
    return [(kind, content) for kind, content in expanded if content.strip()]


# --------------------------------------------------------------------------- #
# Local key-value docstore (LangChain BaseStore compatible)
# --------------------------------------------------------------------------- #


class LocalDocStore(BaseStore[str, "Document"]):
    """A small file-per-key document store implementing LangChain's ``BaseStore``.

    Keys are hashed for the filename so document ids containing ``:`` or ``/``
    cannot escape the store directory.  Writes are atomic.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _filename(key: str) -> str:
        return hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json"

    def _write(self, key: str, document: Document) -> None:
        target = self.path / self._filename(key)
        tmp = target.with_suffix(".json.tmp")
        payload = {
            "key": key,
            "page_content": document.page_content,
            "metadata": dict(document.metadata or {}),
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)

    def mset(self, key_value_pairs: Iterable[tuple[str, Document]]) -> None:
        for key, document in key_value_pairs:
            if not isinstance(key, str) or not key:
                raise IndexerError(f"docstore key must be a non-empty string, got {key!r}")
            if not isinstance(document, Document):
                raise IndexerError(f"docstore value for {key!r} must be a Document")
            self._write(key, document)

    def mget(self, keys: Sequence[str]) -> list[Document | None]:
        results: list[Document | None] = []
        for key in keys:
            target = self.path / self._filename(key)
            if not target.exists():
                results.append(None)
                continue
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Ignoring unreadable docstore entry %s: %s", target, exc)
                results.append(None)
                continue
            results.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {}),
                )
            )
        return results

    def mdelete(self, keys: Iterable[str]) -> None:
        for key in keys:
            (self.path / self._filename(key)).unlink(missing_ok=True)

    def yield_keys(self, *, prefix: str | None = None) -> Iterator[str]:
        for target in sorted(self.path.glob("*.json")):
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            key = payload.get("key")
            if isinstance(key, str) and (prefix is None or key.startswith(prefix)):
                yield key


# --------------------------------------------------------------------------- #
# Embedders
# --------------------------------------------------------------------------- #


def _resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return "cpu"


class TextEmbedder:
    """Dense sentence embeddings for prose and tables (local, CPU friendly)."""

    def __init__(self, model_name: str = TEXT_MODEL, *, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - environment failure
            raise IndexerError(
                "sentence-transformers is required: pip install sentence-transformers"
            ) from exc
        try:
            logger.info("loading text embedder %s on %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise IndexerError(f"cannot load text model {self.model_name}: {exc}") from exc
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load()
        for name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            getter = getattr(model, name, None)
            if callable(getter):
                size = getter()
                if isinstance(size, int) and size > 0:
                    return size
        return len(self.embed_texts(["dimension probe"])[0])

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            vectors = model.encode(
                list(texts),
                batch_size=EMBED_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise IndexerError(f"text embedding failed: {exc}") from exc
        return [list(map(float, vector)) for vector in vectors]


class ClipEmbedder:
    """Local CLIP ``ViT-B-32`` encoder for charts and text-to-image queries."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL,
        *,
        pretrained: str = CLIP_PRETRAINED,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = _resolve_device(device)
        self._model: Any | None = None
        self._preprocess: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None
        self._dimension = CLIP_DIMENSION

    def _load(self) -> tuple[Any, Any, Any, Any]:
        if self._model is not None:
            return self._model, self._preprocess, self._tokenizer, self._torch
        try:
            import open_clip
            import torch
        except ImportError as exc:  # pragma: no cover - environment failure
            raise IndexerError(
                "open-clip-torch and torch are required: pip install open-clip-torch torch"
            ) from exc
        try:
            logger.info(
                "loading CLIP %s/%s on %s", self.model_name, self.pretrained, self.device
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device=self.device
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self.model_name)
        except Exception as exc:
            raise IndexerError(
                f"cannot load CLIP {self.model_name}/{self.pretrained}: {exc}"
            ) from exc

        self._model, self._preprocess, self._tokenizer, self._torch = (
            model,
            preprocess,
            tokenizer,
            torch,
        )
        visual = getattr(model, "visual", None)
        output_dim = getattr(visual, "output_dim", None)
        if isinstance(output_dim, int) and output_dim > 0:
            self._dimension = output_dim
        return self._model, self._preprocess, self._tokenizer, self._torch

    @property
    def dimension(self) -> int:
        self._load()
        return self._dimension

    def embed_images(self, paths: Sequence[str | Path]) -> list[list[float]]:
        if not paths:
            return []
        from PIL import Image, UnidentifiedImageError

        model, preprocess, _tokenizer, torch = self._load()
        tensors = []
        for raw_path in paths:
            path = Path(raw_path)
            try:
                with Image.open(path) as image:
                    tensors.append(preprocess(image.convert("RGB")))
            except (OSError, UnidentifiedImageError) as exc:
                raise IndexerError(f"cannot read chart image {path}: {exc}") from exc
        try:
            batch = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                features = model.encode_image(batch)
                features = features / features.norm(dim=-1, keepdim=True)
                return features.detach().cpu().float().tolist()
        except Exception as exc:
            raise IndexerError(f"CLIP image embedding failed: {exc}") from exc

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model, _preprocess, tokenizer, torch = self._load()
        try:
            tokens = tokenizer(list(texts), context_length=CLIP_CONTEXT_LENGTH).to(self.device)
            with torch.no_grad():
                features = model.encode_text(tokens)
                features = features / features.norm(dim=-1, keepdim=True)
                return features.detach().cpu().float().tolist()
        except Exception as exc:
            raise IndexerError(f"CLIP text embedding failed: {exc}") from exc


class _LangChainTextEmbeddings(Embeddings):
    """Adapter exposing :class:`TextEmbedder` as a LangChain ``Embeddings``."""

    def __init__(self, embedder: TextEmbedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embedder.embed_texts([text])
        if not vectors:
            raise IndexerError("text embedder returned no vector for the query")
        return vectors[0]


# --------------------------------------------------------------------------- #
# Qdrant plumbing
# --------------------------------------------------------------------------- #

_CLIENTS: dict[str, Any] = {}


def get_client(
    qdrant_path: str | Path = QDRANT_DIR, *, url: str | None = None
) -> Any:
    """Return a process-wide Qdrant client.

    With ``url`` (``http://host:6333``) a networked client is created; without
    it Qdrant runs embedded on disk at ``qdrant_path``.  Embedded Qdrant allows
    a single client per directory, so clients are cached and must be released
    with :func:`close_clients` before the path is reused by another process.
    """
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - environment failure
        raise IndexerError("qdrant-client is required: pip install qdrant-client") from exc

    if url:
        key = f"url::{url.strip().rstrip('/')}"
        client = _CLIENTS.get(key)
        if client is None:
            try:
                client = QdrantClient(url=url.strip())
            except Exception as exc:
                raise IndexerError(
                    f"cannot connect to Qdrant server at {url}: {exc}"
                ) from exc
            _CLIENTS[key] = client
        return client

    path = Path(qdrant_path)
    key = str(path.resolve())
    client = _CLIENTS.get(key)
    if client is None:
        try:
            path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(path))
        except Exception as exc:
            raise IndexerError(f"cannot open local Qdrant at {path}: {exc}") from exc
        _CLIENTS[key] = client
    return client


def client_for(config: IndexConfig | None = None) -> Any:
    """Return the cached client for ``config`` (server URL or local disk)."""
    cfg = config or IndexConfig.from_env()
    return get_client(cfg.qdrant_path, url=cfg.qdrant_url)


def source_document_filter(documents: Sequence[str]) -> Any:
    """Build a Qdrant filter restricting hits to ``metadata.source_doc``.

    Returns ``None`` when no usable document name is supplied, which keeps the
    unfiltered search path unchanged.
    """
    from qdrant_client import models as qmodels

    values = [doc.strip() for doc in documents if doc and doc.strip()]
    if not values:
        return None
    if len(values) == 1:
        match: Any = qmodels.MatchValue(value=values[0])
    else:
        match = qmodels.MatchAny(any=values)
    return qmodels.Filter(
        must=[qmodels.FieldCondition(key="metadata.source_doc", match=match)]
    )


def distinct_source_docs(
    config: IndexConfig | None = None,
    *,
    client: Any | None = None,
    page_size: int = 512,
    max_points: int = 200_000,
) -> list[str]:
    """Return every distinct ``source_doc`` stored in the collection payloads.

    Payloads are scrolled page by page without vectors, so this stays cheap on
    both the embedded and the server backend.
    """
    cfg = config or IndexConfig.from_env()
    backend = client if client is not None else client_for(cfg)
    found: dict[str, None] = {}
    offset: Any = None
    scanned = 0
    while scanned < max_points:
        try:
            points, offset = backend.scroll(
                collection_name=cfg.collection,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise IndexerError(
                f"cannot list documents in {cfg.collection!r}: {exc}"
            ) from exc
        for point in points:
            payload = getattr(point, "payload", None) or {}
            metadata = payload.get("metadata") or {}
            source_doc = str(metadata.get("source_doc", "")).strip()
            if source_doc:
                found.setdefault(source_doc, None)
        scanned += len(points)
        if not points or offset is None:
            break
    return sorted(found)


def close_clients() -> None:
    """Close and forget every cached embedded Qdrant client."""
    for key, client in list(_CLIENTS.items()):
        try:
            client.close()
        except Exception as exc:  # pragma: no cover - best effort shutdown
            logger.warning("Failed to close Qdrant client %s: %s", key, exc)
        finally:
            _CLIENTS.pop(key, None)


def _collection_exists(client: Any, collection: str) -> bool:
    return collection in {item.name for item in client.get_collections().collections}


def _collection_dimensions(client: Any, collection: str) -> dict[str, int]:
    info = client.get_collection(collection)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        return {name: int(params.size) for name, params in vectors.items()}
    return {"": int(vectors.size)}


def _ensure_collection(
    client: Any,
    collection: str,
    *,
    text_dimension: int,
    image_dimension: int,
    reset: bool,
) -> None:
    from qdrant_client import models as qmodels

    exists = _collection_exists(client, collection)
    if exists and reset:
        logger.info("dropping collection %s", collection)
        client.delete_collection(collection)
        exists = False

    if exists:
        dimensions = _collection_dimensions(client, collection)
        expected = {TEXT_VECTOR: text_dimension, IMAGE_VECTOR: image_dimension}
        mismatch = {
            name: (dimensions.get(name), size)
            for name, size in expected.items()
            if dimensions.get(name) != size
        }
        if mismatch:
            raise IndexerError(
                f"collection {collection!r} has incompatible vector sizes {mismatch}; "
                "rebuild the index with reset=True"
            )
        return

    logger.info("creating collection %s", collection)
    client.create_collection(
        collection_name=collection,
        vectors_config={
            TEXT_VECTOR: qmodels.VectorParams(
                size=text_dimension, distance=qmodels.Distance.COSINE
            ),
            IMAGE_VECTOR: qmodels.VectorParams(
                size=image_dimension, distance=qmodels.Distance.COSINE
            ),
        },
    )


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sebi-filings::{chunk_id}"))


def _parent_id(source_doc: str, page_number: int) -> str:
    return f"{source_doc}::page-{page_number}"


def _chunk_id(
    parent_id: str, kind: str, ordinal: int, text: str
) -> str:
    digest = hashlib.sha1(f"{parent_id}|{kind}|{ordinal}|{text}".encode("utf-8")).hexdigest()
    return f"{digest[:24]}"


# --------------------------------------------------------------------------- #
# Index build
# --------------------------------------------------------------------------- #


def _prepare_pages(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Chunk], list[Chart], int]:
    """Normalise page records into parents, child chunks and chart records."""
    parents: list[dict[str, Any]] = []
    chunks: list[Chunk] = []
    charts: list[Chart] = []
    skipped = 0

    for record in records:
        source_doc = str(record.get("source_doc") or "").strip()
        if not source_doc:
            skipped += 1
            logger.warning("Skipping record without source_doc: %r", record)
            continue
        try:
            page_number = int(record.get("page_number"))
        except (TypeError, ValueError):
            skipped += 1
            logger.warning("Skipping %s page with invalid number: %r", source_doc, record.get("page_number"))
            continue
        if page_number < 1:
            skipped += 1
            logger.warning("Skipping %s page with number %s", source_doc, page_number)
            continue

        markdown = str(record.get("markdown") or record.get("text") or "")
        text = str(record.get("text") or markdown or "")
        image_paths = [Path(item) for item in (record.get("image_paths") or []) if item]
        parent_id = _parent_id(source_doc, page_number)

        if not markdown.strip() and not image_paths:
            skipped += 1
            logger.info("Skipping empty page %s p%s", source_doc, page_number)
            continue

        parents.append(
            {
                "doc_id": parent_id,
                "page_content": markdown.strip() or text.strip(),
                "metadata": {
                    "doc_id": parent_id,
                    "source_doc": source_doc,
                    "page_number": page_number,
                    "doc_type": "page",
                    "image_paths": [str(path) for path in image_paths],
                    "page_text": text.strip(),
                },
            }
        )

        blocks = split_markdown(markdown or text)
        for ordinal, (kind, content) in enumerate(blocks):
            chunks.append(
                Chunk(
                    doc_id=parent_id,
                    chunk_id=_chunk_id(parent_id, kind, ordinal, content),
                    source_doc=source_doc,
                    page_number=page_number,
                    kind=kind,
                    text=content,
                    ordinal=ordinal,
                )
            )

        context = _normalise_space(text)[:CHART_CONTEXT_CHARS]
        for image_path in image_paths:
            charts.append(
                Chart(
                    doc_id=parent_id,
                    chunk_id=_chunk_id(parent_id, "chart", len(charts), str(image_path)),
                    source_doc=source_doc,
                    page_number=page_number,
                    image_path=image_path,
                    context=f"Chart on {source_doc} page {page_number}. {context}".strip(),
                )
            )
    return parents, chunks, charts, skipped


def build_index(
    records: Sequence[dict[str, Any]],
    *,
    config: IndexConfig | None = None,
    text_embedder: TextEmbedder | None = None,
    image_embedder: ClipEmbedder | None = None,
    reset: bool = False,
) -> IndexStats:
    """Embed ``records`` into local Qdrant and the local docstore.

    ``records`` is the flat page-level corpus produced by
    :func:`src.ingest.load_corpus`.  Re-running is idempotent: child ids are
    content-derived, so unchanged pages simply overwrite their previous vectors.
    """
    if not records:
        raise IndexerError("cannot build an index from an empty corpus")

    cfg = config or IndexConfig.from_env()
    parents, chunks, charts, skipped_pages = _prepare_pages(records)
    if not parents:
        raise IndexerError("no indexable pages found in the supplied records")

    text_embedder = text_embedder or TextEmbedder(cfg.text_model, device=cfg.device)
    image_embedder = image_embedder or ClipEmbedder(
        cfg.clip_model, pretrained=cfg.clip_pretrained, device=cfg.device
    )

    client = client_for(cfg)
    _ensure_collection(
        client,
        cfg.collection,
        text_dimension=text_embedder.dimension,
        image_dimension=image_embedder.dimension,
        reset=reset,
    )

    docstore = LocalDocStore(cfg.docstore_path)
    docstore.mset((parent["doc_id"], _to_document(parent)) for parent in parents)

    from qdrant_client import models as qmodels

    points: list[Any] = []
    text_vectors: list[list[float]] = []
    for batch in _batched(chunks, cfg.batch_size):
        try:
            text_vectors.extend(text_embedder.embed_texts([chunk.text for chunk in batch]))
        except IndexerError:
            raise
        except Exception as exc:
            raise IndexerError(f"text embedding failed: {exc}") from exc

    if len(text_vectors) != len(chunks):
        raise IndexerError(
            f"embedder returned {len(text_vectors)} vectors for {len(chunks)} chunks"
        )

    for chunk, vector in zip(chunks, text_vectors):
        points.append(
            qmodels.PointStruct(
                id=_point_id(f"{chunk.chunk_id}:{TEXT_VECTOR}"),
                vector={TEXT_VECTOR: vector},
                payload=chunk.payload(),
            )
        )

    skipped_charts = 0
    for batch in _batched(charts, cfg.batch_size):
        usable = [chart for chart in batch if chart.image_path.exists()]
        missing = len(batch) - len(usable)
        if missing:
            skipped_charts += missing
            logger.warning("Skipping %d chart image(s) missing on disk", missing)
        if not usable:
            continue
        try:
            vectors = image_embedder.embed_images([chart.image_path for chart in usable])
        except IndexerError as exc:
            skipped_charts += len(usable)
            logger.warning("Skipping chart batch (%d images): %s", len(usable), exc)
            continue
        if len(vectors) != len(usable):
            skipped_charts += len(usable)
            logger.warning("CLIP returned %d vectors for %d charts", len(vectors), len(usable))
            continue
        for chart, vector in zip(usable, vectors):
            points.append(
                qmodels.PointStruct(
                    id=_point_id(f"{chart.chunk_id}:{IMAGE_VECTOR}"),
                    vector={IMAGE_VECTOR: vector},
                    payload=chart.payload(),
                )
            )

    if points:
        for batch in _batched(points, UPSERT_BATCH_SIZE):
            try:
                client.upsert(
                    collection_name=cfg.collection, points=list(batch), wait=True
                )
            except Exception as exc:
                raise IndexerError(f"Qdrant upsert failed: {exc}") from exc

    stats = IndexStats(
        collection=cfg.collection,
        qdrant_path=str(Path(cfg.qdrant_path)),
        documents=len(parents),
        text_chunks=sum(1 for chunk in chunks if chunk.kind == "text"),
        table_chunks=sum(1 for chunk in chunks if chunk.kind == "table"),
        charts=len([point for point in points if IMAGE_VECTOR in _vector_names(point)]),
        skipped_charts=skipped_charts,
        skipped_pages=skipped_pages,
        reset=reset,
    )
    logger.info("indexed %s", stats)
    return stats


def _vector_names(point: Any) -> dict[str, Any]:
    vector = getattr(point, "vector", None)
    if isinstance(vector, dict):
        return vector
    name = getattr(vector, "name", None)
    return {name: True} if name else {}


def _to_document(parent: dict[str, Any]) -> Document:
    return Document(page_content=parent["page_content"], metadata=dict(parent["metadata"]))


# --------------------------------------------------------------------------- #
# Retrieval helpers
# --------------------------------------------------------------------------- #


def build_retriever(
    k: int = 4,
    *,
    config: IndexConfig | None = None,
    text_embedder: TextEmbedder | None = None,
) -> Any:
    """Return a LangChain ``MultiVectorRetriever`` over the text vector.

    Child-chunk hits are resolved through the local docstore to complete page
    documents, preserving ``source_doc`` and ``page_number`` for citations.
    """
    if k < 1:
        raise IndexerError(f"k must be >= 1, got {k}")
    cfg = config or IndexConfig.from_env()
    client = client_for(cfg)
    if not _collection_exists(client, cfg.collection):
        raise IndexerError(
            f"collection {cfg.collection!r} not found in {cfg.qdrant_path}; build the index first"
        )

    try:
        from langchain_qdrant import QdrantVectorStore
    except ImportError as exc:  # pragma: no cover - environment failure
        raise IndexerError("langchain-qdrant is required: pip install langchain-qdrant") from exc

    try:
        from langchain.retrievers.multi_vector import MultiVectorRetriever
    except ImportError:
        try:
            from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
        except ImportError as exc:  # pragma: no cover - environment failure
            raise IndexerError(
                "MultiVectorRetriever requires langchain or langchain-classic"
            ) from exc

    embedder = text_embedder or TextEmbedder(cfg.text_model, device=cfg.device)
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=cfg.collection,
        embedding=_LangChainTextEmbeddings(embedder),
        vector_name=TEXT_VECTOR,
    )
    return MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=LocalDocStore(cfg.docstore_path),
        id_key="doc_id",
        search_kwargs={"k": k},
    )


def search_charts(
    query: str,
    k: int = 4,
    *,
    config: IndexConfig | None = None,
    image_embedder: ClipEmbedder | None = None,
    source_doc: str | None = None,
) -> list[Any]:
    """Retrieve chart figures by text query using the CLIP text encoder.

    ``source_doc`` optionally restricts the search to a single filing so
    multi-document retrieval can guarantee balanced chart coverage.
    """
    if not query.strip():
        raise IndexerError("chart query must not be empty")
    if k < 1:
        raise IndexerError(f"k must be >= 1, got {k}")

    cfg = config or IndexConfig.from_env()
    client = client_for(cfg)
    if not _collection_exists(client, cfg.collection):
        raise IndexerError(
            f"collection {cfg.collection!r} not found in {cfg.qdrant_path}; build the index first"
        )

    embedder = image_embedder or ClipEmbedder(
        cfg.clip_model, pretrained=cfg.clip_pretrained, device=cfg.device
    )
    vector = embedder.embed_texts([query])[0]

    try:
        hits = client.query_points(
            collection_name=cfg.collection,
            query=vector,
            using=IMAGE_VECTOR,
            limit=k,
            query_filter=source_document_filter([source_doc]) if source_doc else None,
            with_payload=True,
        ).points
    except Exception as exc:
        raise IndexerError(f"Qdrant chart search failed: {exc}") from exc

    documents: list[Document] = []
    for hit in hits:
        payload = hit.payload or {}
        metadata = dict(payload.get("metadata") or {})
        metadata["score"] = float(hit.score)
        metadata["_id"] = str(hit.id)
        documents.append(
            Document(
                page_content=str(payload.get("page_content", "")),
                metadata=metadata,
            )
        )
    return documents


def index_stats(config: IndexConfig | None = None) -> dict[str, int]:
    """Return point counts for the stored collection, without loading models."""
    cfg = config or IndexConfig.from_env()
    client = client_for(cfg)
    if not _collection_exists(client, cfg.collection):
        raise IndexerError(f"collection {cfg.collection!r} does not exist")
    info = client.get_collection(cfg.collection)
    points = int(info.points_count or 0)

    # ``info.vectors_count`` is unreliable for named-vector local collections,
    # so count the points that actually carry each named vector.
    from qdrant_client import models as qmodels

    names = sorted((info.config.params.vectors or {}).keys())
    stats: dict[str, int] = {"points": points, "vectors": 0}
    for name in names:
        try:
            counted = client.count(
                collection_name=cfg.collection,
                count_filter=qmodels.Filter(
                    must=[qmodels.HasVectorCondition(has_vector=name)]
                ),
                exact=True,
            )
            value = int(counted.count or 0)
        except Exception as exc:  # pragma: no cover - backend quirk
            logger.warning("cannot count %r vectors: %s", name, exc)
            value = 0
        stats[f"vectors_{name}"] = value
        stats["vectors"] += value
    return stats


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO)
    from src.ingest import load_corpus

    corpus = load_corpus()
    stats = build_index(corpus, reset=True)
    print(stats)
    retriever = build_retriever(k=3)
    for document in retriever.invoke("revenue from operations"):
        print(document.metadata.get("source_doc"), document.metadata.get("page_number"))
