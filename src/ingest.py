"""Phase 1 - ingestion for SEBI filings.

LlamaParse produces per-page Markdown/JSON (cached under ``data/parsed/``),
PyMuPDF extracts chart figures (cached under ``data/figures/``).  Parsing is
never repeated for an unchanged PDF: the cache key covers file size, mtime and
the engine that produced the output.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")
FIGURES_DIR = Path("data/figures")
CACHE_VERSION = 1
PAGE_MARKER = "\n\n<!-- page: {page} -->\n\n"

# Vector charts are detected by clustering large filled vector shapes (bars,
# pie wedges, plot fills) that are far more numerous than the cell shading of a
# ruled financial table.
CHART_MIN_FILLED_SHAPES = 10
CHART_MIN_SHAPE_AREA = 400.0
CHART_MIN_CURVES = 6
COLOUR_TOLERANCE = 0.06
CLUSTER_GAP_POINTS = 25.0
MIN_IMAGE_WIDTH = 200
MIN_IMAGE_HEIGHT = 150


class IngestError(RuntimeError):
    """Raised when a PDF cannot be parsed or figures cannot be extracted."""


def _load_env() -> None:
    """Load ``.env`` when python-dotenv is available (API keys are optional)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(".env"), override=False)
    except Exception:  # dotenv is optional, never fatal
        pass


def _require_pymupdf() -> Any:
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[no-redef]
        except ImportError as exc:  # pragma: no cover - environment failure
            raise IngestError(
                "PyMuPDF is required: pip install pymupdf"
            ) from exc
    return pymupdf


def _file_signature(pdf_path: Path) -> dict[str, Any]:
    stat = pdf_path.stat()
    return {"name": pdf_path.name, "size": stat.st_size, "mtime": int(stat.st_mtime)}


def _is_fresh(payload: Any, signature: dict[str, Any], engine: str | None = None) -> bool:
    if not isinstance(payload, dict):
        return False
    cached = payload.get("source") or {}
    if any(cached.get(key) != signature[key] for key in ("name", "size", "mtime")):
        return False
    if payload.get("cache_version") != CACHE_VERSION:
        return False
    if engine is not None and payload.get("engine") != engine:
        return False
    return bool(payload.get("pages"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _cache_paths(pdf_path: str | Path, cache_dir: str | Path = PARSED_DIR) -> tuple[Path, Path]:
    """Return the ``(markdown_path, json_path)`` cache locations for a PDF."""
    stem = Path(pdf_path).stem
    cache_root = Path(cache_dir)
    return cache_root / f"{stem}.md", cache_root / f"{stem}.json"


def _normalize_pages(pages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, page in enumerate(pages, start=1):
        number = int(page.get("page_number") or page.get("page") or index)
        markdown = (page.get("markdown") or page.get("md") or page.get("text") or "").strip()
        text = (page.get("text") or markdown).strip()
        records.append({"page_number": number, "markdown": markdown, "text": text})
    return sorted(records, key=lambda item: item["page_number"])


def _llamaparse_v2_pages(pdf_path: Path, api_key: str, tier: str) -> list[dict[str, Any]]:
    """Parse via the LlamaCloud v2 Parse API (current LlamaParse backend)."""
    try:
        from llama_cloud.client import LlamaCloud
    except ImportError as exc:
        raise IngestError("llama-cloud is not installed") from exc

    client = LlamaCloud(token=api_key, timeout=120)
    try:
        with pdf_path.open("rb") as handle:
            uploaded = client.files.upload_file(upload_file=handle)
        job = client.v_2.parse_file(file_id=uploaded.id, tier=tier, version="latest")
    except Exception as exc:
        raise IngestError(f"LlamaCloud v2 request failed for {pdf_path.name}: {exc}") from exc

    poll = float(os.environ.get("LLAMAPARSE_POLL_SECONDS", "3"))
    deadline = time.monotonic() + float(os.environ.get("LLAMAPARSE_TIMEOUT_SECONDS", "900"))
    while True:
        result = client.v_2.get_parse_job(job.id, expand=["markdown", "text"])
        status = str(result.job.status).lower()
        if "complete" in status or "success" in status:
            break
        if any(token in status for token in ("fail", "error", "cancel")):
            raise IngestError(
                f"LlamaParse job {job.id} for {pdf_path.name} ended as {status}: "
                f"{result.job.error_message}"
            )
        if time.monotonic() >= deadline:
            raise IngestError(f"LlamaParse job {job.id} for {pdf_path.name} timed out")
        time.sleep(poll)

    markdown_pages = {
        int(page.page_number): page.markdown
        for page in (result.markdown.pages if result.markdown else [])
        if getattr(page, "markdown", None)
    }
    text_pages = {
        int(page.page_number): page.text
        for page in (result.text.pages if result.text else [])
    }
    numbers = sorted(set(markdown_pages) | set(text_pages))
    if not numbers:
        raise IngestError(f"LlamaParse returned no pages for {pdf_path.name}")
    return _normalize_pages(
        {
            "page_number": number,
            "markdown": markdown_pages.get(number),
            "text": text_pages.get(number),
        }
        for number in numbers
    )


def _llamaparse_v1_pages(pdf_path: Path, api_key: str) -> list[dict[str, Any]]:
    """Parse via the legacy ``llama-parse`` package (v1 API)."""
    try:
        from llama_parse import LlamaParse
    except ImportError as exc:
        raise IngestError("llama-parse is not installed") from exc

    parser = LlamaParse(result_type="markdown", api_key=api_key, verbose=False)
    jobs = parser.get_json_result(str(pdf_path))
    if not jobs:
        raise IngestError(f"LlamaParse returned no jobs for {pdf_path.name}")

    pages: list[dict[str, Any]] = []
    for job in jobs:
        for page in job.get("pages", []) or []:
            pages.append(
                {
                    "page_number": page.get("page"),
                    "markdown": page.get("md") or page.get("text"),
                    "text": page.get("text"),
                }
            )
    if not pages:
        raise IngestError(f"LlamaParse returned no pages for {pdf_path.name}")
    return _normalize_pages(pages)


def _llamaparse_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Parse ``pdf_path`` with LlamaParse (v2 preferred, v1 fallback)."""
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY", "").strip()
    if not api_key:
        raise IngestError("LLAMA_CLOUD_API_KEY is not set")

    tier = os.environ.get("LLAMAPARSE_TIER", "agentic")
    try:
        return _llamaparse_v2_pages(pdf_path, api_key, tier)
    except Exception as exc:
        logger.warning("LlamaParse v2 failed for %s (%s); trying v1", pdf_path.name, exc)
        return _llamaparse_v1_pages(pdf_path, api_key)


def _pymupdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Offline fallback: per-page plain text via PyMuPDF."""
    pymupdf = _require_pymupdf()
    try:
        document = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise IngestError(f"Cannot open {pdf_path}: {exc}") from exc

    try:
        pages = [
            {"page_number": i, "markdown": page.get_text("text"), "text": page.get_text("text")}
            for i, page in enumerate(document, start=1)
        ]
    finally:
        document.close()
    return _normalize_pages(pages)


def _read_cache(md_path: Path, json_path: Path, signature: dict[str, Any]) -> dict[str, Any] | None:
    if not md_path.exists() or not json_path.exists():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Ignoring unreadable parse cache %s: %s", json_path, exc)
        return None
    if not _is_fresh(payload, signature):
        return None
    payload["cache_hit"] = True
    return payload


def parse_pdf(pdf_path: str, cache_dir: str | Path = PARSED_DIR) -> dict[str, Any]:
    """Parse one PDF into page-level Markdown/JSON, reusing the disk cache.

    Returns ``{doc_id, source_doc, pdf_path, page_count, pages, cache_hit}``
    where ``pages`` is a list of ``{page_number, markdown, text}``.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise IngestError(f"PDF not found: {path}")

    md_path, json_path = _cache_paths(path, cache_dir)
    signature = _file_signature(path)

    cached = _read_cache(md_path, json_path, signature)
    if cached is not None:
        logger.info("parse cache hit for %s", path.name)
        return cached

    engine = "pymupdf"
    try:
        _load_env()
        pages = _llamaparse_pages(path)
        engine = "llamaparse"
    except Exception as exc:
        logger.warning("LlamaParse unavailable for %s (%s); using PyMuPDF text", path.name, exc)
        pages = _pymupdf_pages(path)

    if not pages:
        raise IngestError(f"No text extracted from {path.name} (scanned PDF?)")

    payload: dict[str, Any] = {
        "cache_version": CACHE_VERSION,
        "engine": engine,
        "source": signature,
        "doc_id": path.stem,
        "source_doc": path.name,
        "pdf_path": str(path),
        "page_count": len(pages),
        "pages": pages,
        "cache_hit": False,
    }

    markdown = "".join(
        PAGE_MARKER.format(page=page["page_number"]) + page["markdown"] for page in pages
    )
    _atomic_write_text(md_path, markdown.strip() + "\n")
    _atomic_write_json(json_path, payload)
    logger.info("parsed %s (%d pages, %s)", path.name, len(pages), engine)
    return payload


def _figure_manifest_path(pdf_path: Path, out_dir: Path) -> Path:
    return out_dir / f"{pdf_path.stem}_figures.json"


def _node_bbox_area(bbox: Iterable[float]) -> float:
    coords = list(bbox)
    if len(coords) != 4:
        return 0.0
    return max(0.0, coords[2] - coords[0]) * max(0.0, coords[3] - coords[1])


def _union(box: list[float], other: list[float]) -> list[float]:
    return [
        min(box[0], other[0]),
        min(box[1], other[1]),
        max(box[2], other[2]),
        max(box[3], other[3]),
    ]


def _overlaps(box: list[float], other: list[float], gap: float) -> bool:
    return not (
        box[2] + gap < other[0]
        or other[2] + gap < box[0]
        or box[3] + gap < other[1]
        or other[3] + gap < box[1]
    )


def _cluster_boxes(boxes: list[list[float]], gap: float = CLUSTER_GAP_POINTS) -> list[list[float]]:
    """Merge rectangles whose expanded bounds touch, yielding chart regions."""
    pending = [list(box) for box in boxes]
    clusters: list[list[float]] = []
    while pending:
        cluster = pending.pop()
        merged_any = True
        while merged_any:
            merged_any = False
            for index in range(len(pending) - 1, -1, -1):
                if _overlaps(cluster, pending[index], gap):
                    cluster = _union(cluster, pending[index])
                    pending.pop(index)
                    merged_any = True
        clusters.append(cluster)
    return clusters


def _is_coloured(fill: Iterable[float]) -> bool:
    values = list(fill)
    if len(values) < 3:
        return False
    red, green, blue = values[0], values[1], values[2]
    return max(abs(red - green), abs(green - blue), abs(red - blue)) > COLOUR_TOLERANCE


def _chart_clip(page: Any, drawings: list[dict[str, Any]]) -> tuple[list[float], int] | None:
    """Return ``(clip_box, shape_count)`` for the densest vector-chart region.

    Ruled financial tables are drawn with black strokes and grey cell shading,
    so a region only qualifies as a chart candidate when it holds several
    coloured filled shapes (multi-series bars/pies) or curved paths (pies,
    line charts).
    """
    coloured = [
        [float(value) for value in item["rect"]]
        for item in drawings
        if item.get("fill") is not None
        and _is_coloured(item["fill"])
        and _node_bbox_area(item["rect"]) >= CHART_MIN_SHAPE_AREA
    ]
    curves = sum(
        1
        for item in drawings
        for segment in item.get("items", [])
        if segment and segment[0] == "c"
    )

    if len(coloured) >= CHART_MIN_FILLED_SHAPES:
        shapes = coloured
    elif curves >= CHART_MIN_CURVES:
        shapes = [
            [float(value) for value in item["rect"]]
            for item in drawings
            if _node_bbox_area(item["rect"]) >= 100.0
        ]
    else:
        return None
    if len(shapes) < 5:
        return None

    best: tuple[list[float], int] | None = None
    for cluster in _cluster_boxes(shapes):
        members = sum(
            1
            for shape in shapes
            if _overlaps(cluster, [shape[0], shape[1], shape[2], shape[3]], 0.0)
        )
        if members < 5:
            continue
        if best is None or members > best[1]:
            best = (cluster, members)
    if best is None:
        return None

    page_rect = page.rect
    clip = [
        max(best[0][0] - 10, page_rect.x0),
        max(best[0][1] - 10, page_rect.y0),
        min(best[0][2] + 10, page_rect.x1),
        min(best[0][3] + 10, page_rect.y1),
    ]
    if _node_bbox_area(clip) < 0.02 * page_rect.width * page_rect.height:
        return None
    return clip, best[1]


def extract_figures(
    pdf_path: str, out_dir: str | Path = FIGURES_DIR, force: bool = False
) -> list[dict[str, Any]]:
    """Extract chart figures from a PDF as PNG files, with an on-disk manifest.

    Embedded raster images are saved directly.  Vector charts (coloured filled
    shapes or curved plot paths) are located by clustering drawing bounds and
    rendered to PNG.  Grey table rules and cell shading are ignored.
    Duplicate images are collapsed by content hash.
    Returns ``[{page_number, path, kind, sha1}]``.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise IngestError(f"PDF not found: {path}")

    out_dir = Path(out_dir)
    manifest_path = _figure_manifest_path(path, out_dir)
    signature = _file_signature(path)

    if not force and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Ignoring unreadable figure manifest %s: %s", manifest_path, exc)
            manifest = None
        if isinstance(manifest, dict) and _is_fresh(manifest, signature, engine="pymupdf-figures"):
            figures = manifest.get("figures", [])
            if all(Path(item["path"]).exists() for item in figures):
                logger.info("figure cache hit for %s", path.name)
                return figures

    pymupdf = _require_pymupdf()
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: list[dict[str, Any]] = []
    seen: set[str] = set()

    try:
        document = pymupdf.open(str(path))
    except Exception as exc:
        raise IngestError(f"Cannot open {path}: {exc}") from exc

    try:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            page_number = page_index + 1
            found_on_page = 0

            for image in page.get_images(full=True):
                xref = image[0]
                try:
                    raw = document.extract_image(xref)
                except Exception as exc:  # corrupt image stream
                    logger.warning("Skipping image xref %s on %s p%s: %s", xref, path.name, page_number, exc)
                    continue
                width, height = int(raw.get("width", 0)), int(raw.get("height", 0))
                if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                    continue
                digest = hashlib.sha1(raw["image"]).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                target = out_dir / f"{path.stem}_p{page_number}_f{found_on_page}.{raw.get('ext', 'png')}"
                target.write_bytes(raw["image"])
                figures.append(
                    {"page_number": page_number, "path": str(target), "kind": "raster", "sha1": digest}
                )
                found_on_page += 1

            if found_on_page:
                continue

            text_chars = len(page.get_text("text").strip())
            chart = _chart_clip(page, page.get_drawings())
            if chart is None:
                continue
            clip_box, _shape_count = chart
            try:
                pixmap = page.get_pixmap(clip=pymupdf.Rect(clip_box), dpi=200)
            except Exception as exc:
                logger.warning("Cannot render chart on %s p%s: %s", path.name, page_number, exc)
                continue
            target = out_dir / f"{path.stem}_p{page_number}_chart.png"
            pixmap.save(str(target))
            digest = hashlib.sha1(target.read_bytes()).hexdigest()
            if digest in seen:
                target.unlink(missing_ok=True)
                continue
            seen.add(digest)
            figures.append(
                {"page_number": page_number, "path": str(target), "kind": "vector", "sha1": digest}
            )
            logger.debug("%s p%s: vector chart (%s text chars)", path.name, page_number, text_chars)
    finally:
        document.close()

    _atomic_write_json(
        manifest_path,
        {
            "cache_version": CACHE_VERSION,
            "engine": "pymupdf-figures",
            "source": signature,
            "figures": figures,
        },
    )
    logger.info("extracted %d figures from %s", len(figures), path.name)
    return figures


def load_corpus(
    raw_dir: str | Path = RAW_DIR,
    parsed_dir: str | Path = PARSED_DIR,
    figures_dir: str | Path = FIGURES_DIR,
) -> list[dict[str, Any]]:
    """Parse every PDF in ``raw_dir`` and return flat page-level records.

    Each record has ``doc_id``, ``source_doc``, ``page_number``, ``markdown``,
    ``text`` and ``image_paths`` (chart figures found on that page).
    """
    directory = Path(raw_dir)
    if not directory.exists():
        raise IngestError(f"Raw PDF directory not found: {directory}")

    pdfs = sorted(directory.glob("*.pdf"))
    if not pdfs:
        raise IngestError(f"No PDFs found in {directory}")

    corpus: list[dict[str, Any]] = []
    failures: list[str] = []
    for pdf in pdfs:
        try:
            parsed = parse_pdf(str(pdf), cache_dir=parsed_dir)
            figures = extract_figures(str(pdf), out_dir=figures_dir)
        except IngestError as exc:
            logger.error("Skipping %s: %s", pdf.name, exc)
            failures.append(f"{pdf.name}: {exc}")
            continue

        by_page: dict[int, list[str]] = {}
        for figure in figures:
            by_page.setdefault(int(figure["page_number"]), []).append(figure["path"])

        for page in parsed["pages"]:
            number = int(page["page_number"])
            corpus.append(
                {
                    "doc_id": parsed["doc_id"],
                    "source_doc": parsed["source_doc"],
                    "page_number": number,
                    "markdown": page["markdown"],
                    "text": page["text"],
                    "image_paths": by_page.get(number, []),
                }
            )

    if failures and not corpus:
        raise IngestError("All PDFs failed to ingest: " + "; ".join(failures))
    logger.info("corpus: %d pages from %d PDFs", len(corpus), len(pdfs) - len(failures))
    return corpus


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO)
    for record in load_corpus()[:3]:
        print(record["source_doc"], record["page_number"], record["image_paths"])
