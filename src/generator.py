"""Phase 3 - grounded, citation-enforcing answer synthesis.

Retrieved passages from :mod:`src.retriever` are rendered into a numbered
context block, chart figures are attached as inline images, and a multimodal
model (Gemini by default, reached over plain REST so no extra SDK is needed) is
asked to answer *only* from that context, citing ``[Document Name, Page N]``
after every claim.

All model output is post-processed: citations are parsed, checked against the
retrieved pages, and an explicit source list is appended when the model forgot
to cite.  The model client is injected, so the pipeline is testable offline.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import requests

from src.retriever import (
    BalancedRetriever,
    Passage,
    RetrievalResult,
    RetrieverError,
    format_context,
)

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3-flash-preview"
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF = 1.5
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_MAX_CONTEXT_CHARS = 14000
DEFAULT_MAX_CHARS_PER_PASSAGE = 2200
DEFAULT_MAX_IMAGES = 4
DEFAULT_MAX_IMAGE_BYTES = 5 * 1024 * 1024

REFUSAL = "The provided filings do not contain enough information to answer this question."

SYSTEM_PROMPT = """You are a financial analyst assistant answering questions about \
SEBI regulatory filings (DRHPs, prospectuses and periodic reports).

Follow these rules without exception:
1. Use ONLY the numbered CONTEXT passages and the attached FIGURES. Do not rely \
on outside knowledge.
2. After every factual claim, add an inline citation in exactly this form: \
[Document Name, Page N] where Document Name and N are copied from the passage \
header, e.g. [company_a.pdf, Page 12].
3. When you describe an attached figure, name it as [Figure 1] and still cite \
the page it came from.
4. Reproduce financial tables as compact Markdown tables; keep units and periods \
exactly as written.
5. Balance evidence across documents: if several filings discuss the topic, \
compare them and cite each one you rely on.
6. Never invent numbers, page numbers or document names. If the context is \
insufficient, reply exactly with: "%s"
""" % REFUSAL

USER_PROMPT_TEMPLATE = """QUESTION
{question}

CONTEXT
{context}
{figures}"""

_CITATION = re.compile(r"\[([^\[\]\n]{1,140}?),\s*[Pp]age\s*(\d{1,4})\]")
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class GenerationConfig:
    """Model and prompt budgets for synthesis."""

    model: str = DEFAULT_MODEL
    api_key: str = ""
    base_url: str = GEMINI_BASE_URL
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff: float = DEFAULT_RETRY_BACKOFF
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    max_chars_per_passage: int = DEFAULT_MAX_CHARS_PER_PASSAGE
    max_images: int = DEFAULT_MAX_IMAGES
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES

    @classmethod
    def from_env(cls) -> "GenerationConfig":
        """Build a config from ``SEBI_*`` / Google environment variables."""
        _load_env()
        api_key = (
            os.environ.get("SEBI_LLM_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
        )
        return cls(
            model=(
                os.environ.get("SEBI_VLM_MODEL", "").strip()
                or os.environ.get("SEBI_LLM_MODEL", "").strip()
                or DEFAULT_MODEL
            ),
            api_key=api_key,
            base_url=os.environ.get("SEBI_LLM_BASE_URL", "").strip() or GEMINI_BASE_URL,
            temperature=_as_float("SEBI_LLM_TEMPERATURE", DEFAULT_TEMPERATURE),
            max_output_tokens=_as_int("SEBI_LLM_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
            timeout=_as_float("SEBI_LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT),
            max_retries=_as_int("SEBI_LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES),
            retry_backoff=_as_float("SEBI_LLM_RETRY_BACKOFF", DEFAULT_RETRY_BACKOFF),
            max_context_chars=_as_int("SEBI_LLM_MAX_CONTEXT_CHARS", DEFAULT_MAX_CONTEXT_CHARS),
            max_chars_per_passage=_as_int(
                "SEBI_LLM_MAX_CHARS_PER_PASSAGE", DEFAULT_MAX_CHARS_PER_PASSAGE
            ),
            max_images=_as_int("SEBI_LLM_MAX_IMAGES", DEFAULT_MAX_IMAGES),
            max_image_bytes=_as_int("SEBI_LLM_MAX_IMAGE_BYTES", DEFAULT_MAX_IMAGE_BYTES),
        )


def _load_env() -> None:
    """Load ``.env`` when python-dotenv is available (never fatal)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(".env"), override=False)
    except Exception:  # dotenv is optional
        pass


def _as_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("ignoring non-integer %s=%r", name, raw)
        return default


def _as_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("ignoring non-numeric %s=%r", name, raw)
        return default


class GenerationError(RuntimeError):
    """Raised when the model call fails or returns unusable output."""


# --------------------------------------------------------------------------- #
# Value objects
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Citation:
    """A validated ``[Document, Page N]`` reference."""

    source_doc: str
    page_number: int

    @property
    def label(self) -> str:
        return f"[{self.source_doc}, Page {self.page_number}]"

    def as_dict(self) -> dict[str, Any]:
        return {"source_doc": self.source_doc, "page_number": self.page_number}


@dataclass(frozen=True)
class Answer:
    """Final answer with validated citations and the evidence behind it."""

    question: str
    answer: str
    citations: tuple[Citation, ...] = ()
    passages: tuple[Passage, ...] = ()
    model: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        return self.answer

    @property
    def refused(self) -> bool:
        return self.answer.strip().rstrip(".").lower() == REFUSAL.rstrip(".").lower()

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [citation.as_dict() for citation in self.citations],
            "passages": [passage.as_dict() for passage in self.passages],
            "model": self.model,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Model client
# --------------------------------------------------------------------------- #


@runtime_checkable
class LLMClient(Protocol):
    """Minimal multimodal text-generation interface."""

    def generate(self, prompt: str, images: Sequence[Path] = ()) -> str:
        """Return the model's text for ``prompt`` plus optional figure images."""


_SUPPORTED_IMAGE_SUFFIXES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


class GeminiClient:
    """Gemini ``generateContent`` client using plain HTTP (no SDK required)."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig.from_env()

    @property
    def endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        return f"{base}/models/{self.config.model}:generateContent"

    def generate(self, prompt: str, images: Sequence[Path] = ()) -> str:
        if not prompt.strip():
            raise GenerationError("prompt must not be empty")
        if not self.config.api_key:
            raise GenerationError(
                "no Gemini API key configured; set GOOGLE_API_KEY or SEBI_LLM_API_KEY"
            )

        parts: list[dict[str, Any]] = [{"text": prompt}]
        parts.extend(self._inline_image_parts(images))
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_output_tokens,
                "topP": 0.95,
            },
        }
        payload = self._post(body)
        return self._extract_text(payload)

    # -- HTTP --------------------------------------------------------------- #

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key,
        }
        last_error = ""
        attempts = max(0, self.config.max_retries) + 1
        for attempt in range(attempts):
            try:
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    data=json.dumps(body),
                    timeout=self.config.timeout,
                )
            except requests.RequestException as exc:
                last_error = f"request failed: {exc}"
                if attempt + 1 < attempts:
                    self._sleep(None, attempt)
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise GenerationError(
                        f"model returned non-JSON response: {exc}"
                    ) from exc
                if not isinstance(data, dict):
                    raise GenerationError("model returned an unexpected payload")
                return data

            last_error = f"HTTP {response.status_code}: {_error_detail(response)}"
            if response.status_code not in _RETRYABLE_STATUS:
                raise GenerationError(f"Gemini request failed ({last_error})")
            if attempt + 1 < attempts:
                self._sleep(response, attempt)

        raise GenerationError(
            f"Gemini request failed after {attempts} attempt(s): {last_error}"
        )

    def _sleep(self, response: requests.Response | None, attempt: int) -> None:
        delay = self.config.retry_backoff * (2**attempt)
        if response is not None:
            retry_after = response.headers.get("Retry-After", "").strip()
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
        delay = min(delay, 30.0)
        logger.warning("retrying Gemini request in %.1fs (attempt %d)", delay, attempt + 1)
        time.sleep(delay)

    # -- payload helpers ----------------------------------------------------- #

    def _inline_image_parts(self, images: Sequence[Path]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for raw in images:
            path = Path(raw)
            mime = _SUPPORTED_IMAGE_SUFFIXES.get(path.suffix.lower())
            if mime is None:
                mime = mimetypes.guess_type(path.name)[0] or ""
            if not mime.startswith("image/"):
                logger.warning("skipping figure with unsupported type: %s", path)
                continue
            try:
                data = path.read_bytes()
            except OSError as exc:
                logger.warning("skipping unreadable figure %s: %s", path, exc)
                continue
            if not data:
                logger.warning("skipping empty figure %s", path)
                continue
            if len(data) > self.config.max_image_bytes:
                logger.warning(
                    "skipping figure %s (%.1f MB exceeds %.1f MB limit)",
                    path,
                    len(data) / 1_048_576,
                    self.config.max_image_bytes / 1_048_576,
                )
                continue
            parts.append(
                {
                    "inline_data": {
                        "mime_type": mime,
                        "data": base64.b64encode(data).decode("ascii"),
                    }
                }
            )
        return parts

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        feedback = payload.get("promptFeedback") or {}
        block_reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
        if block_reason:
            raise GenerationError(f"prompt blocked by safety filter: {block_reason}")

        candidates = payload.get("candidates") or []
        if not candidates:
            raise GenerationError("model returned no candidates")

        candidate = candidates[0] or {}
        finish_reason = str(candidate.get("finishReason", "") or "")
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            parts = []
        text = "".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and part.get("text")
        ).strip()

        if not text:
            raise GenerationError(
                f"model returned an empty answer (finishReason={finish_reason or 'unknown'})"
            )
        if finish_reason.upper() == "MAX_TOKENS":
            logger.warning("answer truncated at max output tokens")
        return text


def _error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text.strip()[:300] or "no details"
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:300]
    return json.dumps(data)[:300]


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


class Generator:
    """Retrieve, synthesize and validate citations."""

    def __init__(
        self,
        retriever: BalancedRetriever | None = None,
        client: LLMClient | None = None,
        *,
        config: GenerationConfig | None = None,
    ) -> None:
        self.config = config or GenerationConfig.from_env()
        if self.config.max_context_chars <= 0:
            raise GenerationError("max_context_chars must be positive")
        if self.config.max_chars_per_passage <= 0:
            raise GenerationError("max_chars_per_passage must be positive")
        if self.config.max_images < 0:
            raise GenerationError("max_images must be >= 0")
        self._retriever = retriever
        self._client = client

    # -- lazy collaborators ------------------------------------------------- #

    @property
    def retriever(self) -> BalancedRetriever:
        if self._retriever is None:
            self._retriever = BalancedRetriever(config=None)
        return self._retriever

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = GeminiClient(self.config)
        return self._client

    # -- public API --------------------------------------------------------- #

    def answer(self, question: str) -> Answer:
        """Answer ``question`` from the indexed filings, with citations."""
        cleaned = question.strip()
        if not cleaned:
            raise GenerationError("question must not be empty")

        try:
            result = self.retriever.retrieve(cleaned)
        except RetrieverError:
            raise
        except Exception as exc:  # pragma: no cover - unexpected backend failure
            raise GenerationError(f"retrieval failed: {exc}") from exc

        if not result.passages:
            logger.info("no evidence for %r; returning refusal", cleaned)
            return Answer(
                question=cleaned,
                answer=REFUSAL,
                model=self.config.model,
                warnings=("no passages retrieved",),
            )

        prompt, images = self._build_prompt(cleaned, result)
        try:
            raw = self.client.generate(prompt, images)
        except GenerationError:
            raise
        except Exception as exc:  # pragma: no cover - client failure
            raise GenerationError(f"model call failed: {exc}") from exc

        text = raw.strip()
        if not text:
            raise GenerationError("model returned an empty answer")

        warnings: list[str] = []
        citations, unresolved = self._resolve_citations(text, result)
        if unresolved:
            warnings.append(
                "citations not present in the retrieved context: "
                + ", ".join(sorted(unresolved))
            )

        if not citations and not _is_refusal(text):
            fallback = _source_appendix(result)
            if fallback:
                text = f"{text}\n\n{fallback}"
                warnings.append("model omitted citations; appended source list")
                citations, _ = self._resolve_citations(fallback, result)

        return Answer(
            question=cleaned,
            answer=text,
            citations=tuple(citations),
            passages=result.passages,
            model=self.config.model,
            warnings=tuple(warnings),
        )

    # -- prompt construction ------------------------------------------------- #

    def _build_prompt(
        self, question: str, result: RetrievalResult
    ) -> tuple[str, list[Path]]:
        context = format_context(
            result,
            max_chars=self.config.max_context_chars,
            max_chars_per_passage=self.config.max_chars_per_passage,
        )
        if not context:
            return (
                USER_PROMPT_TEMPLATE.format(question=question, context="(none)", figures=""),
                [],
            )

        images, figure_lines = self._select_figures(result)
        figures = ""
        if figure_lines:
            figures = "\n\nFIGURES\n" + "\n".join(figure_lines)
        return (
            USER_PROMPT_TEMPLATE.format(
                question=question, context=context, figures=figures
            ),
            images,
        )

    def _select_figures(
        self, result: RetrievalResult
    ) -> tuple[list[Path], list[str]]:
        images: list[Path] = []
        lines: list[str] = []
        seen: set[tuple[str, int, str]] = set()

        for passage in result.passages:
            if len(images) >= self.config.max_images:
                break
            path = passage.image_path
            if path is None or not path.exists():
                continue
            key = (passage.doc_id or passage.source_doc, passage.page_number, str(path))
            if key in seen:
                continue
            seen.add(key)
            images.append(path)
            lines.append(
                f"[Figure {len(images)}] {passage.source_doc} page "
                f"{passage.page_number} (attached image {len(images)})"
            )
        return images, lines

    # -- citation validation ------------------------------------------------- #

    def _resolve_citations(
        self, text: str, result: RetrievalResult
    ) -> tuple[list[Citation], set[str]]:
        allowed: dict[tuple[str, int], str] = {}
        for passage in result.passages:
            for name in {passage.source_doc, Path(passage.source_doc).stem}:
                if name:
                    allowed.setdefault(
                        (name.strip().lower(), passage.page_number),
                        passage.source_doc,
                    )

        citations: list[Citation] = []
        seen: set[tuple[str, int]] = set()
        unresolved: set[str] = set()

        for match in _CITATION.finditer(text):
            raw_doc = " ".join(match.group(1).split())
            try:
                page = int(match.group(2))
            except ValueError:
                continue
            key = (raw_doc.lower(), page)
            canonical = allowed.get(key)
            if canonical is None:
                unresolved.add(f"[{raw_doc}, Page {page}]")
                continue
            if key in seen:
                continue
            seen.add(key)
            citations.append(Citation(source_doc=canonical, page_number=page))
        return citations, unresolved


def _is_refusal(text: str) -> bool:
    stripped = text.strip().rstrip(".").lower()
    return stripped.endswith(REFUSAL.rstrip(".").lower()) or stripped.startswith(
        "the provided filings do not contain"
    )


def _source_appendix(result: RetrievalResult, limit: int = 4) -> str:
    labels = list(dict.fromkeys(passage.citation for passage in result.passages))[:limit]
    if not labels:
        return ""
    return "Sources: " + "; ".join(labels)


def answer_question(
    question: str,
    *,
    retriever: BalancedRetriever | None = None,
    client: LLMClient | None = None,
    config: GenerationConfig | None = None,
) -> Answer:
    """Convenience wrapper around :class:`Generator`."""
    return Generator(retriever=retriever, client=client, config=config).answer(question)


__all__ = [
    "REFUSAL",
    "Answer",
    "Citation",
    "GeminiClient",
    "GenerationConfig",
    "GenerationError",
    "Generator",
    "LLMClient",
    "answer_question",
]
