"""Phase 4 - offline mocked test suite for the multimodal RAG pipeline.

Nothing here touches the network, Qdrant, CLIP, sentence-transformers or a
real LLM: retrieval is driven by fake passages, the docstore by a dict-backed
stub, the model by a recording fake client, and the Gemini transport by a
monkeypatched ``requests.post``.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest

import main as cli
from src.generator import (
    REFUSAL,
    SYSTEM_PROMPT,
    Answer,
    Citation,
    GenerationConfig,
    GenerationError,
    Generator,
    GeminiClient,
)
from src.indexer import IndexConfig, IndexerError
from src.retriever import (
    BalancedRetriever,
    Passage,
    RetrievalResult,
    RetrieverError,
    format_context,
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_passage(
    *,
    source_doc: str = "company_a.pdf",
    page_number: int = 3,
    text: str = "Revenue from operations grew 12% year on year.",
    kind: str = "text",
    score: float = 0.9,
    doc_id: str | None = None,
    page_content: str = "",
    image_path: Path | None = None,
) -> Passage:
    """Build a :class:`Passage` with sensible defaults."""
    return Passage(
        doc_id=doc_id if doc_id is not None else f"{source_doc}:{page_number}",
        source_doc=source_doc,
        page_number=page_number,
        kind=kind,  # type: ignore[arg-type]
        text=text,
        score=score,
        page_content=page_content,
        image_path=image_path,
    )


@pytest.fixture()
def retriever() -> BalancedRetriever:
    """A retriever with no model loading and charts disabled."""
    return BalancedRetriever(
        config=IndexConfig(),
        k=4,
        per_document_k=2,
        chart_k=0,
        include_charts=False,
    )


@pytest.fixture(autouse=True)
def _stub_document_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests hermetic: never scroll a real Qdrant collection."""
    monkeypatch.setattr("src.retriever.distinct_source_docs", lambda *_, **__: [])


class FakeDocStore:
    """Minimal stand-in for :class:`src.indexer.LocalDocStore`."""

    def __init__(self, pages: dict[str, tuple[str, list[str]]] | None = None) -> None:
        self.pages = pages or {}
        self.requested: list[list[str]] = []

    def mget(self, keys: Sequence[str]) -> list[Any]:
        self.requested.append(list(keys))
        resolved: list[Any] = []
        for key in keys:
            body, images = self.pages.get(key, ("", []))
            if not body:
                resolved.append(None)
                continue
            resolved.append(
                SimpleNamespace(page_content=body, metadata={"image_paths": images})
            )
        return resolved


class StaticRetriever:
    """Retriever stub that always returns (or raises) the same result."""

    def __init__(self, result: RetrievalResult | Exception) -> None:
        self.result = result
        self.queries: list[str] = []

    def retrieve(self, query: str) -> RetrievalResult:
        self.queries.append(query)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class RecordingClient:
    """LLM client stub that records the prompt and returns a canned reply."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, tuple[Path, ...]]] = []

    def generate(self, prompt: str, images: Sequence[Path] = ()) -> str:
        self.calls.append((prompt, tuple(images)))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def build_generator(
    result: RetrievalResult, client: RecordingClient
) -> Generator:
    config = GenerationConfig(
        model="test-model",
        api_key="test-key",
        max_images=2,
        max_context_chars=8000,
        max_chars_per_passage=2000,
    )
    return Generator(
        retriever=StaticRetriever(result),  # type: ignore[arg-type]
        client=client,
        config=config,
    )


TWO_DOC_RESULT = RetrievalResult(
    query="revenue",
    passages=(
        make_passage(source_doc="company_a.pdf", page_number=3),
        make_passage(source_doc="company_b.pdf", page_number=7),
    ),
    per_document={"company_a.pdf": 1, "company_b.pdf": 1},
)


class _FakeResponse:
    """Duck-typed ``requests.Response`` for transport tests."""

    def __init__(
        self,
        status_code: int,
        payload: Any = None,
        *,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


def _fake_client(**overrides: Any) -> GeminiClient:
    options: dict[str, Any] = {
        "model": "gemini-test",
        "api_key": "key-123",
        "max_retries": 2,
        "retry_backoff": 0.0,
        "timeout": 1.0,
    }
    options.update(overrides)
    return GeminiClient(GenerationConfig(**options))


def _ok_payload(text: str = "Grounded answer.") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ]
    }


# --------------------------------------------------------------------------- #
# Context formatting
# --------------------------------------------------------------------------- #


class TestFormatContext:
    def test_renders_numbered_citation_headers(self) -> None:
        context = format_context(TWO_DOC_RESULT)
        assert "[1] [company_a.pdf, Page 3] (text)" in context
        assert "[2] [company_b.pdf, Page 7] (text)" in context

    def test_prefers_resolved_page_content(self) -> None:
        result = RetrievalResult(
            query="q",
            passages=(make_passage(page_content="Full page body text"),),
        )
        assert "Full page body text" in format_context(result)

    def test_truncates_each_passage(self) -> None:
        result = RetrievalResult(
            query="q", passages=(make_passage(text="x" * 500),)
        )
        context = format_context(result, max_chars_per_passage=50)
        body = context.splitlines()[-1]
        assert len(body) <= 50
        assert body.endswith("\u2026")

    def test_honours_total_budget(self) -> None:
        passages = tuple(make_passage(text="y" * 400) for _ in range(20))
        result = RetrievalResult(query="q", passages=passages)
        context = format_context(result, max_chars=300)
        assert len(context) <= 300

    def test_rejects_non_positive_budgets(self) -> None:
        with pytest.raises(RetrieverError):
            format_context(TWO_DOC_RESULT, max_chars=0)
        with pytest.raises(RetrieverError):
            format_context(TWO_DOC_RESULT, max_chars_per_passage=0)


# --------------------------------------------------------------------------- #
# Balanced retrieval
# --------------------------------------------------------------------------- #


class TestBalancedSelection:
    def test_round_robin_across_documents(self, retriever: BalancedRetriever) -> None:
        candidates = [
            make_passage(source_doc="company_a.pdf", page_number=1, score=0.90),
            make_passage(source_doc="company_a.pdf", page_number=2, score=0.85),
            make_passage(source_doc="company_a.pdf", page_number=3, score=0.80),
            make_passage(source_doc="company_b.pdf", page_number=4, score=0.70),
            make_passage(source_doc="company_b.pdf", page_number=5, score=0.60),
        ]
        selected = retriever._balanced_select(candidates, k=4)

        assert [p.source_doc for p in selected] == [
            "company_a.pdf",
            "company_b.pdf",
            "company_a.pdf",
            "company_b.pdf",
        ]
        counts = {
            doc: sum(1 for p in selected if p.source_doc == doc)
            for doc in {p.source_doc for p in selected}
        }
        assert counts == {"company_a.pdf": 2, "company_b.pdf": 2}

    def test_overflow_fills_unused_slots(self, retriever: BalancedRetriever) -> None:
        candidates = [
            make_passage(page_number=index + 1, score=0.9 - index * 0.1)
            for index in range(4)
        ]
        selected = retriever._balanced_select(candidates, k=4)

        assert len(selected) == 4
        assert [p.page_number for p in selected] == [1, 2, 3, 4]

    def test_deduplicates_identical_passages(
        self, retriever: BalancedRetriever
    ) -> None:
        repeated = make_passage(text="identical")
        selected = retriever._balanced_select([repeated, repeated, repeated], k=3)
        assert len(selected) == 1

    def test_zero_k_selects_nothing(self, retriever: BalancedRetriever) -> None:
        assert retriever._balanced_select([make_passage()], k=0) == []

    def test_respects_per_document_cap(self) -> None:
        capped = BalancedRetriever(
            config=IndexConfig(), k=4, per_document_k=1, include_charts=False
        )
        candidates = [
            make_passage(source_doc="company_a.pdf", page_number=1, score=0.9),
            make_passage(source_doc="company_b.pdf", page_number=2, score=0.8),
            make_passage(source_doc="company_c.pdf", page_number=3, score=0.7),
        ]
        selected = capped._balanced_select(candidates, k=2)
        assert len(selected) == 2
        assert len({p.source_doc for p in selected}) == 2


class TestRetrieverPipeline:
    def test_retrieve_balances_and_attaches_pages(
        self, retriever: BalancedRetriever, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hits = [
            make_passage(source_doc="company_a.pdf", page_number=3, score=0.92),
            make_passage(source_doc="company_a.pdf", page_number=4, score=0.88),
            make_passage(source_doc="company_b.pdf", page_number=7, score=0.81),
        ]
        monkeypatch.setattr(retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(
            retriever, "_text_passages", lambda query, limit: hits
        )
        retriever._docstore = FakeDocStore(
            {
                "company_a.pdf:3": ("page three body", []),
                "company_b.pdf:7": ("page seven body", []),
            }
        )

        result = retriever.retrieve("revenue from operations")

        assert len(result) == 3
        assert result.documents == ("company_a.pdf", "company_b.pdf")
        assert result.per_document == {"company_a.pdf": 2, "company_b.pdf": 1}
        # Round-robin order: A page 3, B page 7, then the overflow A page 4.
        assert [p.page_number for p in result.passages] == [3, 7, 4]
        assert result.passages[0].page_content == "page three body"
        assert result.passages[2].page_content == (
            "Revenue from operations grew 12% year on year."
        )
        assert result.citations == (
            "[company_a.pdf, Page 3]",
            "[company_b.pdf, Page 7]",
            "[company_a.pdf, Page 4]",
        )

    def test_retrieve_falls_back_to_chunk_text_without_docstore(
        self, retriever: BalancedRetriever, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(
            retriever,
            "_text_passages",
            lambda query, limit: [make_passage(text="chunk only body")],
        )
        retriever._docstore = FakeDocStore()

        result = retriever.retrieve("anything")

        assert result.passages[0].page_content == "chunk only body"

    def test_charts_fill_free_slots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        chart_retriever = BalancedRetriever(
            config=IndexConfig(), k=3, per_document_k=2, chart_k=2
        )
        monkeypatch.setattr(chart_retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(
            chart_retriever,
            "_text_passages",
            lambda query, limit: [make_passage(source_doc="company_a.pdf")],
        )
        monkeypatch.setattr(
            chart_retriever,
            "_chart_passages",
            lambda query, limit: [
                make_passage(
                    source_doc="company_b.pdf",
                    page_number=9,
                    kind="chart",
                    text="Chart on company_b.pdf page 9",
                    score=0.5,
                )
            ],
        )
        chart_retriever._docstore = FakeDocStore()

        result = chart_retriever.retrieve("margins")

        assert len(result) == 2
        assert len(result.charts) == 1

    def test_empty_query_is_rejected(self, retriever: BalancedRetriever) -> None:
        with pytest.raises(RetrieverError):
            retriever.retrieve("   ")

    def test_invalid_k_is_rejected(self) -> None:
        with pytest.raises(RetrieverError):
            BalancedRetriever(config=IndexConfig(), k=0)


# --------------------------------------------------------------------------- #
# Cross-document balance (3 filings)
# --------------------------------------------------------------------------- #


class TestCrossDocumentBalance:
    DOCS = ("company_a.pdf", "company_b.pdf", "company_c.pdf")

    @staticmethod
    def _retriever(**overrides: Any) -> BalancedRetriever:
        options: dict[str, Any] = {
            "config": IndexConfig(),
            "k": 9,
            "per_document_k": 3,
            "chart_k": 0,
            "include_charts": False,
        }
        options.update(overrides)
        return BalancedRetriever(**options)

    @staticmethod
    def _hits(
        source_doc: str, pages: Sequence[int] = (1, 2, 3)
    ) -> list[Passage]:
        offset = {
            "company_a.pdf": 0.0,
            "company_b.pdf": 0.1,
            "company_c.pdf": 0.2,
        }.get(source_doc, 0.3)
        return [
            make_passage(
                source_doc=source_doc,
                page_number=page,
                doc_id=f"{source_doc}:page-{page}",
                score=0.9 - offset - page * 0.01,
            )
            for page in pages
        ]

    def test_balanced_top_k_per_document_across_three_filings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        retriever = self._retriever()
        queried: list[str | None] = []

        def fake_text(
            query: str, limit: int, *, source_doc: str | None = None
        ) -> list[Passage]:
            queried.append(source_doc)
            # Page 1 is returned twice to prove doc_id deduplication.
            return self._hits(source_doc or "company_a.pdf", pages=(1, 2, 3, 1))

        monkeypatch.setattr(retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(retriever, "_text_passages", fake_text)
        monkeypatch.setattr(
            "src.retriever.distinct_source_docs",
            lambda config=None: list(self.DOCS),
        )
        retriever._docstore = FakeDocStore()

        result = retriever.retrieve("compare revenue across the three filings")

        # One filtered search per discovered filing, no re-indexing required.
        assert queried == list(self.DOCS)
        assert set(result.documents) == set(self.DOCS)
        assert result.per_document == {doc: 3 for doc in self.DOCS}
        assert len(result) == 9
        assert {p.source_doc for p in result.passages[:3]} == set(self.DOCS)
        for doc in self.DOCS:
            pages = [p.page_number for p in result.passages if p.source_doc == doc]
            assert pages == [1, 2, 3]
            scores = [p.score for p in result.passages if p.source_doc == doc]
            assert scores == sorted(scores, reverse=True)

    def test_named_filing_is_boosted_with_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        retriever = self._retriever(k=6, per_document_k=2, source_docs=self.DOCS)
        monkeypatch.setattr(retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(
            retriever,
            "_text_passages",
            lambda query, limit, *, source_doc=None: self._hits(
                source_doc or "company_a.pdf"
            ),
        )
        retriever._docstore = FakeDocStore()

        result = retriever.retrieve("How did company_b.pdf revenue move?")

        assert result.passages[0].source_doc == "company_b.pdf"
        assert result.per_document["company_b.pdf"] == 2
        # The other filings still provide fallback evidence.
        assert set(result.documents) == set(self.DOCS)

    def test_source_docs_filter_limits_the_documents_searched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        retriever = self._retriever(k=2, per_document_k=2, source_docs=self.DOCS)
        monkeypatch.setattr(retriever, "ensure_ready", lambda: None)
        monkeypatch.setattr(
            retriever,
            "_text_passages",
            lambda query, limit, *, source_doc=None: self._hits(
                source_doc or "company_a.pdf"
            ),
        )
        retriever._docstore = FakeDocStore()

        result = retriever.retrieve("revenue", source_docs=["company_c.pdf"], top_k=2)

        assert set(result.documents) == {"company_c.pdf"}
        assert result.per_document == {"company_c.pdf": 2}


def test_qdrant_url_env_switches_to_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    config = IndexConfig.from_env()
    assert config.qdrant_url == "http://localhost:6333"
    assert config.uses_qdrant_server is True
    assert IndexConfig(qdrant_path=Path("qdrant_db")).uses_qdrant_server is False


# --------------------------------------------------------------------------- #
# Synthesis + citation validation
# --------------------------------------------------------------------------- #


class TestGenerator:
    def test_returns_validated_citations(self) -> None:
        client = RecordingClient(
            "Revenue grew 12% [company_a.pdf, Page 3]. "
            "Costs fell [company_b.pdf, Page 7]."
        )
        answer = build_generator(TWO_DOC_RESULT, client).answer("How did revenue move?")

        assert isinstance(answer, Answer)
        assert answer.citations == (
            Citation(source_doc="company_a.pdf", page_number=3),
            Citation(source_doc="company_b.pdf", page_number=7),
        )
        assert answer.warnings == ()
        assert "CONTEXT" in client.calls[0][0]

    def test_accepts_document_stem_and_canonicalises(self) -> None:
        client = RecordingClient("Revenue grew [company_a, Page 3].")
        answer = build_generator(TWO_DOC_RESULT, client).answer("q")
        assert answer.citations[0].label == "[company_a.pdf, Page 3]"

    def test_hallucinated_page_is_flagged_and_source_list_appended(self) -> None:
        client = RecordingClient("Revenue grew [company_a.pdf, Page 99].")
        answer = build_generator(TWO_DOC_RESULT, client).answer("q")

        assert "Sources:" in answer.answer
        assert any("Page 99" in warning for warning in answer.warnings)
        assert any("appended source list" in warning for warning in answer.warnings)
        assert answer.citations, "appendix citations should still be validated"

    def test_missing_citations_get_a_source_appendix(self) -> None:
        client = RecordingClient("Revenue rose sharply across both filings.")
        answer = build_generator(TWO_DOC_RESULT, client).answer("q")

        assert answer.answer.endswith("[company_b.pdf, Page 7]")
        assert "Sources:" in answer.answer
        assert "appended source list" in answer.warnings[0]

    def test_refusal_is_not_augmented(self) -> None:
        client = RecordingClient(REFUSAL)
        answer = build_generator(TWO_DOC_RESULT, client).answer("unrelated")

        assert answer.refused is True
        assert "Sources:" not in answer.answer

    def test_empty_retrieval_refuses_without_calling_the_model(self) -> None:
        client = RecordingClient("should not be used")
        empty = RetrievalResult(query="q", passages=())
        answer = build_generator(empty, client).answer("q")

        assert answer.refused is True
        assert answer.warnings == ("no passages retrieved",)
        assert client.calls == []

    def test_blank_question_is_rejected(self) -> None:
        client = RecordingClient("unused")
        with pytest.raises(GenerationError):
            build_generator(TWO_DOC_RESULT, client).answer("  ")

    def test_empty_model_reply_is_rejected(self) -> None:
        client = RecordingClient("   ")
        with pytest.raises(GenerationError):
            build_generator(TWO_DOC_RESULT, client).answer("q")

    def test_figures_are_attached_as_images(self, tmp_path: Path) -> None:
        figure = tmp_path / "chart.png"
        figure.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        result = RetrievalResult(
            query="q",
            passages=(
                make_passage(
                    source_doc="company_a.pdf",
                    page_number=3,
                    kind="chart",
                    image_path=figure,
                ),
            ),
        )
        client = RecordingClient("Chart shows growth [company_a.pdf, Page 3].")
        answer = build_generator(result, client).answer("describe the chart")

        prompt, images = client.calls[0]
        assert images == (figure,)
        assert "[Figure 1]" in prompt
        assert answer.citations[0].page_number == 3

    def test_retriever_failure_is_propagated(self) -> None:
        generator = Generator(
            retriever=StaticRetriever(RetrieverError("index missing")),  # type: ignore[arg-type]
            client=RecordingClient("unused"),
            config=GenerationConfig(api_key="k"),
        )
        with pytest.raises(RetrieverError):
            generator.answer("q")


# --------------------------------------------------------------------------- #
# Gemini transport
# --------------------------------------------------------------------------- #


class TestGeminiClient:
    def test_successful_generate_builds_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[dict[str, Any]] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            recorded.append({"url": url, **kwargs})
            return _FakeResponse(200, _ok_payload("cited answer"))

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        client = _fake_client()

        assert client.generate("question?") == "cited answer"
        assert len(recorded) == 1
        request = recorded[0]
        assert request["url"].endswith("/models/gemini-test:generateContent")
        assert request["headers"]["x-goog-api-key"] == "key-123"
        body = json.loads(request["data"])
        assert body["systemInstruction"]["parts"][0]["text"] == SYSTEM_PROMPT
        assert body["contents"][0]["parts"][0]["text"] == "question?"

    def test_inline_images_are_base64_encoded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        figure = tmp_path / "chart.png"
        payload = b"\x89PNG\r\n\x1a\n" + b"1" * 40
        figure.write_bytes(payload)
        captured: list[dict[str, Any]] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured.append(json.loads(kwargs["data"]))
            return _FakeResponse(200, _ok_payload("ok"))

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        _fake_client().generate("describe", [figure])

        parts = captured[0]["contents"][0]["parts"]
        inline = parts[1]["inline_data"]
        assert inline["mime_type"] == "image/png"
        assert base64.b64decode(inline["data"]) == payload

    def test_unsupported_and_oversized_images_are_skipped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        text_file = tmp_path / "notes.txt"
        text_file.write_text("not an image", encoding="utf-8")
        big = tmp_path / "big.png"
        big.write_bytes(b"\x89PNG\r\n\x1a\n" + b"2" * 64)
        captured: list[dict[str, Any]] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            captured.append(json.loads(kwargs["data"]))
            return _FakeResponse(200, _ok_payload("ok"))

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        _fake_client(max_image_bytes=8).generate("q", [text_file, big])

        assert len(captured[0]["contents"][0]["parts"]) == 1

    def test_retries_retryable_status(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        responses = [
            _FakeResponse(429, {"error": {"message": "quota exceeded"}}),
            _FakeResponse(200, _ok_payload("second try")),
        ]
        calls: list[Any] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            calls.append(url)
            return responses.pop(0)

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        monkeypatch.setattr("src.generator.time.sleep", lambda _seconds: None)

        assert _fake_client().generate("q") == "second try"
        assert len(calls) == 2

    def test_exhausted_retries_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[Any] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            calls.append(url)
            return _FakeResponse(503, {"error": {"message": "unavailable"}})

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        monkeypatch.setattr("src.generator.time.sleep", lambda _seconds: None)

        with pytest.raises(GenerationError, match=r"after 3 attempt"):
            _fake_client(max_retries=2).generate("q")
        assert len(calls) == 3

    def test_non_retryable_status_fails_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[Any] = []

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            calls.append(url)
            return _FakeResponse(401, {"error": {"message": "bad api key"}})

        monkeypatch.setattr("src.generator.requests.post", fake_post)

        with pytest.raises(GenerationError, match="bad api key"):
            _fake_client().generate("q")
        assert len(calls) == 1

    def test_request_exception_is_wrapped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import requests

        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            raise requests.RequestException("connection reset")

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        monkeypatch.setattr("src.generator.time.sleep", lambda _seconds: None)

        with pytest.raises(GenerationError, match="connection reset"):
            _fake_client(max_retries=0).generate("q")

    def test_missing_api_key_is_reported(self) -> None:
        with pytest.raises(GenerationError, match="API key"):
            _fake_client(api_key="").generate("q")

    def test_empty_question_is_rejected(self) -> None:
        with pytest.raises(GenerationError, match="must not be empty"):
            _fake_client().generate("   ")

    def test_safety_block_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                200, {"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
            )

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        with pytest.raises(GenerationError, match="SAFETY"):
            _fake_client().generate("q")

    def test_missing_candidates_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(200, {"candidates": []})

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        with pytest.raises(GenerationError, match="no candidates"):
            _fake_client().generate("q")

    def test_empty_candidate_text_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                200,
                {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]},
            )

        monkeypatch.setattr("src.generator.requests.post", fake_post)
        with pytest.raises(GenerationError, match="empty answer"):
            _fake_client().generate("q")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class FakeGenerator:
    """Stand-in for :class:`src.generator.Generator` used by CLI tests."""

    reply: Answer | Exception = Answer(question="q", answer="ok")
    seen: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        FakeGenerator.seen = kwargs

    def answer(self, question: str) -> Answer:
        FakeGenerator.seen["question"] = question
        if isinstance(FakeGenerator.reply, Exception):
            raise FakeGenerator.reply
        return FakeGenerator.reply


class FakeStats:
    """Stand-in for :class:`src.indexer.IndexStats`."""

    collection = "sebi_filings"
    qdrant_path = "qdrant_db"

    def __init__(self, reset: bool = False) -> None:
        self.reset = reset

    def as_dict(self) -> dict[str, Any]:
        return {
            "collection": self.collection,
            "qdrant_path": self.qdrant_path,
            "documents": 12,
            "text_chunks": 24,
            "table_chunks": 6,
            "charts": 3,
            "skipped_charts": 0,
            "reset": self.reset,
            "skipped_pages": 0,
        }

    def __str__(self) -> str:
        return "12 pages, 24 text chunks, 6 table chunks, 3 charts"


class TestCli:
    def test_no_command_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert cli.main([]) == cli.EXIT_USAGE
        assert "usage:" in capsys.readouterr().out.lower()

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["--version"])
        assert excinfo.value.code == 0
        assert cli.VERSION in capsys.readouterr().out

    def test_unknown_command_is_usage_error(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["nonsense"])
        assert excinfo.value.code == cli.EXIT_USAGE

    def test_ask_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        FakeGenerator.reply = Answer(
            question="How did revenue move?",
            answer="Revenue grew 12% [company_a.pdf, Page 3].",
            citations=(Citation(source_doc="company_a.pdf", page_number=3),),
            model="test-model",
        )
        monkeypatch.setattr("src.generator.Generator", FakeGenerator)
        monkeypatch.setattr("src.retriever.BalancedRetriever", lambda **_: object())

        assert cli.main(["ask", "How did revenue move?", "--json"]) == cli.EXIT_OK

        payload = json.loads(capsys.readouterr().out)
        assert payload["refused"] is False
        assert payload["citations"][0] == {
            "source_doc": "company_a.pdf",
            "page_number": 3,
        }
        assert FakeGenerator.seen["question"] == "How did revenue move?"

    def test_ask_passes_retrieval_options(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        FakeGenerator.reply = Answer(question="q", answer="answer body")
        captured: dict[str, Any] = {}

        def fake_retriever(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return object()

        monkeypatch.setattr("src.generator.Generator", FakeGenerator)
        monkeypatch.setattr("src.retriever.BalancedRetriever", fake_retriever)

        status = cli.main(
            ["ask", "q", "--k", "3", "--per-document-k", "1", "--no-charts"]
        )

        assert status == cli.EXIT_OK
        assert captured == {
            "include_charts": False,
            "k": 3,
            "per_document_k": 1,
        }
        assert "answer body" in capsys.readouterr().out

    def test_ask_prints_sources(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        FakeGenerator.reply = Answer(
            question="q",
            answer="body [company_a.pdf, Page 3]",
            citations=(Citation(source_doc="company_a.pdf", page_number=3),),
        )
        monkeypatch.setattr("src.generator.Generator", FakeGenerator)
        monkeypatch.setattr("src.retriever.BalancedRetriever", lambda **_: object())

        assert cli.main(["ask", "q", "--sources"]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "Sources:" in out
        assert "- [company_a.pdf, Page 3]" in out

    def test_ask_error_maps_to_exit_code(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        FakeGenerator.reply = GenerationError("no API key configured")
        monkeypatch.setattr("src.generator.Generator", FakeGenerator)
        monkeypatch.setattr("src.retriever.BalancedRetriever", lambda **_: object())

        assert cli.main(["ask", "q"]) == cli.EXIT_ERROR
        captured = capsys.readouterr()
        assert "no API key configured" in captured.err
        assert captured.out == ""

    def test_ask_rejects_zero_k(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["ask", "q", "--k", "0"])
        assert excinfo.value.code == cli.EXIT_USAGE

    def test_ingest_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        corpus = [
            {"source_doc": "company_a.pdf", "page_number": 1},
            {"source_doc": "company_a.pdf", "page_number": 2},
            {"source_doc": "company_b.pdf", "page_number": 1},
        ]
        monkeypatch.setattr("src.ingest.load_corpus", lambda **_: corpus)

        assert cli.main(["ingest", "--json", "--raw", "custom/raw"]) == cli.EXIT_OK

        payload = json.loads(capsys.readouterr().out)
        assert payload == {
            "pages": 3,
            "documents": {"company_a.pdf": 2, "company_b.pdf": 1},
        }

    def test_ingest_error_maps_to_exit_code(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from src.ingest import IngestError

        def boom(**_: Any) -> list[dict[str, Any]]:
            raise IngestError("No PDFs found in data/raw")

        monkeypatch.setattr("src.ingest.load_corpus", boom)

        assert cli.main(["ingest"]) == cli.EXIT_ERROR
        assert "No PDFs found" in capsys.readouterr().err

    def test_index_reset_and_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        captured: dict[str, Any] = {}

        monkeypatch.setattr(
            "src.ingest.load_corpus", lambda **_: [{"source_doc": "company_a.pdf"}]
        )

        def fake_build(corpus: Any, **kwargs: Any) -> FakeStats:
            captured["corpus"] = corpus
            captured.update(kwargs)
            return FakeStats(reset=bool(kwargs.get("reset")))

        monkeypatch.setattr("src.indexer.build_index", fake_build)

        assert cli.main(["index", "--reset", "--json"]) == cli.EXIT_OK

        payload = json.loads(capsys.readouterr().out)
        assert payload["reset"] is True
        assert captured["reset"] is True

    def test_index_error_maps_to_exit_code(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            "src.ingest.load_corpus", lambda **_: [{"source_doc": "company_a.pdf"}]
        )

        def boom(*_: Any, **__: Any) -> None:
            raise IndexerError("cannot build an index from an empty corpus")

        monkeypatch.setattr("src.indexer.build_index", boom)

        assert cli.main(["index"]) == cli.EXIT_ERROR
        assert "empty corpus" in capsys.readouterr().err

    def test_stats_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            "src.indexer.index_stats", lambda config: {"points": 33, "vectors": 30}
        )

        assert cli.main(["stats", "--json"]) == cli.EXIT_OK
        assert json.loads(capsys.readouterr().out) == {"points": 33, "vectors": 30}

    def test_stats_text(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            "src.indexer.index_stats", lambda config: {"points": 33}
        )

        assert cli.main(["stats"]) == cli.EXIT_OK
        assert "points: 33" in capsys.readouterr().out

    def test_stats_error_maps_to_exit_code(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def boom(config: Any) -> dict[str, int]:
            raise IndexerError("collection 'sebi_filings' does not exist")

        monkeypatch.setattr("src.indexer.index_stats", boom)

        assert cli.main(["stats"]) == cli.EXIT_ERROR
        assert "does not exist" in capsys.readouterr().err
