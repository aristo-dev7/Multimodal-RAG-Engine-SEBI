#!/usr/bin/env python3
"""Ground-truth evaluation for the multimodal SEBI RAG pipeline.

The harness is intentionally thin: it calls the existing
:class:`src.retriever.BalancedRetriever` and :class:`src.generator.Generator`
with the same signatures the CLI uses, then scores the retrieved
``(source_doc, page_number)`` tuples and the inline ``[Doc Name, Page N]``
citations emitted by the model.

Metrics
-------
Recall@5
    Fraction of expected source pages present in the first five retrieved
    passages, averaged over answerable questions.  Cross-document questions
    therefore score 0.5 when only one of two expected filings is retrieved.
MRR@5
    Reciprocal rank of the first expected source page in the first five
    retrieved passages, averaged over answerable questions.
Citation Precision
    Of the distinct ``[Doc Name, Page N]`` tags in the generated answer, the
    fraction whose ``(source_doc, page_number)`` tuple is in
    ``expected_sources``.  Averaged over answerable questions; a generated
    answer with no citations scores 0.0.  The unanswerable placeholder question
    is reported separately as a refusal check because it has no valid sources.

``--retrieval-only`` never imports the generator and never constructs an LLM
client, so it performs zero model API calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.retriever import BalancedRetriever, RetrieverError

DEFAULT_EVAL_SET = Path("data/eval_set.json")
DEFAULT_PARSED_DIR = Path("data/parsed")
DEFAULT_OUTPUT = Path("eval_results.txt")
DEFAULT_K = 5
DEFAULT_PER_DOCUMENT_K = 2

# Same shape as src.generator._CITATION, kept local so --retrieval-only does
# not need to import the generator (or any Gemini client) at all.
CITATION_RE = re.compile(r"\[([^\[\]\n]{1,140}?),\s*[Pp]age\s*(\d{1,4})\]")

logger = logging.getLogger("sebi_rag.eval")


# --------------------------------------------------------------------------- #
# Value objects
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EvalQuestion:
    """One benchmark item with normalised expected sources."""

    id: str
    type: str
    question: str
    expected_sources: tuple[tuple[str, int], ...]
    expected_answer: str = ""


@dataclass
class QueryResult:
    """Per-question scores plus the evidence used to compute them."""

    item: EvalQuestion
    retrieved: list[tuple[str, int]] = field(default_factory=list)
    citations: list[tuple[str, int]] = field(default_factory=list)
    recall_at_5: float | None = None
    mrr_at_5: float | None = None
    citation_precision: float | None = None
    refused: bool | None = None
    error: str = ""
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Eval-set loading / validation
# --------------------------------------------------------------------------- #


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _coerce_sources(raw: Any, *, qid: str) -> tuple[tuple[str, int], ...]:
    """Accept ``{source_doc, page_number}`` objects or ``[doc, page]`` pairs."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SystemExit(f"eval item {qid!r}: expected_sources must be a list")

    sources: list[tuple[str, int]] = []
    for entry in raw:
        if isinstance(entry, dict):
            doc = str(entry.get("source_doc", "")).strip()
            page_raw = entry.get("page_number")
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            doc = str(entry[0]).strip()
            page_raw = entry[1]
        else:
            raise SystemExit(
                f"eval item {qid!r}: each expected source must be an object "
                "or a [source_doc, page_number] pair"
            )
        if not doc:
            raise SystemExit(f"eval item {qid!r}: empty source_doc")
        try:
            page = int(page_raw)
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f"eval item {qid!r}: invalid page_number {page_raw!r}"
            ) from exc
        if page < 1:
            raise SystemExit(f"eval item {qid!r}: page_number must be >= 1")
        sources.append((doc, page))
    return tuple(sources)


def load_eval_set(path: Path) -> list[EvalQuestion]:
    """Load and normalise ``data/eval_set.json``."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read eval set {path}: {exc}") from exc
    except ValueError as exc:
        raise SystemExit(f"eval set {path} is not valid JSON: {exc}") from exc

    raw_items = payload.get("questions") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list) or not raw_items:
        raise SystemExit(f"eval set {path} must contain a non-empty 'questions' list")

    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            raise SystemExit(f"eval item #{index} must be an object")
        qid = str(raw.get("id") or f"q{index:02d}")
        if qid in seen_ids:
            raise SystemExit(f"duplicate eval item id {qid!r}")
        seen_ids.add(qid)
        question = str(raw.get("question", "")).strip()
        if not question:
            raise SystemExit(f"eval item {qid!r}: empty question")
        questions.append(
            EvalQuestion(
                id=qid,
                type=str(raw.get("type") or "unspecified"),
                question=question,
                expected_sources=_coerce_sources(raw.get("expected_sources"), qid=qid),
                expected_answer=str(raw.get("expected_answer") or "").strip(),
            )
        )
    return questions


def _parsed_page_index(parsed_dir: Path) -> dict[str, set[int]]:
    """Read only source names and page numbers from the cached parse JSON."""
    index: dict[str, set[int]] = {}
    if not parsed_dir.is_dir():
        return index
    for path in sorted(parsed_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        source = str(data.get("source_doc") or f"{path.stem}.pdf")
        pages = {
            int(page["page_number"])
            for page in data.get("pages", [])
            if isinstance(page, dict) and str(page.get("page_number", "")).isdigit()
        }
        if pages:
            index[source] = pages
    return index


def validate_expected_sources(
    questions: Iterable[EvalQuestion], parsed_dir: Path
) -> list[str]:
    """Check every expected page actually exists in ``data/parsed``."""
    page_index = _parsed_page_index(parsed_dir)
    if not page_index:
        logger.warning("no cached parse JSON found in %s; skipping validation", parsed_dir)
        return []

    problems: list[str] = []
    for item in questions:
        for doc, page in item.expected_sources:
            pages = page_index.get(doc)
            if pages is None:
                problems.append(f"{item.id}: source_doc {doc!r} not found in {parsed_dir}")
            elif page not in pages:
                problems.append(
                    f"{item.id}: page {page} not present for {doc!r} "
                    f"(available: {sorted(pages)})"
                )
    return problems


def _build_aliases(questions: Sequence[EvalQuestion]) -> dict[str, str]:
    """Map full names and stems to the canonical ``source_doc`` spelling."""
    aliases: dict[str, str] = {}
    for item in questions:
        for doc, _page in item.expected_sources:
            aliases.setdefault(doc.lower(), doc)
            aliases.setdefault(Path(doc).stem.lower(), doc)
    return aliases


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def recall_at_5(
    retrieved: Sequence[tuple[str, int]], expected: Sequence[tuple[str, int]]
) -> float | None:
    """Fraction of expected pages found in the first five retrieved pages."""
    if not expected:
        return None
    top_five = set(retrieved[:5])
    hits = sum(1 for source in expected if source in top_five)
    return hits / len(expected)


def mrr_at_5(
    retrieved: Sequence[tuple[str, int]], expected: Sequence[tuple[str, int]]
) -> float | None:
    """Reciprocal rank of the first expected page within the top five."""
    if not expected:
        return None
    expected_set = set(expected)
    for rank, source in enumerate(retrieved[:5], start=1):
        if source in expected_set:
            return 1.0 / rank
    return 0.0


def parse_citations(text: str, aliases: dict[str, str]) -> list[tuple[str, int]]:
    """Extract distinct ``[Doc Name, Page N]`` tags from a generated answer."""
    citations: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for match in CITATION_RE.finditer(text or ""):
        raw_doc = " ".join(match.group(1).split())
        try:
            page = int(match.group(2))
        except ValueError:
            continue
        if page < 1:
            continue
        canonical = (
            aliases.get(raw_doc.lower())
            or aliases.get(Path(raw_doc).stem.lower())
            or raw_doc
        )
        key = (canonical, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(key)
    return citations


def citation_precision(
    citations: Sequence[tuple[str, int]],
    expected: Sequence[tuple[str, int]],
) -> float | None:
    """Fraction of distinct generated citations that match expected sources."""
    if not expected:
        return None
    if not citations:
        return 0.0
    expected_set = set(expected)
    correct = sum(1 for citation in citations if citation in expected_set)
    return correct / len(citations)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def _format_sources(sources: Sequence[tuple[str, int]]) -> str:
    return "; ".join(f"{doc} p{page}" for doc, page in sources) or "(none)"


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def three_doc_balance_rate(
    results: Sequence[QueryResult], questions: Sequence[EvalQuestion]
) -> float | None:
    """% of cross-doc comparison queries that retrieve at least 1 chunk from all 3 filings.

    For each cross-document question, check that the retrieved top-5 set contains
    at least one passage from every expected source document (by source_doc only).
    """
    cross_qs = [q for q in questions if q.type == "cross_document"]
    if not cross_qs:
        return None

    cross_results = [r for r, q in zip(results, questions) if q.type == "cross_document"]
    if not cross_results:
        return None

    valid = 0
    for record, question in zip(cross_results, cross_qs):
        retrieved_docs = {doc for doc, _ in record.retrieved[:5]}
        expected_docs = {doc for doc, _ in question.expected_sources}
        if not expected_docs:
            continue
        # Check that at least 1 chunk from each expected doc is in top-5
        if expected_docs.issubset(retrieved_docs):
            valid += 1
    return valid / len(cross_results) if cross_results else None


def evaluate(
    questions: Sequence[EvalQuestion],
    *,
    retriever: BalancedRetriever,
    retrieval_only: bool,
    model: str | None = None,
) -> list[QueryResult]:
    """Run every question through retrieval and (unless disabled) synthesis."""
    aliases = _build_aliases(questions)

    generator = None
    if not retrieval_only:
        # Imported lazily so --retrieval-only is guaranteed to make zero LLM
        # API calls and needs no API key.
        from dataclasses import replace

        from src.generator import GenerationConfig, Generator

        config = GenerationConfig.from_env()
        if model:
            config = replace(config, model=model)
        generator = Generator(retriever=retriever, config=config)

    results: list[QueryResult] = []
    for index, item in enumerate(questions, start=1):
        record = QueryResult(item=item)
        logger.info("[%d/%d] %s", index, len(questions), item.id)

        if generator is None:
            try:
                result = retriever.retrieve(item.question)
            except RetrieverError as exc:
                record.error = f"RetrieverError: {exc}"
                results.append(record)
                logger.error("%s: retrieval failed: %s", item.id, exc)
                continue
            record.retrieved = [
                (passage.source_doc, passage.page_number) for passage in result.passages
            ]
            record.recall_at_5 = recall_at_5(
                record.retrieved, item.expected_sources
            )
            record.mrr_at_5 = mrr_at_5(record.retrieved, item.expected_sources)
            results.append(record)
            continue

        try:
            answer = generator.answer(item.question)
        except Exception as exc:  # keep going; report the failure per question
            record.error = f"{type(exc).__name__}: {exc}"
            logger.error("%s: generation failed: %s", item.id, exc)
            # Retrieval is local and still worth scoring when synthesis fails.
            try:
                result = retriever.retrieve(item.question)
            except Exception:
                result = None
            if result is not None:
                record.retrieved = [
                    (passage.source_doc, passage.page_number)
                    for passage in result.passages
                ]
                record.recall_at_5 = recall_at_5(
                    record.retrieved, item.expected_sources
                )
                record.mrr_at_5 = mrr_at_5(
                    record.retrieved, item.expected_sources
                )
            results.append(record)
            continue

        record.retrieved = [
            (passage.source_doc, passage.page_number) for passage in answer.passages
        ]
        record.refused = answer.refused
        record.warnings = list(answer.warnings)
        record.recall_at_5 = recall_at_5(record.retrieved, item.expected_sources)
        record.mrr_at_5 = mrr_at_5(record.retrieved, item.expected_sources)
        record.citations = parse_citations(answer.answer, aliases)
        record.citation_precision = citation_precision(
            record.citations, item.expected_sources
        )
        results.append(record)

    return results


def _summarise(
    results: Sequence[QueryResult],
    *,
    retrieval_only: bool,
    model: str | None,
    eval_set: Path,
    questions: Sequence[EvalQuestion],
) -> tuple[str, dict[str, float | None]]:
    answerable = [r for r in results if r.item.expected_sources]
    unanswerable = [r for r in results if not r.item.expected_sources]

    recall_values = [r.recall_at_5 for r in answerable if r.recall_at_5 is not None]
    mrr_values = [r.mrr_at_5 for r in answerable if r.mrr_at_5 is not None]
    precision_values = [
        r.citation_precision for r in answerable if r.citation_precision is not None
    ]

    recall = _mean(recall_values)
    mrr = _mean(mrr_values)
    precision = _mean(precision_values)

    balance_rate = three_doc_balance_rate(results, questions)

    lines: list[str] = []
    lines.append("SEBI RAG Evaluation")
    lines.append("=" * 72)
    lines.append(f"Eval set: {eval_set} ({len(results)} questions)")
    lines.append(
        "Mode: retrieval-only (zero LLM API calls)"
        if retrieval_only
        else f"Mode: full pipeline (model={model or 'from environment'})"
    )
    lines.append(f"Answerable questions: {len(answerable)}")
    lines.append(f"Unanswerable questions: {len(unanswerable)}")
    lines.append("")
    lines.append("Per-question results")
    lines.append("-" * 72)

    for record in results:
        item = record.item
        lines.append(f"{item.id} [{item.type}]")
        lines.append(f"  Q: {item.question}")
        lines.append(f"  Expected: {_format_sources(item.expected_sources)}")
        lines.append(f"  Retrieved@5: {_format_sources(record.retrieved[:5])}")
        if record.recall_at_5 is not None:
            lines.append(
                f"  Recall@5={_format_metric(record.recall_at_5)}"
                f"  MRR@5={_format_metric(record.mrr_at_5)}"
            )
        else:
            lines.append("  Recall@5=n/a  MRR@5=n/a (unanswerable)")
        if not retrieval_only:
            if record.citation_precision is not None:
                lines.append(
                    "  CitationPrecision="
                    f"{_format_metric(record.citation_precision)}"
                    f"  citations={_format_sources(record.citations)}"
                )
            else:
                refusal = (
                    "yes"
                    if record.refused
                    else "no" if record.refused is not None else "n/a"
                )
                lines.append(
                    f"  CitationPrecision=n/a (unanswerable)  refused={refusal}"
                    f"  citations={_format_sources(record.citations)}"
                )
            if record.warnings:
                lines.append(f"  Warnings: {'; '.join(record.warnings)}")
        if record.error:
            lines.append(f"  ERROR: {record.error}")
        lines.append("")

    errors = sum(1 for record in results if record.error)
    lines.append("Summary")
    lines.append("-" * 72)
    lines.append(
        "Averaged over answerable questions only"
        if answerable
        else "No answerable questions in eval set"
    )
    lines.append(f"Recall@5: {_format_metric(recall)}")
    lines.append(f"MRR@5: {_format_metric(mrr)}")
    lines.append(f"3-Doc Balance Rate: {_format_metric(balance_rate)}")
    if retrieval_only:
        lines.append("Citation Precision: n/a (retrieval-only mode)")
    else:
        lines.append(f"Citation Precision: {_format_metric(precision)}")
    if unanswerable and not retrieval_only:
        refused_count = sum(1 for r in unanswerable if r.refused)
        lines.append(
            f"Unanswerable refusal checks: {refused_count}/{len(unanswerable)}"
        )
    if errors:
        lines.append(f"Errors: {errors}/{len(results)} questions")

    return "\n".join(lines) + "\n", {
        "recall_at_5": recall,
        "mrr_at_5": mrr,
        "citation_precision": precision,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.py",
        description=(
            "Score retrieval and citation quality against data/eval_set.json "
            "using the existing BalancedRetriever and Generator."
        ),
    )
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=DEFAULT_EVAL_SET,
        metavar="PATH",
        help=f"benchmark JSON (default: {DEFAULT_EVAL_SET})",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=DEFAULT_PARSED_DIR,
        metavar="DIR",
        help=f"cached parse output used to validate page numbers (default: {DEFAULT_PARSED_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="PATH",
        help=f"summary file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="score retrieval only; never import or call the LLM",
    )
    parser.add_argument(
        "--k",
        type=_positive_int,
        default=DEFAULT_K,
        metavar="N",
        help=f"passages to retrieve (default: {DEFAULT_K})",
    )
    parser.add_argument(
        "--per-document-k",
        dest="per_document_k",
        type=_positive_int,
        default=DEFAULT_PER_DOCUMENT_K,
        metavar="N",
        help=f"per-document passage cap (default: {DEFAULT_PER_DOCUMENT_K})",
    )
    parser.add_argument(
        "--chart-k",
        dest="chart_k",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help="chart passages to allow (default: 0, text/table-only evaluation)",
    )
    parser.add_argument(
        "--model",
        metavar="NAME",
        help="override the synthesis model for a full-pipeline run",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug logging"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    questions = load_eval_set(args.eval_set)
    problems = validate_expected_sources(questions, args.parsed_dir)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    retriever = BalancedRetriever(
        k=args.k,
        per_document_k=args.per_document_k,
        chart_k=args.chart_k,
        include_charts=args.chart_k > 0,
    )

    try:
        results = evaluate(
            questions,
            retriever=retriever,
            retrieval_only=args.retrieval_only,
            model=args.model,
        )
    except RetrieverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary, metrics = _summarise(
        results,
        retrieval_only=args.retrieval_only,
        model=args.model,
        eval_set=args.eval_set,
        questions=questions,
    )
    print(summary, end="")
    try:
        args.output.write_text(summary, encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write {args.output}: {exc}", file=sys.stderr)
        return 1

    failed = any(record.error for record in results)
    if failed:
        print(f"warning: some questions failed; see {args.output}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
