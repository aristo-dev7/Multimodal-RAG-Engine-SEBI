"""Phase 4 - command line interface for the multimodal SEBI RAG engine.

The pipeline has three stages, each exposed as a subcommand:

``ingest``  parse every PDF in ``data/raw`` (cached to ``data/parsed``) and
            extract chart figures with PyMuPDF.
``index``   embed the parsed corpus into local Qdrant + the local docstore.
``stats``   report how many vectors the collection currently holds.
``ask``     run balanced retrieval and cited synthesis over the index.

Design notes:
* Heavy collaborators (LlamaParse, torch/CLIP, sentence-transformers) are
  imported *inside* the command functions, so ``--help`` and ``--version``
  stay fast and work in a bare environment.
* Machine-readable output (``--json``) always goes to stdout; logs and
  warnings go to stderr, so the CLI can be piped into ``jq``.
* Every expected pipeline failure is mapped to a single stderr line and a
  non-zero exit status instead of a traceback.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from typing import Any, Sequence

VERSION = "0.4.0"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"

logger = logging.getLogger("sebi_rag")


# --------------------------------------------------------------------------- #
# Argument parsing helpers
# --------------------------------------------------------------------------- #


def _positive_int(raw: str) -> int:
    """``argparse`` type for integers that must be >= 1."""
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(raw: str) -> int:
    """``argparse`` type for integers that must be >= 0."""
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    """Add the optional ingestion path overrides shared by ingest/index."""
    parser.add_argument(
        "--raw",
        dest="raw_dir",
        metavar="DIR",
        help="directory holding the source PDFs (default: data/raw)",
    )
    parser.add_argument(
        "--parsed",
        dest="parsed_dir",
        metavar="DIR",
        help="directory for cached parse output (default: data/parsed)",
    )
    parser.add_argument(
        "--figures",
        dest="figures_dir",
        metavar="DIR",
        help="directory for extracted chart images (default: data/figures)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser and all subcommands."""
    parser = argparse.ArgumentParser(
        prog="sebi-rag",
        description=(
            "Multimodal retrieval-augmented generation over SEBI filings: "
            "parse PDFs, build a local hybrid index, and ask cited questions."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {VERSION}"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug logging"
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="only log warnings and errors",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    ingest = subparsers.add_parser(
        "ingest",
        help="parse PDFs and extract chart figures (cached on disk)",
        description="Parse every PDF in the raw directory and extract figures.",
    )
    _add_path_args(ingest)
    ingest.add_argument(
        "--json", action="store_true", help="print a JSON summary"
    )
    ingest.set_defaults(handler=cmd_ingest)

    index = subparsers.add_parser(
        "index",
        help="embed the parsed corpus into local Qdrant",
        description="Parse (if needed) and embed the corpus into local Qdrant.",
    )
    _add_path_args(index)
    index.add_argument(
        "--reset",
        action="store_true",
        help="drop and rebuild the collection before indexing",
    )
    index.add_argument(
        "--json", action="store_true", help="print the index stats as JSON"
    )
    index.set_defaults(handler=cmd_index)

    stats = subparsers.add_parser(
        "stats",
        help="show stored vector counts",
        description="Report point and vector counts for the local collection.",
    )
    stats.add_argument(
        "--json", action="store_true", help="print the counts as JSON"
    )
    stats.set_defaults(handler=cmd_stats)

    ask = subparsers.add_parser(
        "ask",
        help="ask a cited question over the indexed filings",
        description=(
            "Retrieve a balanced cross-document context and synthesize an "
            "answer with [Document, Page N] citations."
        ),
    )
    ask.add_argument("question", help="natural-language question")
    ask.add_argument(
        "--k",
        type=_positive_int,
        default=None,
        help="total passages to retrieve (default: 6)",
    )
    ask.add_argument(
        "--per-document-k",
        dest="per_document_k",
        type=_positive_int,
        default=None,
        metavar="N",
        help="cap on passages taken from a single filing (default: 2)",
    )
    ask.add_argument(
        "--chart-k",
        dest="chart_k",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help="maximum chart passages added when text leaves slots free",
    )
    ask.add_argument(
        "--no-charts",
        dest="no_charts",
        action="store_true",
        help="disable CLIP chart retrieval and answer from text/tables only",
    )
    ask.add_argument(
        "--model",
        metavar="NAME",
        help="override the synthesis model (default: from the environment)",
    )
    ask.add_argument(
        "--sources", action="store_true", help="append the validated source list"
    )
    ask.add_argument(
        "--json",
        action="store_true",
        help="print the full answer object as JSON",
    )
    ask.set_defaults(handler=cmd_ask)

    return parser


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _fail(message: str, exc: BaseException | None = None) -> int:
    """Log ``exc`` at debug level and report ``message`` on stderr."""
    if exc is not None:
        logger.debug("command failed", exc_info=exc)
    print(f"error: {message}", file=sys.stderr)
    return EXIT_ERROR


def _path_kwargs(args: argparse.Namespace) -> dict[str, str]:
    """Collect the ingestion path overrides the user actually supplied."""
    kwargs: dict[str, str] = {}
    for field in ("raw_dir", "parsed_dir", "figures_dir"):
        value = getattr(args, field, None)
        if value:
            kwargs[field] = str(value)
    return kwargs


def _configure_logging(*, verbose: bool, quiet: bool) -> None:
    """Configure root logging for one CLI invocation."""
    if verbose and quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    else:
        level = logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr, force=True)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_ingest(args: argparse.Namespace) -> int:
    """Parse the raw PDFs and summarise the resulting page corpus."""
    from src.ingest import IngestError, load_corpus

    try:
        corpus = load_corpus(**_path_kwargs(args))
    except IngestError as exc:
        return _fail(str(exc), exc)
    except OSError as exc:
        return _fail(f"cannot read the raw PDF directory: {exc}", exc)

    counts: dict[str, int] = {}
    for record in corpus:
        source = str(record.get("source_doc") or "unknown")
        counts[source] = counts.get(source, 0) + 1

    if args.json:
        _print_json({"pages": len(corpus), "documents": counts})
        return EXIT_OK

    print(f"parsed {len(corpus)} page(s) from {len(counts)} document(s)")
    for source, pages in sorted(counts.items()):
        print(f"  {source}: {pages} page(s)")
    return EXIT_OK


def cmd_index(args: argparse.Namespace) -> int:
    """Parse (if needed) and embed the corpus into the local index."""
    from src.indexer import IndexConfig, IndexerError, build_index
    from src.ingest import IngestError, load_corpus

    try:
        corpus = load_corpus(**_path_kwargs(args))
        stats = build_index(
            corpus, config=IndexConfig.from_env(), reset=bool(args.reset)
        )
    except (IngestError, IndexerError) as exc:
        return _fail(str(exc), exc)
    except OSError as exc:
        return _fail(f"index build failed: {exc}", exc)
    except Exception as exc:  # model download or Qdrant/backend failure
        return _fail(f"index build failed: {exc}", exc)

    if args.json:
        _print_json(stats.as_dict())
        return EXIT_OK

    print(
        f"indexed into {stats.collection!r} at {stats.qdrant_path}: {stats}"
    )
    return EXIT_OK


def cmd_stats(args: argparse.Namespace) -> int:
    """Report how many points and vectors the collection holds."""
    from src.indexer import IndexConfig, IndexerError, index_stats

    try:
        stats = index_stats(IndexConfig.from_env())
    except IndexerError as exc:
        return _fail(str(exc), exc)
    except Exception as exc:  # backend failure while opening Qdrant
        return _fail(f"cannot read the index: {exc}", exc)

    if args.json:
        _print_json(stats)
        return EXIT_OK

    if not stats:
        print("collection is empty")
        return EXIT_OK
    for name, value in stats.items():
        print(f"{name}: {value}")
    return EXIT_OK


def cmd_ask(args: argparse.Namespace) -> int:
    """Retrieve balanced evidence and synthesize a cited answer."""
    from src.generator import GenerationConfig, GenerationError, Generator
    from src.indexer import IndexerError
    from src.retriever import BalancedRetriever, RetrieverError

    try:
        config = GenerationConfig.from_env()
        if args.model:
            config = replace(config, model=args.model)

        retriever_kwargs: dict[str, Any] = {"include_charts": not args.no_charts}
        if args.k is not None:
            retriever_kwargs["k"] = args.k
        if args.per_document_k is not None:
            retriever_kwargs["per_document_k"] = args.per_document_k
        if args.chart_k is not None:
            retriever_kwargs["chart_k"] = args.chart_k

        retriever = BalancedRetriever(**retriever_kwargs)
        answer = Generator(retriever=retriever, config=config).answer(args.question)
    except (GenerationError, RetrieverError, IndexerError) as exc:
        return _fail(str(exc), exc)
    except OSError as exc:
        return _fail(f"pipeline I/O failure: {exc}", exc)

    if args.json:
        payload = answer.as_dict()
        payload["refused"] = answer.refused
        _print_json(payload)
        return EXIT_OK

    print(answer.answer)
    if args.sources and answer.citations:
        print()
        print("Sources:")
        for citation in answer.citations:
            print(f"- {citation.label}")
    for warning in answer.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _configure_logging(verbose=bool(args.verbose), quiet=bool(args.quiet))

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help(sys.stdout)
        return EXIT_USAGE

    try:
        return int(handler(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:  # e.g. piped into `head`
        return EXIT_OK
    except Exception as exc:  # defensive: never leak a traceback to users
        return _fail(f"unexpected failure: {exc}", exc)


if __name__ == "__main__":  # pragma: no cover - process entry point
    sys.exit(main())
