"""Generate the synthetic evaluation PDFs from ``evaluation/datasets/source_documents.py``.

Usage (from the project root):

    python -m evaluation.generate_pdfs           # write any missing PDFs
    python -m evaluation.generate_pdfs --check   # verify committed PDFs are up to date
    python -m evaluation.generate_pdfs --force   # rewrite PDFs whose content changed
    python -m evaluation.generate_pdfs --dataset-version 1.1.0   # the held-out set

Generation is deterministic: fixed metadata, no random file identifier and
PyMuPDF's reproducible save mode, so the same source text always produces the
same bytes. Existing PDFs are never overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

import pymupdf

from evaluation.datasets.source_documents import SOURCE_DOCUMENTS, SourceDocument
from evaluation.datasets.source_documents_v1_1 import HELDOUT_SOURCE_DOCUMENTS


DOCUMENTS_DIR = Path(__file__).resolve().parent / "datasets" / "documents"
HELDOUT_DOCUMENTS_DIR = Path(__file__).resolve().parent / "datasets" / "heldout_v1_1" / "documents"
# Dataset version -> (source documents, default PDF directory).
DOCUMENT_SETS: dict[str, tuple[tuple[SourceDocument, ...], Path]] = {
    "1.0.0": (SOURCE_DOCUMENTS, DOCUMENTS_DIR),
    "1.1.0": (HELDOUT_SOURCE_DOCUMENTS, HELDOUT_DOCUMENTS_DIR),
}

PAGE_WIDTH, PAGE_HEIGHT = pymupdf.paper_size("a4")
MARGIN = 56
BODY_FONT, BODY_SIZE = "helv", 10.5
HEADING_FONT, HEADING_SIZE = "hebo", 12.5
BLOCK_GAP = 7

FIXED_METADATA = {
    "title": "",
    "author": "RAG Document Q&A evaluation set (synthetic)",
    "subject": "Synthetic evaluation document; all content is fictional",
    "keywords": "evaluation, synthetic",
    "creator": "evaluation/generate_pdfs.py",
    "producer": "PyMuPDF",
    "creationDate": "D:20260101000000Z",
    "modDate": "D:20260101000000Z",
}


class PDFLayoutError(RuntimeError):
    """Raised when source text does not fit on its page."""


def _write_page(page: pymupdf.Page, blocks: Sequence[str]) -> None:
    top = MARGIN
    bottom = PAGE_HEIGHT - MARGIN
    for block in blocks:
        is_heading = block.startswith("# ")
        text = block[2:] if is_heading else block
        rect = pymupdf.Rect(MARGIN, top, PAGE_WIDTH - MARGIN, bottom)
        unused_height = page.insert_textbox(
            rect,
            text,
            fontname=HEADING_FONT if is_heading else BODY_FONT,
            fontsize=HEADING_SIZE if is_heading else BODY_SIZE,
        )
        if unused_height < 0:
            raise PDFLayoutError(f"Text does not fit on page {page.number + 1}: {text[:40]!r}")
        top = bottom - unused_height + BLOCK_GAP


def render_pdf(source: SourceDocument) -> bytes:
    """Render one source document to PDF bytes, one source page per PDF page."""

    document = pymupdf.open()
    try:
        for blocks in source.pages:
            page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            _write_page(page, blocks)
        document.set_metadata({**FIXED_METADATA, "title": source.title})
        return document.tobytes(garbage=4, deflate=True, no_new_id=True, reproducible=True)
    finally:
        document.close()


def generate_pdfs(
    output_dir: Path = DOCUMENTS_DIR,
    *,
    force: bool = False,
    sources: Sequence[SourceDocument] = SOURCE_DOCUMENTS,
) -> dict[str, str]:
    """Write each PDF that is missing; rewrite changed PDFs only with ``force``.

    Returns a mapping of filename to "created", "unchanged", "updated" or
    "stale" (content differs but ``force`` was not given; file left untouched).
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, str] = {}
    for source in sources:
        content = render_pdf(source)
        path = output_dir / source.filename
        if not path.exists():
            path.write_bytes(content)
            statuses[source.filename] = "created"
        elif path.read_bytes() == content:
            statuses[source.filename] = "unchanged"
        elif force:
            path.write_bytes(content)
            statuses[source.filename] = "updated"
        else:
            statuses[source.filename] = "stale"
    return statuses


def check_pdfs(
    output_dir: Path = DOCUMENTS_DIR,
    sources: Sequence[SourceDocument] = SOURCE_DOCUMENTS,
) -> dict[str, str]:
    """Compare committed PDFs with freshly rendered ones without writing anything."""

    statuses: dict[str, str] = {}
    for source in sources:
        path = output_dir / source.filename
        if not path.exists():
            statuses[source.filename] = "missing"
        elif path.read_bytes() == render_pdf(source):
            statuses[source.filename] = "up-to-date"
        else:
            statuses[source.filename] = "stale"
    return statuses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-version", choices=sorted(DOCUMENT_SETS), default="1.0.0")
    parser.add_argument("--output-dir", type=Path, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="verify only; write nothing")
    group.add_argument("--force", action="store_true", help="rewrite PDFs whose content changed")
    args = parser.parse_args(argv)
    sources, default_dir = DOCUMENT_SETS[args.dataset_version]
    output_dir = args.output_dir or default_dir

    if args.check:
        statuses = check_pdfs(output_dir, sources=sources)
        ok = all(status == "up-to-date" for status in statuses.values())
    else:
        statuses = generate_pdfs(output_dir, force=args.force, sources=sources)
        ok = "stale" not in statuses.values()

    for filename, status in statuses.items():
        print(f"{status:>10}  {filename}")
    if not ok:
        print("Some PDFs are missing or out of date; run with --force to regenerate.", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
