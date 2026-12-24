"""
PDF parsing with Docling, one Markdown string per page.

Docling runs a layout model and a table-structure model (locally, on CPU), so page
headers and footers are dropped, section titles become Markdown headings and tables
become Markdown tables instead of a stream of numbers. Parsing takes a few seconds per
page, so each parsed document is cached as JSON in ``data/parsed/``.
"""

import re
from functools import lru_cache
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument

CACHE_DIR_NAME = "parsed"


def extract_pages(path: Path) -> list[str]:
    """Return the cleaned Markdown of each page; index 0 is page 1."""
    doc = parse(path)
    return [clean_text(doc.export_to_markdown(page_no=n)) for n in range(1, len(doc.pages) + 1)]


def parse(path: Path) -> DoclingDocument:
    """Parse a PDF with Docling, reusing the cached result while the PDF is unchanged."""
    cache = path.parent / CACHE_DIR_NAME / f"{path.stem}.json"
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return DoclingDocument.load_from_json(cache)
    doc = converter().convert(path).document
    cache.parent.mkdir(exist_ok=True)
    doc.save_as_json(cache)
    return doc


@lru_cache
def converter() -> DocumentConverter:
    # Reports have a text layer, so OCR is off. FAST table mode is ~2x quicker than
    # ACCURATE with the same result on the financial tables we checked.
    options = PdfPipelineOptions(
        do_ocr=False, do_table_structure=True, accelerator_options=AcceleratorOptions(device="cpu")
    )
    options.table_structure_options.mode = TableFormerMode.FAST
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def clean_text(text: str) -> str:
    """
    Tidy Docling's Markdown for chunking and embedding, without dropping any content.

    Steps, in order:

    1. Remove ``<!-- image -->`` placeholders. Docling marks charts and photos this way;
       with OCR and image descriptions off they carry no text.
    2. Shorten table separator rows (``|-----------|`` → ``|---|``). Docling pads them to
       the column width; the short form is still valid Markdown. Table cells are untouched.
    3. Collapse runs of spaces, tabs and non-breaking spaces (column padding) to one space.
    4. Strip spaces around line breaks.
    5. Collapse three or more line breaks to one blank line, then trim the ends.

    The padding removed in steps 2–3 would otherwise use up the chunk size and add noise
    to the embeddings.
    """
    text = text.replace("<!-- image -->", "")
    text = re.sub(r"-{3,}", "---", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
