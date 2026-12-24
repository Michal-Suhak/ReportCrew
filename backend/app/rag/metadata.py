"""
Report metadata and the context header built from it.

The metadata is read from the file name: reports are named ``<company>_<year>_<kind>.pdf``,
e.g. ``kghm_2024_financial_statements.pdf``.

A chunk cut out of a long table or a list of numbers says nothing about which company or
statement it belongs to. The context header (report title and section) puts that back for
the embedding and for the answering model.
"""

from dataclasses import dataclass
from pathlib import Path

COMPANY_NAMES = {
    "cdprojekt": "CD PROJEKT",
    "kghm": "KGHM Polska Miedź",
    "pkobp": "PKO Bank Polski",
}


@dataclass(frozen=True)
class ReportMeta:
    company: str
    year: int
    kind: str

    @property
    def title(self) -> str:
        return f"{self.company} {self.kind} {self.year}"


def parse_filename(filename: str) -> ReportMeta:
    """Return the company, year and report kind encoded in a report file name."""
    slug, year, *kind = Path(filename).stem.split("_")
    if not year.isdigit() or not kind:
        raise ValueError(f"Expected <company>_<year>_<kind>.pdf, got {filename}")
    return ReportMeta(COMPANY_NAMES.get(slug, slug), int(year), " ".join(kind))


def context_header(title: str, section: str) -> str:
    """Return the lines that tell a chunk's report and section: ``title`` and ``Section: …``."""
    lines = [title] if title else []
    if section:
        lines.append(f"Section: {section}")
    return "\n".join(lines)


def with_context(title: str, section: str, text: str) -> str:
    """
    Prefix a chunk with its context header.

    Used for the text that is embedded and for the sources in the prompt; the database and
    the UI keep the plain chunk.
    """
    header = context_header(title, section)
    return f"{header}\n\n{text}" if header else text
