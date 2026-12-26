"""Plain data records passed between parse -> chunk -> load."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class DocMeta:
    doc_id: str
    company: str
    fiscal_year: int
    source_file: str
    page_count: int
    sha256: str


@dataclass
class TextBlock:
    """One paragraph-ish block of body text on a page."""

    page: int  # 1-based, matches the page number a reader sees in a PDF viewer
    text: str
    section: str | None = None


@dataclass
class Table:
    table_id: str
    page: int
    title: str | None
    header: list[str]                 # one label per column
    rows: list[list[str]]
    caption: str | None = None        # e.g. "Fiscal Year ended March 31,"
    periods: list[int | None] = field(default_factory=list)  # fiscal year per column
    units: list[str | None] = field(default_factory=list)    # unit per column, e.g. "€M"
    table_level_period: bool = False  # periods came from one table-wide year


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    fiscal_year: int
    page_start: int
    page_end: int
    section: str | None
    content: str
    token_count: int


@dataclass
class ParsedDoc:
    meta: DocMeta
    blocks: list[TextBlock] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)


def to_dict(obj) -> dict:
    return asdict(obj)
