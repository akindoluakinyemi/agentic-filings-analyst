"""PDF -> page-tagged text blocks + tables.

Design choices worth defending:
- Tables are detected first and their regions are removed from the text,
  so numbers are never duplicated as broken prose.
- Headings are found from font size/weight relative to the document's body
  size, which gives every chunk a `section` for filtering and citations.
- Running headers/footers (company name, page numbers) repeat on most pages
  and pollute retrieval, so lines that repeat across pages are dropped.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from .models import DocMeta, ParsedDoc, Table, TextBlock
from .tables import normalise

FILENAME_RE = re.compile(r"^(?P<company>[a-z0-9-]+)_(?P<year>\d{4})$")
BOLD_FLAG = 1 << 4
HEADING_MAX_WORDS = 12
PARSER_VERSION = 2  # bump when parsing changes, so `ingest` re-processes old documents


def doc_meta_from_path(path: Path, page_count: int) -> DocMeta:
    """Files must be named {company}_{fiscal_year}.pdf, e.g. ryanair_2024.pdf."""
    match = FILENAME_RE.match(path.stem.lower())
    if not match:
        raise ValueError(
            f"{path.name}: rename to '<company>_<year>.pdf' (e.g. ryanair_2024.pdf)"
        )
    company, year = match["company"], int(match["year"])
    return DocMeta(
        doc_id=f"{company}_{year}",
        company=company,
        fiscal_year=year,
        source_file=path.name,
        page_count=page_count,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _norm(line: str) -> str:
    """Normalise a line so 'Page 12' and 'Page 13' count as the same footer."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _lines(block: dict) -> list[tuple[str, float, bool]]:
    """(text, max font size, is_bold) for each line in a text block."""
    out = []
    for line in block.get("lines", []):
        spans = [s for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = "".join(s["text"] for s in spans).strip()
        size = max(s["size"] for s in spans)
        bold = all(s["flags"] & BOLD_FLAG for s in spans)
        out.append((text, size, bold))
    return out


def _is_heading_line(text: str, size: float, bold: bool, body_size: float) -> bool:
    if len(text.split()) > HEADING_MAX_WORDS or text.rstrip().endswith((".", ",", ";")):
        return False
    if "www." in text.lower() or "http" in text.lower():
        return False
    # small tolerance: body size is rounded, real fonts are e.g. 9.96pt
    return size >= body_size * 1.2 or (bold and size >= body_size * 0.97)


def _join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line  # undo end-of-line hyphenation
        else:
            text = f"{text} {line}" if text else line
    return re.sub(r"\s+", " ", text).strip()


def _body_font_size(doc: pymupdf.Document) -> float:
    sizes: Counter[float] = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for text, size, _ in _lines(block):
                sizes[round(size, 1)] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _boilerplate_lines(doc: pymupdf.Document) -> set[str]:
    """Lines at the top/bottom of pages that repeat on >= half the pages."""
    if doc.page_count < 4:
        return set()
    seen: Counter[str] = Counter()
    for page in doc:
        page_lines = [
            _norm(t)
            for b in page.get_text("dict")["blocks"]
            for t, _, _ in _lines(b)
        ]
        edge = set(page_lines[:2] + page_lines[-2:])
        seen.update(edge)
    return {line for line, n in seen.items() if n >= doc.page_count / 2}


def _extract_cells(page: pymupdf.Page, tab, words: list | None = None) -> list[list[str | None]]:
    """Read each cell's text from its own bounding box.

    `Table.extract()` can scramble digits and punctuation ("13,444.0" ->
    "134440 , ."), which would silently corrupt every number downstream.
    Assigning the page's words to cells by position keeps characters in order.
    The page's words are read once and reused for every cell.
    """
    if words is None:
        words = page.get_text("words")
    out = []
    for row in tab.rows:
        cells = []
        for bbox in row.cells:
            if bbox is None:  # merged cell
                cells.append(None)
                continue
            x0, y0, x1, y1 = bbox
            inside = [
                w for w in words
                if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1
            ]
            inside.sort(key=lambda w: (round(w[3]), w[0]))  # line, then x
            cells.append(" ".join(w[4] for w in inside))
        out.append(cells)
    return out


def _detect_tables(args: tuple[str, list[int]]) -> list[tuple[int, tuple, list]]:
    """Worker: find tables on a batch of pages. Runs in a separate process."""
    path, page_indices = args
    doc = pymupdf.open(path)
    found = []
    for i in page_indices:
        page = doc[i]
        tabs = page.find_tables().tables
        if not tabs:
            continue
        words = page.get_text("words")
        for tab in tabs:
            found.append((i, tuple(tab.bbox), _extract_cells(page, tab, words)))
    doc.close()
    return found


def detect_tables(path: Path, page_count: int, workers: int | None = None) -> dict[int, list]:
    """Table detection is ~75% of parse time and independent per page, so it
    runs across processes. Returns {page_index: [(bbox, raw_rows), ...]}."""
    workers = workers or int(os.getenv("INGEST_WORKERS", "0")) or os.cpu_count() or 1
    workers = max(1, min(workers, page_count))
    batches = [(str(path), list(range(k, page_count, workers))) for k in range(workers)]
    if workers == 1:
        results = [_detect_tables(batches[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_detect_tables, batches))
    by_page: dict[int, list] = {}
    for batch in results:
        for i, bbox, rows in batch:
            by_page.setdefault(i, []).append((bbox, rows))
    return by_page


def parse_pdf(path: str | Path) -> ParsedDoc:
    path = Path(path)
    doc = pymupdf.open(path)
    parsed = ParsedDoc(meta=doc_meta_from_path(path, doc.page_count))
    doc_id = parsed.meta.doc_id

    page_tables = detect_tables(path, doc.page_count)
    body_size = _body_font_size(doc)
    boilerplate = _boilerplate_lines(doc)
    section: str | None = None

    for page_index, page in enumerate(doc):
        page_no = page_index + 1

        # 1. Tables first, so their area can be excluded from body text.
        table_rects: list[pymupdf.Rect] = []
        found = []
        for bbox, raw_rows in page_tables.get(page_index, []):
            clean = normalise(raw_rows)
            if clean:
                table_rects.append(pymupdf.Rect(bbox))
                found.append((pymupdf.Rect(bbox), clean))

        # 2. Body text and headings, in reading order.
        short_lines_above: list[tuple[float, str]] = []  # (y-bottom, text) for table titles
        blocks = sorted(
            (b for b in page.get_text("dict")["blocks"] if b["type"] == 0),
            key=lambda b: (b["bbox"][1], b["bbox"][0]),
        )
        for block in blocks:
            rect = pymupdf.Rect(block["bbox"])
            if any(rect.intersects(t) for t in table_rects):
                continue
            lines = [l for l in _lines(block) if _norm(l[0]) not in boilerplate]
            if not lines:
                continue

            # Headings often share a text block with the paragraph below them,
            # so peel heading-like lines off the top of the block.
            head: list[str] = []
            while lines and _is_heading_line(*lines[0], body_size):
                head.append(lines.pop(0)[0])
            heading = _join_lines(head)
            if head and len(heading.split()) <= HEADING_MAX_WORDS:
                section = heading
                short_lines_above.append((rect.y0, heading))
            elif head:  # too long to be a heading after all
                lines = [(t, body_size, False) for t in head] + lines
            if not lines:
                continue

            text = _join_lines([t for t, _, _ in lines])
            if len(text.split()) <= HEADING_MAX_WORDS:
                short_lines_above.append((rect.y1, text))
            parsed.blocks.append(TextBlock(page=page_no, text=text, section=section))

        # 3. Title each table with the nearest short line above it.
        for n, (rect, clean) in enumerate(found, start=1):
            above = [(y, t) for y, t in short_lines_above if y <= rect.y0 + 1]
            title = max(above)[1] if above else section
            parsed.tables.append(
                Table(
                    table_id=f"{doc_id}_p{page_no}_t{n}",
                    page=page_no,
                    title=title,
                    header=clean.header,
                    rows=clean.rows,
                    caption=clean.caption,
                    periods=clean.periods,
                    units=clean.units,
                    table_level_period=clean.table_level_period,
                )
            )

    doc.close()
    return parsed
