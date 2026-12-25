"""Text blocks + tables -> retrieval chunks.

- Chunks never cross a section boundary, so a chunk about "Principal risks"
  doesn't bleed into "Financial review".
- Consecutive chunks overlap by a few sentences so an answer split across a
  boundary is still retrievable.
- Each table also becomes a Markdown chunk, so a question like "what does the
  income statement show" can find it by search; exact numbers come from SQL.
"""

from __future__ import annotations

import math
import re

from ..config import settings
from .models import Chunk, DocMeta, Table, TextBlock

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")


def count_tokens(text: str) -> int:
    """Cheap, deterministic estimate (~1.33 tokens per English word).

    Good enough for sizing chunks; swap in the embedding model's tokenizer if
    chunk sizes ever need to be exact.
    """
    return math.ceil(len(text.split()) * 1.33)


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Break an oversized paragraph at sentence ends (words as a last resort)."""
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(text):
        candidate = f"{current} {sentence}".strip()
        if current and count_tokens(candidate) > max_tokens:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)

    out = []
    for piece in pieces:
        words = piece.split()
        step = max(1, int(max_tokens / 1.33))
        out.extend(" ".join(words[i : i + step]) for i in range(0, len(words), step))
    return out


def chunk_blocks(
    meta: DocMeta,
    blocks: list[TextBlock],
    max_tokens: int = settings.chunk_max_tokens,
    overlap_tokens: int = settings.chunk_overlap_tokens,
) -> list[Chunk]:
    # Pre-split anything bigger than one chunk.
    units: list[TextBlock] = []
    for b in blocks:
        if count_tokens(b.text) > max_tokens:
            units += [TextBlock(b.page, t, b.section) for t in _split_long(b.text, max_tokens)]
        else:
            units.append(b)

    chunks: list[Chunk] = []
    window: list[TextBlock] = []

    def emit() -> None:
        content = "\n\n".join(u.text for u in window)
        page = window[0].page
        n = sum(1 for c in chunks if c.page_start == page) + 1
        chunks.append(
            Chunk(
                chunk_id=f"{meta.doc_id}_p{page}_c{n}",
                doc_id=meta.doc_id,
                company=meta.company,
                fiscal_year=meta.fiscal_year,
                page_start=page,
                page_end=window[-1].page,
                section=window[0].section,
                content=content,
                token_count=count_tokens(content),
            )
        )

    for unit in units:
        new_section = window and unit.section != window[-1].section
        too_big = window and count_tokens(
            "\n\n".join(u.text for u in window + [unit])
        ) > max_tokens

        if new_section:
            emit()
            window = []
        elif too_big:
            emit()
            # Carry the tail of the previous chunk forward as overlap.
            carry: list[TextBlock] = []
            for prev in reversed(window):
                if count_tokens(" ".join(u.text for u in [prev] + carry)) > overlap_tokens:
                    break
                carry.insert(0, prev)
            if count_tokens(" ".join(u.text for u in carry + [unit])) > max_tokens:
                carry = []
            window = carry
        window.append(unit)

    if window:
        emit()
    return chunks


def table_to_markdown(table: Table) -> str:
    width = max(len(table.header), *(len(r) for r in table.rows))
    pad = lambda r: r + [""] * (width - len(r))
    lines = [
        "| " + " | ".join(pad(table.header)) + " |",
        "|" + "---|" * width,
        *("| " + " | ".join(pad(r)) + " |" for r in table.rows),
    ]
    title = f"Table: {table.title}\n" if table.title else ""
    caption = f"{table.caption}\n" if table.caption else ""
    return title + caption + "\n".join(lines)


def chunk_tables(meta: DocMeta, tables: list[Table]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{t.table_id}_md",
            doc_id=meta.doc_id,
            company=meta.company,
            fiscal_year=meta.fiscal_year,
            page_start=t.page,
            page_end=t.page,
            section=t.title,
            content=(md := table_to_markdown(t)),
            token_count=count_tokens(md),
        )
        for t in tables
    ]
