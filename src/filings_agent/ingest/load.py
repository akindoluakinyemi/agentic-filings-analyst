"""Write a parsed document into Postgres.

Each document is replaced in one transaction (delete, then insert), so a
failed run never leaves half a document behind, and re-running is safe.
Unchanged files (same sha256) are skipped.
"""

from __future__ import annotations

import json

import psycopg

from .models import Chunk, ParsedDoc
from .numbers import parse_cell
from .parse import PARSER_VERSION
from .tables import cell_period


def already_loaded(conn: psycopg.Connection, doc_id: str, sha256: str) -> bool:
    """Same file, parsed by the current parser version."""
    row = conn.execute(
        "SELECT sha256, parser_version FROM documents WHERE doc_id = %s", (doc_id,)
    ).fetchone()
    return row is not None and row[0] == sha256 and row[1] == PARSER_VERSION


def load_document(conn: psycopg.Connection, parsed: ParsedDoc, chunks: list[Chunk]) -> None:
    m = parsed.meta
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE doc_id = %s", (m.doc_id,))
        conn.execute(
            """INSERT INTO documents (doc_id, company, fiscal_year, source_file, page_count,
                                     sha256, parser_version)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (m.doc_id, m.company, m.fiscal_year, m.source_file, m.page_count, m.sha256,
             PARSER_VERSION),
        )

        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (chunk_id, doc_id, company, fiscal_year, page_start,
                                       page_end, section, content, token_count)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [
                    (c.chunk_id, c.doc_id, c.company, c.fiscal_year, c.page_start,
                     c.page_end, c.section, c.content, c.token_count)
                    for c in chunks
                ],
            )

            for t in parsed.tables:
                cur.execute(
                    """INSERT INTO doc_tables (table_id, doc_id, company, fiscal_year,
                                               page, title, caption, header, rows)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (t.table_id, m.doc_id, m.company, m.fiscal_year, t.page, t.title,
                     t.caption, json.dumps(t.header), json.dumps(t.rows)),
                )
                cells = []
                periods = t.periods or [None] * len(t.header)
                units = t.units or [None] * len(t.header)
                for row in t.rows:
                    if not row or not row[0]:
                        continue
                    for j in range(1, len(row)):
                        raw = row[j]
                        if not raw:
                            continue
                        value, cell_unit = parse_cell(raw)
                        cells.append(
                            (t.table_id, m.company, m.fiscal_year, t.page, row[0],
                             t.header[j] if j < len(t.header) else "",
                             cell_period(periods[j] if j < len(periods) else None,
                                         t.table_level_period, row[0]),
                             cell_unit or (units[j] if j < len(units) else None),
                             raw, value)
                        )
                cur.executemany(
                    """INSERT INTO table_cells (table_id, company, fiscal_year, page, row_label,
                                                col_label, period, unit, raw_value, value)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    cells,
                )


def refresh_stats(conn: psycopg.Connection) -> None:
    """Recompute keyword-search word statistics after documents change."""
    conn.execute("REFRESH MATERIALIZED VIEW lexeme_idf")
