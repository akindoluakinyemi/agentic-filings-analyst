"""Ingestion CLI.

    python -m filings_agent.ingest data/raw              # parse + chunk -> data/processed
    python -m filings_agent.ingest data/raw --load       # ...and load into Postgres
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from ..config import settings
from .chunk import chunk_blocks, chunk_tables
from .models import to_dict
from .parse import doc_meta_from_path, parse_pdf

log = logging.getLogger("ingest")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("raw_dir", type=Path, help="folder of <company>_<year>.pdf files")
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--load", action="store_true", help="also write to Postgres")
    ap.add_argument("--force", action="store_true", help="reload even if unchanged")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    pdfs = sorted(args.raw_dir.glob("*.pdf"))
    if not pdfs:
        log.error("no PDFs in %s", args.raw_dir)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    conn = None
    if args.load:
        import psycopg

        conn = psycopg.connect(settings.database_url, autocommit=True)
        from .load import already_loaded, load_document, refresh_stats

    failures = loaded = 0
    for pdf in pdfs:
        start = time.perf_counter()
        try:
            # Cheap check first: hash + page count, before the expensive parse.
            import pymupdf

            with pymupdf.open(pdf) as d:
                quick = doc_meta_from_path(pdf, d.page_count)
            if conn and not args.force and already_loaded(conn, quick.doc_id, quick.sha256):
                log.info("%s unchanged, skipping", quick.doc_id)
                continue

            parsed = parse_pdf(pdf)
            meta = parsed.meta

            chunks = chunk_blocks(meta, parsed.blocks) + chunk_tables(meta, parsed.tables)
            out = args.out / meta.doc_id
            out.mkdir(exist_ok=True)
            (out / "meta.json").write_text(json.dumps(to_dict(meta), indent=2))
            with (out / "chunks.jsonl").open("w") as f:
                f.writelines(json.dumps(to_dict(c)) + "\n" for c in chunks)
            with (out / "tables.jsonl").open("w") as f:
                f.writelines(json.dumps(to_dict(t)) + "\n" for t in parsed.tables)

            if conn:
                load_document(conn, parsed, chunks)
                loaded += 1

            log.info(
                "%s: %d pages, %d chunks, %d tables in %.1fs",
                meta.doc_id, meta.page_count, len(chunks), len(parsed.tables),
                time.perf_counter() - start,
            )
        except Exception:  # keep going; one bad PDF shouldn't stop the batch
            failures += 1
            log.exception("failed on %s", pdf.name)

    if conn:
        if loaded:
            refresh_stats(conn)
        conn.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
