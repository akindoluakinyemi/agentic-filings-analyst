# Filings Agent

An agentic RAG analyst for company annual reports. Ask questions like
*"How did Ryanair's net debt change vs easyJet over three years?"* and get an
answer with page-level citations, where every number comes from the filing
itself, not from the model's memory.

**Status:** Week 1 of 4. Ingestion pipeline done and validated on Ryanair's FY2024–FY2026 annual reports (900+ pages).

## Architecture

```
Offline   PDFs (S3) ──► parse & chunk (SQS + Lambda) ──► Postgres
                                                         ├─ chunks: text + pgvector + full-text index
                                                         └─ table_cells: numbers for SQL

Online    API ──► agent planner (LangGraph + Bedrock) ◄──► tools: search · SQL · calculator
                          │
                          ▼
                    verifier (claims vs sources) ──► answer with page citations

Throughout: traces, cost/latency per query, golden-set accuracy in CI
```

Key decisions:

| Decision | Why |
|---|---|
| Tables stored as typed cells, not just text | Financial answers are numbers; SQL over cells is exact, LLM reading of prose is not |
| Metadata filters (company, year) before vector search | "Ryanair 2023" and "Ryanair 2024" embed almost identically |
| Chunks never cross section headings | Keeps each chunk on one topic; `section` doubles as a citation |
| Running headers/footers removed | They repeat on every page and pollute retrieval |
| No semantic answer cache | A "similar" cached question can return another year's figures |
| Postgres + pgvector, not a separate vector DB | One store for text, vectors, and tables; cheap on AWS |
| Every number stored with its `period` and `unit` | "13,443.8" is useless to the agent unless it knows that means €M for FY2024 |
| Ambiguous cells rejected, never guessed | A fused cell like `97 28` must not become 9728 |
| Table detection runs in parallel across pages | It's ~75% of parse time and independent per page |
| `parser_version` stored per document | Improving the parser re-ingests old documents automatically |

## Quick start

Requires Python 3.11+ and Docker.

```bash
make setup     # venv + install
make db        # Postgres 16 + pgvector on localhost:5432
make test      # 21 tests, builds its own sample PDF
```

Add annual reports to `data/raw/`, named `<company>_<fiscal_year>.pdf`:

```
data/raw/ryanair_2024.pdf
data/raw/crh_2023.pdf
```

Then:

```bash
make ingest    # parse, chunk, load; re-runs skip unchanged files
make psql      # inspect the data
```

Example query once loaded:

```sql
SELECT c.period, c.page, t.title, c.row_label, c.unit, c.value
FROM table_cells c JOIN doc_tables t USING (table_id)
WHERE c.row_label ILIKE 'total revenue%' AND c.unit = '€M'
ORDER BY c.period DESC;
--  period | page |           title            |   row_label   | unit |  value
--    2024 |  222 | Disaggregation of revenues | Total revenue | €M   | 13443.8
--    2023 |  222 | Disaggregation of revenues | Total revenue | €M   | 10775.2
```

`fiscal_year` is the report a number came from; `period` is the year it describes.
A 2024 report restates 2023 and 2022, which later lets the agent cross-check figures.

If you change `db/schema.sql`, run `make reset-db` and then `make ingest`.

Parsed output is also written to `data/processed/<doc_id>/` as JSONL, which is
handy for eyeballing what the parser did before anything touches the database.

## Project layout

```
db/schema.sql                    tables: documents, chunks, doc_tables, table_cells
src/filings_agent/
  config.py                      env-driven settings
  ingest/
    parse.py                     PDF → text blocks (with sections) + tables; parallel table detection
    tables.py                    multi-row headers, fused-column splitting, period + unit per column
    chunk.py                     blocks → ~400-token chunks with overlap; tables → markdown chunks
    numbers.py                   "(1,234.5)" → -1234.5, "(7)%" → (-7, %), rejects "97 28"
    load.py                      idempotent, per-document transactional load
    __main__.py                  CLI
tests/                           synthetic report fixture + regression tests from real Ryanair tables
```

## Ingestion results (Ryanair FY2024 report, 244 pages)

| Metric | v0.1 | v0.2 |
|---|---|---|
| Parse time (2-core machine) | 94.5 s | 39.2 s |
| Numeric table cells tied to a fiscal year | ~0% (year header rows lost) | 79% |
| Fused cells silently mis-parsed (e.g. `97 28` → 9728) | yes | rejected, or split into correct columns |
| Distinct section headings found | 42 (mostly one wrong heading) | 309 |
| Re-run on unchanged file | full parse | 0.3 s skip |

The remaining year-less numbers are mostly tables where no year applies
(facilities, peer comparisons).

## Roadmap

- [x] **Week 1:** ingestion (parse, chunk, tables to SQL, Postgres)
- [ ] **Week 2:** embeddings (Bedrock Titan v2), hybrid retrieval, golden question set from ESEF/XBRL figures, baseline metrics
- [ ] **Week 3:** LangGraph agent, tools (search, SQL, calculator), verifier
- [ ] **Week 4:** AWS via Terraform (S3, SQS, Lambda, RDS, Bedrock), Streamlit UI, CI evals
