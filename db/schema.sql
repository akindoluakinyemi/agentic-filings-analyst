-- Filings agent schema. Idempotent: safe to re-run (`make migrate`) on an existing database.
-- Text goes to `chunks` (hybrid search: pgvector + full-text).
-- Tables go to `table_cells` so the agent can answer numeric questions with SQL
-- instead of asking the LLM to read numbers out of prose.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,          -- e.g. ryanair_2024
    company       TEXT NOT NULL,             -- e.g. ryanair
    fiscal_year   INT  NOT NULL,
    source_file   TEXT NOT NULL,
    s3_uri        TEXT,                      -- filled once we move to AWS
    page_count    INT  NOT NULL,
    sha256        TEXT NOT NULL,             -- lets re-ingestion skip unchanged files
    parser_version INT NOT NULL DEFAULT 1,   -- re-ingest when the parser improves
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,          -- {doc_id}_p{page}_c{n}
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    company       TEXT NOT NULL,             -- denormalised for fast metadata filters
    fiscal_year   INT  NOT NULL,
    page_start    INT  NOT NULL,
    page_end      INT  NOT NULL,
    section       TEXT,                      -- nearest heading above the chunk
    content       TEXT NOT NULL,
    token_count   INT  NOT NULL,
    embedding     vector(1024),              -- Titan Text Embeddings V2
    embedding_model TEXT,                    -- which model made `embedding`; re-embed on change
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

-- Columns added after v0.1 (ADD COLUMN IF NOT EXISTS keeps this file re-runnable as a migration).
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT;

CREATE INDEX IF NOT EXISTS chunks_filter_idx ON chunks (company, fiscal_year);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx    ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- Inverse document frequency per word, for keyword ranking. Postgres ranking
-- (ts_rank) ignores how rare a word is, so "year" counted as much as "EBITDA".
-- BM25-style IDF fixes that. Refreshed at the end of every ingest run.
-- Derived data, so it's rebuilt on every migration. The table inside ts_stat is
-- schema-qualified because pg_restore runs with an empty search_path.
DROP MATERIALIZED VIEW IF EXISTS lexeme_idf;
CREATE MATERIALIZED VIEW lexeme_idf AS
SELECT word,
       ln(1 + ((SELECT count(*) FROM public.chunks) - ndoc + 0.5) / (ndoc + 0.5)) AS idf
FROM ts_stat('SELECT tsv FROM public.chunks');
CREATE UNIQUE INDEX lexeme_idf_word ON lexeme_idf (word);

CREATE TABLE IF NOT EXISTS doc_tables (
    table_id      TEXT PRIMARY KEY,          -- {doc_id}_p{page}_t{n}
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    company       TEXT NOT NULL,
    fiscal_year   INT  NOT NULL,
    page          INT  NOT NULL,
    title         TEXT,                      -- heading found just above the table
    caption       TEXT,                      -- spanning header, e.g. "Fiscal Year ended March 31,"
    header        JSONB NOT NULL,            -- one label per column
    rows          JSONB NOT NULL             -- raw cell text, kept for citation
);

CREATE TABLE IF NOT EXISTS table_cells (
    table_id      TEXT NOT NULL REFERENCES doc_tables(table_id) ON DELETE CASCADE,
    company       TEXT NOT NULL,
    fiscal_year   INT  NOT NULL,
    page          INT  NOT NULL,
    row_label     TEXT NOT NULL,             -- e.g. "Revenue"
    col_label     TEXT NOT NULL,             -- full column header, e.g. "2024 €M"
    period        INT,                       -- fiscal year the column refers to, e.g. 2023
    unit          TEXT,                      -- e.g. "€M", "%", "m"
    raw_value     TEXT NOT NULL,             -- e.g. "(1,234.5)"
    value         NUMERIC                    -- e.g. -1234.5; NULL if not a number
);

-- `fiscal_year` is the report a number came from; `period` is the year it describes.
-- A 2024 report also restates 2023 and 2022, which lets the agent cross-check years.
CREATE INDEX IF NOT EXISTS cells_lookup_idx ON table_cells (company, period, row_label);

-- One row per API request: the observability record (latency, tokens, cost, outcome)
-- and the source for the daily query cap.
CREATE TABLE IF NOT EXISTS query_log (
    id            BIGSERIAL PRIMARY KEY,
    ts            TIMESTAMPTZ NOT NULL DEFAULT now(),
    question      TEXT NOT NULL,
    model         TEXT,
    found         BOOLEAN,
    verified      BOOLEAN,
    steps         INT,
    revisions     INT,
    input_tokens  INT,
    output_tokens INT,
    latency_ms    INT,
    cost_usd      NUMERIC(10, 6),
    error         TEXT
);
CREATE INDEX IF NOT EXISTS query_log_ts_idx ON query_log (ts);
