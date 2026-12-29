# Filings Agent

An agentic RAG analyst for company annual reports. Ask questions like
*"How did Ryanair's net debt change vs easyJet over three years?"* and get an
answer with page-level citations, where every number comes from the filing
itself, not from the model's memory.

**Live demo:** https://agentic-filings-analyst.streamlit.app/

**Status:** Complete. Ingestion, hybrid retrieval, a verified tool-using agent (LangGraph + Claude on Amazon Bedrock) and a serverless AWS deployment (Terraform), evaluated on a golden set over Ryanair's FY2024–FY2026 annual reports (900+ pages).

| Answer accuracy | Figures verified against sources | Out-of-scope questions refused | Cost / latency per question |
|---|---|---|---|
| **94%** (33/35) | **100%** | **3/3** | **$0.05 · 6 s** (p50) |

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
make test      # 93 tests; set TEST_DATABASE_URL to also run the database tests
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

## Retrieval (week 2)

```
question ──► filter: company, fiscal year
          ├─► keyword: Postgres full-text, ranked by IDF of matched words
          └─► vector:  Titan Text Embeddings V2 (Bedrock) + pgvector HNSW
                    ▼
        reciprocal rank fusion ──► top-k chunks with page citations
```

| Decision | Why |
|---|---|
| Metadata filter before ranking | Embeddings can't tell FY2024 from FY2025; a hard filter can |
| IDF-weighted keyword ranking | Postgres `ts_rank` ignores word rarity, so "year" counted as much as "buyback" |
| Reciprocal rank fusion | Merges keyword and vector rankings without calibrating their scores |
| Company/year/section prefixed to each chunk before embedding | A chunk saying "revenue rose 4%" still carries *whose* revenue and *when* |
| `embedding_model` stored per chunk | Changing model re-embeds only what's stale; interrupted runs resume |
| Offline `hash` embedder | Tests and CI run the full pipeline with no AWS account or cost |

### Running it

```bash
aws configure            # access key for an IAM user allowed bedrock:InvokeModel, region eu-west-1
make migrate             # adds embedding columns + keyword stats to an existing database
make embed               # ~2,600 chunks, ~0.6M tokens, about $0.01 on Titan V2
make eval                # metrics for keyword / vector / hybrid, filters on and off
```

### Evaluation method

`eval/golden.jsonl` holds 32 questions written from the three reports: numeric facts,
narrative ("why did Ryanair miss its traffic target?") and paraphrases that avoid the
report's own wording ("how many people worked there?" → "Team Members at Period End").
Each question lists regex `evidence` that must appear in a retrieved chunk, from the
right company and report, for it to count. This checks that the answer is actually in
what was retrieved, not just that a nearby page came back.

Before scoring, every question is checked to be answerable from the stored chunks, so
parsing gaps and search misses are never confused.

### Results

32 questions; a question counts if a chunk containing its evidence is at rank 1 / in the top 5.

| Mode | Filters | hit@1 | hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| keyword (plain `ts_rank`) | on | 3% | 47% | 0.198 | 10 ms |
| keyword (IDF-weighted) | on | 56% | 88% | 0.685 | 9 ms |
| vector (Titan V2) | on | 34% | 78% | 0.529 | 77 ms |
| **hybrid (IDF + Titan V2, RRF)** | **on** | **59%** | **97%** | **0.731** | 85 ms |
| hybrid | off | 28% | 84% | 0.510 | 100 ms |

- IDF weighting took keyword hit@5 from 47% to 88%.
- Hybrid beats both parts: vector search is weak on exact figures (70% hit@5 on numeric
  questions) but perfect on narrative and paraphrased ones; keyword is the reverse.
- Company/year filters: +13 points hit@5 and double the hit@1.
- Embedding all 2,575 chunks (675k tokens) cost $0.0135. Query latency is almost all
  the Bedrock call that embeds the question; the database search takes under 10 ms.

## Agent (week 3)

```
            ┌──────────── tool results ◄──────────┐
            ▼                                      │
  START ─► agent ──(tool calls)──────────────► tools: search_filings · lookup_table_values
            │                                         calculate · list_documents
            ├──(submit_answer)─► verify ──ok──────────────► answer + citations
            │                      └─fail─► agent (one revision with feedback)
            └──(step budget used)─► give up
```

Claude (Sonnet 5.5 via a Bedrock `eu.*` inference profile) plans by choosing tools; a
LangGraph state machine enforces the rules around it.

| Guardrail | How |
|---|---|
| Every claim is cited | Tools label evidence `S#` (passage), `T#` (table row), `C#` (calculation); answers must cite them |
| Numbers can't be invented | The verifier checks every figure against the cited evidence, allowing display rounding and bn/m scaling; a failure goes back to the model once, then the answer is returned flagged |
| No model-written SQL | `lookup_table_values` is a fixed parameterised query; the model only supplies search words and years |
| No mental arithmetic | `calculate` evaluates expressions with an AST walker (no `eval`); results are citable |
| No outside knowledge | Unanswerable questions (other companies, future years) must be declined with `found=false` |
| Bounded cost | Hard step budget (8 model calls); token usage tracked per question |

Real-data details the tools handle: Ryanair's US filing adds US-dollar convenience
translations next to euro figures (labelled `currency: USD` and sorted last), and
"percentage of revenue" tables print % only on their first row (the parser now marks the
whole table as %, so "Staff costs | 11" isn't read as €11m).

### Running it

```bash
make ask Q="How did Ryanair's profit after tax change from FY24 to FY26?"
make eval-agent          # all 35 golden questions end to end, roughly $1 of Claude usage
```

### Answer evaluation

`make eval-agent` runs the 32 answerable questions plus 3 the reports can't answer
(easyJet's revenue, Ryanair's FY2030 profit, FY2015 revenue). Scoring is deterministic,
with no LLM judge: an answer is correct if it matches the question's `answer_patterns`
(e.g. `1\.92|1,917` for FY24 profit), or, for unanswerable questions, if the agent
declined. *Grounded* means correct **and** every figure traced to a cited source.

Patterns accept the reported value at any precision: FY24 ancillary growth passes as
`11.8%` (computed from the income statement) or `12%` (the report's rounding). The first
full run scored four exact, correct answers as wrong because the patterns only accepted
the rounded form; the rule was then applied to every numeric question, not just those four.

### Results

Claude Sonnet 4.6 (`eu.anthropic.claude-sonnet-4-6`), 35 questions, one run on the final code:

| Metric | Result |
|---|---|
| Accuracy | **94%** (33/35): narrative 5/5, paraphrase 4/4, numeric 21/23, unanswerable 3/3 |
| Grounded (correct and every figure traced to a source) | 94% |
| Answers passing verification | 100% (5 revisions triggered along the way) |
| False refusals | 0 |
| Steps / tool calls per question | 3.8 / 2.8 |
| Latency | p50 5.9 s, p95 14.1 s |
| Tokens / cost per question | 12.1k in, 0.6k out, **$0.049** |

The two misses aren't invented numbers (both passed verification): FY26 passengers was
answered as "208 million" from a table rounded to millions where the text says 208.4m, and
the FY26 fare change was computed as 9.9% from the booked-passenger fare where the report's
headline says 10%. The patterns were deliberately not widened again to absorb them.

Model note: new AWS accounts can't call the newest Claude models until they build usage
history, so the agent runs on Sonnet 4.6; `LLM_MODEL` switches it.

## Deployment (week 4)

```
Browser ─► Streamlit Community Cloud (UI, holds the API key server-side)
              │ HTTPS + X-API-Key
              ▼
        Lambda function URL ─► Lambda (FastAPI + agent, container image from ECR)
                                 │  inside a VPC, no internet access
                                 ├─► RDS PostgreSQL 16 + pgvector (private to Lambda + your IP)
                                 └─► Bedrock via VPC endpoint (Claude, Titan embeddings)
        S3: the PDFs, linked from citations with presigned URLs that open the cited page
        CloudWatch: one JSON log line per question · query_log table · /stats endpoint
```

| Decision | Why |
|---|---|
| Lambda + function URL | Pay per request, nothing when idle; no servers to patch |
| VPC endpoint instead of a NAT gateway | Lambda only needs Bedrock and Postgres; an endpoint is ~4× cheaper and keeps traffic on AWS's network |
| Database reachable only from Lambda and one IP | Data loads from your laptop; nothing else can connect |
| API key + daily query cap (counted in Postgres) | A leaked key can't run up a bill |
| Budget alert on spend *before* credits | Warns while credits are being used, not after they're gone |
| `db-push` copies the local database | Moves chunks, embeddings and tables to RDS without re-embedding |
| Least-privilege IAM | Lambda can call two models and read one bucket prefix, nothing else |
| Everything in Terraform | One command up, one command down |

Approximate monthly cost while deployed (eu-west-1): RDS db.t4g.micro + 20 GB ≈ $15,
VPC endpoint ≈ $8, RDS public IPv4 ≈ $4, Lambda/S3/ECR/logs < $1: **≈ $27/month**, plus
about $0.05 per question. `make infra-down` removes everything; `make deploy` brings it
back in about 15 minutes with the same data.

### Deploying

Needs Terraform, Docker and an AWS CLI profile (`aws configure`).

```bash
make my-ip                                   # -> put it in infra/terraform.tfvars
cp infra/terraform.tfvars.example infra/terraform.tfvars
make deploy                                  # Terraform, image, PDFs, database, smoke test
make ui-secrets                              # paste into Streamlit Cloud -> Secrets
```

Code change: `make redeploy`. Your IP changed: update `my_ip_cidr`, `make infra-up`.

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
  embed.py                       Bedrock Titan V2 + offline hash embedder; `python -m filings_agent.embed`
  retrieve.py                    filters, keyword (IDF), vector, reciprocal rank fusion
  evaluate.py                    retrieval: hit@k / MRR / latency on the golden set
  agent/
    tools.py                     search, table lookup, calculator; evidence registry (S#/T#/C#)
    verify.py                    citations exist + every figure backed by cited evidence
    graph.py                     LangGraph state machine: agent ⇄ tools → verify
    llm.py                       Bedrock Converse client; scripted model for tests
    __main__.py                  `python -m filings_agent.agent "question"`
  evaluate_agent.py              answer accuracy, grounding, refusals, tokens, cost
  api.py                         FastAPI app + Lambda handler: /ask /documents /stats /health
infra/                           Terraform: VPC, RDS, S3, ECR, Lambda, IAM, endpoint, alerts
ui/app.py                        Streamlit UI
Dockerfile                       Lambda image (runtime deps only, no PDF parser)
eval/golden.jsonl                35 questions: evidence + answer patterns, 3 unanswerable
.github/workflows/ci.yml         lint + tests, including end-to-end search on pgvector
tests/                           synthetic report fixture, real-table regressions, retrieval tests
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
- [x] **Week 2:** embeddings (Bedrock Titan V2), hybrid retrieval, golden question set, baseline metrics
- [x] **Week 3:** LangGraph agent, tools (search, table lookup, calculator), verifier, answer eval
- [x] **Week 4:** AWS via Terraform (VPC, RDS + pgvector, S3, ECR, Lambda, Bedrock endpoint), Streamlit UI, monitoring
