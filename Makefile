.PHONY: setup db reset-db migrate test sample ingest embed eval ask eval-agent psql down

setup:            ## create venv and install
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

db:               ## start Postgres + pgvector
	docker compose up -d --wait

reset-db:         ## wipe the database and recreate it from db/schema.sql
	docker compose down -v && docker compose up -d --wait

migrate:          ## apply db/schema.sql to an existing database (safe to re-run)
	docker exec -i filings-db psql -q -U filings -d filings < db/schema.sql

test:
	.venv/bin/pytest

sample:           ## build a synthetic report in data/raw for a smoke test
	.venv/bin/python -c "import sys; sys.path.insert(0,'tests'); from pathlib import Path; from conftest import build_sample_report; build_sample_report(Path('data/raw/acme_2024.pdf'))"

ingest:           ## parse every PDF in data/raw and load into Postgres
	.venv/bin/python -m filings_agent.ingest data/raw --load

embed:            ## embed new/changed chunks (EMBED_PROVIDER=bedrock by default)
	.venv/bin/python -m filings_agent.embed

eval:             ## retrieval metrics on eval/golden.jsonl
	.venv/bin/python -m filings_agent.evaluate --show-misses

ask:              ## ask the agent: make ask Q="How did Ryanair's profit change from FY24 to FY26?"
	.venv/bin/python -m filings_agent.agent "$(Q)" --trace

# Prices: Claude Sonnet 5.5 via an eu.* (in-region) profile, USD per 1M tokens. Check the
# Bedrock pricing page and adjust if they change or you switch LLM_MODEL.
eval-agent:       ## answer accuracy on all golden questions (~35 agent runs, roughly $1)
	.venv/bin/python -m filings_agent.evaluate_agent --price-in 2.20 --price-out 11.00

psql:
	docker exec -it filings-db psql -U filings -d filings

down:
	docker compose down
