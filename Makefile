.PHONY: setup db reset-db migrate test sample ingest embed eval ask eval-agent psql down \
	my-ip infra-init infra-base image-push infra-up pdfs-push db-push deploy redeploy api-check ui ui-secrets infra-down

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

# Prices: Claude Sonnet 4.6 via an eu.* (in-region) profile, USD per 1M tokens. Check the
# Bedrock pricing page and adjust if they change or you switch LLM_MODEL.
eval-agent:       ## answer accuracy on all golden questions (~35 agent runs, ~$1.70)
	.venv/bin/python -m filings_agent.evaluate_agent --price-in 3.30 --price-out 16.50

psql:
	docker exec -it filings-db psql -U filings -d filings

down:
	docker compose down

# ============================================================================ AWS deploy
# First time:  make my-ip, fill infra/terraform.tfvars, then `make deploy`.
# Code change: `make redeploy`.   Done demoing: `make infra-down`.

TF     = terraform -chdir=infra
REGION ?= eu-west-1

my-ip:            ## your public IP, for my_ip_cidr in infra/terraform.tfvars
	@echo "$$(curl -s https://checkip.amazonaws.com)/32"

infra-init:
	$(TF) init
	$(TF) fmt

infra-base:       ## everything Lambda needs first (the image must exist before the function)
	$(TF) apply -target=aws_ecr_repository.api -target=aws_db_instance.main \
		-target=aws_s3_bucket.pdfs -target=aws_route_table_association.main -target=aws_vpc_endpoint.bedrock_runtime

image-push:       ## build the Lambda image and push it to ECR
	ECR=$$($(TF) output -raw ecr_repository_url); \
	aws ecr get-login-password --region $(REGION) | docker login --username AWS --password-stdin $${ECR%%/*} && \
	docker build --platform linux/amd64 --provenance=false -t $$ECR:latest . && \
	docker push $$ECR:latest

infra-up:         ## create/update everything (Lambda, function URL, alerts)
	$(TF) apply

pdfs-push:        ## upload the PDFs so citations can link to pages
	aws s3 sync data/raw s3://$$($(TF) output -raw pdf_bucket)/raw --exclude "*" --include "*.pdf"

db-push: migrate  ## copy the local database (chunks, embeddings, tables) to RDS: no re-embedding
	docker exec filings-db pg_dump -U filings -d filings -Fc --no-owner --no-privileges \
		--exclude-table-data=query_log > /tmp/filings.dump
	docker run --rm -v /tmp:/tmp pgvector/pgvector:pg16 pg_restore --no-owner --no-privileges \
		--clean --if-exists -d "$$($(TF) output -raw database_url)" /tmp/filings.dump \
		|| echo "(pg_restore printed warnings; the counts below show whether the data arrived)"
	rm -f /tmp/filings.dump
	docker run --rm pgvector/pgvector:pg16 psql "$$($(TF) output -raw database_url)" -q -c \
		"REFRESH MATERIALIZED VIEW lexeme_idf" -c \
		"SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM chunks) AS chunks, (SELECT count(*) FROM chunks WHERE embedding IS NOT NULL) AS embedded, (SELECT count(*) FROM table_cells) AS table_cells"

deploy: infra-init infra-base image-push infra-up pdfs-push db-push api-check

redeploy: image-push  ## ship a code change: new image, then point Lambda at it
	aws lambda update-function-code --region $(REGION) --function-name $$($(TF) output -raw function_name) \
		--image-uri $$($(TF) output -raw ecr_repository_url):latest > /dev/null
	aws lambda wait function-updated --region $(REGION) --function-name $$($(TF) output -raw function_name)
	@echo "deployed"

api-check:        ## health check + one real question against the deployed API
	@URL=$$($(TF) output -raw api_url); KEY=$$($(TF) output -raw api_key); \
	curl -s "$${URL}health"; echo; \
	curl -s -X POST "$${URL}ask" -H "X-API-Key: $$KEY" -H "content-type: application/json" \
		-d '{"question":"What credit rating does Ryanair hold?"}' | python3 -m json.tool | head -20

ui-secrets:       ## the two lines to paste into Streamlit Cloud -> Settings -> Secrets
	@echo "API_URL = \"$$($(TF) output -raw api_url)\""
	@echo "API_KEY = \"$$($(TF) output -raw api_key)\""

ui:               ## run the UI locally against the deployed API
	$(MAKE) -s ui-secrets > ui/.streamlit/secrets.toml
	.venv/bin/pip install -q streamlit requests && cd ui && ../.venv/bin/streamlit run app.py

infra-down:       ## delete everything in AWS (the database can be rebuilt with make db-push)
	$(TF) destroy
