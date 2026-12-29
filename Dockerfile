# Lambda container image for the API. Only runtime dependencies go in: PDF parsing
# (PyMuPDF) runs on your machine at ingest time, so it's left out to keep cold starts fast.
FROM public.ecr.aws/lambda/python:3.12

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir . && rm -rf src

CMD ["filings_agent.api.handler"]
