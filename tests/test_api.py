"""API tests with a scripted model. Database tests need TEST_DATABASE_URL."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from filings_agent.agent.llm import ScriptedChat, tool_call
from filings_agent.api import Deps, create_app

TEST_DB = os.getenv("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not TEST_DB, reason="set TEST_DATABASE_URL")


def _no_db():
    raise RuntimeError("no database in this test")


def test_ask_requires_api_key_before_touching_anything():
    app = create_app(Deps(connect=_no_db, make_llm=lambda: None, embedder=lambda: None,
                          api_key="secret"))
    client = TestClient(app)
    assert client.post("/ask", json={"question": "anything?"}).status_code == 401
    r = client.post("/ask", json={"question": "anything?"}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_question_length_is_validated():
    client = TestClient(create_app(Deps(connect=_no_db, make_llm=lambda: None,
                                        embedder=lambda: None)))
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_health_reports_degraded_without_db():
    client = TestClient(create_app(Deps(connect=_no_db, make_llm=lambda: None,
                                        embedder=lambda: None)))
    assert client.get("/health").json()["status"] == "degraded"


def test_lambda_function_url_event_is_routed():
    """A Lambda Function URL (payload v2) event goes through Mangum to FastAPI."""
    from mangum import Mangum

    handler = Mangum(create_app(Deps(connect=_no_db, make_llm=lambda: None,
                                     embedder=lambda: None)), lifespan="off")
    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": "/health", "rawQueryString": "",
        "headers": {"host": "abc.lambda-url.eu-west-1.on.aws"}, "isBase64Encoded": False,
        "requestContext": {"http": {"method": "GET", "path": "/health", "protocol": "HTTP/1.1",
                                    "sourceIp": "1.2.3.4", "userAgent": "test"},
                           "domainName": "abc.lambda-url.eu-west-1.on.aws",
                           "requestId": "r1", "stage": "$default"},
    }
    resp = handler(event, None)
    assert resp["statusCode"] == 200 and '"degraded"' in resp["body"]


# --------------------------------------------------------------------------- with database


@pytest.fixture
def db_client(sample_pdf):
    import psycopg

    from filings_agent.ingest.chunk import chunk_blocks, chunk_tables
    from filings_agent.ingest.load import load_document, refresh_stats
    from filings_agent.ingest.parse import parse_pdf

    schema = (Path(__file__).parents[1] / "db" / "schema.sql").read_text()
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
        conn.execute(schema)
        parsed = parse_pdf(sample_pdf)
        load_document(conn, parsed, chunk_blocks(parsed.meta, parsed.blocks)
                      + chunk_tables(parsed.meta, parsed.tables))
        refresh_stats(conn)

    scripts: list[list] = []

    def make_llm():
        return ScriptedChat(scripts.pop(0))

    deps = Deps(
        connect=lambda: psycopg.connect(TEST_DB, autocommit=True),
        make_llm=make_llm, embedder=lambda: None,
        page_url=lambda doc_id, page: f"https://pdfs.example/{doc_id}.pdf#page={page}",
        api_key="k", max_queries_per_day=2, price_in_per_m=3.0, price_out_per_m=15.0,
    )
    return TestClient(create_app(deps)), scripts


ANSWER = [
    [tool_call("lookup_table_values",
               {"company": "acme", "row_contains": "revenue", "period": 2024}, "t")],
    [tool_call("submit_answer", {"answer": "Revenue was €13,444.0m [T1].", "found": True}, "s")],
]


@needs_db
def test_ask_end_to_end_logs_and_links(db_client):
    client, scripts = db_client
    scripts.append([list(b) for b in ANSWER])
    r = client.post("/ask", json={"question": "Acme revenue 2024?"}, headers={"X-API-Key": "k"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verified"] and body["found"]
    src = body["sources"][0]
    assert src["id"] == "T1" and src["page"] == 2
    assert src["url"] == "https://pdfs.example/acme_2024.pdf#page=2"
    assert body["cost_usd"] == pytest.approx((200 * 3.0 + 40 * 15.0) / 1e6)

    stats = client.get("/stats", headers={"X-API-Key": "k"}).json()
    assert stats["last_24h"]["questions"] == 1 and stats["last_24h"]["verified_rate"] == 1.0
    docs = client.get("/documents", headers={"X-API-Key": "k"}).json()
    assert docs == {"documents": [{"company": "acme", "fiscal_year": 2024, "pages": 6}]}


@needs_db
def test_daily_cap_returns_429(db_client):
    client, scripts = db_client
    for _ in range(2):
        scripts.append([list(b) for b in ANSWER])
        assert client.post("/ask", json={"question": "Acme revenue?"},
                           headers={"X-API-Key": "k"}).status_code == 200
    r = client.post("/ask", json={"question": "Acme revenue?"}, headers={"X-API-Key": "k"})
    assert r.status_code == 429 and "daily limit" in r.json()["detail"]


@needs_db
def test_model_failure_is_logged_and_returns_503(db_client):
    client, scripts = db_client
    scripts.append([])  # ScriptedChat raises immediately: simulates Bedrock being down
    r = client.post("/ask", json={"question": "Acme revenue?"}, headers={"X-API-Key": "k"})
    assert r.status_code == 503
    stats = client.get("/stats", headers={"X-API-Key": "k"}).json()
    assert stats["last_24h"]["errors"] == 1
