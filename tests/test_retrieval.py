"""Retrieval tests.

Unit tests run anywhere. The end-to-end test needs a Postgres with pgvector:
set TEST_DATABASE_URL to an empty, throwaway database to enable it (CI does).
"""

from __future__ import annotations

import math
import os
import re

import pytest

from filings_agent.embed import HashEmbedder, chunk_embedding_text, to_pgvector
from filings_agent.evaluate import Question, first_relevant_rank, load_golden
from filings_agent.retrieve import Filters, Hit, rrf

# --- fusion -----------------------------------------------------------------


def test_rrf_rewards_agreement_between_lists():
    fused = rrf({"keyword": ["a", "b", "c"], "vector": ["b", "d", "a"]})
    order = [cid for cid, _, _ in fused]
    assert order[0] == "b"  # ranked 2nd and 1st beats 1st and 3rd
    assert order.index("a") < order.index("c") and order.index("a") < order.index("d")
    ranks = {cid: r for cid, _, r in fused}
    assert ranks["b"] == {"keyword": 2, "vector": 1}


def test_rrf_weights_shift_the_balance():
    lists = {"keyword": ["a", "b"], "vector": ["b", "a"]}
    assert rrf(lists, weights={"keyword": 2.0})[0][0] == "a"
    assert rrf(lists, weights={"vector": 2.0})[0][0] == "b"


def test_rrf_single_list_keeps_order():
    assert [c for c, _, _ in rrf({"keyword": ["x", "y", "z"]})] == ["x", "y", "z"]


# --- filters ----------------------------------------------------------------


def test_filters_build_parameterised_sql():
    where, params = Filters(["Ryanair"], [2025]).sql()
    assert where == "company = ANY(%(companies)s) AND fiscal_year = ANY(%(years)s)"
    assert params == {"companies": ["ryanair"], "years": [2025]}
    assert Filters().sql() == ("TRUE", {})


# --- embeddings -------------------------------------------------------------


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(dim=256)
    a, b = e.embed(["Revenue rose 25% to €13.44bn", "Revenue rose 25% to €13.44bn"])
    assert a == b
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)
    assert e.usage.calls == 2


def test_hash_embedder_similar_texts_score_higher():
    e = HashEmbedder(dim=1024)
    q, near, far = e.embed([
        "profit after tax fiscal year 2024",
        "The Company recorded a profit after tax of €1.92bn in fiscal year 2024.",
        "Cabin crew complete safety training every year at Stansted.",
    ])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(q, near) > dot(q, far)


def test_chunk_embedding_text_adds_context_header():
    text = chunk_embedding_text("ryanair", 2025, "Financial review", "Revenue rose 4%.")
    assert text.splitlines()[0] == "Ryanair annual report FY2025 | Financial review"
    assert text.endswith("Revenue rose 4%.")


def test_to_pgvector_literal():
    assert to_pgvector([0.5, -0.25]) == "[0.5000000,-0.2500000]"


# --- golden set + relevance -------------------------------------------------


def _hit(year=2024, content="", company="ryanair") -> Hit:
    return Hit("c", f"{company}_{year}", company, year, 1, 1, None, content, 0.0)


def test_relevance_requires_right_report_and_all_evidence():
    q = Question("q", "?", "ryanair", 2024, "numeric", "€1.92bn", [r"1\.92bn", r"profit"], [1])
    assert q.is_relevant(_hit(2024, "a profit after tax of €1.92bn"))
    assert not q.is_relevant(_hit(2025, "a profit after tax of €1.92bn"))  # wrong report
    assert not q.is_relevant(_hit(2024, "revenue of €1.92bn"))             # missing evidence
    assert first_relevant_rank(q, [_hit(2024, "x"), _hit(2024, "profit 1.92bn")]) == 2


def test_golden_set_is_well_formed():
    qs = load_golden(include_unanswerable=True)
    assert len(qs) >= 30
    assert len({q.id for q in qs}) == len(qs)
    for q in qs:
        assert q.question.endswith("?")
        assert q.kind in {"numeric", "narrative", "paraphrase", "unanswerable"}
        if q.kind == "unanswerable":
            assert not q.evidence and not q.answer_patterns
        else:
            assert q.evidence and all(re.compile(p) for p in q.evidence)
            assert q.answer_patterns and all(re.compile(p) for p in q.answer_patterns)
    assert all(q.kind != "unanswerable" for q in load_golden())


# --- end to end (needs pgvector) ---------------------------------------------

TEST_DB = os.getenv("TEST_DATABASE_URL")


@pytest.mark.skipif(not TEST_DB, reason="set TEST_DATABASE_URL to a throwaway pgvector database")
def test_end_to_end_ingest_embed_search(sample_pdf):
    from pathlib import Path

    import psycopg

    from filings_agent.embed import embed_chunks
    from filings_agent.ingest.chunk import chunk_blocks, chunk_tables
    from filings_agent.ingest.load import load_document, refresh_stats
    from filings_agent.ingest.parse import parse_pdf
    from filings_agent.retrieve import search

    schema = (Path(__file__).parents[1] / "db" / "schema.sql").read_text()
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
        conn.execute(schema)
        parsed = parse_pdf(sample_pdf)
        chunks = chunk_blocks(parsed.meta, parsed.blocks) + chunk_tables(parsed.meta, parsed.tables)
        load_document(conn, parsed, chunks)
        refresh_stats(conn)

        embedder = HashEmbedder()
        assert embed_chunks(conn, embedder) == len(chunks)
        assert embed_chunks(conn, embedder) == 0  # nothing left to do

        for mode in ("keyword", "vector", "hybrid"):
            res = search(conn, embedder, "net debt at year end", Filters(["acme"], [2024]), mode=mode)
            assert res.hits, mode
            assert res.hits[0].section == "Financial review", mode
            assert res.hits[0].citation == "Acme FY2024 annual report, p.2"

        none = search(conn, embedder, "net debt", Filters(["acme"], [1999]), mode="hybrid")
        assert none.hits == []  # the year filter is a hard filter


def test_bedrock_embedder_request_and_usage(monkeypatch):
    """Exercises the Bedrock code path with a stand-in client (no AWS needed)."""
    import io
    import json

    import boto3

    from filings_agent.embed import BedrockEmbedder

    sent = []

    class FakeClient:
        def invoke_model(self, modelId, body, contentType, accept):
            req = json.loads(body)
            sent.append((modelId, req))
            out = {"embedding": [0.1] * req["dimensions"], "inputTextTokenCount": 7}
            return {"body": io.BytesIO(json.dumps(out).encode())}

    monkeypatch.setattr(boto3, "client", lambda *a, **k: FakeClient())
    e = BedrockEmbedder(dim=256, max_workers=2)
    vecs = e.embed(["first chunk", "second chunk"])

    assert len(vecs) == 2 and len(vecs[0]) == 256
    model_id, req = sent[0]
    assert model_id == "amazon.titan-embed-text-v2:0"
    assert req["normalize"] is True and req["dimensions"] == 256
    assert e.usage.tokens == 14 and e.usage.calls == 2
    assert e.usage.usd == 14 / 1000 * 0.00002
    assert e.name == "amazon.titan-embed-text-v2:0@256"
