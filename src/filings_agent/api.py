"""HTTP API for the filings agent. Runs on AWS Lambda (via Mangum) or locally (uvicorn).

    POST /ask        {"question": "..."}  -> answer, verification, sources with page links
    GET  /documents  reports available
    GET  /stats      usage over the last 24h / 7d (latency, verified rate, cost)
    GET  /health     liveness + database check (no auth)

Guardrails for a public endpoint:
- API key in the X-API-Key header (constant-time comparison).
- A daily query cap, counted from query_log, so a leaked key can't drain credits.
- Question length limits, and the agent's own step budget.
- Every request is logged to query_log and as one JSON line to CloudWatch.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .agent.graph import ask
from .agent.llm import BedrockChat, Chat
from .agent.tools import Toolbox
from .config import settings
from .embed import Embedder, get_embedder

log = logging.getLogger("filings_agent.api")
log.setLevel(logging.INFO)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@dataclass
class Deps:
    """Everything the API talks to, injectable so tests need no AWS."""

    connect: Callable[[], psycopg.Connection]
    make_llm: Callable[[], Chat]
    embedder: Callable[[], Embedder | None]
    page_url: Callable[[str, int | None], str | None] = lambda doc_id, page: None
    api_key: str = ""
    max_queries_per_day: int = 100
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    _conn: psycopg.Connection | None = field(default=None, repr=False)

    def conn(self) -> psycopg.Connection:
        """One connection per Lambda container, reopened if it dropped between invocations."""
        if self._conn is None or self._conn.closed or self._conn.broken:
            self._conn = self.connect()
        return self._conn


def production_deps() -> Deps:
    import boto3

    s3 = boto3.client("s3", region_name=settings.aws_region) if settings.pdf_bucket else None

    def page_url(doc_id: str, page: int | None) -> str | None:
        # Presigning is a local computation: no network call, so it works inside the VPC.
        if s3 is None:
            return None
        url = s3.generate_presigned_url(
            "get_object", Params={"Bucket": settings.pdf_bucket, "Key": f"raw/{doc_id}.pdf"},
            ExpiresIn=3600,
        )
        return f"{url}#page={page}" if page else url

    embedder_cache: list[Embedder | None] = []

    def embedder() -> Embedder | None:
        if not embedder_cache:
            embedder_cache.append(get_embedder())
        return embedder_cache[0]

    return Deps(
        connect=lambda: psycopg.connect(settings.database_url, autocommit=True, connect_timeout=10),
        make_llm=lambda: BedrockChat(model_id=settings.llm_model),
        embedder=embedder,
        page_url=page_url,
        api_key=settings.api_key,
        max_queries_per_day=settings.max_queries_per_day,
        price_in_per_m=settings.price_in_per_m,
        price_out_per_m=settings.price_out_per_m,
    )


def create_app(deps: Deps | None = None) -> FastAPI:
    deps = deps or production_deps()
    app = FastAPI(title="Filings Agent", version=__version__)

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if not deps.api_key:
            return  # local development
        if not x_api_key or not hmac.compare_digest(x_api_key, deps.api_key):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        try:
            deps.conn().execute("SELECT 1")
            db = True
        except Exception:  # noqa: BLE001 - health must never raise
            db = False
        return {"status": "ok" if db else "degraded", "db": db, "version": __version__}

    @app.get("/documents", dependencies=[Depends(require_key)])
    def documents() -> dict[str, Any]:
        rows = deps.conn().execute(
            "SELECT company, fiscal_year, page_count FROM documents ORDER BY company, fiscal_year"
        ).fetchall()
        return {"documents": [{"company": c, "fiscal_year": y, "pages": p} for c, y, p in rows]}

    @app.post("/ask", dependencies=[Depends(require_key)])
    def ask_endpoint(req: AskRequest) -> dict[str, Any]:
        conn = deps.conn()
        used = conn.execute(
            "SELECT count(*) FROM query_log WHERE ts > now() - interval '1 day'"
        ).fetchone()[0]
        if used >= deps.max_queries_per_day:
            raise HTTPException(status_code=429, detail=(
                f"daily limit of {deps.max_queries_per_day} questions reached; try again later"
            ))

        start = time.perf_counter()
        error = None
        try:
            result = ask(req.question, deps.make_llm(), Toolbox(conn, deps.embedder()))
        except Exception as e:  # noqa: BLE001 - Bedrock throttling, timeouts: logged, then 503
            error = f"{type(e).__name__}: {e}"[:500]
            result = None
        latency_ms = round((time.perf_counter() - start) * 1000)

        cost = None
        if result is not None:
            cost = round((result.input_tokens * deps.price_in_per_m
                          + result.output_tokens * deps.price_out_per_m) / 1e6, 6)
        conn.execute(
            """INSERT INTO query_log (question, model, found, verified, steps, revisions,
                                      input_tokens, output_tokens, latency_ms, cost_usd, error)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (req.question, getattr(result, "model", None), getattr(result, "found", None),
             getattr(result, "verified", None), getattr(result, "steps", None),
             getattr(result, "revisions", None), getattr(result, "input_tokens", None),
             getattr(result, "output_tokens", None), latency_ms, cost, error),
        )
        log.info(json.dumps({
            "event": "ask", "latency_ms": latency_ms, "cost_usd": cost, "error": error,
            "verified": getattr(result, "verified", None), "steps": getattr(result, "steps", None),
            "tokens_in": getattr(result, "input_tokens", None),
            "tokens_out": getattr(result, "output_tokens", None),
        }))
        if result is None:
            raise HTTPException(status_code=503, detail="the model is unavailable; try again")

        body = result.to_dict()
        for src, ev in zip(body["sources"], result.sources):
            src["kind"] = ev.kind
            src["page"] = ev.page
            src["url"] = (deps.page_url(f"{ev.company}_{ev.fiscal_year}", ev.page)
                          if ev.company and ev.fiscal_year else None)
        body["cost_usd"] = cost
        body["latency_ms"] = latency_ms
        return body

    @app.get("/stats", dependencies=[Depends(require_key)])
    def stats() -> dict[str, Any]:
        def window(interval: str) -> dict[str, Any]:
            row = deps.conn().execute(
                f"""SELECT count(*),
                           count(*) FILTER (WHERE error IS NOT NULL),
                           avg(verified::int) FILTER (WHERE error IS NULL),
                           percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms),
                           percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),
                           coalesce(sum(cost_usd), 0)
                    FROM query_log WHERE ts > now() - interval '{interval}'"""
            ).fetchone()
            n, errors, verified, p50, p95, cost = row
            return {"questions": n, "errors": errors,
                    "verified_rate": float(verified) if verified is not None else None,
                    "p50_ms": p50, "p95_ms": p95, "cost_usd": float(cost)}

        return {"last_24h": window("1 day"), "last_7d": window("7 days"),
                "daily_limit": deps.max_queries_per_day}

    return app


# Lambda entry point. Created lazily so importing this module (e.g. in tests) needs no AWS.
_handler = None


def handler(event: dict, context: Any) -> dict:
    global _handler
    if _handler is None:
        from mangum import Mangum

        logging.basicConfig(level=logging.INFO)
        _handler = Mangum(create_app(), lifespan="off")
    return _handler(event, context)
