"""Hybrid retrieval over annual-report chunks.

    question ──► metadata filter (company, fiscal year)
             ├─► keyword search  (Postgres full-text, ts_rank_cd)
             └─► vector search   (pgvector cosine, HNSW)
                       │
                       ▼
           reciprocal rank fusion ──► top-k chunks with page citations

Why both: keyword search nails exact terms ("EBITDA", "Boeing", "Buzz") and
numbers; vector search finds paraphrases ("how many people work there" →
"team members at period end"). RRF merges the two rankings without having to
calibrate their scores against each other.

Why filter first: "Ryanair 2024 revenue" and "Ryanair 2025 revenue" are nearly
identical to an embedding model. A hard filter on company/year removes the
wrong year before ranking, which similarity alone cannot do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import psycopg

from .embed import Embedder, to_pgvector

RRF_K = 60  # standard constant from Cormack et al. (2009); damps the top ranks


@dataclass
class Filters:
    companies: list[str] | None = None
    fiscal_years: list[int] | None = None

    def sql(self) -> tuple[str, dict]:
        clauses, params = [], {}
        if self.companies:
            clauses.append("company = ANY(%(companies)s)")
            params["companies"] = [c.lower() for c in self.companies]
        if self.fiscal_years:
            clauses.append("fiscal_year = ANY(%(years)s)")
            params["years"] = self.fiscal_years
        return (" AND ".join(clauses) or "TRUE"), params


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    company: str
    fiscal_year: int
    page_start: int
    page_end: int
    section: str | None
    content: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # rank in each list, for debugging

    @property
    def citation(self) -> str:
        pages = (
            f"p.{self.page_start}" if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        return f"{self.company.title()} FY{self.fiscal_year} annual report, {pages}"


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float]


def keyword_search(
    conn: psycopg.Connection, query: str, filters: Filters, limit: int
) -> list[str]:
    """Full-text search ranked by the summed IDF of the query words each chunk contains.

    - Any query word may match (a whole question rarely matches as an AND query).
    - Rare words dominate: matching "EBITDA" is worth far more than matching "year".
    - ts_rank_cd (term proximity/density) only breaks ties.
    """
    where, params = filters.sql()
    rows = conn.execute(
        f"""
        WITH terms AS (
            SELECT DISTINCT t.lexeme, coalesce(i.idf, 0) AS idf,
                   quote_literal(t.lexeme)::tsquery AS tq
            FROM unnest(to_tsvector('english', %(q)s)) AS t
            LEFT JOIN lexeme_idf i ON i.word = t.lexeme
        ),
        anyq AS (
            SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|') AS t
        ),
        scored AS (
            SELECT c.chunk_id, c.tsv, sum(terms.idf) AS idf_score
            FROM chunks c JOIN terms ON c.tsv @@ terms.tq
            WHERE {where.replace("company", "c.company").replace("fiscal_year", "c.fiscal_year")}
            GROUP BY c.chunk_id, c.tsv
        )
        SELECT chunk_id
        FROM scored, anyq
        ORDER BY idf_score + 0.1 * ts_rank_cd(tsv, to_tsquery('english', anyq.t), 32) DESC,
                 chunk_id
        LIMIT %(limit)s
        """,
        {**params, "q": query, "limit": limit},
    ).fetchall()
    return [r[0] for r in rows]


def vector_search(
    conn: psycopg.Connection, query_vec: list[float], filters: Filters, limit: int
) -> list[str]:
    where, params = filters.sql()
    rows = conn.execute(
        f"""
        SELECT chunk_id FROM chunks
        WHERE {where} AND embedding IS NOT NULL
        ORDER BY embedding <=> %(v)s::vector
        LIMIT %(limit)s
        """,
        {**params, "v": to_pgvector(query_vec), "limit": limit},
    ).fetchall()
    return [r[0] for r in rows]


def rrf(
    rankings: dict[str, list[str]],
    k: int = RRF_K,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float, dict]]:
    """Reciprocal rank fusion: score(d) = Σ w_list / (k + rank_in_list(d)).

    Equal weights by default; tune them only against the golden set.
    """
    weights = weights or {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            ranks.setdefault(cid, {})[name] = rank
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [(cid, score, ranks[cid]) for cid, score in ordered]


def _load_hits(conn: psycopg.Connection, fused: list[tuple[str, float, dict]]) -> list[Hit]:
    if not fused:
        return []
    rows = conn.execute(
        """SELECT chunk_id, doc_id, company, fiscal_year, page_start, page_end, section, content
           FROM chunks WHERE chunk_id = ANY(%s)""",
        ([cid for cid, _, _ in fused],),
    ).fetchall()
    by_id = {r[0]: r for r in rows}
    return [
        Hit(*by_id[cid], score=score, ranks=ranks) for cid, score, ranks in fused if cid in by_id
    ]


def search(
    conn: psycopg.Connection,
    embedder: Embedder | None,
    query: str,
    filters: Filters | None = None,
    k: int = 8,
    mode: str = "hybrid",
    candidates: int = 40,
    weights: dict[str, float] | None = None,
) -> SearchResult:
    """mode: 'keyword', 'vector' or 'hybrid'."""
    filters = filters or Filters()
    timings: dict[str, float] = {}
    rankings: dict[str, list[str]] = {}

    if mode in ("keyword", "hybrid"):
        t = time.perf_counter()
        rankings["keyword"] = keyword_search(conn, query, filters, candidates)
        timings["keyword"] = (time.perf_counter() - t) * 1000
    if mode in ("vector", "hybrid"):
        if embedder is None:
            raise ValueError("vector search needs an embedder")
        t = time.perf_counter()
        qvec = embedder.embed([query])[0]
        timings["embed_query"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        rankings["vector"] = vector_search(conn, qvec, filters, candidates)
        timings["vector"] = (time.perf_counter() - t) * 1000
    if not rankings:
        raise ValueError(f"unknown mode {mode!r}")

    fused = rrf(rankings, weights=weights)[:k]
    hits = _load_hits(conn, fused)
    timings["total"] = sum(timings.values())
    return SearchResult(hits=hits, timings_ms=timings)
