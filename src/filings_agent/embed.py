"""Text embeddings.

Two providers behind one interface:

- `bedrock`: Amazon Titan Text Embeddings V2 (1024 dims, normalised). The real one.
- `hash`: a deterministic bag-of-words hashing embedder. No model download,
  no AWS account, no cost. It is *not* semantic: it exists so tests and CI can
  run the whole pipeline offline, and as a floor to compare Bedrock against.

Choose with EMBED_PROVIDER (default: bedrock).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from .config import settings

log = logging.getLogger(__name__)

TITAN_V2 = "amazon.titan-embed-text-v2:0"
TITAN_V2_USD_PER_1K_TOKENS = 0.00002


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class Usage:
    """Running token count, so every embedding run reports what it cost."""

    calls: int = 0
    tokens: int = 0
    usd_per_1k: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, tokens: int) -> None:
        with self._lock:
            self.calls += 1
            self.tokens += tokens

    @property
    def usd(self) -> float:
        return self.tokens / 1000 * self.usd_per_1k


# --------------------------------------------------------------------------- hash

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with", "what", "which", "how", "did", "does", "do"]
)


class HashEmbedder:
    """Feature hashing of unigrams + bigrams into a fixed-size, L2-normalised vector."""

    def __init__(self, dim: int = settings.embed_dim):
        self.dim = dim
        self.name = f"hash-{dim}"
        self.usage = Usage()

    def _vector(self, text: str) -> list[float]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]
        feats = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
        counts: dict[int, float] = {}
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            idx, sign = h % self.dim, 1.0 if (h >> 63) & 1 else -1.0
            counts[idx] = counts.get(idx, 0.0) + sign
        vec = [0.0] * self.dim
        for idx, c in counts.items():
            vec[idx] = math.copysign(math.log1p(abs(c)), c)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        for t in texts:
            self.usage.add(len(t.split()))
        return [self._vector(t) for t in texts]


# --------------------------------------------------------------------------- bedrock


class BedrockEmbedder:
    """Titan Text Embeddings V2 via the Bedrock runtime.

    InvokeModel takes one text per call, so batches are sent concurrently.
    botocore's adaptive retry mode handles throttling with backoff.
    """

    def __init__(
        self,
        model_id: str = TITAN_V2,
        dim: int = settings.embed_dim,
        region: str = settings.aws_region,
        max_workers: int = 8,
    ):
        import boto3
        from botocore.config import Config

        self.model_id, self.dim = model_id, dim
        self.name = f"{model_id}@{dim}"
        self.max_workers = max_workers
        self.usage = Usage(usd_per_1k=TITAN_V2_USD_PER_1K_TOKENS)
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(retries={"mode": "adaptive", "max_attempts": 10}),
        )

    def _one(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text, "dimensions": self.dim, "normalize": True})
        resp = self.client.invoke_model(
            modelId=self.model_id, body=body,
            contentType="application/json", accept="application/json",
        )
        out = json.loads(resp["body"].read())
        self.usage.add(out.get("inputTextTokenCount", 0))
        return out["embedding"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._one, texts))


def get_embedder(provider: str | None = None) -> Embedder:
    provider = (provider or settings.embed_provider).lower()
    if provider == "bedrock":
        return BedrockEmbedder()
    if provider == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown EMBED_PROVIDER {provider!r} (use 'bedrock' or 'hash')")


def chunk_embedding_text(company: str, fiscal_year: int, section: str | None, content: str) -> str:
    """What actually gets embedded for a chunk.

    Prefixing company, year and section ("contextual chunk header") means a chunk
    that just says "revenue rose 25%" still carries which company and year it is
    about, which plain chunk text loses.
    """
    header = f"{company.title()} annual report FY{fiscal_year}"
    if section:
        header += f" | {section}"
    return f"{header}\n{content}"


def to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.7f}" for v in vec) + "]"


# --------------------------------------------------------------------------- CLI


def embed_chunks(conn, embedder: Embedder, batch_size: int = 64, force: bool = False) -> int:
    """Embed chunks that have no embedding, or one from a different model.

    Each batch commits on its own, so an interrupted run resumes where it stopped.
    """
    where = "TRUE" if force else "embedding IS NULL OR embedding_model IS DISTINCT FROM %(model)s"
    rows = conn.execute(
        f"SELECT chunk_id, company, fiscal_year, section, content FROM chunks WHERE {where} "
        "ORDER BY chunk_id",
        {"model": embedder.name},
    ).fetchall()
    log.info("%d chunks to embed with %s", len(rows), embedder.name)

    done = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        vectors = embedder.embed([chunk_embedding_text(c, y, s, t) for _, c, y, s, t in batch])
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET embedding = %s::vector, embedding_model = %s WHERE chunk_id = %s",
                [(to_pgvector(v), embedder.name, cid) for (cid, *_), v in zip(batch, vectors)],
            )
        done += len(batch)
        log.info("embedded %d/%d", done, len(rows))
    return done


def main(argv: list[str] | None = None) -> int:
    import argparse
    import time

    import psycopg

    ap = argparse.ArgumentParser(description="Embed chunks into chunks.embedding")
    ap.add_argument("--provider", default=None, help="bedrock | hash (default: EMBED_PROVIDER)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="re-embed everything")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    embedder = get_embedder(args.provider)
    start = time.perf_counter()
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        n = embed_chunks(conn, embedder, args.batch_size, args.force)
    u = embedder.usage
    log.info(
        "done: %d chunks in %.1fs | %d calls, %d tokens, $%.4f",
        n, time.perf_counter() - start, u.calls, u.tokens, u.usd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
