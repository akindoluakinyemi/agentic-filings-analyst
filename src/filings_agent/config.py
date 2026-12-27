"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://filings:filings@localhost:5432/filings"
    )
    # Chunking. Annual-report paragraphs are long; ~400 tokens keeps one idea per
    # chunk while leaving room for several chunks in the agent's context.
    chunk_max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "400"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "60"))
    # Embeddings: "bedrock" (Titan Text Embeddings V2) or "hash" (offline, for tests/CI).
    embed_provider: str = os.getenv("EMBED_PROVIDER", "bedrock")
    embed_dim: int = int(os.getenv("EMBED_DIM", "1024"))  # must match chunks.embedding
    aws_region: str = os.getenv("AWS_REGION", "eu-west-1")
    # Agent model: a Bedrock inference profile id (`aws bedrock list-inference-profiles`).
    # The eu.* profiles keep requests inside EU regions.
    llm_model: str = os.getenv("LLM_MODEL", "eu.anthropic.claude-sonnet-5-5")
    agent_max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "8"))


settings = Settings()
