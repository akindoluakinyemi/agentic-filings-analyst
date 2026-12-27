"""Chat models behind one small interface.

`BedrockChat` calls Claude through Bedrock's Converse API, which handles tool
use natively. `ScriptedChat` replays canned responses so the agent loop can be
tested without AWS (and without paying for tokens).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from ..config import settings


@dataclass
class ChatResponse:
    content: list[dict]            # Converse content blocks: {"text": ...} / {"toolUse": ...}
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def tool_uses(self) -> list[dict]:
        return [b["toolUse"] for b in self.content if "toolUse" in b]

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content)


class Chat(Protocol):
    model_id: str

    def converse(self, system: str, messages: list[dict], tools: list[dict]) -> ChatResponse: ...


class BedrockChat:
    def __init__(
        self,
        model_id: str = settings.llm_model,
        region: str = settings.aws_region,
        max_tokens: int = 1500,
    ):
        import boto3
        from botocore.config import Config

        self.model_id, self.max_tokens = model_id, max_tokens
        self.client = boto3.client(
            "bedrock-runtime", region_name=region,
            config=Config(retries={"mode": "adaptive", "max_attempts": 8}, read_timeout=120),
        )

    def converse(self, system: str, messages: list[dict], tools: list[dict]) -> ChatResponse:
        start = time.perf_counter()
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=messages,
            toolConfig={"tools": [{"toolSpec": t} for t in tools]},
            inferenceConfig={"maxTokens": self.max_tokens},
        )
        usage = resp.get("usage", {})
        return ChatResponse(
            content=resp["output"]["message"]["content"],
            stop_reason=resp.get("stopReason", ""),
            input_tokens=usage.get("inputTokens", 0),
            output_tokens=usage.get("outputTokens", 0),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


@dataclass
class ScriptedChat:
    """Returns pre-written responses in order. For tests."""

    script: list[list[dict]]
    model_id: str = "scripted"
    calls: list[dict] = field(default_factory=list)

    def converse(self, system: str, messages: list[dict], tools: list[dict]) -> ChatResponse:
        self.calls.append({"system": system, "messages": [m.copy() for m in messages]})
        if not self.script:
            raise RuntimeError("ScriptedChat ran out of responses")
        content = self.script.pop(0)
        stop = "tool_use" if any("toolUse" in b for b in content) else "end_turn"
        return ChatResponse(content=content, stop_reason=stop, input_tokens=100, output_tokens=20)


def tool_call(name: str, args: dict, call_id: str | None = None) -> dict:
    """Build a Converse toolUse block (handy for scripts and tests)."""
    return {"toolUse": {"toolUseId": call_id or f"{name}-{id(args)}", "name": name, "input": args}}
