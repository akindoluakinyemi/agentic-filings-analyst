"""Ask the filings agent a question.

    python -m filings_agent.agent "How did Ryanair's profit after tax change from FY24 to FY26?"
    python -m filings_agent.agent "..." --trace      # show each tool call
    python -m filings_agent.agent "..." --json       # machine-readable result
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import psycopg

from ..config import settings
from ..embed import get_embedder
from .graph import ask
from .llm import BedrockChat
from .tools import Toolbox


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        result = ask(args.question, BedrockChat(model_id=args.model), Toolbox(conn, get_embedder()))

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0

    status = "verified" if result.verified else "NOT VERIFIED: " + "; ".join(result.problems)
    print(f"\n{result.answer}\n")
    if result.sources:
        print("Sources:")
        for s in result.sources:
            print(f"  [{s.id}] {s.citation}")
    print(f"\n({status} | {result.steps} steps, {result.revisions} revisions | "
          f"{result.input_tokens} in / {result.output_tokens} out tokens | "
          f"{result.latency_ms / 1000:.1f}s | {result.model})")
    if args.trace:
        print("\nTrace:")
        for t in result.trace:
            print(f"  {t['tool']}({json.dumps(t['input'], ensure_ascii=False)}) "
                  f"-> {t['returned'] or ('ok' if t['ok'] else 'error')} [{t['ms']}ms]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
