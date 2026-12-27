"""End-to-end agent evaluation on the golden set.

    python -m filings_agent.evaluate_agent                 # all 35 questions
    python -m filings_agent.evaluate_agent --ids q01 q24   # a subset

Per question the agent runs exactly as in production (Bedrock model, tools,
verifier). Scoring is deterministic, with no LLM judge:

  correct      answerable: the answer matches every `answer_patterns` regex
               unanswerable: the agent declined (found = false)
  grounded     correct AND passed verification (every figure traced to a cited source)
  refusals     answerable questions the agent wrongly declined

Token counts are always reported. Pass --price-in / --price-out (USD per
million tokens, from the Bedrock pricing page) to also report cost.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import psycopg

from .agent.graph import AgentResult, ask
from .agent.llm import BedrockChat, Chat
from .agent.tools import Toolbox
from .config import settings
from .embed import Embedder, get_embedder
from .evaluate import GOLDEN, RESULTS_DIR, Question, load_golden


def score(q: Question, r: AgentResult) -> dict:
    if q.kind == "unanswerable":
        correct = not r.found
    else:
        correct = r.found and all(re.search(p, r.answer, re.IGNORECASE) for p in q.answer_patterns)
    return {
        "id": q.id, "kind": q.kind, "question": q.question, "expected": q.answer,
        "answer": r.answer, "found": r.found, "correct": correct,
        "verified": r.verified, "grounded": correct and (r.verified or q.kind == "unanswerable"),
        "false_refusal": q.kind != "unanswerable" and not r.found,
        "problems": r.problems,
        "sources": [{"id": s.id, "citation": s.citation, "text": s.text} for s in r.sources],
        "steps": r.steps, "revisions": r.revisions, "tool_calls": len(r.trace),
        "tools": [t["tool"] for t in r.trace],
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "latency_ms": round(r.latency_ms),
    }


def run(conn: psycopg.Connection, llm: Chat, embedder: Embedder | None,
        questions: list[Question], verbose: bool = True) -> list[dict]:
    rows = []
    for i, q in enumerate(questions, 1):
        result = ask(q.question, llm, Toolbox(conn, embedder))
        row = score(q, result)
        rows.append(row)
        if verbose:
            mark = "✓" if row["correct"] else "✗"
            print(f"[{i:>2}/{len(questions)}] {mark} {q.id} {row['steps']} steps "
                  f"{row['latency_ms'] / 1000:.1f}s  {q.question[:60]}", flush=True)
    return rows


def summarise(rows: list[dict], price_in: float | None, price_out: float | None) -> dict:
    n = len(rows)
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
    lat = sorted(r["latency_ms"] for r in rows)
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    out = {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "grounded": sum(r["grounded"] for r in rows) / n,
        "answerable_accuracy": sum(r["correct"] for r in answerable) / max(1, len(answerable)),
        "verified_rate": sum(r["verified"] for r in answerable) / max(1, len(answerable)),
        "false_refusals": sum(r["false_refusal"] for r in rows),
        "unanswerable_declined": f"{sum(r['correct'] for r in unanswerable)}/{len(unanswerable)}",
        "mean_steps": statistics.mean(r["steps"] for r in rows),
        "mean_tool_calls": statistics.mean(r["tool_calls"] for r in rows),
        "revisions": sum(r["revisions"] for r in rows),
        "p50_s": statistics.median(lat) / 1000,
        "p95_s": lat[min(n - 1, int(0.95 * n))] / 1000,
        "tokens_in_per_q": tin / n,
        "tokens_out_per_q": tout / n,
        "by_kind": {
            k: f"{sum(r['correct'] for r in rows if r['kind'] == k)}"
               f"/{sum(1 for r in rows if r['kind'] == k)}"
            for k in sorted({r["kind"] for r in rows})
        },
    }
    if price_in is not None and price_out is not None:
        out["usd_per_q"] = (tin * price_in + tout * price_out) / 1e6 / n
        out["usd_total"] = (tin * price_in + tout * price_out) / 1e6
    return out


def print_summary(s: dict, model: str) -> None:
    print(f"\nmodel: {model} | {s['n']} questions")
    print(f"  accuracy           {s['accuracy']:.0%}   (answerable {s['answerable_accuracy']:.0%}, "
          f"unanswerable declined {s['unanswerable_declined']})")
    print(f"  grounded           {s['grounded']:.0%}   (correct AND every figure traced to a source)")
    print(f"  verified answers   {s['verified_rate']:.0%}   | revisions triggered: {s['revisions']}")
    print(f"  false refusals     {s['false_refusals']}")
    print("  by kind            " + "  ".join(f"{k} {v}" for k, v in s["by_kind"].items()))
    print(f"  steps / tool calls {s['mean_steps']:.1f} / {s['mean_tool_calls']:.1f} per question")
    print(f"  latency            p50 {s['p50_s']:.1f}s  p95 {s['p95_s']:.1f}s")
    print(f"  tokens per q       {s['tokens_in_per_q']:.0f} in / {s['tokens_out_per_q']:.0f} out")
    if "usd_per_q" in s:
        print(f"  cost               ${s['usd_per_q']:.4f} per question, ${s['usd_total']:.2f} total")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--ids", nargs="+", help="only these question ids")
    ap.add_argument("--model", default=settings.llm_model)
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    args = ap.parse_args(argv)

    questions = load_golden(args.golden, include_unanswerable=True)
    if args.ids:
        questions = [q for q in questions if q.id in set(args.ids)]

    llm = BedrockChat(model_id=args.model)
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        rows = run(conn, llm, get_embedder(), questions)

    summary = summarise(rows, args.price_in, args.price_out)
    print_summary(summary, args.model)

    wrong = [r for r in rows if not r["correct"] or not r["grounded"]]
    if wrong:
        print("\nNeeds a look:")
        for r in wrong:
            flag = "wrong" if not r["correct"] else "unverified"
            print(f"  {r['id']} ({flag}) expected: {r['expected']}")
            print(f"      got: {r['answer'][:240]}")
            if r["problems"]:
                print(f"      verifier: {'; '.join(r['problems'])}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"agent_{time.strftime('%Y%m%d-%H%M%S')}_{args.model.replace(':', '_')}.json"
    out.write_text(json.dumps({"model": args.model, "summary": summary, "questions": rows},
                              indent=2, ensure_ascii=False))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
