"""Retrieval evaluation against the golden question set.

    python -m filings_agent.evaluate                    # all modes, filters on and off
    python -m filings_agent.evaluate --modes hybrid     # one mode

A retrieved chunk is *relevant* if it is from the right company and report AND
its text matches every `evidence` pattern for that question (e.g. "1\\.92bn").
That checks the answer is actually in the chunk, rather than trusting a hand-
labelled page number that misses restatements elsewhere in the report.

Metrics per configuration:
  hit@1, hit@5      share of questions with a relevant chunk in the top 1 / 5
  MRR@10            mean of 1/rank of the first relevant chunk (0 if none in top 10)
  latency           p50 / p95 milliseconds per query (embedding + search)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from .config import settings
from .embed import get_embedder
from .retrieve import Filters, Hit, search

GOLDEN = Path("eval/golden.jsonl")
RESULTS_DIR = Path("eval/results")
log = logging.getLogger("evaluate")


@dataclass
class Question:
    id: str
    question: str
    company: str
    fiscal_year: int
    kind: str
    answer: str
    evidence: list[str]
    pages: list[int]
    answer_patterns: list[str] = field(default_factory=list)  # all must match the agent's answer

    def is_relevant(self, hit: Hit) -> bool:
        return (
            hit.company == self.company
            and hit.fiscal_year == self.fiscal_year
            and all(re.search(p, hit.content) for p in self.evidence)
        )


def load_golden(path: Path = GOLDEN, include_unanswerable: bool = False) -> list[Question]:
    """Unanswerable questions test the agent's refusals; retrieval eval skips them."""
    with path.open() as f:
        qs = [Question(**json.loads(line)) for line in f if line.strip()]
    return qs if include_unanswerable else [q for q in qs if q.kind != "unanswerable"]


def answerable(conn: psycopg.Connection, questions: list[Question]) -> list[Question]:
    """Questions whose evidence exists in at least one chunk.

    If a question has no matching chunk, retrieval can't succeed, so the problem
    is in parsing/chunking, not search. Reported separately so the two never mix.
    """
    missing = []
    for q in questions:
        rows = conn.execute(
            "SELECT content FROM chunks WHERE company = %s AND fiscal_year = %s",
            (q.company, q.fiscal_year),
        ).fetchall()
        if not any(all(re.search(p, r[0]) for p in q.evidence) for r in rows):
            missing.append(q)
    return missing


def first_relevant_rank(q: Question, hits: list[Hit]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if q.is_relevant(hit):
            return rank
    return None


def run_config(conn, embedder, questions, mode: str, use_filters: bool, k: int = 10) -> dict:
    ranks, latencies, per_q = [], [], []
    for q in questions:
        filters = Filters([q.company], [q.fiscal_year]) if use_filters else Filters()
        t = time.perf_counter()
        result = search(conn, embedder, q.question, filters, k=k, mode=mode)
        latencies.append((time.perf_counter() - t) * 1000)
        rank = first_relevant_rank(q, result.hits)
        ranks.append(rank)
        per_q.append({
            "id": q.id, "kind": q.kind, "rank": rank,
            "top3": [f"{h.doc_id} p{h.page_start} [{h.section}]" for h in result.hits[:3]],
        })

    n = len(questions)
    lat = sorted(latencies)
    return {
        "mode": mode,
        "filters": use_filters,
        "n": n,
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
        "p50_ms": statistics.median(lat),
        "p95_ms": lat[min(n - 1, int(0.95 * n))],
        "by_kind": {
            kind: sum(1 for p in per_q if p["kind"] == kind and p["rank"] and p["rank"] <= 5)
            / max(1, sum(1 for p in per_q if p["kind"] == kind))
            for kind in sorted({q.kind for q in questions})
        },
        "questions": per_q,
    }


def print_table(rows: list[dict]) -> None:
    head = f"{'mode':<8} {'filters':<8} {'hit@1':>6} {'hit@5':>6} {'MRR@10':>7} {'p50 ms':>7} {'p95 ms':>7}"
    print("\n" + head + "\n" + "-" * len(head))
    for r in rows:
        print(
            f"{r['mode']:<8} {('on' if r['filters'] else 'off'):<8} {r['hit@1']:>6.0%} "
            f"{r['hit@5']:>6.0%} {r['mrr@10']:>7.3f} {r['p50_ms']:>7.0f} {r['p95_ms']:>7.0f}"
        )
    kinds = sorted(rows[0]["by_kind"]) if rows else []
    if kinds:
        print("\nhit@5 by question kind:")
        print(f"{'mode':<8} {'filters':<8} " + " ".join(f"{k:>11}" for k in kinds))
        for r in rows:
            print(
                f"{r['mode']:<8} {('on' if r['filters'] else 'off'):<8} "
                + " ".join(f"{r['by_kind'][k]:>11.0%}" for k in kinds)
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--modes", nargs="+", default=["keyword", "vector", "hybrid"])
    ap.add_argument("--filters", choices=["on", "off", "both"], default="both")
    ap.add_argument("--provider", default=None, help="embedder: bedrock | hash")
    ap.add_argument("--show-misses", action="store_true", help="print questions not found in top 5")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    questions = load_golden(args.golden)
    needs_vectors = any(m in ("vector", "hybrid") for m in args.modes)
    embedder = get_embedder(args.provider) if needs_vectors else None

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        missing = answerable(conn, questions)
        for q in missing:
            log.warning("%s has no chunk containing its evidence %s; excluded", q.id, q.evidence)
        questions = [q for q in questions if q not in missing]

        if embedder is not None:
            stale = conn.execute(
                "SELECT count(*) FROM chunks WHERE embedding_model IS DISTINCT FROM %s",
                (embedder.name,),
            ).fetchone()[0]
            if stale:
                log.error("%d chunks not embedded with %s; run `make embed` first", stale, embedder.name)
                return 1

        filter_opts = {"on": [True], "off": [False], "both": [True, False]}[args.filters]
        rows = [
            run_config(conn, embedder, questions, mode, f)
            for f in filter_opts for mode in args.modes
        ]

    print(f"\n{len(questions)} answerable questions"
          + (f" ({len(missing)} excluded)" if missing else "")
          + (f" | embedder: {embedder.name}" if embedder else ""))
    print_table(rows)

    if args.show_misses:
        for r in rows:
            misses = [p for p in r["questions"] if not (p["rank"] and p["rank"] <= 5)]
            if misses:
                print(f"\nmisses: {r['mode']} filters={'on' if r['filters'] else 'off'}")
                for p in misses:
                    print(f"  {p['id']} ({p['kind']}): top3 = {p['top3']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = embedder.name.replace(":", "_").replace("@", "_") if embedder else "keyword"
    out = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}.json"
    out.write_text(json.dumps({
        "embedder": embedder.name if embedder else None,
        "excluded": [q.id for q in missing],
        "results": rows,
    }, indent=2))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
