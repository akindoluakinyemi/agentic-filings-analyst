"""Agent loop tests with a scripted model: no AWS, no tokens.

Most use only the `calculate` tool, so they need no database. The last test
exercises the search and table tools against Postgres (TEST_DATABASE_URL).
"""

from __future__ import annotations

import os

import pytest

from filings_agent.agent.graph import ask
from filings_agent.agent.llm import ScriptedChat, tool_call
from filings_agent.agent.tools import Toolbox, safe_eval
from filings_agent.agent.verify import figures_in, is_supported, verify


def submit(answer: str, found: bool = True, cid: str = "s") -> dict:
    return tool_call("submit_answer", {"answer": answer, "found": found}, cid)


def calc(expr: str, cid: str = "c") -> dict:
    return tool_call("calculate", {"expression": expr}, cid)


def run(script, max_steps=8):
    llm = ScriptedChat(script)
    return ask("test question?", llm, Toolbox(conn=None, embedder=None), max_steps=max_steps), llm


# --- loop behaviour ---------------------------------------------------------


def test_answer_with_supported_figure_is_verified():
    r, _ = run([[calc("1917 / 1000", "c1")], [submit("PAT was €1.917bn [C1].")]])
    assert r.verified and r.found and r.revisions == 0
    assert r.steps == 2 and [s.id for s in r.sources] == ["C1"]
    assert r.input_tokens == 200 and r.output_tokens == 40


def test_failed_verification_gets_one_revision():
    r, llm = run([
        [calc("200 + 200", "c1")],
        [submit("The answer is 500 [C1].", cid="s1")],
        [submit("The answer is 400 [C1].", cid="s2")],
    ])
    assert r.verified and r.revisions == 1 and r.answer == "The answer is 400 [C1]."
    feedback = llm.calls[2]["messages"][-1]["content"][0]["toolResult"]
    assert feedback["toolUseId"] == "s1" and feedback["status"] == "error"
    assert "500" in feedback["content"][0]["text"]


def test_still_unsupported_after_revision_is_returned_flagged():
    r, _ = run([
        [calc("200 + 200", "c1")],
        [submit("It is 500 [C1].", cid="s1")],
        [submit("It is 450 [C1].", cid="s2")],
    ])
    assert not r.verified and r.revisions == 1
    assert any("450" in p for p in r.problems)


def test_step_budget_stops_runaway_loops():
    r, llm = run([[calc(f"{i} + 1", f"c{i}")] for i in range(10)], max_steps=3)
    assert r.steps == 3 and not r.found and not r.verified
    assert "step budget" in r.answer
    last_user = llm.calls[-1]["messages"][-1]["content"]
    assert any("submit_answer next" in b.get("text", "") for b in last_user)


def test_plain_text_reply_is_nudged_to_submit():
    r, llm = run([[{"text": "I think it's fine."}], [submit("Not in the reports.", found=False)]])
    assert r.steps == 2 and not r.found and r.verified
    assert "submit_answer" in llm.calls[1]["messages"][-1]["content"][0]["text"]


def test_declining_without_citations_is_valid():
    r, _ = run([[submit("The reports don't cover easyJet.", found=False)]])
    assert r.verified and not r.found and r.sources == []


def test_tool_errors_go_back_to_the_model():
    r, llm = run([[calc("__import__('os')", "bad")], [submit("Could not compute.", found=False)]])
    result = llm.calls[1]["messages"][-1]["content"][0]["toolResult"]
    assert result["status"] == "error" and r.trace[0]["ok"] is False


def test_every_tool_use_gets_a_matching_result():
    """Bedrock rejects a conversation where a toolUse has no toolResult."""
    _, llm = run([[calc("1+1", "a"), calc("2+2", "b")], [submit("2 and 4 [C1][C2]")]])
    ids = [b["toolResult"]["toolUseId"] for b in llm.calls[1]["messages"][-1]["content"]
           if "toolResult" in b]
    assert ids == ["a", "b"]


# --- calculator & verifier ----------------------------------------------------


@pytest.mark.parametrize("expr,expected", [
    ("(2.17 - 1.61) / 1.61 * 100", 34.78260869565217),
    ("round(13,443.8 / 10,775.2 * 100 - 100, 1)", 24.8),
    ("max(1, 2) - abs(-3)", -1),
])
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["__import__('os')", "x + 1", "2 ** 1000", "1 / 0", "().__class__"])
def test_safe_eval_rejects(expr):
    with pytest.raises(ValueError):
        safe_eval(expr)


def test_figures_skip_years_fy_labels_pages_and_small_counts():
    found = [f.text for f in figures_in("In FY2026 (fiscal 2026) traffic grew 4% to 208.4m "
                                        "across 3 bases, see p.6 [S1].")]
    assert found == ["4%", "208.4m"]


@pytest.mark.parametrize("text", [
    "48 new B737-8200s were delivered",       # was read as 48 and 820
    "the Boeing 737-8200 Gamechanger",
    "300 MAX-10s on order",                  # 300 is a real figure, MAX-10 is a name
    "growth since the 1980s",
    "30 spare LEAP-1B engines and A320s",
])
def test_model_names_and_decades_are_not_figures(text):
    figs = [f.text for f in figures_in(text)]
    assert not any(x in figs for x in ("820", "8200", "198", "737", "10", "320"))


@pytest.mark.parametrize("figure,evidence,ok", [
    ("€1.92bn", [1917.0], True),     # rounded and rescaled from €M
    ("€13.44bn", [13443.8], True),
    ("25%", [24.766], True),         # display rounding
    ("€2.5bn", [1917.0], False),
    ("613", [613.0], True),
    ("614", [613.0], False),
])
def test_is_supported(figure, evidence, ok):
    [fig] = figures_in(figure)
    assert is_supported(fig, evidence) is ok


def test_verify_flags_unknown_ids():
    from filings_agent.agent.tools import EvidenceRegistry

    v = verify("Revenue was €13.4bn [T7].", True, EvidenceRegistry())
    assert not v.ok and any("T7" in p for p in v.problems)


# --- tools against a real database ------------------------------------------

TEST_DB = os.getenv("TEST_DATABASE_URL")


@pytest.mark.skipif(not TEST_DB, reason="set TEST_DATABASE_URL to a throwaway pgvector database")
def test_agent_tools_on_database(sample_pdf):
    from pathlib import Path

    import psycopg

    from filings_agent.embed import HashEmbedder, embed_chunks
    from filings_agent.ingest.chunk import chunk_blocks, chunk_tables
    from filings_agent.ingest.load import load_document, refresh_stats
    from filings_agent.ingest.parse import parse_pdf

    schema = (Path(__file__).parents[1] / "db" / "schema.sql").read_text()
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
        conn.execute(schema)
        parsed = parse_pdf(sample_pdf)
        chunks = chunk_blocks(parsed.meta, parsed.blocks) + chunk_tables(parsed.meta, parsed.tables)
        load_document(conn, parsed, chunks)
        refresh_stats(conn)
        embed_chunks(conn, HashEmbedder())

        script = [
            [tool_call("list_documents", {}, "d"),
             tool_call("lookup_table_values",
                       {"company": "acme", "row_contains": "revenue", "period": 2024}, "t"),
             tool_call("search_filings",
                       {"query": "net debt", "company": "acme", "fiscal_year": 2024}, "s")],
            [submit("Revenue was €13,444.0m [T1] and net debt fell to €1,234.5m [S1].")],
        ]
        llm = ScriptedChat(script)
        tb = Toolbox(conn, HashEmbedder())
        r = ask("Revenue and net debt in 2024?", llm, tb)

    tool_results = {b["toolResult"]["toolUseId"]: b["toolResult"]["content"][0]["json"]
                    for b in llm.calls[1]["messages"][-1]["content"] if "toolResult" in b}
    assert tool_results["d"]["documents"] == [{"company": "acme", "fiscal_year": 2024, "pages": 6}]
    row = tool_results["t"]["rows"][0]
    assert (row["row"], row["period"], row["value"], row["unit"]) == ("Revenue", 2024, 13444.0, "€m")
    assert tool_results["s"]["passages"][0]["source"] == "Acme FY2024 annual report, p.2"
    assert r.verified, r.problems
    assert {s.id for s in r.sources} == {"T1", "S1"}
