"""The agent as a LangGraph state machine.

            ┌──────────── tool results ◄──────────┐
            ▼                                      │
  START ─► agent ──(tool calls)──────────────► tools
            │
            ├──(submit_answer)─► verify ──ok──────────────► END
            │                      │
            │                      └─fail, 1st time─► agent (with feedback)
            │
            └──(step budget used)─► give_up ─► END

The model plans by choosing tools; the graph enforces the rules around it:
a hard step budget, a structured final answer, and verification against
evidence before anything is returned.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import settings
from .llm import Chat, ChatResponse
from .tools import SUBMIT_SPEC, TOOL_SPECS, Evidence, Toolbox
from .verify import Verification, verify

MAX_REVISIONS = 1

SYSTEM_PROMPT = """You are a financial analyst answering questions strictly from company \
annual reports, using the tools provided.

How to work:
- Plan briefly, then call tools. Prefer lookup_table_values for exact figures and \
search_filings for explanations, events and figures stated in prose. Use both when unsure.
- Set company and fiscal_year in every search. Fiscal years are named by the year they \
end: Ryanair's FY24 / fiscal 2024 ended 31 March 2024 and is covered by the 2024 report.
- Never do arithmetic yourself: use calculate for every change, ratio or percentage.
- Use only what tools return. No outside knowledge, no guessing. If the reports don't \
contain the answer (e.g. another company, a future year), submit found=false and say so.

How to answer (submit_answer):
- Lead with the direct answer in 1-3 sentences, then brief context only if it helps.
- Plain text: no markdown headings, bold or tables. At most a short bulleted list.
- Cite evidence ids in square brackets after each claim, e.g. "€1.92bn [T3]".
- Every number you write must appear in the evidence you cite, or in a cited calculation."""


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict]
    steps: int
    revisions: int
    answer: str | None
    found: bool
    submit_id: str | None
    pending: list[dict]          # tool calls waiting to run
    verification: Verification | None
    gave_up: bool
    retry: bool                  # verification failed and the agent gets one more try
    trace: list[dict]
    input_tokens: int
    output_tokens: int


@dataclass
class AgentResult:
    question: str
    answer: str
    found: bool
    verified: bool
    problems: list[str]
    sources: list[Evidence]
    steps: int
    revisions: int
    trace: list[dict]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "answer": self.answer, "found": self.found,
            "verified": self.verified, "problems": self.problems,
            "sources": [{"id": s.id, "citation": s.citation, "text": s.text} for s in self.sources],
            "steps": self.steps, "revisions": self.revisions, "trace": self.trace,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "latency_ms": round(self.latency_ms), "model": self.model,
        }


def build_graph(llm: Chat, toolbox: Toolbox, max_steps: int = settings.agent_max_steps):
    tools = [*TOOL_SPECS, SUBMIT_SPEC]

    def agent(state: AgentState) -> AgentState:
        resp: ChatResponse = llm.converse(SYSTEM_PROMPT, state["messages"], tools)
        messages = [*state["messages"], {"role": "assistant", "content": resp.content}]
        update: AgentState = {
            "messages": messages,
            "steps": state.get("steps", 0) + 1,
            "input_tokens": state.get("input_tokens", 0) + resp.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + resp.output_tokens,
            "pending": [], "submit_id": None,
        }
        calls = resp.tool_uses
        submit = next((c for c in calls if c["name"] == "submit_answer"), None)
        if submit:
            args = submit.get("input") or {}
            update.update(
                answer=str(args.get("answer", "")).strip(),
                found=bool(args.get("found", True)),
                submit_id=submit["toolUseId"],
                pending=[c for c in calls if c is not submit],  # answered as "ignored" if revised
            )
        elif calls:
            update["pending"] = calls
        else:
            # Plain text without a tool call: ask for a structured answer.
            update["messages"] = [*messages, {"role": "user", "content": [
                {"text": "Please call submit_answer with your final answer and citations."}
            ]}]
        return update

    def route_after_agent(state: AgentState) -> str:
        if state.get("submit_id"):
            return "verify"
        if state.get("steps", 0) >= max_steps:
            return "give_up"
        return "tools" if state.get("pending") else "agent"

    def run_tools(state: AgentState) -> AgentState:
        results, trace = [], list(state.get("trace", []))
        for call in state["pending"]:
            t = time.perf_counter()
            out = toolbox.run(call["name"], call.get("input") or {})
            trace.append({
                "tool": call["name"], "input": call.get("input"),
                "ok": "error" not in out, "ms": round((time.perf_counter() - t) * 1000),
                "returned": [x.get("id") for x in out.get("passages", out.get("rows", []))]
                            or ([out["id"]] if "id" in out else []),
            })
            results.append({"toolResult": {
                "toolUseId": call["toolUseId"],
                "content": [{"json": out}],
                "status": "error" if "error" in out else "success",
            }})
        if state.get("steps", 0) >= max_steps - 1:
            results.append({"text": "Step budget almost used: call submit_answer next."})
        return {"messages": [*state["messages"], {"role": "user", "content": results}],
                "pending": [], "trace": trace}

    def check(state: AgentState) -> AgentState:
        v = verify(state.get("answer") or "", state.get("found", True), toolbox.evidence)
        retry = (not v.ok and state.get("revisions", 0) < MAX_REVISIONS
                 and state.get("steps", 0) < max_steps)
        update: AgentState = {"verification": v, "retry": retry}
        if retry:
            content = [{"toolResult": {
                "toolUseId": state["submit_id"],
                "content": [{"text": v.feedback()}], "status": "error",
            }}] + [{"toolResult": {
                "toolUseId": c["toolUseId"],
                "content": [{"text": "Not run: an answer was submitted in the same turn."}],
                "status": "error",
            }} for c in state.get("pending", [])]
            update.update(
                messages=[*state["messages"], {"role": "user", "content": content}],
                revisions=state.get("revisions", 0) + 1,
                submit_id=None, pending=[],
            )
        return update

    def route_after_verify(state: AgentState) -> str:
        return "agent" if state.get("retry") else END

    def give_up(state: AgentState) -> AgentState:
        return {"answer": "I couldn't complete this within the step budget.",
                "found": False, "gave_up": True,
                "verification": Verification(ok=False, problems=["step budget exhausted"])}

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_node("verify", check)
    g.add_node("give_up", give_up)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent,
                            {"verify": "verify", "tools": "tools", "agent": "agent",
                             "give_up": "give_up"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verify", route_after_verify, {"agent": "agent", END: END})
    g.add_edge("give_up", END)
    return g.compile()


def ask(question: str, llm: Chat, toolbox: Toolbox,
        max_steps: int = settings.agent_max_steps) -> AgentResult:
    graph = build_graph(llm, toolbox, max_steps)
    start = time.perf_counter()
    state: dict[str, Any] = graph.invoke(
        {"question": question,
         "messages": [{"role": "user", "content": [{"text": question}]}],
         "steps": 0, "revisions": 0, "trace": [], "input_tokens": 0, "output_tokens": 0},
        config={"recursion_limit": 4 * max_steps + 10},
    )
    v: Verification = state.get("verification") or Verification(ok=False, problems=["no answer"])
    sources = [toolbox.evidence.items[i] for i in v.cited if i in toolbox.evidence.items]
    return AgentResult(
        question=question,
        answer=state.get("answer") or "",
        found=bool(state.get("found", False)),
        verified=v.ok,
        problems=v.problems,
        sources=sources,
        steps=state.get("steps", 0),
        revisions=state.get("revisions", 0),
        trace=state.get("trace", []),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        latency_ms=(time.perf_counter() - start) * 1000,
        model=getattr(llm, "model_id", "?"),
    )
