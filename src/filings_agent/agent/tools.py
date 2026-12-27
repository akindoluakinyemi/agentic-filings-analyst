"""The agent's tools.

Every piece of evidence a tool returns gets a short id the model must cite:
S# for text passages, T# for table rows, C# for calculations. The registry
keeps the full source of each id, so the verifier and the UI can check and
show exactly what an answer rests on.

Design choices:
- The model never writes SQL. `lookup_table_values` is a fixed, parameterised
  query, so there is no injection risk and no way to touch other tables.
- The model never does arithmetic. `calculate` evaluates expressions with a
  small AST walker (no eval), and its results are citable like any source.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any

import psycopg

from ..embed import Embedder
from ..retrieve import Filters, search

MAX_PASSAGE_CHARS = 1800


@dataclass
class Evidence:
    id: str
    kind: str                 # "passage" | "table" | "calc"
    text: str                 # what the model saw
    company: str | None = None
    fiscal_year: int | None = None
    page: int | None = None
    citation: str = ""


@dataclass
class EvidenceRegistry:
    items: dict[str, Evidence] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def add(self, prefix: str, **kw: Any) -> Evidence:
        n = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = n
        ev = Evidence(id=f"{prefix}{n}", **kw)
        self.items[ev.id] = ev
        return ev


# --------------------------------------------------------------------------- specs
# JSON schemas in the shape Bedrock's Converse API expects (toolSpec).

TOOL_SPECS: list[dict] = [
    {
        "name": "list_documents",
        "description": "List the annual reports available (company and fiscal year). "
                       "Call this first if unsure which companies or years exist.",
        "inputSchema": {"json": {"type": "object", "properties": {}}},
    },
    {
        "name": "search_filings",
        "description": (
            "Hybrid keyword + semantic search over annual-report text. Use for narrative "
            "questions (strategy, risks, reasons, events) and to find figures stated in prose. "
            "Always set company, and set fiscal_year to the report year when the question "
            "names a year. Returns passages with ids S1, S2, ... to cite."
        ),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words"},
                "company": {"type": "string", "description": "e.g. 'ryanair'"},
                "fiscal_year": {"type": "integer", "description": "Report year, e.g. 2025"},
                "k": {"type": "integer", "description": "Passages to return (default 6, max 10)"},
            },
            "required": ["query", "company"],
        }},
    },
    {
        "name": "lookup_table_values",
        "description": (
            "Exact figures from financial tables in the reports. Matches row labels "
            "containing every word in `row_contains` (case-insensitive), e.g. 'total revenue', "
            "'profit after tax', 'load factor'. `period` is the year a figure describes; "
            "a report also restates earlier years. Some reports add US-dollar convenience "
            "translations (currency USD): prefer EUR figures unless asked for dollars. "
            "Returns rows with ids T1, T2, ... to cite."
        ),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "row_contains": {"type": "string"},
                "period": {"type": "integer", "description": "Year the figure is for"},
                "fiscal_year": {"type": "integer", "description": "Report the figure is from"},
            },
            "required": ["company", "row_contains"],
        }},
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression exactly: + - * / ** ( ), round(x, n), abs, "
            "min, max. Use for every change, ratio or percentage instead of mental maths. "
            "Returns a result with an id C1, C2, ... to cite."
        ),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '(2.17 - 1.61) / 1.61 * 100'"},
                "label": {"type": "string", "description": "What it computes, e.g. 'PAT growth FY26 %'"},
            },
            "required": ["expression"],
        }},
    },
]

SUBMIT_SPEC: dict = {
    "name": "submit_answer",
    "description": (
        "Submit the final answer. Every factual sentence must cite evidence ids in square "
        "brackets, e.g. 'Profit after tax was €1.92bn [S2].' If the reports do not contain "
        "the answer, set found=false and say what is missing. Never use outside knowledge."
    ),
    "inputSchema": {"json": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "found": {"type": "boolean", "description": "false if the reports don't answer it"},
        },
        "required": ["answer", "found"],
    }},
}


# --------------------------------------------------------------------------- calculator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max}


def safe_eval(expression: str) -> float:
    """Arithmetic only. Raises ValueError for anything else (names, calls, attributes)."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BIN[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")

    # Drop thousands separators ("13,443.8") but keep argument commas ("round(x, 1)").
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)
    cleaned = cleaned.replace("€", "").replace("%", "")
    try:
        result = ev(ast.parse(cleaned, mode="eval"))
    except ZeroDivisionError as e:
        raise ValueError("division by zero") from e
    except SyntaxError as e:
        raise ValueError(f"could not parse {expression!r}") from e
    if not math.isfinite(result):
        raise ValueError("result is not a finite number")
    return result


# --------------------------------------------------------------------------- executor


class Toolbox:
    """Runs tool calls against the database and records evidence."""

    def __init__(self, conn: psycopg.Connection, embedder: Embedder | None):
        self.conn = conn
        self.embedder = embedder
        self.evidence = EvidenceRegistry()

    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"_tool_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}
        except ValueError as e:
            return {"error": str(e)}

    def _tool_list_documents(self) -> dict:
        rows = self.conn.execute(
            "SELECT company, fiscal_year, page_count FROM documents ORDER BY company, fiscal_year"
        ).fetchall()
        return {"documents": [{"company": c, "fiscal_year": y, "pages": p} for c, y, p in rows]}

    def _tool_search_filings(
        self, query: str, company: str, fiscal_year: int | None = None, k: int = 6
    ) -> dict:
        k = max(1, min(int(k), 10))
        filters = Filters([company], [int(fiscal_year)] if fiscal_year else None)
        mode = "hybrid" if self.embedder is not None else "keyword"
        result = search(self.conn, self.embedder, query, filters, k=k, mode=mode)
        if not result.hits:
            return {"passages": [], "note": "no matching passages; check company/year"}
        out = []
        for h in result.hits:
            text = h.content[:MAX_PASSAGE_CHARS]
            ev = self.evidence.add(
                "S", kind="passage", text=text, company=h.company,
                fiscal_year=h.fiscal_year, page=h.page_start, citation=h.citation,
            )
            out.append({"id": ev.id, "source": h.citation, "section": h.section, "text": text})
        return {"passages": out}

    def _tool_lookup_table_values(
        self, company: str, row_contains: str,
        period: int | None = None, fiscal_year: int | None = None,
    ) -> dict:
        words = [w for w in row_contains.lower().split() if w]
        if not words:
            raise ValueError("row_contains is empty")
        clauses = ["c.company = %(company)s", "c.value IS NOT NULL"]
        params: dict[str, Any] = {"company": company.lower()}
        for i, w in enumerate(words):
            clauses.append(f"c.row_label ILIKE %(w{i})s")
            params[f"w{i}"] = f"%{w}%"
        if period:
            clauses.append("c.period = %(period)s")
            params["period"] = int(period)
        if fiscal_year:
            clauses.append("c.fiscal_year = %(fy)s")
            params["fy"] = int(fiscal_year)
        rows = self.conn.execute(
            f"""SELECT c.fiscal_year, c.page, t.title, c.row_label, c.col_label, c.period,
                       c.unit, c.raw_value, c.value
                FROM table_cells c JOIN doc_tables t USING (table_id)
                WHERE {' AND '.join(clauses)}
                ORDER BY (c.raw_value LIKE '%%$%%' OR c.col_label LIKE '%%$%%'),
                         c.period DESC NULLS LAST, c.fiscal_year DESC, c.page
                LIMIT 25""",
            params,
        ).fetchall()
        out = []
        for fy, page, title, label, col, per, unit, raw, value in rows:
            marks = f"{raw} {col} {unit or ''}"
            currency = "USD" if "$" in marks else "EUR" if "€" in marks else None
            desc = (f"{label} | column: {col or '-'} | period: {per or '?'} | "
                    f"value: {raw}{(' ' + unit) if unit else ''}"
                    f"{(' | currency: ' + currency) if currency else ''} | table: {title}")
            ev = self.evidence.add(
                "T", kind="table", text=desc, company=company.lower(), fiscal_year=fy,
                page=page, citation=f"{company.title()} FY{fy} annual report, p.{page}",
            )
            out.append({"id": ev.id, "source": ev.citation, "row": label, "column": col,
                        "period": per, "value": float(value), "raw": raw, "unit": unit,
                        "currency": currency, "table": title})
        if not out:
            return {"rows": [], "note": "no rows matched; try fewer or different words"}
        return {"rows": out}

    def _tool_calculate(self, expression: str, label: str = "") -> dict:
        result = safe_eval(expression)
        shown = round(result, 6)
        ev = self.evidence.add(
            "C", kind="calc", text=f"{label + ': ' if label else ''}{expression} = {shown}",
            citation=f"calculation: {expression}",
        )
        return {"id": ev.id, "expression": expression, "result": shown}
