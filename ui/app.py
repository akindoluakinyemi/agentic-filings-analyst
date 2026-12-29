"""Web UI for the filings agent. Calls the API server-side, so the key never reaches the browser.

Local:  streamlit run ui/app.py   (with ui/.streamlit/secrets.toml or API_URL/API_KEY env vars)
Cloud:  Streamlit Community Cloud, main file ui/app.py, secrets API_URL and API_KEY.
"""

from __future__ import annotations

import os
import re

import requests
import streamlit as st


def _setting(name: str) -> str:
    try:  # st.secrets raises when there is no secrets file (e.g. env-var-only local runs)
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001
        value = None
    return value or os.getenv(name, "")


API_URL = _setting("API_URL")
API_KEY = _setting("API_KEY")
REPO = "https://github.com/akindoluakinyemi/agentic-filings-analyst"
SESSION_LIMIT = 15
EXAMPLES = [
    "How did Ryanair's profit after tax change from FY24 to FY26?",
    "Why did Ryanair miss its 185 million passenger target in FY24?",
    "How many aircraft were in the fleet at the end of March 2025?",
    "What was easyJet's revenue in fiscal 2025?",
]

st.set_page_config(page_title="Filings Agent", page_icon="📑", layout="centered")


def api(method: str, path: str, **kw):
    return requests.request(method, API_URL.rstrip("/") + path,
                            headers={"X-API-Key": API_KEY}, timeout=100, **kw)


@st.cache_data(ttl=300)
def documents() -> list[dict]:
    try:
        return api("GET", "/documents").json()["documents"]
    except Exception:  # noqa: BLE001
        return []


def stats() -> dict | None:
    try:
        return api("GET", "/stats").json()
    except Exception:  # noqa: BLE001
        return None


def link_citations(answer: str, sources: list[dict]) -> str:
    """Turn [T1] into a link to the cited PDF page where one exists."""
    urls = {s["id"]: s.get("url") for s in sources}

    def sub(m: re.Match) -> str:
        ids = re.findall(r"[STC]\d+", m.group(0))
        return "".join(f"[[{i}]]({urls[i]})" if urls.get(i) else f"[{i}]" for i in ids)

    return re.sub(r"\[(?:[STC]\d+)(?:\s*[,;]\s*[STC]\d+)*\]", sub, answer).replace("$", r"\$")


# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("About")
    st.write("An agent that answers questions from company annual reports. Every figure "
             "is checked against the page it cites before the answer is shown.")
    docs = documents()
    if docs:
        st.caption("Reports loaded")
        for d in docs:
            st.write(f"• {d['company'].title()} FY{d['fiscal_year']} ({d['pages']} pages)")
    s = stats()
    if s and s.get("last_7d"):
        w = s["last_7d"]
        st.caption("Last 7 days")
        c1, c2 = st.columns(2)
        c1.metric("Questions", w["questions"])
        c2.metric("Verified", f"{w['verified_rate']:.0%}" if w["verified_rate"] is not None else "–")
        c1.metric("Median time", f"{(w['p50_ms'] or 0) / 1000:.1f}s")
        c2.metric("Cost", f"${w['cost_usd']:.2f}")
    st.markdown(f"[Source code and evaluation]({REPO})")

# --------------------------------------------------------------------------- main

st.title("📑 Filings Agent")
st.caption("Claude on Amazon Bedrock · hybrid search over pgvector · LangGraph · verified citations")

if not API_URL or not API_KEY:
    st.error("API_URL and API_KEY are not configured (see ui/.streamlit/secrets.toml.example).")
    st.stop()

st.session_state.setdefault("asked", 0)
st.session_state.setdefault("question", "")

cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, use_container_width=True):
        st.session_state.question = ex

question = st.text_area("Ask about the reports", key="question", height=80,
                        placeholder="e.g. What final dividend did the board recommend for FY26?")

if st.button("Ask", type="primary", disabled=not question.strip()):
    if st.session_state.asked >= SESSION_LIMIT:
        st.warning("You've reached this session's question limit. Thanks for trying it!")
        st.stop()
    st.session_state.asked += 1
    with st.spinner("Searching the reports, checking figures..."):
        try:
            r = api("POST", "/ask", json={"question": question.strip()})
        except requests.Timeout:
            st.error("That took too long. Try again, or ask something narrower.")
            st.stop()
    if r.status_code == 429:
        st.warning(r.json().get("detail", "Daily limit reached."))
        st.stop()
    if r.status_code != 200:
        st.error(f"Something went wrong ({r.status_code}): {r.text[:300]}")
        st.stop()
    res = r.json()

    if not res["found"]:
        st.info("Not found in the reports")
    elif res["verified"]:
        st.success("Verified: every figure matches a cited source")
    else:
        st.warning("Not fully verified: " + "; ".join(res["problems"]))

    st.markdown(link_citations(res["answer"], res["sources"]))

    if res["sources"]:
        st.subheader("Sources", divider="gray")
        for src in res["sources"]:
            label = f"**[{src['id']}]** {src['citation']}"
            if src.get("url"):
                label += f" · [open page]({src['url']})"
            with st.expander(label.replace("$", r"\$")):
                st.text(src["text"])

    m = st.columns(4)
    m[0].metric("Time", f"{res['latency_ms'] / 1000:.1f}s")
    m[1].metric("Steps", res["steps"])
    m[2].metric("Tokens", f"{res['input_tokens'] + res['output_tokens']:,}")
    m[3].metric("Cost", f"${res['cost_usd']:.3f}" if res.get("cost_usd") is not None else "–")

    with st.expander("How the agent got there"):
        for t in res["trace"]:
            status = "✓" if t["ok"] else "✗"
            st.code(f"{status} {t['tool']}({t['input']}) -> {t['returned'] or '…'}  [{t['ms']} ms]",
                    language="text")
