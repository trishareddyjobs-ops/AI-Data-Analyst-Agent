"""Streamlit web app: ask business questions about your data in plain English."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import DEFAULT_MODEL, Analysis, Analyst, openai_llm
from db import DataSource, DuckDBSource, MySQLSource, parse_date_columns
from tools import build_chart

load_dotenv()
logging.basicConfig(level=logging.INFO)

SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample"
EXAMPLES = [
    "How has monthly revenue trended over the last two years, and which months peak?",
    "Which product categories bring in the most revenue and profit margin?",
    "Compare revenue and average order value across regions and sales channels.",
    "Which products have the highest return rates?",
]

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")


def secret(name: str) -> str | None:
    """Read a setting from the environment / .env, then from Streamlit secrets (for Streamlit Cloud)."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def sample_tables():
    import pandas as pd
    return parse_date_columns({f.stem: pd.read_csv(f) for f in sorted(SAMPLE_DIR.glob("*.csv"))})


# ─── Session state ──────────────────────────────────────────────────────────────
st.session_state.setdefault("history", [])       # list[Analysis]
st.session_state.setdefault("pending", None)     # question waiting to run (from a follow-up button)
st.session_state.setdefault("source_key", None)
st.session_state.setdefault("source", None)
st.session_state.setdefault("analyst_key", None)
st.session_state.setdefault("analyst", None)


def set_source(key: str, build) -> DataSource | None:
    """Keep one data source per session; rebuild (and reset the conversation) when it changes."""
    if st.session_state.source_key != key:
        try:
            st.session_state.source = build()
        except Exception as exc:
            st.session_state.source = None
            st.sidebar.error(f"Could not load the data: {exc}")
        st.session_state.source_key = key
        st.session_state.history = []
    return st.session_state.source


# ─── Sidebar: settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = secret("OPENAI_API_KEY") or st.text_input(
        "OpenAI API key", type="password", help="Used only for this session. Not stored.")
    model = st.text_input("Model", value=secret("OPENAI_MODEL") or DEFAULT_MODEL)

    st.header("🗂️ Data source")
    choice = st.radio("Choose data", ["Sample e-commerce data", "Upload CSV files", "MySQL database"],
                      label_visibility="collapsed")

    source: DataSource | None = None
    if choice == "Sample e-commerce data":
        source = set_source("sample", lambda: DuckDBSource(
            {k: v.copy() for k, v in sample_tables().items()}, label="sample e-commerce data"))
    elif choice == "Upload CSV files":
        files = st.file_uploader("CSV files (one table per file)", type="csv", accept_multiple_files=True)
        if files:
            sig = "upload:" + hashlib.md5("|".join(f"{f.name}:{f.size}" for f in files).encode()).hexdigest()
            source = set_source(sig, lambda: DuckDBSource.from_uploads(files))
    else:
        with st.form("mysql"):
            host = st.text_input("Host", value=secret("DB_HOST") or "localhost")
            port = st.number_input("Port", value=int(secret("DB_PORT") or 3306), step=1)
            user = st.text_input("User (read-only user recommended)", value=secret("DB_USER") or "")
            password = st.text_input("Password", type="password", value=secret("DB_PASSWORD") or "")
            database = st.text_input("Database", value=secret("DB_NAME") or "")
            connect = st.form_submit_button("Connect")
        if connect or str(st.session_state.source_key).startswith("mysql:"):
            sig = f"mysql:{user}@{host}:{port}/{database}"
            source = set_source(sig, lambda: MySQLSource(host, user, password, database, int(port)))

    if source is not None:
        st.success(f"Connected to {source.label}")
        with st.expander("View schema"):
            st.code(source.schema_summary(), language="text")
    if st.session_state.history and st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.rerun()


# ─── Rendering ──────────────────────────────────────────────────────────────────
def render(analysis: Analysis, idx: int) -> None:
    st.markdown(f"### ❓ {analysis.question}")
    if analysis.understanding:
        st.caption(analysis.understanding)
    if analysis.error:
        st.warning(analysis.error)

    shown = [k for k in analysis.kpis if k.value]
    if shown:
        for col, k in zip(st.columns(len(shown)), shown):
            col.metric(k.label, k.value)

    if analysis.insight:
        st.markdown(f"**💡 Insight:** {analysis.insight}")
    if analysis.drivers:
        st.markdown(f"**🔍 Why:** {analysis.drivers}")

    for j, chart in enumerate(analysis.charts):
        st.markdown(f"#### 📊 {chart.title}")
        st.caption(chart.explanation)
        if chart.error:
            st.error(f"This query could not be run: {chart.error}")
        elif chart.data is not None:
            if chart.data.empty:
                st.info("The query ran but returned no rows.")
            else:
                fig = build_chart(chart.data, chart.chart_type, chart.config)
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", key=f"chart_{idx}_{j}")
                else:
                    st.dataframe(chart.data, width="stretch", hide_index=True)
        c1, c2 = st.columns([4, 1])
        with c1.expander("🧾 Show SQL" + ("  (auto-corrected)" if chart.fixed else "")):
            st.code(chart.sql, language="sql")
            if chart.data is not None and not chart.data.empty:
                st.dataframe(chart.data, width="stretch", hide_index=True)
        if chart.data is not None and not chart.data.empty:
            c2.download_button("⬇️ CSV", chart.data.to_csv(index=False).encode(),
                               file_name=f"{chart.title[:50].strip().replace(' ', '_')}.csv",
                               mime="text/csv", key=f"dl_{idx}_{j}")

    failed_kpis = [k for k in analysis.kpis if k.error]
    if analysis.kpis:
        with st.expander("🧾 KPI SQL"):
            for k in analysis.kpis:
                st.markdown(f"**{k.label}**" + (f" (failed: {k.error})" if k.error else ""))
                st.code(k.sql, language="sql")
    if failed_kpis and not shown:
        st.caption("KPI queries failed; see KPI SQL above.")

    if analysis.recommendations:
        st.markdown(f"**✅ Recommendations:** {analysis.recommendations}")
    if analysis.next_questions:
        st.markdown("**🔄 Follow-up questions** (click to ask)")
        for j, q in enumerate(analysis.next_questions):
            if st.button(q, key=f"fu_{idx}_{j}"):
                st.session_state.pending = q
                st.rerun()
    st.divider()


# ─── Main page ──────────────────────────────────────────────────────────────────
st.title("📊 AI Data Analyst Agent")
st.write("Ask a business question in plain English. The agent writes the SQL, runs it read-only, "
         "draws the charts and explains what the numbers mean.")

if not api_key:
    st.info("Add your OpenAI API key in the sidebar (or in a `.env` file) to start.")
    st.stop()
if source is None:
    st.info("Choose or connect a data source in the sidebar to start.")
    st.stop()

analyst_key = f"{st.session_state.source_key}|{model}|{hashlib.md5(api_key.encode()).hexdigest()}"
if st.session_state.analyst_key != analyst_key:
    st.session_state.analyst = Analyst(source, llm=openai_llm(model=model, api_key=api_key))
    st.session_state.analyst_key = analyst_key
analyst: Analyst = st.session_state.analyst

if not st.session_state.history and choice == "Sample e-commerce data":
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex_{i}"):
            st.session_state.pending = q
            st.rerun()

for i, past in enumerate(st.session_state.history):
    render(past, i)

with st.form("ask", clear_on_submit=True):
    label = "Ask a follow-up question" if st.session_state.history else "Ask a business question"
    typed = st.text_area(label, height=90,
                         placeholder="e.g. Which regions grew fastest in 2025, and in which categories?")
    asked = st.form_submit_button("Analyze", type="primary")

question = st.session_state.pending or (typed.strip() if asked else "")
if asked and not typed.strip() and not st.session_state.pending:
    st.warning("Please type a question.")
if question:
    st.session_state.pending = None
    with st.spinner("Writing SQL, running queries and analyzing results…"):
        result = analyst.analyze(question, history=st.session_state.history)
    st.session_state.history.append(result)
    st.rerun()
