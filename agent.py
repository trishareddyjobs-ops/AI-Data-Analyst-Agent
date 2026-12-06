"""The analyst pipeline: question -> plan (SQL + charts) -> run SQL (self-correcting) -> insight.

1. The LLM reads the schema and the question and returns a plan: KPI queries,
   chart queries and chart types (``AnalysisPlan``).
2. Every query is validated as read-only and run. If one fails, the error is sent
   back to the LLM, which corrects the query (up to ``MAX_FIX_ATTEMPTS`` times).
3. The LLM writes the insight, root cause and recommendations from the real
   query results, so the narrative is grounded in the actual numbers.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Type, TypeVar

import pandas as pd
from pydantic import BaseModel

from db import DataSource, UnsafeSQLError
from tools import AnalysisPlan, Narrative, SQLFix, format_kpi

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.txt"
DEFAULT_MODEL = "gpt-4o-mini"
MAX_FIX_ATTEMPTS = 2
HISTORY_TURNS = 3
PREVIEW_ROWS = 25

M = TypeVar("M", bound=BaseModel)
# A function that sends (system, user) text to an LLM and returns a filled-in model.
StructuredLLM = Callable[[Type[M], str, str], M]


def openai_llm(model: Optional[str] = None, api_key: Optional[str] = None, temperature: float = 0) -> StructuredLLM:
    """Structured-output caller backed by OpenAI through LangChain."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    chat = ChatOpenAI(model=model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
                      api_key=api_key or os.getenv("OPENAI_API_KEY"), temperature=temperature)

    def call(schema: Type[M], system: str, user: str) -> M:
        runnable = chat.with_structured_output(schema, method="function_calling")
        return runnable.invoke([SystemMessage(content=system), HumanMessage(content=user)])

    return call


@dataclass
class ChartResult:
    title: str
    explanation: str
    chart_type: str
    config: dict
    sql: str
    data: Optional[pd.DataFrame] = None
    error: Optional[str] = None
    fixed: bool = False  # True if the SQL was corrected after an error


@dataclass
class KPIResult:
    label: str
    sql: str
    format: str
    value: Optional[str] = None
    error: Optional[str] = None


@dataclass
class Analysis:
    question: str
    understanding: str = ""
    kpis: list[KPIResult] = field(default_factory=list)
    charts: list[ChartResult] = field(default_factory=list)
    insight: str = ""
    drivers: str = ""
    recommendations: str = ""
    next_questions: list[str] = field(default_factory=list)
    error: Optional[str] = None

    def history_entry(self) -> str:
        sqls = "\n".join(f"  - {c.title}: {c.sql}" for c in self.charts if not c.error)
        return f"Q: {self.question}\nSQL used:\n{sqls or '  (none)'}\nAnswer: {self.insight}"


class Analyst:
    def __init__(self, source: DataSource, llm: Optional[StructuredLLM] = None,
                 prompt_path: Path = PROMPT_PATH):
        self.source = source
        self.llm = llm or openai_llm()
        self.system_prompt = prompt_path.read_text(encoding="utf-8").replace("{dialect}", source.dialect)
        self._schema: Optional[str] = None

    @property
    def schema(self) -> str:
        if self._schema is None:  # read once per data source, not on every question
            self._schema = self.source.schema_summary()
        return self._schema

    # ── public ──────────────────────────────────────────────────────────────────
    def analyze(self, question: str, history: Optional[list[Analysis]] = None) -> Analysis:
        result = Analysis(question=question)
        try:
            plan = self.llm(AnalysisPlan, self.system_prompt, self._plan_message(question, history or []))
        except Exception as exc:  # network, auth, rate limit, malformed output
            log.exception("Planning call failed")
            result.error = f"The AI model could not be reached or returned an unusable answer: {exc}"
            return result

        result.understanding = plan.question_understanding
        result.next_questions = plan.next_questions[:3]
        if plan.error and not plan.visualizations:
            result.error = plan.error
            return result
        if not plan.visualizations and not plan.kpis:
            result.error = "The model did not propose any queries for this question. Try rephrasing it."
            return result

        for kpi in plan.kpis[:4]:
            result.kpis.append(self._run_kpi(kpi.label, kpi.sql, kpi.format))
        for viz in plan.visualizations[:3]:
            df, sql, err, fixed = self._run_with_fixes(viz.sql, question)
            result.charts.append(ChartResult(
                title=viz.chart_title, explanation=viz.explanation, chart_type=viz.chart_type,
                config=viz.style.model_dump(), sql=sql, data=df, error=err, fixed=fixed))

        self._write_narrative(result)
        return result

    # ── steps ───────────────────────────────────────────────────────────────────
    def _plan_message(self, question: str, history: list[Analysis]) -> str:
        parts = [f"DATABASE SCHEMA\n{self.schema}"]
        earlier = [h for h in history if not h.error][-HISTORY_TURNS:]
        if earlier:
            parts.append("EARLIER IN THIS CONVERSATION\n" + "\n\n".join(h.history_entry() for h in earlier))
        parts.append(f"QUESTION\n{question}")
        return "\n\n".join(parts)

    def _run_with_fixes(self, sql: str, question: str):
        """Run a query; on failure ask the LLM to correct it. Returns (df, final_sql, error, fixed)."""
        current, fixed = sql, False
        for attempt in range(MAX_FIX_ATTEMPTS + 1):
            try:
                return self.source.run_query(current), current, None, fixed
            except UnsafeSQLError as exc:
                error = str(exc)
            except Exception as exc:
                error = str(exc).splitlines()[0][:500]
            log.info("Query failed (attempt %d): %s", attempt + 1, error)
            if attempt == MAX_FIX_ATTEMPTS:
                return None, current, error, fixed
            try:
                fix = self.llm(SQLFix, self.system_prompt,
                               f"DATABASE SCHEMA\n{self.schema}\n\nQUESTION\n{question}\n\n"
                               f"This query failed:\n{current}\n\nError:\n{error}\n\n"
                               "Return a corrected read-only query that answers the same thing.")
            except Exception as exc:
                return None, current, f"{error} (automatic fix failed: {exc})", fixed
            if not fix.sql or fix.sql.strip() == current.strip():
                return None, current, error, fixed
            current, fixed = fix.sql, True
        return None, current, "Query failed.", fixed

    def _run_kpi(self, label: str, sql: str, fmt: str) -> KPIResult:
        df, final_sql, err, _ = self._run_with_fixes(sql, f"KPI: {label}")
        kpi = KPIResult(label=label, sql=final_sql, format=fmt, error=err)
        if df is not None:
            if df.empty or df.shape[1] == 0:
                kpi.error = "Query returned no value."
            else:
                kpi.value = format_kpi(df.iat[0, 0], fmt)
        return kpi

    def _write_narrative(self, result: Analysis) -> None:
        blocks = []
        for k in result.kpis:
            blocks.append(f"KPI {k.label}: {k.value if k.value else 'unavailable'}")
        for c in result.charts:
            if c.data is not None:
                preview = c.data.head(PREVIEW_ROWS).to_string(index=False, max_colwidth=40)
                more = f"\n... ({len(c.data)} rows total)" if len(c.data) > PREVIEW_ROWS else ""
                blocks.append(f"CHART '{c.title}'\n{preview}{more}")
            else:
                blocks.append(f"CHART '{c.title}': query failed ({c.error})")
        if not any(c.data is not None for c in result.charts) and not any(k.value for k in result.kpis):
            result.error = "None of the queries could be run, so there are no results to explain."
            return
        try:
            story = self.llm(Narrative, self.system_prompt,
                             f"QUESTION\n{result.question}\n\nQUERY RESULTS\n" + "\n\n".join(blocks) +
                             "\n\nUsing only these results, write the insight (cite the key numbers), "
                             "the likely root causes, and specific recommendations. Plain, non-technical "
                             "language. If results are limited, say so instead of guessing.")
            result.insight = story.insight
            result.drivers = story.drivers
            result.recommendations = story.recommendations
        except Exception as exc:
            log.exception("Narrative call failed")
            result.insight = f"(Charts are ready, but the written summary failed: {exc})"
