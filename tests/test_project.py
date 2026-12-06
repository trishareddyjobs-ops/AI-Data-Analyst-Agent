"""Tests that run without an OpenAI key: the LLM is replaced by a scripted fake."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import Analyst  # noqa: E402
from db import DuckDBSource, UnsafeSQLError, table_name_from_file, validate_sql  # noqa: E402
from tools import (CHART_TYPES, AnalysisPlan, KPI, Narrative, SQLFix,  # noqa: E402
                   ChartSpec, format_kpi, build_chart)

SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="module")
def source():
    return DuckDBSource.from_csv_dir(SAMPLE, label="sample")


# ─── SQL guard ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("sql", [
    "SELECT * FROM orders",
    "select count(*) from orders;",
    "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
    "SELECT 'please drop table' AS note",           # keywords inside strings are fine
    "SELECT REPLACE(status, 'a', 'b') FROM orders",
])
def test_safe_sql_allowed(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "UPDATE orders SET status = 'x'",
    "INSERT INTO orders VALUES (1)",
    "DROP TABLE orders",
    "TRUNCATE orders",
    "SELECT 1; DROP TABLE orders",
    "SELECT * INTO OUTFILE '/tmp/x' FROM orders",
    "SELECT * FROM read_csv('/etc/passwd')",
    "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
    "",
])
def test_unsafe_sql_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_duckdb_cannot_read_files(source):
    with pytest.raises(Exception):
        source.con.execute("SELECT * FROM read_csv_auto('/etc/hostname')").fetchall()


# ─── Data source ────────────────────────────────────────────────────────────────
def test_sample_data_loads(source):
    assert set(source.tables) == {"customers", "products", "orders", "order_items"}
    schema = source.schema_summary()
    assert "order_date TIMESTAMP" in schema and "Sample rows" in schema


def test_row_cap(source):
    assert len(source.run_query("SELECT * FROM order_items", max_rows=50)) == 50


def test_table_names():
    assert table_name_from_file("Sales Data 2024.csv") == "sales_data_2024"
    assert table_name_from_file("2024-orders.csv") == "t_2024_orders"


# ─── Charts ─────────────────────────────────────────────────────────────────────
SHAPES = {
    "two": pd.DataFrame({"region": ["East", "West", "South"], "revenue": [10.0, 20.0, 15.0]}),
    "series": pd.DataFrame({"month": ["Jan", "Jan", "Feb", "Feb"], "channel": ["Web", "App"] * 2,
                            "revenue": [1, 2, 3, 4]}),
    "multi": pd.DataFrame({"month": pd.date_range("2024-01-01", periods=4, freq="MS"),
                           "revenue": [1, 2, 3, 4], "profit": [0.5, 1, 1.2, 2]}),
    "nums": pd.DataFrame({"product": list("abcd"), "price": [1, 2, 3, 4], "units": [4, 3, 2, 1]}),
    "hier": pd.DataFrame({"category": ["A", "A", "B"], "sub": ["x", "y", "z"], "sales": [1, 2, 3]}),
}
BEST_SHAPE = {"grouped_bar": "series", "stacked_bar": "series", "line": "multi", "area": "multi",
              "scatter": "nums", "histogram": "nums", "box": "nums", "heatmap": "series",
              "treemap": "hier", "sunburst": "hier"}


@pytest.mark.parametrize("chart_type", [c for c in CHART_TYPES if c != "table"])
def test_every_chart_type_draws(chart_type):
    df = SHAPES[BEST_SHAPE.get(chart_type, "two")]
    assert build_chart(df, chart_type) is not None, chart_type


def test_table_and_empty_return_none():
    assert build_chart(SHAPES["two"], "table") is None
    assert build_chart(pd.DataFrame(), "bar") is None


def test_unusable_data_falls_back_to_none():
    text_only = pd.DataFrame({"a": ["x"], "b": ["y"]})
    assert build_chart(text_only, "bar") is None


def test_pretty_labels_and_ranking():
    from tools import pretty_label
    assert pretty_label("net_revenue") == "Net Revenue"
    assert pretty_label("return_rate_pct") == "Return Rate %"
    fig = build_chart(SHAPES["two"], "horizontal_bar")
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.xaxis.title.text == "Revenue"


def test_kpi_format():
    assert format_kpi(1234567.8, "currency") == "$1,234,568"
    assert format_kpi(0.4237, "percent") == "42.4%"
    assert format_kpi(6000, "number") == "6,000"
    assert format_kpi(None, "number") == "–"


# ─── Agent pipeline with a fake LLM ─────────────────────────────────────────────
class FakeLLM:
    """Returns scripted answers per output type and records every call."""

    def __init__(self, plan: AnalysisPlan, fixes=None):
        self.plan, self.fixes, self.calls = plan, list(fixes or []), []

    def __call__(self, schema, system, user):
        self.calls.append((schema.__name__, user))
        if schema is AnalysisPlan:
            return self.plan
        if schema is SQLFix:
            return SQLFix(sql=self.fixes.pop(0))
        if schema is Narrative:
            return Narrative(insight="Home & Kitchen leads revenue.", drivers="Higher prices.",
                             recommendations="Promote it.")
        raise AssertionError(schema)


REVENUE_SQL = ("SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue "
               "FROM order_items oi JOIN products p USING (product_id) GROUP BY 1 ORDER BY 2 DESC")


def make_plan(sql=REVENUE_SQL, chart="bar"):
    return AnalysisPlan(
        question_understanding="Revenue by category",
        kpis=[KPI(label="Orders", sql="SELECT COUNT(*) FROM orders", format="number")],
        visualizations=[ChartSpec(sql=sql, chart_type=chart, chart_title="Revenue by Category (USD)",
                                      explanation="Revenue per category.")],
        next_questions=["Which products drive it?"],
    )


def test_pipeline_happy_path(source):
    llm = FakeLLM(make_plan())
    result = Analyst(source, llm=llm).analyze("Revenue by category?")
    assert result.error is None
    assert result.kpis[0].value == "6,000"
    chart = result.charts[0]
    assert chart.error is None and not chart.fixed and len(chart.data) == 5
    assert result.insight.startswith("Home")
    # The narrative is written after the queries, from the actual numbers.
    narrative_prompt = [u for name, u in llm.calls if name == "Narrative"][0]
    assert "Home & Kitchen" in narrative_prompt


def test_pipeline_self_corrects_bad_sql(source):
    llm = FakeLLM(make_plan(sql="SELECT category, SUM(revenue) FROM products GROUP BY 1"), fixes=[REVENUE_SQL])
    chart = Analyst(source, llm=llm).analyze("Revenue by category?").charts[0]
    assert chart.fixed and chart.error is None and chart.sql == REVENUE_SQL


def test_pipeline_blocks_and_reports_unsafe_sql(source):
    llm = FakeLLM(make_plan(sql="DELETE FROM orders"), fixes=["DROP TABLE orders", "DELETE FROM orders"])
    chart = Analyst(source, llm=llm).analyze("delete everything").charts[0]
    assert chart.error and chart.data is None
    assert source.run_query("SELECT COUNT(*) AS n FROM orders").n[0] == 6000  # nothing changed


def test_pipeline_handles_model_error(source):
    plan = AnalysisPlan(error="The data has no marketing spend, so ROI cannot be calculated.")
    result = Analyst(source, llm=FakeLLM(plan)).analyze("What is our marketing ROI?")
    assert result.error.startswith("The data has no marketing")
    assert result.charts == []


def test_pipeline_handles_llm_failure(source):
    def broken(schema, system, user):
        raise RuntimeError("401 invalid api key")
    result = Analyst(source, llm=broken).analyze("anything")
    assert "401" in result.error


def test_follow_up_gets_history(source):
    llm = FakeLLM(make_plan())
    analyst = Analyst(source, llm=llm)
    first = analyst.analyze("Revenue by category?")
    analyst.analyze("Now split that by region", history=[first])
    last_plan_prompt = [u for name, u in llm.calls if name == "AnalysisPlan"][-1]
    assert "EARLIER IN THIS CONVERSATION" in last_plan_prompt and "Revenue by category?" in last_plan_prompt


# ─── Streamlit app smoke tests ──────────────────────────────────────────────────
def test_app_asks_for_key(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("API key" in i.value for i in at.info)


def test_app_sample_data_has_real_dates(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    app_source = at.session_state["source"]
    df = app_source.run_query("SELECT YEAR(order_date) AS yr, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY 1")
    assert list(df.yr) == [2024, 2025]


def test_app_renders_an_analysis(monkeypatch, source):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.chdir(ROOT)
    analysis = Analyst(source, llm=FakeLLM(make_plan())).analyze("Revenue by category?")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.session_state["history"] = [analysis]
    at.run()
    assert not at.exception
    assert any("Revenue by category?" in m.value for m in at.markdown)
    assert any(b.label == "Which products drive it?" for b in at.button)
    assert at.metric[0].value == "6,000"
