"""Output models for the LLM and the chart builder.

The chart types the model may choose (``ChartType``) are exactly the ones
``build_chart`` can draw, so the prompt, the validation and the charts stay in step.
"""
from __future__ import annotations

from typing import List, Literal, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field

ChartType = Literal[
    "bar", "horizontal_bar", "grouped_bar", "stacked_bar", "line", "area",
    "pie", "donut", "scatter", "histogram", "box", "heatmap", "treemap",
    "sunburst", "funnel", "waterfall", "table",
]
CHART_TYPES: tuple[str, ...] = ChartType.__args__  # type: ignore[attr-defined]

DEFAULT_COLORS = ["#4e79a7", "#f28e2c", "#e15759", "#76b7b2", "#59a14f",
                  "#edc949", "#af7aa1", "#ff9da7", "#9c755f", "#bab0ab"]


# ─── LLM output models ──────────────────────────────────────────────────────────
class ChartStyle(BaseModel):
    x_axis_label: Optional[str] = Field(None, description="Label for the x-axis, with units")
    y_axis_label: Optional[str] = Field(None, description="Label for the y-axis, with units")
    colors: Optional[List[str]] = Field(None, description="Optional hex colors, colorblind-friendly")


class ChartSpec(BaseModel):
    sql: str = Field(description="One read-only SELECT query that returns the chart's data")
    chart_type: ChartType = Field(description="Which chart to draw from the query result")
    chart_title: str = Field(description="Specific, informative title with units")
    explanation: str = Field(description="One plain-English sentence on what the chart shows")
    style: ChartStyle = Field(default_factory=ChartStyle)


class KPI(BaseModel):
    label: str = Field(description="Short KPI name, e.g. 'Total Revenue'")
    sql: str = Field(description="SELECT query returning exactly one row and one column")
    format: Literal["number", "currency", "percent"] = Field(
        "number", description="'percent' means the query returns a fraction such as 0.42")


class AnalysisPlan(BaseModel):
    """Everything the analyst returns for one question."""

    question_understanding: str = Field("", description="Brief restatement of what is being asked")
    kpis: List[KPI] = Field(default_factory=list, description="0-4 headline numbers")
    visualizations: List[ChartSpec] = Field(default_factory=list, description="1-3 charts")
    insight: str = Field("", description="Concise business takeaway from the results")
    drivers: str = Field("", description="Likely reasons behind the pattern")
    recommendations: str = Field("", description="Specific, actionable next steps")
    next_questions: List[str] = Field(default_factory=list, description="2-3 follow-up questions")
    error: Optional[str] = Field(
        None, description="Set only if the question cannot be answered from this data, explaining why")


class SQLFix(BaseModel):
    sql: str = Field(description="The corrected read-only SELECT query")


class Narrative(BaseModel):
    """Insight written after the queries have run, from the actual numbers."""

    insight: str = Field(description="Concise business takeaway that cites the actual numbers")
    drivers: str = Field(description="Likely reasons behind the pattern")
    recommendations: str = Field(description="Specific, actionable next steps")


# ─── Formatting ─────────────────────────────────────────────────────────────────
def format_kpi(value, fmt: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "–"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if fmt == "currency":
        return f"${num:,.0f}" if abs(num) >= 100 else f"${num:,.2f}"
    if fmt == "percent":
        return f"{num * 100:.1f}%" if abs(num) <= 1 else f"{num:.1f}%"
    return f"{num:,.0f}" if num == int(num) else f"{num:,.2f}"


# ─── Charts ─────────────────────────────────────────────────────────────────────
def pretty_label(name) -> str:
    """'net_revenue' -> 'Net Revenue', 'return_rate_pct' -> 'Return Rate %'."""
    text = str(name)
    if "_" not in text and not text.islower():
        return text
    words = text.replace("_", " ").split()
    words = ["%" if w.lower() == "pct" else w.upper() if w.lower() in ("id", "usd", "aov", "kpi") else w.capitalize()
             for w in words]
    return " ".join(words)


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _category_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _numeric_cols(df)]


def _x_and_values(df: pd.DataFrame):
    """First non-numeric column as x (or first column), remaining numeric columns as values."""
    cats = _category_cols(df)
    x = cats[0] if cats else df.columns[0]
    values = [c for c in _numeric_cols(df) if c != x]
    return x, values


def build_chart(df: pd.DataFrame, chart_type: str, config: ChartStyle | dict | None = None) -> Optional[go.Figure]:
    """Build a Plotly figure for ``chart_type``. Returns None for 'table' or data that cannot be charted."""
    if df is None or df.empty or chart_type == "table" or df.shape[1] == 0:
        return None
    if isinstance(config, dict):
        config = ChartStyle(**{k: v for k, v in config.items() if k in ChartStyle.model_fields})
    config = config or ChartStyle()
    colors = config.colors or DEFAULT_COLORS
    df = df.rename(columns=pretty_label)  # net_revenue -> Net Revenue in axes and legends
    x, values = _x_and_values(df)
    cats = _category_cols(df)
    try:
        fig = _build(df, chart_type, x, values, cats, colors)
    except Exception:
        return None
    if fig is None:
        return None
    if chart_type == "horizontal_bar":
        fig.update_yaxes(autorange="reversed")  # keep the query's ranking: first row on top
    fig.update_layout(template="plotly_white", font=dict(family="Arial", size=12),
                      margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    if config.x_axis_label:
        fig.update_xaxes(title_text=config.x_axis_label)
    if config.y_axis_label:
        fig.update_yaxes(title_text=config.y_axis_label)
    return fig


def _build(df, chart_type, x, values, cats, colors):
    seq = dict(color_discrete_sequence=colors)
    if chart_type in ("bar", "horizontal_bar"):
        if not values:
            return None
        if len(values) > 1:  # several measures -> grouped bars
            long = df.melt(id_vars=x, value_vars=values, var_name="measure", value_name="value")
            return px.bar(long, x=x, y="value", color="measure", barmode="group", **seq)
        if chart_type == "horizontal_bar":
            return px.bar(df, x=values[0], y=x, orientation="h", **seq)
        return px.bar(df, x=x, y=values[0], **seq)

    if chart_type in ("grouped_bar", "stacked_bar"):
        mode = "group" if chart_type == "grouped_bar" else "stack"
        if len(cats) >= 2 and values:  # [x, series, value]
            return px.bar(df, x=cats[0], y=values[0], color=cats[1], barmode=mode, **seq)
        if values:
            long = df.melt(id_vars=x, value_vars=values, var_name="measure", value_name="value")
            return px.bar(long, x=x, y="value", color="measure", barmode=mode, **seq)
        return None

    if chart_type in ("line", "area"):
        draw = px.line if chart_type == "line" else px.area
        first = df.columns[0]
        if len(cats) >= 2 and values:  # [date, series, value]
            return draw(df, x=cats[0], y=values[0], color=cats[1], **seq)
        ys = [c for c in _numeric_cols(df) if c != first]
        if not ys:
            return None
        if len(ys) > 1:
            long = df.melt(id_vars=first, value_vars=ys, var_name="measure", value_name="value")
            return draw(long, x=first, y="value", color="measure", **seq)
        return draw(df, x=first, y=ys[0], **seq)

    if chart_type in ("pie", "donut"):
        if not values:
            return None
        return px.pie(df, names=x, values=values[0], hole=0.45 if chart_type == "donut" else 0, **seq)

    if chart_type == "scatter":
        nums = _numeric_cols(df)
        if len(nums) < 2:
            return None
        label = cats[0] if cats else None
        return px.scatter(df, x=nums[0], y=nums[1], hover_name=label, **seq)

    if chart_type == "histogram":
        nums = _numeric_cols(df)
        if not nums:
            return None
        return px.histogram(df, x=nums[-1], **seq)

    if chart_type == "box":
        nums = _numeric_cols(df)
        if not nums:
            return None
        return px.box(df, x=cats[0] if cats else None, y=nums[-1], **seq)

    if chart_type == "heatmap":
        if len(cats) >= 2 and values:
            grid = df.pivot_table(index=cats[1], columns=cats[0], values=values[0], aggfunc="sum")
        elif values:
            grid = df.set_index(x)[values]
        else:
            return None
        return px.imshow(grid, aspect="auto", color_continuous_scale="Blues", text_auto=".3s")

    if chart_type in ("treemap", "sunburst"):
        if not cats or not values:
            return None
        draw = px.treemap if chart_type == "treemap" else px.sunburst
        return draw(df, path=cats[:3], values=values[0], **seq)

    if chart_type == "funnel":
        if not values:
            return None
        return px.funnel(df, x=values[0], y=x, **seq)

    if chart_type == "waterfall":
        if not values:
            return None
        return go.Figure(go.Waterfall(x=df[x].astype(str), y=df[values[0]],
                                      increasing=dict(marker_color=colors[4 % len(colors)]),
                                      decreasing=dict(marker_color=colors[2 % len(colors)])))
    return None
