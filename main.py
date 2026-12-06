"""Command-line version of the AI Data Analyst Agent.

    python main.py                     # sample e-commerce data
    python main.py --csv path/to/dir   # every CSV in a folder
    python main.py --mysql             # MySQL settings from .env

Charts open in your browser; tables and text print in the terminal.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from agent import Analyst
from db import DuckDBSource, MySQLSource
from tools import build_chart

SAMPLE_DIR = Path(__file__).resolve().parent / "data" / "sample"


def build_source(args):
    if args.mysql:
        return MySQLSource(os.getenv("DB_HOST", "localhost"), os.getenv("DB_USER", ""),
                           os.getenv("DB_PASSWORD", ""), os.getenv("DB_NAME", ""),
                           int(os.getenv("DB_PORT") or 3306))
    folder = Path(args.csv) if args.csv else SAMPLE_DIR
    return DuckDBSource.from_csv_dir(folder, label="sample e-commerce data" if not args.csv else None)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask business questions about your data.")
    parser.add_argument("--csv", help="folder of CSV files to analyze (default: bundled sample data)")
    parser.add_argument("--mysql", action="store_true", help="use the MySQL settings in .env")
    parser.add_argument("--no-charts", action="store_true", help="print tables instead of opening charts")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in your environment or .env file first.")

    source = build_source(args)
    analyst = Analyst(source)
    history = []
    print(f"AI Data Analyst Agent, connected to {source.label}. Type 'exit' to quit.")

    while True:
        question = input("\n📥 Ask a business question: ").strip()
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not question:
            continue
        result = analyst.analyze(question, history=history)
        history.append(result)

        if result.error:
            print(f"\n⚠️  {result.error}")
            continue
        for k in result.kpis:
            print(f"  {k.label}: {k.value if k.value else 'n/a (' + str(k.error) + ')'}")
        for chart in result.charts:
            print(f"\n📊 {chart.title}\n   {chart.explanation}\n   SQL: {chart.sql}")
            if chart.error:
                print(f"   ❌ {chart.error}")
                continue
            print(chart.data.head(15).to_string(index=False))
            fig = None if args.no_charts else build_chart(chart.data, chart.chart_type, chart.config)
            if fig is not None:
                fig.show()
        print(f"\n💡 {result.insight}")
        if result.drivers:
            print(f"🔍 Why: {result.drivers}")
        if result.recommendations:
            print(f"✅ {result.recommendations}")
        for q in result.next_questions:
            print(f"   🔄 {q}")


if __name__ == "__main__":
    main()
