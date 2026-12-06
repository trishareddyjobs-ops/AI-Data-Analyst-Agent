"""Data sources the agent can query, plus the SQL safety guard.

Two kinds of source share one interface:

* ``DuckDBSource``: CSV files (the bundled sample dataset or files the user uploads),
  loaded into an in-memory DuckDB database. Needs no database server.
* ``MySQLSource``: an existing MySQL database, queried in a read-only session.

Every query, whatever the source, goes through ``validate_sql`` first, so only a
single read-only SELECT / WITH statement ever reaches the database.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

MAX_ROWS = 5_000          # cap on rows returned to the app per query
SAMPLE_ROWS = 3           # example rows per table shown to the LLM
QUERY_TIMEOUT_MS = 30_000  # MySQL statement timeout


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only query."""


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|rename|grant|revoke|merge|"
    r"call|exec|execute|attach|detach|copy|export|import|pragma|install|load|"
    r"lock|unlock|handler|into|outfile|dumpfile|load_file|read_csv|read_csv_auto|"
    r"read_parquet|read_json|read_text|read_blob|glob|sleep|benchmark)\b",
    re.IGNORECASE,
)


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out comments and quoted strings so keyword checks only see real SQL."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"(--|#)[^\n]*", " ", sql)
    sql = re.sub(r"'(?:[^'\\]|\\.|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"\\]|\\.)*"', '""', sql)
    return sql


def validate_sql(sql: str) -> str:
    """Return the cleaned query if it is one read-only SELECT/WITH statement, else raise."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")
    cleaned = sql.strip().rstrip(";").strip()
    bare = _strip_literals_and_comments(cleaned).strip()
    if ";" in bare:
        raise UnsafeSQLError("Only one SQL statement is allowed.")
    first_word = bare.split(None, 1)[0].lower() if bare else ""
    if first_word not in ("select", "with"):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    match = _FORBIDDEN.search(bare)
    if match:
        raise UnsafeSQLError(f"Keyword '{match.group(1).upper()}' is not allowed in a read-only query.")
    return cleaned


def table_name_from_file(filename: str) -> str:
    """'Sales Data 2024.csv' -> 'sales_data_2024'."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", Path(filename).stem).strip("_").lower()
    if not name:
        name = "table"
    if name[0].isdigit():
        name = f"t_{name}"
    return name


class DataSource(ABC):
    """Common interface for anything the agent can query."""

    dialect: str = "SQL"
    label: str = "data source"

    @abstractmethod
    def schema_summary(self) -> str:
        """Tables, columns with types, keys and a few sample rows, for the LLM."""

    @abstractmethod
    def _execute(self, sql: str, max_rows: int) -> pd.DataFrame:
        """Run an already-validated query."""

    def run_query(self, sql: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
        return self._execute(validate_sql(sql), max_rows)


class DuckDBSource(DataSource):
    """CSV files loaded into an in-memory DuckDB database."""

    dialect = "DuckDB (PostgreSQL-like SQL)"

    def __init__(self, tables: dict[str, pd.DataFrame], label: str = "CSV files"):
        import duckdb

        if not tables:
            raise ValueError("No tables to load.")
        self.label = label
        self.con = duckdb.connect(database=":memory:")
        for name, df in tables.items():
            self.con.register(f"_src_{name}", df)
            self.con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM "_src_{name}"')
            self.con.unregister(f"_src_{name}")
        # From here on, queries cannot read or write files on the machine.
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")
        self.tables = list(tables)

    @classmethod
    def from_csv_dir(cls, folder: str | Path, label: str | None = None) -> "DuckDBSource":
        folder = Path(folder)
        files = sorted(folder.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {folder}")
        tables = {table_name_from_file(f.name): pd.read_csv(f) for f in files}
        return cls(parse_date_columns(tables), label=label or folder.name)

    @classmethod
    def from_uploads(cls, uploads) -> "DuckDBSource":
        """Build from Streamlit UploadedFile objects (anything with .name and file-like reading)."""
        tables = {}
        for up in uploads:
            name = table_name_from_file(up.name)
            base, n = name, 2
            while name in tables:
                name, n = f"{base}_{n}", n + 1
            tables[name] = pd.read_csv(up)
        return cls(parse_date_columns(tables), label="uploaded CSV files")

    def schema_summary(self) -> str:
        parts = []
        for table in self.tables:
            cols = self.con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position", [table]
            ).fetchall()
            n = self.con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            col_text = ", ".join(f"{c} {t}" for c, t in cols)
            sample = self.con.execute(f'SELECT * FROM "{table}" LIMIT {SAMPLE_ROWS}').df()
            parts.append(
                f"Table {table} ({n:,} rows): {col_text}\n"
                f"Sample rows:\n{sample.to_string(index=False, max_colwidth=40)}"
            )
        return "\n\n".join(parts)

    def _execute(self, sql: str, max_rows: int) -> pd.DataFrame:
        return self.con.sql(sql).limit(max_rows).df()


class MySQLSource(DataSource):
    """An existing MySQL database, queried read-only."""

    dialect = "MySQL 8"

    def __init__(self, host: str, user: str, password: str, database: str, port: int = 3306):
        self.config = {"host": host, "port": int(port or 3306), "user": user,
                       "password": password, "database": database}
        self.label = f"MySQL database '{database}'"
        with self._connect():  # fail fast on bad credentials
            pass

    def _connect(self):
        import mysql.connector

        conn = mysql.connector.connect(**self.config, connection_timeout=10)
        cur = conn.cursor()
        cur.execute("SET SESSION TRANSACTION READ ONLY")
        cur.execute(f"SET SESSION max_execution_time = {QUERY_TIMEOUT_MS}")
        cur.close()
        return _Closing(conn)

    def schema_summary(self) -> str:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT table_name, column_name, column_type, column_key "
                "FROM information_schema.columns WHERE table_schema = %s "
                "ORDER BY table_name, ordinal_position", (self.config["database"],)
            )
            columns: dict[str, list[str]] = {}
            for table, col, ctype, key in cur.fetchall():
                flag = {"PRI": " PK", "UNI": " UNIQUE"}.get(key, "")
                columns.setdefault(table, []).append(f"{col} {ctype}{flag}")
            cur.execute(
                "SELECT table_name, column_name, referenced_table_name, referenced_column_name "
                "FROM information_schema.key_column_usage WHERE table_schema = %s "
                "AND referenced_table_name IS NOT NULL", (self.config["database"],)
            )
            fks = cur.fetchall()
            parts = []
            for table, cols in columns.items():
                cur.execute(f"SELECT * FROM `{table}` LIMIT {SAMPLE_ROWS}")
                rows = cur.fetchall()
                names = [d[0] for d in cur.description]
                sample = pd.DataFrame(rows, columns=names).to_string(index=False, max_colwidth=40)
                parts.append(f"Table {table}: {', '.join(cols)}\nSample rows:\n{sample}")
            if fks:
                parts.append("Foreign keys:\n" + "\n".join(
                    f"{t}.{c} -> {rt}.{rc}" for t, c, rt, rc in fks))
            cur.close()
        return "\n\n".join(parts)

    def _execute(self, sql: str, max_rows: int) -> pd.DataFrame:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchmany(max_rows)
            names = [d[0] for d in cur.description]
            cur.close()
        return pd.DataFrame(rows, columns=names)


class _Closing:
    """Context manager that closes a DB connection."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, *exc):
        self.conn.close()


def parse_date_columns(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Turn text columns that look like dates (e.g. order_date) into real dates."""
    for df in tables.values():
        for col in df.columns:
            is_text = df[col].dtype == object or pd.api.types.is_string_dtype(df[col])
            if is_text and re.search(r"date|_at$|time|day", col, re.I):
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.9:
                    df[col] = parsed
    return tables
