"""Read-only SQL guardrail using sqlparse, keyword blocking, LIMIT 100 cap, and timeout."""

from __future__ import annotations

import re
import sqlite3
import time

import pandas as pd
import sqlparse
from sqlparse import tokens as T

from src.db import get_readonly_connection

FORBIDDEN_KEYWORDS = {
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REPLACE",
    "CREATE",
    "GRANT",
    "REVOKE",
    "EXEC",
    "EXECUTE",
    "VACUUM",
    "REINDEX",
}


class SQLGuardrailError(ValueError):
    """Raised when a SQL query violates read-only security policies."""


def _strip_markdown_fences(sql: str) -> str:
    cleaned = sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def validate_and_prepare_sql(sql_query: str, max_limit: int = 100) -> str:
    """Validate that sql_query is a single read-only SELECT/WITH statement and enforce LIMIT <= 100."""
    raw = _strip_markdown_fences(sql_query or "")
    if not raw:
        raise SQLGuardrailError("Empty SQL query.")

    # Reject stacked statements separated by semicolons
    parsed = [s for s in sqlparse.parse(raw) if s.tokens and str(s).strip("; \n\t")]
    if len(parsed) != 1:
        raise SQLGuardrailError("Multiple SQL statements are not allowed.")

    stmt = parsed[0]
    stmt_type = stmt.get_type()
    if stmt_type != "SELECT":
        raise SQLGuardrailError(f"Only SELECT / WITH ... SELECT queries are allowed (got {stmt_type}).")

    # Inspect all non-literal, non-comment tokens for forbidden keywords
    for tok in stmt.flatten():
        if tok.ttype in (T.Comment.Single, T.Comment.Multiline, T.String.Single, T.String.Symbol):
            continue
        if tok.ttype in (T.Keyword, T.Keyword.DDL, T.Keyword.DML, T.Name, T.Name.Builtin):
            upper_val = tok.value.strip().upper()
            if upper_val in FORBIDDEN_KEYWORDS:
                raise SQLGuardrailError(f"Forbidden SQL keyword detected: {upper_val}")

    clean_sql = str(stmt).strip().rstrip(";").strip()

    # Enforce LIMIT <= max_limit
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", clean_sql, flags=re.IGNORECASE)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > max_limit:
            clean_sql = re.sub(
                r"\bLIMIT\s+\d+\b",
                f"LIMIT {max_limit}",
                clean_sql,
                count=1,
                flags=re.IGNORECASE,
            )
    else:
        clean_sql = f"{clean_sql}\nLIMIT {max_limit}"

    return clean_sql


def execute_readonly_sql(
    sql_query: str, db_url: str | None = None, timeout_sec: float = 5.0
) -> tuple[pd.DataFrame, str]:
    """Validate and execute a read-only SQL query with timeout protection."""
    safe_sql = validate_and_prepare_sql(sql_query, max_limit=100)

    with get_readonly_connection(db_url=db_url) as conn:
        if isinstance(conn, sqlite3.Connection):
            deadline = time.monotonic() + timeout_sec

            def _progress_handler() -> int:
                return 1 if time.monotonic() > deadline else 0

            conn.set_progress_handler(_progress_handler, 1000)
            try:
                df = pd.read_sql_query(safe_sql, conn)
            finally:
                conn.set_progress_handler(None, 0)
        else:
            df = pd.read_sql_query(safe_sql, conn)

    return df, safe_sql
