"""SQLite connection helper for the local trained-model registry.

Like docs-mcp (and unlike grk-mcp/irim-mcp/idms_mcp, which read a live remote
MySQL/SQL Server database), this MCP's "database" is a local SQLite file:
there's no remote credential or read-only pin to worry about here. Unlike
docs-mcp though, this registry IS written by the MCP tools themselves
(train_model/delete_model in ml_engine.py) — training a model is the whole
point of this server — so there's no separate ingest.py step.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

DB_PATH = os.environ.get("ML_DB_PATH", str(Path(__file__).parent / "ml_registry.sqlite3"))
DATASETS_PATH = os.environ.get("DATASETS_PATH", str(Path(__file__).parent / "datasets"))
MODELS_PATH = os.environ.get("MODELS_PATH", str(Path(__file__).parent / "models"))


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        # Idempotent (CREATE ... IF NOT EXISTS): cheap to run every time, and
        # means list_trained_models works (returning "no models") even before
        # train_model has ever been called, instead of erroring on a missing table.
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        yield conn
    finally:
        conn.close()


def fetch_all(sql: str, params=()) -> list[dict]:
    with get_connection() as conn:
        cur = conn.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]


def fetch_one(sql: str, params=()) -> dict | None:
    rows = fetch_all(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params=()) -> None:
    with get_connection() as conn:
        conn.execute(sql, params)
        conn.commit()


SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_key TEXT NOT NULL UNIQUE,
    dataset TEXT NOT NULL,
    task TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    target_column TEXT,
    feature_columns TEXT,
    horizon INTEGER,
    threshold REAL,
    metrics TEXT NOT NULL,
    model_path TEXT NOT NULL,
    trained_at TEXT NOT NULL
);
"""
