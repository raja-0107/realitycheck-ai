"""SQLite database initialization and connection management for REALITYCHECK AI."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from app.core.config import settings

_INIT_LOCK = threading.Lock()

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti TEXT PRIMARY KEY,
    expires_at INTEGER NOT NULL,
    revoked_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    media_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    analysis_status TEXT NOT NULL,
    assessment_label TEXT NOT NULL,
    suspicious_indicator INTEGER NOT NULL DEFAULT 0,
    processing_time_ms REAL,
    result_json TEXT NOT NULL,
    artifact_dir TEXT,
    report_path TEXT,
    report_available INTEGER NOT NULL DEFAULT 0,
    frames_extracted INTEGER,
    frames_analyzed INTEGER,
    suspicious_frames INTEGER,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analyses_user_created
    ON analyses (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    analysis_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    progress_percent INTEGER NOT NULL DEFAULT 0,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    total_frames INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_user_created
    ON jobs (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS attribution_investigations (
    investigation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    media_type TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT,
    classification TEXT NOT NULL,
    ai_tool TEXT NOT NULL DEFAULT 'Unknown',
    ai_tool_status TEXT NOT NULL DEFAULT 'UNKNOWN',
    editing_app TEXT NOT NULL DEFAULT 'Unknown',
    editing_app_status TEXT NOT NULL DEFAULT 'UNKNOWN',
    c2pa_status TEXT NOT NULL DEFAULT 'NOT_FOUND',
    processing_time_ms REAL,
    result_json TEXT NOT NULL,
    artifact_dir TEXT,
    report_path TEXT,
    report_available INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_attribution_user_created
    ON attribution_investigations (user_id, created_at DESC);
"""


def init_db(db_path: Optional[Path] = None) -> Path:
    """Initialize SQLite database file and schema tables safely."""
    resolved = (db_path or settings.database_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with _INIT_LOCK:
        conn = sqlite3.connect(str(resolved), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()
    return resolved


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Open a short-lived, thread-safe SQLite connection with row dictionary access."""
    resolved = (db_path or settings.database_path).resolve()
    if not resolved.exists():
        init_db(resolved)
    conn = sqlite3.connect(str(resolved), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
