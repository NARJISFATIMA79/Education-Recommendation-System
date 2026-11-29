"""Thin SQLite access layer. All SQL lives in repositories.py, so moving to PostgreSQL later means
replacing this module and the repository SQL dialect details, not the services or the API."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    id TEXT PRIMARY KEY, video_id TEXT, title TEXT NOT NULL, channel_title TEXT, source TEXT NOT NULL,
    language TEXT, segments_json TEXT NOT NULL, text TEXT NOT NULL, has_timestamps INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL, segment_count INTEGER NOT NULL, duration_seconds REAL,
    content_hash TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS materials (
    id TEXT PRIMARY KEY, transcript_id TEXT NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, params_json TEXT NOT NULL, result_json TEXT NOT NULL, provider TEXT, model TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_materials_transcript ON materials(transcript_id);
CREATE TABLE IF NOT EXISTS analysis_runs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, topic TEXT, params_json TEXT NOT NULL,
    summary_json TEXT NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_kind ON analysis_runs(kind, created_at);
CREATE TABLE IF NOT EXISTS oauth_tokens (
    provider TEXT PRIMARY KEY, token_enc BLOB NOT NULL, scopes TEXT, account_hint TEXT, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS managed_videos (
    id TEXT PRIMARY KEY, original_name TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]', content_type TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    object_key TEXT NOT NULL UNIQUE, thumbnail_key TEXT, visibility TEXT NOT NULL DEFAULT 'private',
    status TEXT NOT NULL DEFAULT 'uploaded', scheduled_at TEXT, youtube_video_id TEXT, youtube_url TEXT,
    error_message TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, published_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_managed_videos_status ON managed_videos(status, scheduled_at);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(self.path, timeout=15)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def session(self):
        with self._lock:
            conn = self._connect()
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                if self._memory_conn is None:
                    conn.close()

    def init_schema(self) -> None:
        with self.session() as c:
            c.executescript(SCHEMA)
