"""Small SQLite metadata DB for papers, trees, summaries, and runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id TEXT PRIMARY KEY,
    title TEXT,
    authors TEXT,
    published TEXT,
    primary_category TEXT,
    pdf_path TEXT,
    text_key TEXT,
    meta_json TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS trees (
    arxiv_id TEXT,
    model TEXT,
    content_hash TEXT,
    storage_key TEXT,
    built_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (arxiv_id, model, content_hash)
);
CREATE TABLE IF NOT EXISTS summaries (
    arxiv_id TEXT,
    style TEXT,
    content_hash TEXT,
    storage_key TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (arxiv_id, style, content_hash)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    kind TEXT,
    params_json TEXT,
    trace_json TEXT,
    started_at TEXT DEFAULT (datetime('now')),
    finished_at TEXT
);
"""


class MetadataDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def upsert_paper(self, paper: dict) -> None:
        cols = (
            "arxiv_id", "title", "authors", "published",
            "primary_category", "pdf_path", "text_key", "meta_json",
        )
        row = (
            paper.get("arxiv_id"),
            paper.get("title"),
            json.dumps(paper.get("authors", []), ensure_ascii=False),
            paper.get("published"),
            paper.get("primary_category"),
            paper.get("pdf_path"),
            paper.get("text_key"),
            json.dumps(paper, ensure_ascii=False),
        )
        placeholders = ",".join(["?"] * len(cols))
        self._conn.execute(
            f"INSERT OR REPLACE INTO papers ({','.join(cols)}) VALUES ({placeholders})",
            row,
        )
        self._conn.commit()

    def get_paper(self, arxiv_id: str) -> Optional[dict]:
        cur = self._conn.execute(
            "SELECT meta_json FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def record_tree(self, arxiv_id: str, model: str, content_hash: str, storage_key: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO trees (arxiv_id, model, content_hash, storage_key) VALUES (?, ?, ?, ?)",
            (arxiv_id, model, content_hash, storage_key),
        )
        self._conn.commit()

    def latest_tree(self, arxiv_id: str, model: str) -> Optional[str]:
        cur = self._conn.execute(
            "SELECT storage_key FROM trees WHERE arxiv_id = ? AND model = ? ORDER BY built_at DESC LIMIT 1",
            (arxiv_id, model),
        )
        row = cur.fetchone()
        return row[0] if row else None

    def record_run(self, run_id: str, kind: str, params: dict, trace: dict) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, kind, params_json, trace_json, finished_at) "
            "VALUES (?, ?, ?, ?, datetime('now'))",
            (run_id, kind, json.dumps(params, default=str), json.dumps(trace, default=str)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def make_storage(cfg: Any):
    """Build the configured Storage backend."""
    from resagent.storage.local import LocalStorage

    if cfg.storage == "s3":
        from resagent.storage.s3 import S3Storage

        return S3Storage(bucket=cfg.s3_bucket, prefix=cfg.s3_prefix)
    return LocalStorage(root=cfg.local_root)
