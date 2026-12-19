"""SQLite WAL translation cache and structured-file job progress store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CachedTranslation:
    """Cached single-item translation entry."""

    translated_text: str
    status: str
    issues: list[str]
    updated_at: float


class TranslationStore:
    """Persistent SQLite store for translation cache and file-job resume state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # The sqlite connection context commits/rolls back, but does not close.
        with closing(sqlite3.connect(str(self.db_path), timeout=30.0)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    issues_json TEXT NOT NULL,
                    model_alias TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    input_path TEXT NOT NULL,
                    output_path TEXT NOT NULL,
                    file_format TEXT NOT NULL,
                    total_items INTEGER NOT NULL,
                    completed_items INTEGER NOT NULL DEFAULT 0,
                    cached_items INTEGER NOT NULL DEFAULT 0,
                    flagged_items INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_items (
                    job_id TEXT NOT NULL,
                    item_index INTEGER NOT NULL,
                    item_key TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    issues_json TEXT NOT NULL,
                    from_cache INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (job_id, item_index)
                );

                CREATE INDEX IF NOT EXISTS idx_job_items_status
                    ON job_items (job_id, status);
                """
            )

    @staticmethod
    def make_cache_key(
        *,
        source_text: str,
        model_alias: str,
        prompt_profile: str,
        source_lang: str,
        target_lang: str,
        glossary_sig: str,
        style_note: str | None = None,
        context_sig: str = "",
        options: tuple = (),
    ) -> str:
        payload = json.dumps(
            [
                "v1",
                options,
                source_text,
                model_alias,
                prompt_profile,
                source_lang,
                target_lang,
                glossary_sig,
                style_note or "",
                context_sig,
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_translation(self, cache_key: str) -> CachedTranslation | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT translated_text, status, issues_json, updated_at "
                "FROM translations WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return CachedTranslation(
            translated_text=str(row["translated_text"]),
            status=str(row["status"]),
            issues=json.loads(row["issues_json"]),
            updated_at=float(row["updated_at"]),
        )

    def put_translation(
        self,
        *,
        cache_key: str,
        source_text: str,
        translated_text: str,
        status: str,
        issues: list[str],
        model_alias: str,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO translations
                    (cache_key, source_text, translated_text, status, issues_json, model_alias, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text,
                    status = excluded.status,
                    issues_json = excluded.issues_json,
                    model_alias = excluded.model_alias,
                    updated_at = excluded.updated_at
                """,
                (
                    cache_key,
                    source_text,
                    translated_text,
                    status,
                    json.dumps(issues, ensure_ascii=False),
                    model_alias,
                    now,
                ),
            )

    def upsert_job(
        self,
        *,
        job_id: str,
        input_path: str,
        output_path: str,
        file_format: str,
        total_items: int,
        completed_items: int,
        cached_items: int,
        flagged_items: int,
        status: str,
    ) -> None:
        now = time.time()
        with self._connect() as conn:
            if completed_items == 0 and status == "running":
                conn.execute("DELETE FROM job_items WHERE job_id=?", (job_id,))
            conn.execute(
                """
                INSERT INTO jobs
                    (job_id, input_path, output_path, file_format, total_items,
                     completed_items, cached_items, flagged_items, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    input_path = excluded.input_path,
                    file_format = excluded.file_format,
                    output_path = excluded.output_path,
                    total_items = excluded.total_items,
                    completed_items = excluded.completed_items,
                    cached_items = excluded.cached_items,
                    flagged_items = excluded.flagged_items,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    input_path,
                    output_path,
                    file_format,
                    total_items,
                    completed_items,
                    cached_items,
                    flagged_items,
                    status,
                    now,
                    now,
                ),
            )

    def fail_job(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status='failed', updated_at=? WHERE job_id=?",
                (time.time(), job_id),
            )

    def save_job_items(self, job_id: str, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        now = time.time()
        rows = [
            (
                job_id,
                int(item["index"]),
                str(item["key"]),
                str(item["source"]),
                str(item["translated"]),
                str(item["status"]),
                json.dumps(item.get("issues", []), ensure_ascii=False),
                1 if item.get("from_cache") else 0,
                now,
            )
            for item in items
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO job_items
                    (job_id, item_index, item_key, source_text, translated_text,
                     status, issues_json, from_cache, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, item_index) DO UPDATE SET
                    item_key = excluded.item_key,
                    source_text = excluded.source_text,
                    translated_text = excluded.translated_text,
                    status = excluded.status,
                    issues_json = excluded.issues_json,
                    from_cache = excluded.from_cache,
                    updated_at = excluded.updated_at
                """,
                rows,
            )

    def list_jobs(self, *, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        jobs = [dict(row) for row in rows]
        has_more = total > offset + len(jobs)
        return {
            "total": total,
            "count": len(jobs),
            "offset": offset,
            "has_more": has_more,
            "next_offset": (offset + len(jobs)) if has_more else None,
            "jobs": jobs,
        }

    def get_job_status(
        self,
        job_id: str,
        *,
        only_flagged: bool = True,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            job_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job_row is None:
                return None

            where_clause = "WHERE job_id = ?"
            params: list[Any] = [job_id]
            if only_flagged:
                where_clause += " AND status != 'ok'"

            total_items = int(
                conn.execute(f"SELECT COUNT(*) FROM job_items {where_clause}", params).fetchone()[0]
            )
            item_rows = conn.execute(
                f"SELECT item_index, item_key, source_text, translated_text, status, issues_json, from_cache "
                f"FROM job_items {where_clause} ORDER BY item_index ASC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        items = [
            {
                "index": int(r["item_index"]),
                "key": str(r["item_key"]),
                "source": str(r["source_text"]),
                "translated": str(r["translated_text"]),
                "status": str(r["status"]),
                "issues": json.loads(r["issues_json"]),
                "from_cache": bool(r["from_cache"]),
            }
            for r in item_rows
        ]
        has_more = total_items > offset + len(items)
        return {
            "job": dict(job_row),
            "only_flagged": only_flagged,
            "total": total_items,
            "count": len(items),
            "offset": offset,
            "has_more": has_more,
            "next_offset": (offset + len(items)) if has_more else None,
            "items": items,
        }
