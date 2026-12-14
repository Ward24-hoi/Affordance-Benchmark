from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobDatabase:
    """Persistent SQLite storage for benchmark jobs."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def initialize(self):
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    env_json TEXT,
                    metadata_json TEXT,
                    log_path TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    exit_code INTEGER,
                    error TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_status_created
                ON jobs(status, created_at)
            """)

    def create_job(
        self,
        name: str,
        command: list[str],
        cwd: str | Path,
        env: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
        log_path: str | Path | None = None,
    ) -> str:
        if not command or not all(isinstance(x, str) for x in command):
            raise ValueError("command must be a non-empty list of strings")

        job_id = str(uuid4())

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, name, status, command_json, cwd,
                    env_json, metadata_json, log_path, created_at
                )
                VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    name,
                    json.dumps(command),
                    str(Path(cwd).resolve()),
                    json.dumps(env or {}),
                    json.dumps(metadata or {}),
                    str(log_path) if log_path else None,
                    utc_now(),
                ),
            )

        return job_id

    def claim_next_job(self):
        """Atomically claim the oldest queued job."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()

            if row is None:
                conn.commit()
                return None

            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', started_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (utc_now(), row["id"]),
            )
            conn.commit()

        return self.get_job(row["id"])

    def update_job(self, job_id: str, **fields):
        allowed = {
            "status", "started_at", "finished_at",
            "exit_code", "error", "log_path"
        }
        updates = {
            key: value for key, value in fields.items()
            if key in allowed
        }

        if not updates:
            return

        sql = ", ".join(f"{key} = ?" for key in updates)
        values = list(updates.values()) + [job_id]

        with self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {sql} WHERE id = ?",
                values,
            )

    def get_job(self, job_id: str):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()

        return self._decode(row) if row else None

    def list_jobs(self, limit: int = 100):
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [self._decode(row) for row in rows]

    @staticmethod
    def _decode(row):
        result = dict(row)

        for key in ("command_json", "env_json", "metadata_json"):
            raw = result.pop(key, None)
            target = key.removesuffix("_json")
            result[target] = json.loads(raw) if raw else {}

        return result
