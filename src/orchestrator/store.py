"""SQLite persistence: workflow specs, checkpoints, shared state, events, messages.

One file, WAL mode, opened by the coordinator and by every worker process. The
coordinator is the only writer of workflow, checkpoint and node-output rows; workers
read dependency outputs and may write their own scratch keys through `put_state`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    workflow_id TEXT PRIMARY KEY,
    spec        TEXT NOT NULL,
    status      TEXT NOT NULL,
    error       TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    workflow_id TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    node_id     TEXT,
    snapshot    TEXT NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (workflow_id, seq)
);
CREATE TABLE IF NOT EXISTS state (
    workflow_id TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,
    version     INTEGER NOT NULL,
    writer      TEXT NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (workflow_id, key)
);
CREATE TABLE IF NOT EXISTS events (
    workflow_id TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    event       TEXT NOT NULL,
    PRIMARY KEY (workflow_id, seq)
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT,
    message     TEXT NOT NULL
);
"""


class VersionConflict(Exception):
    """Compare-and-set failed: the key was changed by another writer."""


class Store:
    def __init__(self, path: str) -> None:
        self.path = path
        self.db = sqlite3.connect(path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ---- workflows -------------------------------------------------------
    def save_workflow(self, workflow_id: str, spec: dict[str, Any], status: str) -> None:
        now = time.time()
        self.db.execute(
            "INSERT INTO workflows(workflow_id, spec, status, created_at, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(workflow_id) DO UPDATE SET spec=excluded.spec, status=excluded.status, "
            "error=NULL, updated_at=excluded.updated_at",
            (workflow_id, json.dumps(spec), status, now, now),
        )

    def set_status(self, workflow_id: str, status: str, error: str | None = None) -> None:
        self.db.execute(
            "UPDATE workflows SET status=?, error=?, updated_at=? WHERE workflow_id=?",
            (status, error, time.time(), workflow_id),
        )

    def get_workflow(self, workflow_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT spec, status, error, created_at, updated_at FROM workflows WHERE workflow_id=?",
            (workflow_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "workflow_id": workflow_id,
            "spec": json.loads(row[0]),
            "status": row[1],
            "error": row[2],
            "created_at": row[3],
            "updated_at": row[4],
        }

    def list_workflows(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT workflow_id, status, error, updated_at FROM workflows ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [{"workflow_id": r[0], "status": r[1], "error": r[2], "updated_at": r[3]} for r in rows]

    # ---- checkpoints -----------------------------------------------------
    def commit_checkpoint(
        self,
        workflow_id: str,
        seq: int,
        node_id: str | None,
        snapshot: dict[str, Any],
        *,
        output: tuple[str, Any] | None = None,
        events: list[tuple[int, dict[str, Any]]] | None = None,
        messages: list[dict[str, Any]] | None = None,
        status: str | None = None,
        error: str | None = None,
    ) -> None:
        """Write a checkpoint, the node output and buffered logs in one transaction.

        Either the node is recorded as complete with its output visible to other
        agents, or none of it is.
        """
        now = time.time()
        cur = self.db.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            cur.execute(
                "INSERT OR REPLACE INTO checkpoints(workflow_id, seq, node_id, snapshot, created_at) "
                "VALUES (?,?,?,?,?)",
                (workflow_id, seq, node_id, json.dumps(snapshot), now),
            )
            if output is not None:
                cur.execute(
                    "INSERT INTO state(workflow_id, key, value, version, writer, updated_at) "
                    "VALUES (?,?,?,1,'coordinator',?) "
                    "ON CONFLICT(workflow_id, key) DO UPDATE SET value=excluded.value, "
                    "version=state.version+1, writer='coordinator', updated_at=excluded.updated_at",
                    (workflow_id, f"out:{output[0]}", json.dumps(output[1]), now),
                )
            if events:
                cur.executemany(
                    "INSERT OR REPLACE INTO events(workflow_id, seq, event) VALUES (?,?,?)",
                    [(workflow_id, s, json.dumps(e)) for s, e in events],
                )
            if messages:
                cur.executemany(
                    "INSERT INTO messages(workflow_id, message) VALUES (?,?)",
                    [(workflow_id, json.dumps(m)) for m in messages],
                )
            if status is not None:
                cur.execute(
                    "UPDATE workflows SET status=?, error=?, updated_at=? WHERE workflow_id=?",
                    (status, error, now, workflow_id),
                )
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise

    def latest_checkpoint(self, workflow_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT seq, node_id, snapshot, created_at FROM checkpoints WHERE workflow_id=? "
            "ORDER BY seq DESC LIMIT 1",
            (workflow_id,),
        ).fetchone()
        if not row:
            return None
        return {"seq": row[0], "node_id": row[1], "snapshot": json.loads(row[2]), "created_at": row[3]}

    def list_checkpoints(self, workflow_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT seq, node_id, snapshot, created_at FROM checkpoints WHERE workflow_id=? ORDER BY seq",
            (workflow_id,),
        ).fetchall()
        return [
            {"seq": r[0], "node_id": r[1], "snapshot": json.loads(r[2]), "created_at": r[3]} for r in rows
        ]

    # ---- shared state ----------------------------------------------------
    def get_state(self, workflow_id: str, key: str) -> Any:
        row = self.db.execute(
            "SELECT value FROM state WHERE workflow_id=? AND key=?", (workflow_id, key)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def get_state_versioned(self, workflow_id: str, key: str) -> tuple[Any, int]:
        row = self.db.execute(
            "SELECT value, version FROM state WHERE workflow_id=? AND key=?", (workflow_id, key)
        ).fetchone()
        return (json.loads(row[0]), row[1]) if row else (None, 0)

    def put_state(
        self,
        workflow_id: str,
        key: str,
        value: Any,
        writer: str,
        expected_version: int | None = None,
    ) -> int:
        """Write a key. With `expected_version`, fail unless the stored version matches
        (0 means the key must not exist yet). Returns the new version."""
        cur = self.db.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            row = cur.execute(
                "SELECT version FROM state WHERE workflow_id=? AND key=?", (workflow_id, key)
            ).fetchone()
            current = row[0] if row else 0
            if expected_version is not None and expected_version != current:
                raise VersionConflict(f"{key}: expected version {expected_version}, found {current}")
            new = current + 1
            cur.execute(
                "INSERT OR REPLACE INTO state(workflow_id, key, value, version, writer, updated_at) "
                "VALUES (?,?,?,?,?,?)",
                (workflow_id, key, json.dumps(value), new, writer, time.time()),
            )
            cur.execute("COMMIT")
            return new
        except BaseException:
            cur.execute("ROLLBACK")
            raise

    def state_items(self, workflow_id: str) -> dict[str, Any]:
        rows = self.db.execute(
            "SELECT key, value, version, writer FROM state WHERE workflow_id=? ORDER BY key",
            (workflow_id,),
        ).fetchall()
        return {r[0]: {"value": json.loads(r[1]), "version": r[2], "writer": r[3]} for r in rows}

    def clear_workflow(self, workflow_id: str) -> None:
        for table in ("checkpoints", "state", "events", "messages"):
            self.db.execute(f"DELETE FROM {table} WHERE workflow_id=?", (workflow_id,))  # noqa: S608

    # ---- logs ------------------------------------------------------------
    def list_events(self, workflow_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT event FROM events WHERE workflow_id=? ORDER BY seq", (workflow_id,)
        ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def list_messages(self, workflow_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT message FROM messages WHERE workflow_id=? ORDER BY id", (workflow_id,)
        ).fetchall()
        return [json.loads(r[0]) for r in rows]
