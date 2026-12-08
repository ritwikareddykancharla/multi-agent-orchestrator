"""Mock tools and the mock external system they act on.

`MockBackend` stands in for the systems a real deployment would call: a reference
data table that `lookup` reads and a record table that `write_record` appends to.
The record table has no uniqueness rule on (workflow, record id), so a caller that
repeats a write without an idempotency key creates a duplicate row. That is what the
duplicate-side-effect metric counts.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any

MOD = 9973
COMPUTE_OPS = ("sum", "max", "min", "prod_mod", "scale")

BACKEND_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS records (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id     TEXT NOT NULL,
    record_id       TEXT NOT NULL,
    value           INTEGER NOT NULL,
    idempotency_key TEXT,
    written_at      REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS records_idem ON records(idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS records_wf ON records(workflow_id);
"""


class ToolError(Exception):
    """A tool rejected its arguments or failed."""


class MalformedOutput(Exception):
    """A tool returned something that does not match its output contract."""


def compute(op: str, inputs: list[int], args: dict[str, Any] | None = None) -> int:
    args = args or {}
    if not inputs:
        raise ToolError("compute needs at least one input")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in inputs):
        raise ToolError("compute inputs must be integers")
    if op == "sum":
        return sum(inputs)
    if op == "max":
        return max(inputs)
    if op == "min":
        return min(inputs)
    if op == "prod_mod":
        out = 1
        for v in inputs:
            out = (out * v) % MOD
        return out
    if op == "scale":
        k = args.get("k")
        if not isinstance(k, int) or isinstance(k, bool):
            raise ToolError("scale needs integer argument k")
        return sum(inputs) * k
    raise ToolError(f"unknown compute op: {op!r}")


class MockBackend:
    def __init__(self, path: str) -> None:
        self.path = path
        self.db = sqlite3.connect(path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.executescript(BACKEND_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def seed_kv(self, table: dict[str, int]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO kv(key, value) VALUES (?,?)", list(table.items()))

    def lookup(self, key: str) -> int:
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if row is None:
            raise ToolError(f"lookup: unknown key {key!r}")
        return int(row[0])

    def write_record(self, workflow_id: str, record_id: str, value: int, idempotency_key: str | None) -> bool:
        """Append a record. Returns False when the idempotency key was already applied."""
        cur = self.db.execute(
            "INSERT INTO records(workflow_id, record_id, value, idempotency_key, written_at) "
            "VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
            (workflow_id, record_id, value, idempotency_key, time.time()),
        )
        return cur.rowcount == 1

    def records(self, workflow_id: str) -> list[tuple[str, int]]:
        rows = self.db.execute(
            "SELECT record_id, value FROM records WHERE workflow_id=? ORDER BY seq", (workflow_id,)
        ).fetchall()
        return [(r[0], int(r[1])) for r in rows]

    def duplicate_count(self, workflow_id: str) -> int:
        """Rows beyond the first for each record id of a workflow."""
        rows = self.records(workflow_id)
        return len(rows) - len({r[0] for r in rows})

    def clear(self, workflow_id: str) -> None:
        self.db.execute("DELETE FROM records WHERE workflow_id=?", (workflow_id,))


class ToolBox:
    """Dispatches a node to its tool. One instance per agent."""

    def __init__(self, backend: MockBackend, latency_s: float = 0.0) -> None:
        self.backend = backend
        self.latency_s = latency_s

    def call(
        self,
        tool: str,
        args: dict[str, Any],
        inputs: list[Any],
        *,
        workflow_id: str,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        if self.latency_s:
            time.sleep(self.latency_s)
        if tool == "lookup":
            key = args.get("key")
            if not isinstance(key, str):
                raise ToolError("lookup needs string argument key")
            return {"value": self.backend.lookup(key)}
        if tool == "compute":
            return {"value": compute(str(args.get("op")), list(inputs), args)}
        if tool == "write_record":
            record_id = args.get("record_id")
            if not isinstance(record_id, str) or not record_id:
                raise ToolError("write_record needs string argument record_id")
            if len(inputs) != 1 or not isinstance(inputs[0], int) or isinstance(inputs[0], bool):
                raise ToolError("write_record needs exactly one integer input")
            applied = self.backend.write_record(workflow_id, record_id, inputs[0], idempotency_key)
            return {"value": inputs[0], "record_id": record_id, "applied": applied}
        raise ToolError(f"unknown tool: {tool!r}")


def validate_output(tool: str, out: Any) -> int:
    """Check a tool result against the output contract and return the value."""
    if not isinstance(out, dict):
        raise MalformedOutput(f"{tool}: expected an object, got {type(out).__name__}")
    value = out.get("value")
    if not isinstance(value, int) or isinstance(value, bool):
        raise MalformedOutput(f"{tool}: field 'value' missing or not an integer")
    if tool == "write_record" and not isinstance(out.get("record_id"), str):
        raise MalformedOutput("write_record: field 'record_id' missing")
    return value
