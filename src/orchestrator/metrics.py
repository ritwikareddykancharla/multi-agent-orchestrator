"""Per-run measurements derived from a workflow's event log and the mock backend."""

from __future__ import annotations

import math
from typing import Any

from .models import WF_COMPLETED, NodeSpec, WorkflowResult, WorkflowSpec
from .tasks import Task, check_outcome
from .tools import MockBackend


def with_cycle(spec: WorkflowSpec, node_id: str, add_dep: str) -> WorkflowSpec:
    """Copy of a workflow with one extra dependency edge that closes a cycle."""
    nodes = [NodeSpec.from_dict(n.to_dict()) for n in spec.nodes]
    for n in nodes:
        if n.id == node_id:
            n.deps = list(n.deps) + [add_dep]
    return WorkflowSpec(spec.workflow_id, nodes)


def run_metrics(task: Task, result: WorkflowResult, backend: MockBackend) -> dict[str, Any]:
    """Measure one run against the task's known correct outcome."""
    ev = result.events
    assigned = [e for e in ev if e["type"] == "node_assigned"]
    completed_before: set[str] = set()
    completed_rerun = 0
    for e in ev:
        if e["type"] == "node_assigned" and e["node"] in completed_before:
            completed_rerun += 1
        if e["type"] == "node_completed":
            completed_before.add(e["node"])
    records = backend.records(result.workflow_id)
    outputs_ok = all(result.outputs.get(n) == v for n, v in task.expected_outputs.items())
    exact, _ = check_outcome(task, result.outputs, records)
    recovered = [e for e in ev if e["type"] == "node_recovered"]
    return {
        "task_id": task.task_id,
        "nodes": len(task.nodes),
        "status": result.status,
        "completed": result.status == WF_COMPLETED and outputs_ok,
        "exactly_once_correct": result.status == WF_COMPLETED and exact,
        "executions": len(assigned),
        "reexecuted_nodes": len(assigned) - len({e["node"] for e in assigned}),
        "completed_nodes_rerun": completed_rerun,
        "restarts": sum(1 for e in ev if e["type"] == "workflow_restarted"),
        "records_written": len(records),
        "duplicate_side_effects": backend.duplicate_count(result.workflow_id),
        "recovery_ms": recovered[0]["recovery_ms"] if recovered else None,
        "detect_ms": recovered[0]["detect_ms"] if recovered else None,
        "duration_ms": result.duration_ms,
        "error": result.error,
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def dist(values: list[float]) -> dict[str, Any]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 3),
        "p50": percentile(vals, 50),
        "p95": percentile(vals, 95),
        "max": round(max(vals), 3),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    recoverable = [r for r in rows if not r.get("expected_unrecoverable")]
    unrecoverable = [r for r in rows if r.get("expected_unrecoverable")]
    done = sum(1 for r in rows if r["completed"])
    return {
        "workflows": n,
        "completed": done,
        "completion_rate": round(done / n, 4) if n else None,
        "exactly_once_correct": sum(1 for r in rows if r["exactly_once_correct"]),
        "exactly_once_correct_rate": round(sum(1 for r in rows if r["exactly_once_correct"]) / n, 4)
        if n
        else None,
        "recoverable_workflows": len(recoverable),
        "recoverable_completed": sum(1 for r in recoverable if r["completed"]),
        "unrecoverable_workflows": len(unrecoverable),
        "unrecoverable_failed_cleanly": sum(
            1 for r in unrecoverable if not r["completed"] and r["duplicate_side_effects"] == 0
        ),
        "nodes_total": sum(r["nodes"] for r in rows),
        "node_executions": sum(r["executions"] for r in rows),
        "reexecuted_nodes_total": sum(r["reexecuted_nodes"] for r in rows),
        "reexecuted_nodes_mean": round(sum(r["reexecuted_nodes"] for r in rows) / n, 3) if n else None,
        "completed_nodes_rerun_total": sum(r["completed_nodes_rerun"] for r in rows),
        "duplicate_side_effects": sum(r["duplicate_side_effects"] for r in rows),
        "workflows_with_duplicates": sum(1 for r in rows if r["duplicate_side_effects"] > 0),
        "records_written": sum(r["records_written"] for r in rows),
        "recovery_ms": dist(
            [r["recovery_ms"] for r in rows if r["recovery_ms"] is not None and r["completed"]]
        ),
        "detect_ms": dist([r["detect_ms"] for r in rows if r["detect_ms"] is not None and r["completed"]]),
        "duration_ms": dist([r["duration_ms"] for r in rows]),
    }
