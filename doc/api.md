# API specification

Base URL `http://localhost:8000`. JSON in, JSON out. No authentication: this is a local
demonstration service. FastAPI also serves an OpenAPI document at `/openapi.json` and interactive
docs at `/docs`.

Workflow runs are synchronous: `POST /api/workflows` returns when the workflow has completed,
failed, been rejected or paused for approval. Runs are serialized by a process-wide lock, so one
request executes at a time.

## Errors

Errors use FastAPI's standard shape.

```json
{"detail": "workflow wf-123 not found"}
```

| Status | Meaning |
| --- | --- |
| 404 | Unknown workflow, task or node |
| 409 | The workflow is in a state that does not allow the request |
| 422 | The body failed validation. `detail` is a list of field errors for schema violations, or a string for rule violations |

A workflow that fails, is rejected or deadlocks is not an HTTP error. The request succeeded; the
outcome is in `status` and `error`.

## Objects

### Node

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `id` | string | yes | Unique in the workflow |
| `tool` | string | yes | `lookup`, `compute` or `write_record` |
| `args` | object | no | `lookup`: `{"key": "K17"}`. `compute`: `{"op": "sum" or "max" or "min" or "prod_mod"}` or `{"op": "scale", "k": 3}`. `write_record`: `{"record_id": "R1"}` |
| `deps` | string[] | no | Ids of nodes whose outputs are this node's inputs. `write_record` takes exactly one |
| `timeout_s` | number | no | Overrides the request's `node_timeout_s` for this node |
| `requires_approval` | boolean | no | Pause before this node until it is approved |
| `when` | object | no | `{"node": "<id>", "op": ">" or ">=" or "<" or "<=" or "==" or "!=", "value": 10}`. The node and its dependents are skipped when false |

### Fault

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `kind` | string | yes | `kill`, `hang` or `malformed` |
| `node_id` | string | yes | Node in which the fault fires |
| `point` | string | no | `before_tool` (default) or `after_tool` |
| `fail_attempts` | integer >= 1 | no | Fault fires on attempts 1..n. Default 1 |
| `hang_s` | number | no | Duration of a hang. Default 30 |

### Workflow view

Returned by every workflow endpoint.

```json
{
  "workflow_id": "wf-3f9a1c2b7d",
  "status": "COMPLETED",
  "error": null,
  "node_status": {"n1": "COMPLETED", "n2": "COMPLETED"},
  "outputs": {"n1": 76, "n2": 380},
  "attempts": {"n1": 1, "n2": 2},
  "checkpoint_seq": 7,
  "records": [{"record_id": "R-t005-1", "value": 76}],
  "duplicate_side_effects": 0
}
```

`status` is one of `RUNNING`, `COMPLETED`, `FAILED`, `REJECTED`, `DEADLOCKED`, `PAUSED`.
Node status is one of `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `SKIPPED`, `CANCELLED`,
`WAITING_APPROVAL`. `records` are the rows in the mock backend for this workflow, in write order.
`duplicate_side_effects` counts rows beyond the first for a record id.

### Event

```json
{"t_ms": 137.626, "type": "node_assigned", "node": "n9", "agent": "writer-1", "attempt": 2,
 "role": "writer", "reassigned_from": "writer-2"}
```

`t_ms` is milliseconds since submission. Types: `workflow_started`, `workflow_rejected`,
`workflow_resumed`, `workflow_paused`, `workflow_finished`, `checkpoint_written`,
`node_assigned`, `node_started`, `node_completed`, `node_failed`, `node_timeout`,
`node_skipped`, `node_escalated`, `node_recovered`, `retry_scheduled`, `fault_injected`,
`agent_died`, `agent_ready`, `approval_requested`, `approval_granted`, `deadlock_detected`,
`stale_message_ignored`, `message_routed`.

## Endpoints

### `GET /health`

```json
{"status": "ok", "agents": {"analyst": ["analyst-1", "analyst-2"], "retriever": ["retriever-1", "retriever-2"], "writer": ["writer-1", "writer-2"]}, "tasks": 200}
```

`agents` lists the agents that are currently ready, by role.

### `GET /api/tasks`

List of benchmark tasks: `[{"task_id": "t000", "nodes": 7}, ...]`.

### `GET /api/tasks/{task_id}`

One task: `task_id`, `nodes`, `goal` (the plain-English statement given to planners),
`goal_lines`, `expected_outputs`, `expected_records`. **404** if unknown.

### `POST /api/workflows`

Submit a workflow and run it.

Request body:

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `task_id` | string | one of `task_id` or `nodes` | Run a benchmark task |
| `nodes` | Node[] | one of `task_id` or `nodes` | Run a custom DAG |
| `workflow_id` | string | no | Generated if absent. Reusing the id of a finished workflow replaces it |
| `fault` | Fault | no | Inject one fault |
| `validate_dag` | boolean | no | Default true. False skips cycle validation and leaves it to run-time deadlock detection |
| `node_timeout_s` | number, 0 < x <= 60 | no | Default 2.0 |
| `max_attempts` | integer, 1..10 | no | Default 4 |

```bash
curl -s -X POST localhost:8000/api/workflows -H 'content-type: application/json' -d '{
  "nodes": [
    {"id": "a", "tool": "lookup", "args": {"key": "K00"}},
    {"id": "b", "tool": "compute", "args": {"op": "scale", "k": 2}, "deps": ["a"]},
    {"id": "c", "tool": "write_record", "args": {"record_id": "R1"}, "deps": ["b"]}
  ],
  "fault": {"kind": "kill", "node_id": "c", "point": "after_tool"}
}'
```

**201** with the workflow view plus `duration_ms` and `events` (the full event list).
A rejected workflow also returns 201, with `"status": "REJECTED"` and the reason in `error`,
for example `"dependency cycle: a -> b -> a"`.

Errors: **422** if both or neither of `task_id` and `nodes` are given, or a field is invalid;
**404** if `task_id` is unknown; **409** if `workflow_id` exists and is `RUNNING` or `PAUSED`.

### `GET /api/workflows?limit=50`

Most recently updated workflows: `[{"workflow_id", "status", "error", "updated_at"}]`.
`limit` is clamped to 1..500.

### `GET /api/workflows/{workflow_id}`

The workflow view, built from the latest checkpoint. **404** if unknown.

### `GET /api/workflows/{workflow_id}/events`

Event list in the order the coordinator recorded them. **404** if unknown.

### `GET /api/workflows/{workflow_id}/checkpoints`

```json
[{"seq": 2, "node_id": "n1", "created_at": 1796745000.12,
  "snapshot": {"status": {"n1": "COMPLETED", "n2": "RUNNING"}, "outputs": {"n1": 76}, "attempts": {"n1": 1, "n2": 1}}}]
```

`node_id` is null for the initial, pause and final checkpoints. **404** if unknown.

### `GET /api/workflows/{workflow_id}/state`

The shared state store for the workflow.

```json
{"out:n1": {"value": 76, "version": 1, "writer": "coordinator"},
 "approval:n5": {"value": true, "version": 1, "writer": "human"}}
```

### `GET /api/workflows/{workflow_id}/messages`

Envelopes of every message the coordinator sent or received for the workflow:
`[{"msg_id", "type", "sender", "recipient", "node_id", "assignment_id", "ts"}]`.

### `POST /api/workflows/{workflow_id}/approve`

Grant the approval a paused workflow is waiting for and continue it.

Request: `{"node_id": "n5"}`.

**200** with the workflow view and `events`. The workflow runs until it finishes or reaches
another approval gate.

Errors: **404** unknown workflow or node; **409** the workflow is not `PAUSED`.

### `POST /api/workflows/{workflow_id}/resume`

Continue a workflow from its last checkpoint. Intended for a workflow left `RUNNING` by a
coordinator that stopped. Completed nodes are not run again.

**200** with the workflow view and `events`.

Errors: **404** unknown workflow; **409** the workflow is already in a final state.

### `POST /api/planner/run`

Run one planning strategy on one benchmark task with the scripted model.

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `task_id` | string | yes | |
| `strategy` | string | yes | `react`, `planner_executor`, `reflection`, `multi_agent_delegation` |
| `wrong_rate` | number 0..1 | no | Default 0.06 |
| `error_rate` | number 0..1 | no | Default 0.03 |
| `seed` | integer | no | Default 0 |

**200**:

```json
{
  "strategy": "reflection", "task_id": "t010", "success": true, "reason": null,
  "llm_calls": 2, "tool_calls": 8, "steps": 10,
  "input_tokens": 1180, "output_tokens": 262, "cost_usd": 0.00747,
  "latency_ms": 3890.2, "latency_serial_ms": 4075.2,
  "model": "scripted model (deterministic simulation)", "simulated": true,
  "trace": [{"kind": "llm", "mode": "plan", "attempt": 1, "input_tokens": 520, "output_tokens": 201, "latency_ms": 2722.4, "reply": "..."},
            {"kind": "tool", "node": "n1", "tool": "lookup", "value": 42}]
}
```

`simulated` is always true here. The numbers in the example are illustrative of the shape, not
measurements.

Errors: **404** unknown task; **422** unknown strategy or out-of-range rate.

### `GET /api/results`, `GET /api/results/bedrock`

The contents of `bench/results/results.json` and `bench/results/results_bedrock.json`.
**404** if the file has not been generated.

### `GET /`

The static UI from `ui/`. It reads `data/results.json`, `data/results_bedrock.json` and
`data/trace_*.json` relative to itself, so the same directory works on any static host.

## Python interface

The HTTP API is a thin layer. The same operations in code:

```python
from orchestrator.engine import Engine, EngineConfig
from orchestrator.pool import ProcessAgentPool
from orchestrator.store import Store
from orchestrator.tools import MockBackend

store, backend = Store("orch.db"), MockBackend("backend.db")
pool = ProcessAgentPool(store.path, backend.path)
pool.wait_ready()
engine = Engine(store, pool, EngineConfig(node_timeout_s=2.0, max_attempts=4))

result = engine.run_workflow(spec)  # WorkflowResult: status, outputs, attempts, events
engine.submit(spec)
engine.run_until_idle()  # or submit several, then run them together
Engine(store, pool).resume(workflow_id)  # after a coordinator restart; then run_until_idle()
engine.approve(workflow_id, node_id)  # human approval
```

Planning strategies:

```python
from orchestrator.planning import STRATEGIES

result = STRATEGIES["multi_agent_delegation"](llm_client, backend).solve(task)  # StrategyResult
```
