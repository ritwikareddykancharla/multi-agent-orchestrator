"""HTTP API and static UI. See doc/api.md for the contract."""

from __future__ import annotations

import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import Engine, EngineConfig
from .faults import FaultInjector, FaultSpec
from .llm import ScriptedClient
from .models import WF_PAUSED, WF_TERMINAL, NodeSpec, WorkflowSpec
from .planning import STRATEGIES
from .pool import InlineAgentPool, ProcessAgentPool
from .store import Store
from .tasks import load_dataset
from .tools import MockBackend

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(os.getenv("ORCH_UI_DIR", ROOT / "ui"))
RESULTS_DIR = Path(os.getenv("ORCH_RESULTS_DIR", ROOT / "bench" / "results"))


class NodeIn(BaseModel):
    id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    deps: list[str] = Field(default_factory=list)
    timeout_s: float | None = None
    requires_approval: bool = False
    when: dict[str, Any] | None = None


class FaultIn(BaseModel):
    kind: str = Field(pattern="^(kill|hang|malformed)$")
    node_id: str
    point: str = Field(default="before_tool", pattern="^(before_tool|after_tool)$")
    fail_attempts: int = Field(default=1, ge=1)
    hang_s: float = 30.0


class WorkflowIn(BaseModel):
    workflow_id: str | None = None
    task_id: str | None = None
    nodes: list[NodeIn] | None = None
    fault: FaultIn | None = None
    validate_dag: bool = True
    node_timeout_s: float = Field(default=2.0, gt=0, le=60)
    max_attempts: int = Field(default=4, ge=1, le=10)


class ApproveIn(BaseModel):
    node_id: str


class PlannerIn(BaseModel):
    task_id: str
    strategy: str
    wrong_rate: float = Field(default=0.06, ge=0, le=1)
    error_rate: float = Field(default=0.03, ge=0, le=1)
    seed: int = 0


class Runtime:
    """Process-wide resources: store, mock backend, agent pool."""

    def __init__(self) -> None:
        data = Path(os.getenv("ORCH_DATA_DIR", ROOT / "data"))
        data.mkdir(parents=True, exist_ok=True)
        self.dataset = load_dataset(os.getenv("ORCH_DATASET", ROOT / "bench" / "dataset" / "tasks.json"))
        self.store = Store(str(data / "orchestrator.db"))
        self.backend = MockBackend(str(data / "backend.db"))
        self.backend.seed_kv(self.dataset.kv)
        per_role = int(os.getenv("ORCH_AGENTS_PER_ROLE", "2"))
        self.pool: Any
        if os.getenv("ORCH_POOL", "process") == "inline":
            self.pool = InlineAgentPool(self.store, self.backend, per_role=per_role)
        else:
            self.pool = ProcessAgentPool(self.store.path, self.backend.path, per_role=per_role)
            self.pool.wait_ready()
        self.lock = threading.Lock()

    def close(self) -> None:
        self.pool.shutdown()
        self.store.close()
        self.backend.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rt = Runtime()
    yield
    app.state.rt.close()


app = FastAPI(title="Multi-agent workflow orchestrator", version="0.1.0", lifespan=lifespan)


def rt() -> Runtime:
    return app.state.rt


def _view(r: Runtime, workflow_id: str) -> dict[str, Any]:
    wf = r.store.get_workflow(workflow_id)
    if wf is None:
        raise HTTPException(404, f"workflow {workflow_id} not found")
    ck = r.store.latest_checkpoint(workflow_id)
    snap = ck["snapshot"] if ck else {"status": {}, "outputs": {}, "attempts": {}}
    return {
        "workflow_id": workflow_id,
        "status": wf["status"],
        "error": wf["error"],
        "node_status": snap["status"],
        "outputs": snap["outputs"],
        "attempts": snap["attempts"],
        "checkpoint_seq": ck["seq"] if ck else 0,
        "records": [{"record_id": k, "value": v} for k, v in r.backend.records(workflow_id)],
        "duplicate_side_effects": r.backend.duplicate_count(workflow_id),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    r = rt()
    return {
        "status": "ok",
        "agents": {role: r.pool.ready_agents(role) for role in sorted(r.pool.roles())},
        "tasks": len(r.dataset.tasks),
    }


@app.get("/api/tasks")
def list_tasks() -> list[dict[str, Any]]:
    return [{"task_id": t.task_id, "nodes": len(t.nodes)} for t in rt().dataset.tasks]


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    try:
        return rt().dataset.task(task_id).to_dict()
    except KeyError:
        raise HTTPException(404, f"task {task_id} not found") from None


@app.post("/api/workflows", status_code=201)
def create_workflow(body: WorkflowIn) -> dict[str, Any]:
    """Submit a workflow and run it until it finishes, fails or pauses for approval."""
    r = rt()
    if (body.task_id is None) == (body.nodes is None):
        raise HTTPException(422, "provide exactly one of task_id or nodes")
    wid = body.workflow_id or f"wf-{uuid.uuid4().hex[:10]}"
    if body.task_id is not None:
        try:
            spec = r.dataset.task(body.task_id).spec(wid)
        except KeyError:
            raise HTTPException(404, f"task {body.task_id} not found") from None
    else:
        spec = WorkflowSpec(wid, [NodeSpec.from_dict(n.model_dump()) for n in body.nodes or []])
    existing = r.store.get_workflow(wid)
    if existing is not None and existing["status"] not in WF_TERMINAL:
        raise HTTPException(409, f"workflow {wid} already exists with status {existing['status']}")
    inj = FaultInjector()
    if body.fault is not None:
        inj.add(wid, FaultSpec.from_dict(body.fault.model_dump()))
    cfg = EngineConfig(node_timeout_s=body.node_timeout_s, max_attempts=body.max_attempts)
    with r.lock:
        r.backend.clear(wid)
        engine = Engine(r.store, r.pool, cfg, inj)
        result = engine.run_workflow(spec, validate=body.validate_dag)
    return {**_view(r, wid), "duration_ms": result.duration_ms, "events": result.events}


@app.get("/api/workflows")
def list_workflows(limit: int = 50) -> list[dict[str, Any]]:
    return rt().store.list_workflows(max(1, min(limit, 500)))


@app.get("/api/workflows/{workflow_id}")
def get_workflow(workflow_id: str) -> dict[str, Any]:
    return _view(rt(), workflow_id)


@app.get("/api/workflows/{workflow_id}/events")
def get_events(workflow_id: str) -> list[dict[str, Any]]:
    _view(rt(), workflow_id)
    return rt().store.list_events(workflow_id)


@app.get("/api/workflows/{workflow_id}/checkpoints")
def get_checkpoints(workflow_id: str) -> list[dict[str, Any]]:
    _view(rt(), workflow_id)
    return rt().store.list_checkpoints(workflow_id)


@app.get("/api/workflows/{workflow_id}/state")
def get_state(workflow_id: str) -> dict[str, Any]:
    _view(rt(), workflow_id)
    return rt().store.state_items(workflow_id)


@app.get("/api/workflows/{workflow_id}/messages")
def get_messages(workflow_id: str) -> list[dict[str, Any]]:
    _view(rt(), workflow_id)
    return rt().store.list_messages(workflow_id)


def _resume(r: Runtime, workflow_id: str, approve_node: str | None = None) -> dict[str, Any]:
    wf = r.store.get_workflow(workflow_id)
    if wf is None:
        raise HTTPException(404, f"workflow {workflow_id} not found")
    if wf["status"] in WF_TERMINAL:
        raise HTTPException(409, f"workflow {workflow_id} is {wf['status']} and cannot be resumed")
    if approve_node is not None:
        if wf["status"] != WF_PAUSED:
            raise HTTPException(409, f"workflow {workflow_id} is not waiting for approval")
        if approve_node not in {n["id"] for n in wf["spec"]["nodes"]}:
            raise HTTPException(404, f"node {approve_node} not found")
    with r.lock:
        engine = Engine(r.store, r.pool, EngineConfig())
        if approve_node is not None:
            engine.approve(workflow_id, approve_node)
        engine.resume(workflow_id)
        engine.run_until_idle()
        result = engine.result(workflow_id)
    return {**_view(r, workflow_id), "events": result.events}


@app.post("/api/workflows/{workflow_id}/resume")
def resume_workflow(workflow_id: str) -> dict[str, Any]:
    """Continue an interrupted workflow from its last checkpoint."""
    return _resume(rt(), workflow_id)


@app.post("/api/workflows/{workflow_id}/approve")
def approve_node(workflow_id: str, body: ApproveIn) -> dict[str, Any]:
    """Grant a human approval and continue the paused workflow."""
    return _resume(rt(), workflow_id, approve_node=body.node_id)


@app.post("/api/planner/run")
def planner_run(body: PlannerIn) -> dict[str, Any]:
    """Run one planning strategy on one task with the scripted model."""
    r = rt()
    if body.strategy not in STRATEGIES:
        raise HTTPException(422, f"unknown strategy; choose one of {sorted(STRATEGIES)}")
    try:
        task = r.dataset.task(body.task_id)
    except KeyError:
        raise HTTPException(404, f"task {body.task_id} not found") from None
    llm = ScriptedClient(
        {t.task_id: t for t in r.dataset.tasks},
        list(r.dataset.kv),
        seed=body.seed,
        wrong_rate=body.wrong_rate,
        error_rate=body.error_rate,
    )
    with r.lock:
        result = STRATEGIES[body.strategy](llm, r.backend, run_tag="api").solve(task)
    return result.to_dict(with_trace=True)


def _results(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise HTTPException(404, f"{name} not found; run bench/run_benchmark.py")
    return json.loads(path.read_text())


@app.get("/api/results")
def results() -> dict[str, Any]:
    return _results("results.json")


@app.get("/api/results/bedrock")
def results_bedrock() -> dict[str, Any]:
    return _results("results_bedrock.json")


if UI_DIR.exists():
    app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
