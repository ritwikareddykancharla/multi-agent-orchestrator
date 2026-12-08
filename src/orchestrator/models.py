"""Core data types: workflow specs, statuses, messages and run results."""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, field
from typing import Any

# Node statuses
PENDING = "PENDING"
RUNNING = "RUNNING"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
SKIPPED = "SKIPPED"
CANCELLED = "CANCELLED"
WAITING_APPROVAL = "WAITING_APPROVAL"

# Workflow statuses
WF_RUNNING = "RUNNING"
WF_COMPLETED = "COMPLETED"
WF_FAILED = "FAILED"
WF_REJECTED = "REJECTED"  # failed validation (for example a dependency cycle)
WF_DEADLOCKED = "DEADLOCKED"  # runtime stall with unfinished nodes
WF_PAUSED = "PAUSED"  # waiting for a human approval
WF_INTERRUPTED = "INTERRUPTED"  # coordinator stopped; resumable from checkpoint

NODE_TERMINAL = {COMPLETED, FAILED, SKIPPED, CANCELLED}
WF_TERMINAL = {WF_COMPLETED, WF_FAILED, WF_REJECTED, WF_DEADLOCKED}

# Tool name -> specialist role that owns it
TOOL_ROLE = {"lookup": "retriever", "compute": "analyst", "write_record": "writer"}
ROLES = ("retriever", "analyst", "writer")


@dataclass
class NodeSpec:
    """One unit of work in a workflow DAG."""

    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    deps: list[str] = field(default_factory=list)
    timeout_s: float | None = None  # per-node override of the agent timeout
    requires_approval: bool = False  # human-in-the-loop gate before execution
    when: dict[str, Any] | None = None  # {"node": id, "op": ">", "value": 3}

    @property
    def role(self) -> str:
        return TOOL_ROLE.get(self.tool, "analyst")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NodeSpec:
        return cls(
            id=d["id"],
            tool=d["tool"],
            args=dict(d.get("args") or {}),
            deps=list(d.get("deps") or []),
            timeout_s=d.get("timeout_s"),
            requires_approval=bool(d.get("requires_approval", False)),
            when=d.get("when"),
        )


@dataclass
class WorkflowSpec:
    workflow_id: str
    nodes: list[NodeSpec]

    def node(self, node_id: str) -> NodeSpec:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def to_dict(self) -> dict[str, Any]:
        return {"workflow_id": self.workflow_id, "nodes": [n.to_dict() for n in self.nodes]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorkflowSpec:
        return cls(d["workflow_id"], [NodeSpec.from_dict(n) for n in d["nodes"]])


# Message types
ASSIGN = "ASSIGN"
READY = "READY"
STARTED = "STARTED"
RESULT = "RESULT"
ERROR = "ERROR"
ESCALATE = "ESCALATE"
FAULT_MARK = "FAULT_MARK"
PEER = "PEER"
PEER_ACK = "PEER_ACK"
SHUTDOWN = "SHUTDOWN"

_msg_counter = itertools.count(1)


@dataclass
class Message:
    """Envelope for everything that crosses an agent boundary."""

    type: str
    sender: str
    recipient: str
    workflow_id: str | None = None
    node_id: str | None = None
    assignment_id: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    msg_id: int = field(default_factory=lambda: next(_msg_counter))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentDied:
    """Pool-level notification that a worker process is gone."""

    agent_id: str
    reason: str = "exit"
    ts: float = field(default_factory=time.time)


@dataclass
class WorkflowResult:
    workflow_id: str
    status: str
    node_status: dict[str, str]
    outputs: dict[str, Any]
    attempts: dict[str, int]
    events: list[dict[str, Any]]
    error: str | None = None
    duration_ms: float = 0.0

    @property
    def executions(self) -> int:
        return sum(1 for e in self.events if e["type"] == "node_assigned")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
