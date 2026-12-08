"""Specialist agent logic and the worker process entry point.

An agent receives an ASSIGN message, reads its dependency outputs from the shared
state store, runs the node handler and replies with RESULT, ERROR or ESCALATE.
"""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import faults as F
from .models import (
    ASSIGN,
    ERROR,
    ESCALATE,
    FAULT_MARK,
    PEER,
    PEER_ACK,
    READY,
    RESULT,
    SHUTDOWN,
    STARTED,
    Message,
)
from .tools import MalformedOutput, ToolBox, ToolError, validate_output


class Escalation(Exception):
    """An agent cannot finish the node and asks the coordinator to decide."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("escalation")
        self.payload = payload


@dataclass
class NodeContext:
    agent_id: str
    role: str
    workflow_id: str
    node: dict[str, Any]
    inputs: list[Any]
    idempotency_key: str | None
    attempt: int
    toolbox: ToolBox
    fault: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    on_fault: Callable[[dict[str, Any]], None] = lambda fault: None


Handler = Callable[[NodeContext], dict[str, Any]]


def run_tool(ctx: NodeContext, tool: str | None = None, args: dict[str, Any] | None = None) -> int:
    """Call the node's tool with fault hooks and output validation."""
    tool = tool or ctx.node["tool"]
    args = ctx.node.get("args", {}) if args is None else args
    fault = ctx.fault
    if fault and fault["kind"] in (F.KILL, F.HANG) and fault["point"] == F.BEFORE_TOOL:
        ctx.on_fault(fault)
    out: Any = ctx.toolbox.call(
        tool, args, ctx.inputs, workflow_id=ctx.workflow_id, idempotency_key=ctx.idempotency_key
    )
    if fault and fault["kind"] in (F.KILL, F.HANG) and fault["point"] == F.AFTER_TOOL:
        ctx.on_fault(fault)
    if fault and fault["kind"] == F.MALFORMED:
        ctx.on_fault(fault)
        out = '{"value": ' + str(out.get("value"))[:1]  # truncated JSON text instead of an object
    return validate_output(tool, out)


def tool_handler(ctx: NodeContext) -> dict[str, Any]:
    """Default handler: the node already names its tool and arguments."""
    return {"value": run_tool(ctx)}


def handle_assignment(
    msg: Message,
    *,
    agent_id: str,
    role: str,
    toolbox: ToolBox,
    read_state: Callable[[str, str], Any],
    handler: Handler,
    on_fault: Callable[[dict[str, Any]], None],
) -> Message:
    """Run one assignment and build the reply message."""
    p = msg.payload
    node = p["node"]
    base = dict(
        sender=agent_id,
        recipient="coordinator",
        workflow_id=msg.workflow_id,
        node_id=msg.node_id,
        assignment_id=msg.assignment_id,
    )
    try:
        if "inputs" in p:
            inputs = list(p["inputs"])
        else:
            inputs = [read_state(msg.workflow_id or "", f"out:{d}") for d in node.get("deps", [])]
        ctx = NodeContext(
            agent_id=agent_id,
            role=role,
            workflow_id=msg.workflow_id or "",
            node=node,
            inputs=inputs,
            idempotency_key=p.get("idempotency_key"),
            attempt=int(p.get("attempt", 1)),
            toolbox=toolbox,
            fault=p.get("fault"),
            extra=p.get("extra") or {},
            on_fault=on_fault,
        )
        return Message(RESULT, payload=handler(ctx), **base)
    except Escalation as exc:
        return Message(ESCALATE, payload=exc.payload, **base)
    except MalformedOutput as exc:
        return Message(ERROR, payload={"kind": "malformed_output", "detail": str(exc)}, **base)
    except ToolError as exc:
        return Message(ERROR, payload={"kind": "tool_error", "detail": str(exc)}, **base)
    except Exception as exc:  # noqa: BLE001 - an agent must always answer
        return Message(ERROR, payload={"kind": "agent_error", "detail": repr(exc)}, **base)


def worker_main(
    agent_id: str, role: str, conn: Any, db_path: str, backend_path: str, tool_latency_s: float
) -> None:
    """Entry point of a worker process. Runs until SHUTDOWN or until it is killed."""
    from .store import Store
    from .tools import MockBackend

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    store = Store(db_path)
    toolbox = ToolBox(MockBackend(backend_path), latency_s=tool_latency_s)
    current: dict[str, Any] = {}

    def on_fault(fault: dict[str, Any]) -> None:
        conn.send(
            Message(
                FAULT_MARK,
                sender=agent_id,
                recipient="coordinator",
                workflow_id=current.get("workflow_id"),
                node_id=current.get("node_id"),
                assignment_id=current.get("assignment_id"),
                payload={"kind": fault["kind"], "point": fault["point"], "pid": os.getpid()},
            )
        )
        if fault["kind"] == F.KILL:
            os.kill(os.getpid(), signal.SIGKILL)
        elif fault["kind"] == F.HANG:
            time.sleep(float(fault.get("hang_s", 30.0)))

    conn.send(Message(READY, sender=agent_id, recipient="coordinator", payload={"pid": os.getpid()}))
    while True:
        try:
            msg: Message = conn.recv()
        except (EOFError, OSError):
            return
        if msg.type == SHUTDOWN:
            return
        if msg.type == PEER:
            conn.send(
                Message(
                    PEER_ACK,
                    sender=agent_id,
                    recipient=msg.sender,
                    workflow_id=msg.workflow_id,
                    payload={"ack_of": msg.msg_id, "echo": msg.payload},
                )
            )
            continue
        if msg.type != ASSIGN:
            continue
        current = {
            "workflow_id": msg.workflow_id,
            "node_id": msg.node_id,
            "assignment_id": msg.assignment_id,
        }
        conn.send(
            Message(
                STARTED,
                sender=agent_id,
                recipient="coordinator",
                workflow_id=msg.workflow_id,
                node_id=msg.node_id,
                assignment_id=msg.assignment_id,
            )
        )
        reply = handle_assignment(
            msg,
            agent_id=agent_id,
            role=role,
            toolbox=toolbox,
            read_state=store.get_state,
            handler=tool_handler,
            on_fault=on_fault,
        )
        conn.send(reply)
