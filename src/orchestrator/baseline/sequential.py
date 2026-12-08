"""Baseline: one agent, one node at a time, no checkpoints.

Results live only in the supervisor's memory. Any failure (agent death, timeout, bad
tool output) discards them and restarts the workflow from its first node. Writes
carry no idempotency key. It gets the same per-node timeout and the same total
number of tries as the orchestrator so the comparison isolates the recovery strategy.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

from ..faults import FaultInjector
from ..models import (
    ASSIGN,
    COMPLETED,
    ERROR,
    FAULT_MARK,
    PENDING,
    RESULT,
    STARTED,
    WF_COMPLETED,
    WF_FAILED,
    WF_INTERRUPTED,
    AgentDied,
    Message,
    NodeSpec,
    WorkflowResult,
    WorkflowSpec,
)
from ..pool import AgentPool

_ids = itertools.count(10_000_000)
ROLE = "generalist"


class SequentialBaseline:
    def __init__(
        self,
        pool: AgentPool,
        *,
        node_timeout_s: float = 2.0,
        max_restarts: int = 3,
        injector: FaultInjector | None = None,
    ) -> None:
        self.pool = pool
        self.node_timeout_s = node_timeout_s
        self.max_restarts = max_restarts
        self.injector = injector

    def run(self, spec: WorkflowSpec, *, abort_after_nodes: int | None = None) -> WorkflowResult:
        t0 = time.time()
        events: list[dict[str, Any]] = []
        exec_count = {n.id: 0 for n in spec.nodes}
        fault_ts: dict[str, float] = {}
        detect_ts: dict[str, float] = {}

        def ev(etype: str, ts: float | None = None, **fields: Any) -> None:
            t = ts if ts is not None else time.time()
            events.append({"t_ms": round((t - t0) * 1000, 3), "type": etype, **fields})

        def finish(status: str, outputs: dict[str, Any], error: str | None) -> WorkflowResult:
            ev("workflow_finished", status=status, error=error)
            return WorkflowResult(
                workflow_id=spec.workflow_id,
                status=status,
                node_status={n.id: (COMPLETED if n.id in outputs else PENDING) for n in spec.nodes},
                outputs=dict(outputs),
                attempts=dict(exec_count),
                events=events,
                error=error,
                duration_ms=round((time.time() - t0) * 1000, 3),
            )

        ev("workflow_started", nodes=len(spec.nodes))
        restarts = 0
        done_this_call = 0
        while True:
            outputs: dict[str, Any] = {}
            remaining = list(spec.nodes)
            failure: str | None = None
            while remaining:
                node = next((n for n in remaining if all(d in outputs for d in n.deps)), None)
                if node is None:
                    # No runnable node: a cycle or a missing dependency. Found only after
                    # the runnable prefix has already executed.
                    ev("stalled", blocked=[n.id for n in remaining])
                    return finish(WF_FAILED, outputs, "stalled: no runnable node (dependency cycle)")
                ok, value, kind = self._exec(spec, node, outputs, exec_count, ev, fault_ts, detect_ts)
                if not ok:
                    failure = f"node {node.id}: {kind}"
                    break
                outputs[node.id] = value
                remaining.remove(node)
                done_this_call += 1
                if abort_after_nodes is not None and done_this_call >= abort_after_nodes:
                    return finish(WF_INTERRUPTED, outputs, "supervisor stopped")
            if failure is None:
                return finish(WF_COMPLETED, outputs, None)
            restarts += 1
            if restarts > self.max_restarts:
                return finish(WF_FAILED, {}, f"{failure}; gave up after {self.max_restarts} restarts")
            ev("workflow_restarted", restart=restarts, discarded_nodes=len(outputs), cause=failure)

    def _exec(
        self,
        spec: WorkflowSpec,
        node: NodeSpec,
        outputs: dict[str, Any],
        exec_count: dict[str, int],
        ev: Any,
        fault_ts: dict[str, float],
        detect_ts: dict[str, float],
    ) -> tuple[bool, Any, str | None]:
        while not self.pool.ready_agents(ROLE):
            for e in self.pool.poll(0.05):
                if isinstance(e, AgentDied):
                    ev("agent_died", agent=e.agent_id, reason=e.reason, ts=e.ts)
                elif e.type == "READY":
                    ev("agent_ready", agent=e.sender, ts=e.ts)
        agent = self.pool.ready_agents(ROLE)[0]
        exec_count[node.id] += 1
        attempt = exec_count[node.id]
        aid = next(_ids)
        payload: dict[str, Any] = {
            "node": node.to_dict(),
            "inputs": [outputs[d] for d in node.deps],
            "idempotency_key": None,
            "attempt": attempt,
        }
        if self.injector is not None:
            payload["fault"] = self.injector.directive(spec.workflow_id, node.id, attempt)
        now = time.time()
        deadline = now + (node.timeout_s or self.node_timeout_s)
        ev("node_assigned", node=node.id, agent=agent, attempt=attempt, role=ROLE, reassigned_from=None)
        self.pool.send(
            agent,
            Message(
                ASSIGN,
                sender="supervisor",
                recipient=agent,
                workflow_id=spec.workflow_id,
                node_id=node.id,
                assignment_id=aid,
                payload=payload,
            ),
        )

        def failed(kind: str) -> tuple[bool, Any, str]:
            if node.id in fault_ts:
                detect_ts.setdefault(node.id, time.time())
            ev("node_failed", node=node.id, attempt=attempt, kind=kind)
            return False, None, kind

        while True:
            now = time.time()
            if now >= deadline:
                ev("node_timeout", node=node.id, agent=agent, attempt=attempt)
                self.pool.kill(agent, "timeout")
                return failed("timeout")
            for e in self.pool.poll(min(0.05, deadline - now)):
                if isinstance(e, AgentDied):
                    ev("agent_died", agent=e.agent_id, reason=e.reason, ts=e.ts)
                    if e.agent_id == agent:
                        return failed("agent_died")
                    continue
                if e.type == "READY":
                    ev("agent_ready", agent=e.sender, ts=e.ts)
                    continue
                if e.assignment_id != aid:
                    continue
                if e.type == STARTED:
                    ev("node_started", node=node.id, agent=agent, attempt=attempt, ts=e.ts)
                elif e.type == FAULT_MARK:
                    fault_ts.setdefault(node.id, e.ts)
                    ev(
                        "fault_injected",
                        node=node.id,
                        agent=agent,
                        attempt=attempt,
                        kind=e.payload.get("kind"),
                        point=e.payload.get("point"),
                        pid=e.payload.get("pid"),
                        ts=e.ts,
                    )
                elif e.type == ERROR:
                    return failed(str(e.payload.get("kind")))
                elif e.type == RESULT:
                    value = e.payload.get("value")
                    ev("node_completed", node=node.id, agent=agent, attempt=attempt, value=value)
                    if node.id in fault_ts:
                        t_fault = fault_ts.pop(node.id)
                        t_detect = detect_ts.pop(node.id, t_fault)
                        ev(
                            "node_recovered",
                            node=node.id,
                            agent=agent,
                            recovery_ms=round((time.time() - t_fault) * 1000, 3),
                            detect_ms=round((t_detect - t_fault) * 1000, 3),
                        )
                    return True, value, None
