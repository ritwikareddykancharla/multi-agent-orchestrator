"""The coordinator: dependency scheduling, delegation, timeouts, retries with backoff,
deadlock detection, checkpointing after every node and recovery.

The engine is a single-threaded event loop. It owns all workflow state; agents only
see the assignment they were sent and the shared state store.
"""

from __future__ import annotations

import itertools
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import dag
from .faults import FaultInjector
from .models import (
    ASSIGN,
    CANCELLED,
    COMPLETED,
    ERROR,
    ESCALATE,
    FAILED,
    FAULT_MARK,
    NODE_TERMINAL,
    PENDING,
    READY,
    RESULT,
    RUNNING,
    SKIPPED,
    STARTED,
    WAITING_APPROVAL,
    WF_COMPLETED,
    WF_DEADLOCKED,
    WF_FAILED,
    WF_INTERRUPTED,
    WF_PAUSED,
    WF_REJECTED,
    WF_RUNNING,
    AgentDied,
    Message,
    NodeSpec,
    WorkflowResult,
    WorkflowSpec,
)
from .pool import AgentPool, PoolEvent
from .store import Store

_assignment_ids = itertools.count(1)

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


@dataclass
class EngineConfig:
    node_timeout_s: float = 2.0
    max_attempts: int = 4
    backoff_base_s: float = 0.02
    backoff_factor: float = 2.0
    backoff_max_s: float = 0.5
    backoff_jitter: float = 0.25
    poll_interval_s: float = 0.05
    seed: int = 0


@dataclass
class _Assignment:
    assignment_id: int
    workflow_id: str
    node_id: str
    attempt: int
    deadline: float
    sent_at: float


@dataclass
class _Run:
    spec: WorkflowSpec
    t0: float
    status: dict[str, str]
    attempts: dict[str, int]
    outputs: dict[str, Any] = field(default_factory=dict)
    ready_at: dict[str, float] = field(default_factory=dict)
    last_agent: dict[str, str] = field(default_factory=dict)
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    approvals: set[str] = field(default_factory=set)
    fault_ts: dict[str, float] = field(default_factory=dict)
    detect_ts: dict[str, float] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    flushed: int = 0
    msg_buffer: list[dict[str, Any]] = field(default_factory=list)
    ckpt_seq: int = 0
    wf_status: str = WF_RUNNING
    error: str | None = None
    finished_at: float | None = None
    session_checkpoints: int = 0


class Engine:
    def __init__(
        self,
        store: Store,
        pool: AgentPool,
        config: EngineConfig | None = None,
        injector: FaultInjector | None = None,
    ) -> None:
        self.store = store
        self.pool = pool
        self.cfg = config or EngineConfig()
        self.injector = injector
        self.runs: dict[str, _Run] = {}
        self.inflight: dict[str, _Assignment] = {}
        self.escalation_handler: Callable[[str, NodeSpec, dict[str, Any]], dict[str, Any]] | None = None
        self.message_handlers: dict[str, Callable[[Message], None]] = {}
        self.crash_after_checkpoints: int | None = None  # test hook: simulate a coordinator crash
        self.crashed = False
        self._rng = random.Random(self.cfg.seed)

    # ------------------------------------------------------------------ API
    def submit(self, spec: WorkflowSpec, *, validate: bool = True) -> str:
        """Persist a workflow and queue it. A workflow that fails validation is stored
        as REJECTED and never reaches an agent."""
        wid = spec.workflow_id
        now = time.time()
        self.store.clear_workflow(wid)
        self.store.save_workflow(wid, spec.to_dict(), WF_RUNNING)
        run = _Run(
            spec=spec,
            t0=now,
            status={n.id: PENDING for n in spec.nodes},
            attempts={n.id: 0 for n in spec.nodes},
        )
        self.runs[wid] = run
        self._event(run, "workflow_started", nodes=len(spec.nodes))
        problem: str | None = None
        cycle: list[str] | None = None
        if validate:
            try:
                dag.validate(spec)
            except dag.ValidationError as exc:
                problem, cycle = str(exc), exc.cycle
        missing = {n.role for n in spec.nodes} - self.pool.roles()
        if problem is None and missing:
            problem = f"no agent for role(s): {sorted(missing)}"
        if problem is not None:
            for n in spec.nodes:
                run.status[n.id] = CANCELLED
            self._event(run, "workflow_rejected", reason=problem, cycle=cycle)
            self._finish(run, WF_REJECTED, problem)
            return wid
        self._checkpoint(run, None)
        return wid

    def resume(self, workflow_id: str) -> str:
        """Load a workflow from its last checkpoint. Completed nodes keep their
        outputs; nodes that were in flight go back to PENDING and are reassigned."""
        wf = self.store.get_workflow(workflow_id)
        if wf is None:
            raise KeyError(workflow_id)
        ck = self.store.latest_checkpoint(workflow_id)
        if ck is None:
            raise ValueError(f"{workflow_id} has no checkpoint")
        spec = WorkflowSpec.from_dict(wf["spec"])
        snap = ck["snapshot"]
        status = dict(snap["status"])
        for nid, st in status.items():
            if st in (RUNNING, WAITING_APPROVAL):
                status[nid] = PENDING
        run = _Run(
            spec=spec,
            t0=wf["created_at"],
            status=status,
            attempts=dict(snap["attempts"]),
            outputs=dict(snap["outputs"]),
            ckpt_seq=ck["seq"],
        )
        run.events = self.store.list_events(workflow_id)
        run.flushed = len(run.events)
        for n in spec.nodes:
            if self.store.get_state(workflow_id, f"approval:{n.id}"):
                run.approvals.add(n.id)
        self.runs[workflow_id] = run
        self.store.set_status(workflow_id, WF_RUNNING)
        self._event(
            run,
            "workflow_resumed",
            from_checkpoint=ck["seq"],
            completed=sorted(n for n, s in status.items() if s == COMPLETED),
        )
        return workflow_id

    def approve(self, workflow_id: str, node_id: str) -> None:
        self.store.put_state(workflow_id, f"approval:{node_id}", True, "human")
        run = self.runs.get(workflow_id)
        if run is not None:
            run.approvals.add(node_id)
            self._event(run, "approval_granted", node=node_id)

    def run_workflow(self, spec: WorkflowSpec, *, validate: bool = True) -> WorkflowResult:
        wid = self.submit(spec, validate=validate)
        self.run_until_idle()
        return self.result(wid)

    def result(self, workflow_id: str) -> WorkflowResult:
        run = self.runs[workflow_id]
        end = run.finished_at or time.time()
        return WorkflowResult(
            workflow_id=workflow_id,
            status=run.wf_status,
            node_status=dict(run.status),
            outputs=dict(run.outputs),
            attempts=dict(run.attempts),
            events=list(run.events),
            error=run.error,
            duration_ms=round((end - run.t0) * 1000, 3),
        )

    def send_peer(
        self, sender: str, recipient: str, workflow_id: str | None, payload: dict[str, Any]
    ) -> None:
        """Route a message from one agent to another through the coordinator."""
        self._route(
            Message("PEER", sender=sender, recipient=recipient, workflow_id=workflow_id, payload=payload)
        )

    # ----------------------------------------------------------------- loop
    def run_until_idle(self) -> None:
        while not self.crashed:
            now = time.time()
            self._check_deadlines(now)
            for run in self._active():
                self._schedule(run, now)
                if self.crashed:
                    return
            if not self._active() and not self.inflight:
                break
            for ev in self.pool.poll(self._next_wakeup(time.time())):
                self._handle(ev)
                if self.crashed:
                    return

    def _active(self) -> list[_Run]:
        return [r for r in self.runs.values() if r.wf_status == WF_RUNNING]

    def _next_wakeup(self, now: float) -> float:
        wake = now + self.cfg.poll_interval_s
        for a in self.inflight.values():
            wake = min(wake, a.deadline)
        for run in self._active():
            for nid, t in run.ready_at.items():
                if run.status[nid] == PENDING and t > now:
                    wake = min(wake, t)
        return max(0.0005, wake - now)

    # ----------------------------------------------------------- scheduling
    def _deps_state(self, run: _Run, node: NodeSpec) -> list[str | None]:
        return [run.status.get(d) for d in node.deps]

    def _propagate_skips(self, run: _Run) -> None:
        changed = True
        while changed:
            changed = False
            for node in run.spec.nodes:
                if run.status[node.id] != PENDING:
                    continue
                deps = self._deps_state(run, node)
                reason = None
                if any(s == SKIPPED for s in deps):
                    reason = "upstream node skipped"
                elif node.when and all(s == COMPLETED for s in deps):
                    w = node.when
                    op = _OPS.get(str(w.get("op")))
                    left = run.outputs.get(str(w.get("node")))
                    if op is None or left is None or not op(left, w.get("value")):
                        reason = "condition false"
                if reason:
                    run.status[node.id] = SKIPPED
                    self._event(run, "node_skipped", node=node.id, reason=reason)
                    self._checkpoint(run, node.id)
                    changed = True

    def _schedule(self, run: _Run, now: float) -> None:
        self._propagate_skips(run)
        busy = set(self.inflight)
        for node in run.spec.nodes:
            st = run.status[node.id]
            if st not in (PENDING, WAITING_APPROVAL):
                continue
            if not all(s == COMPLETED for s in self._deps_state(run, node)):
                continue
            if node.requires_approval and node.id not in run.approvals:
                if st != WAITING_APPROVAL:
                    run.status[node.id] = WAITING_APPROVAL
                    self._event(run, "approval_requested", node=node.id)
                continue
            if st == WAITING_APPROVAL:
                run.status[node.id] = PENDING
            if run.ready_at.get(node.id, 0.0) > now:
                continue
            agent = self._pick_agent(node.role, busy, run.last_agent.get(node.id))
            if agent is None:
                continue
            busy.add(agent)
            self._assign(run, node, agent, now)
        self._finalize_if_done(run)

    def _pick_agent(self, role: str, busy: set[str], avoid: str | None) -> str | None:
        free = [a for a in self.pool.ready_agents(role) if a not in busy]
        if not free:
            return None
        for a in free:
            if a != avoid:
                return a
        return free[0]

    def _assign(self, run: _Run, node: NodeSpec, agent: str, now: float) -> None:
        wid = run.spec.workflow_id
        attempt = run.attempts[node.id] + 1
        run.attempts[node.id] = attempt
        aid = next(_assignment_ids)
        payload: dict[str, Any] = {
            "node": node.to_dict(),
            "idempotency_key": f"{wid}:{node.id}",
            "attempt": attempt,
        }
        if self.injector is not None:
            payload["fault"] = self.injector.directive(wid, node.id, attempt)
        if node.id in run.overrides:
            payload["extra"] = run.overrides[node.id]
        msg = Message(
            ASSIGN,
            sender="coordinator",
            recipient=agent,
            workflow_id=wid,
            node_id=node.id,
            assignment_id=aid,
            payload=payload,
        )
        timeout = node.timeout_s or self.cfg.node_timeout_s
        self.inflight[agent] = _Assignment(aid, wid, node.id, attempt, now + timeout, now)
        run.status[node.id] = RUNNING
        prev = run.last_agent.get(node.id)
        self._event(
            run,
            "node_assigned",
            node=node.id,
            agent=agent,
            attempt=attempt,
            role=node.role,
            reassigned_from=prev if attempt > 1 else None,
        )
        run.last_agent[node.id] = agent
        self._log_message(run, msg)
        self.pool.send(agent, msg)

    def _finalize_if_done(self, run: _Run) -> None:
        if run.wf_status != WF_RUNNING:
            return
        st = run.status
        if all(s in NODE_TERMINAL for s in st.values()):
            self._finish(run, WF_COMPLETED, None)
            return
        wid = run.spec.workflow_id
        if any(a.workflow_id == wid for a in self.inflight.values()):
            return
        waiting = [n for n, s in st.items() if s == WAITING_APPROVAL]
        runnable = [
            n.id
            for n in run.spec.nodes
            if st[n.id] == PENDING and all(s == COMPLETED for s in self._deps_state(run, n))
        ]
        if runnable:
            return  # waiting for a free agent or for a backoff timer
        if waiting:
            run.wf_status = WF_PAUSED
            self._event(run, "workflow_paused", waiting_for=waiting)
            self._checkpoint(run, None, status=WF_PAUSED)
            return
        # Nothing is running, nothing can start, and work remains: a deadlock.
        open_nodes = {n.id for n in run.spec.nodes if st[n.id] not in NODE_TERMINAL}
        waits = {
            n.id: [d for d in n.deps if st.get(d) != COMPLETED] for n in run.spec.nodes if n.id in open_nodes
        }
        cycle = dag.find_cycle(waits)
        if cycle:
            reason = "deadlock: wait-for cycle " + " -> ".join(cycle)
        else:
            reason = "deadlock: nodes blocked on dependencies that can never complete"
        for nid in open_nodes:
            st[nid] = CANCELLED
        self._event(run, "deadlock_detected", cycle=cycle, blocked=sorted(open_nodes))
        self._finish(run, WF_DEADLOCKED, reason)

    # -------------------------------------------------------------- events
    def _check_deadlines(self, now: float) -> None:
        for agent, a in list(self.inflight.items()):
            if now < a.deadline:
                continue
            del self.inflight[agent]
            run = self.runs.get(a.workflow_id)
            if run is not None:
                self._event(
                    run,
                    "node_timeout",
                    node=a.node_id,
                    agent=agent,
                    attempt=a.attempt,
                    waited_ms=round((now - a.sent_at) * 1000, 1),
                )
            self.pool.kill(agent, "timeout")  # a hung tool cannot be interrupted, so the process goes
            if run is not None and run.wf_status == WF_RUNNING and run.status[a.node_id] == RUNNING:
                self._node_failed(run, a.node_id, "timeout", "no result before the deadline", backoff=True)

    def _handle(self, ev: PoolEvent) -> None:
        if isinstance(ev, AgentDied):
            a = self.inflight.pop(ev.agent_id, None)
            for run in self._active():
                self._event(run, "agent_died", agent=ev.agent_id, reason=ev.reason, ts=ev.ts)
            if a is not None:
                run = self.runs.get(a.workflow_id)
                if run is not None and run.wf_status == WF_RUNNING and run.status[a.node_id] == RUNNING:
                    self._node_failed(run, a.node_id, "agent_died", f"{ev.agent_id} exited", backoff=False)
            return
        msg = ev
        run = self.runs.get(msg.workflow_id) if msg.workflow_id else None
        if run is not None:
            self._log_message(run, msg)
        if msg.type == READY:
            for r in self._active():
                self._event(r, "agent_ready", agent=msg.sender, ts=msg.ts)
            return
        if msg.type in (STARTED, FAULT_MARK, RESULT, ERROR, ESCALATE):
            a = self.inflight.get(msg.sender)
            if a is None or a.assignment_id != msg.assignment_id or run is None:
                if run is not None and msg.type in (RESULT, ERROR, ESCALATE):
                    self._event(
                        run, "stale_message_ignored", node=msg.node_id, agent=msg.sender, kind=msg.type
                    )
                return
            nid = a.node_id
            if msg.type == STARTED:
                self._event(run, "node_started", node=nid, agent=msg.sender, attempt=a.attempt, ts=msg.ts)
                return
            if msg.type == FAULT_MARK:
                run.fault_ts.setdefault(nid, msg.ts)
                self._event(
                    run,
                    "fault_injected",
                    node=nid,
                    agent=msg.sender,
                    attempt=a.attempt,
                    kind=msg.payload.get("kind"),
                    point=msg.payload.get("point"),
                    pid=msg.payload.get("pid"),
                    ts=msg.ts,
                )
                return
            del self.inflight[msg.sender]
            if run.wf_status != WF_RUNNING or run.status[nid] != RUNNING:
                return
            if msg.type == RESULT:
                self._node_completed(run, nid, msg.payload, msg.sender, a.attempt)
            elif msg.type == ERROR:
                self._node_failed(
                    run, nid, str(msg.payload.get("kind")), str(msg.payload.get("detail")), backoff=True
                )
            else:
                self._node_escalated(run, nid, msg)
            return
        self._route(msg)

    def _route(self, msg: Message) -> None:
        """Message passing between agents: the coordinator relays by recipient."""
        run = self.runs.get(msg.workflow_id) if msg.workflow_id else None
        if run is not None:
            self._event(run, "message_routed", kind=msg.type, sender=msg.sender, recipient=msg.recipient)
        if msg.recipient == "coordinator":
            handler = self.message_handlers.get(msg.type)
            if handler:
                handler(msg)
            return
        if msg.recipient in self.pool.roles():
            targets = self.pool.ready_agents(msg.recipient)[:1]
        else:
            targets = [msg.recipient]
        for t in targets:
            self.pool.send(t, msg)

    def _node_completed(self, run: _Run, nid: str, payload: dict[str, Any], agent: str, attempt: int) -> None:
        now = time.time()
        value = payload.get("value")
        run.status[nid] = COMPLETED
        run.outputs[nid] = value
        self._event(run, "node_completed", node=nid, agent=agent, attempt=attempt, value=value)
        if nid in run.fault_ts:
            t_fault = run.fault_ts.pop(nid)
            t_detect = run.detect_ts.pop(nid, t_fault)
            self._event(
                run,
                "node_recovered",
                node=nid,
                agent=agent,
                recovery_ms=round((now - t_fault) * 1000, 3),
                detect_ms=round((t_detect - t_fault) * 1000, 3),
            )
        self._checkpoint(run, nid, output=(nid, value))
        run.session_checkpoints += 1
        if (
            self.crash_after_checkpoints is not None
            and run.session_checkpoints >= self.crash_after_checkpoints
        ):
            # Simulated coordinator crash: stop without writing anything further.
            run.wf_status = WF_INTERRUPTED
            self.crashed = True
            return
        self._finalize_if_done(run)

    def _node_failed(self, run: _Run, nid: str, kind: str, detail: str, *, backoff: bool) -> None:
        now = time.time()
        attempt = run.attempts[nid]
        if nid in run.fault_ts:
            run.detect_ts.setdefault(nid, now)
        self._event(run, "node_failed", node=nid, attempt=attempt, kind=kind, detail=detail)
        if attempt >= self.cfg.max_attempts:
            run.status[nid] = FAILED
            for other, s in run.status.items():
                if s in (PENDING, WAITING_APPROVAL, RUNNING):
                    run.status[other] = CANCELLED
            self._finish(run, WF_FAILED, f"node {nid} failed after {attempt} attempts: {kind}")
            return
        delay = 0.0
        if backoff:
            delay = min(
                self.cfg.backoff_max_s, self.cfg.backoff_base_s * self.cfg.backoff_factor ** (attempt - 1)
            )
            delay *= 1.0 + self.cfg.backoff_jitter * self._rng.uniform(-1.0, 1.0)
        run.status[nid] = PENDING
        run.ready_at[nid] = now + delay
        self._event(
            run, "retry_scheduled", node=nid, next_attempt=attempt + 1, backoff_ms=round(delay * 1000, 2)
        )

    def _node_escalated(self, run: _Run, nid: str, msg: Message) -> None:
        attempt = run.attempts[nid]
        self._event(run, "node_escalated", node=nid, agent=msg.sender, attempt=attempt)
        if self.escalation_handler is None or attempt >= self.cfg.max_attempts:
            self._node_failed(run, nid, "escalation_unresolved", "no resolution", backoff=False)
            return
        run.overrides[nid] = self.escalation_handler(run.spec.workflow_id, run.spec.node(nid), msg.payload)
        run.status[nid] = PENDING
        run.ready_at[nid] = 0.0

    # --------------------------------------------------------- persistence
    def _event(self, run: _Run, etype: str, *, ts: float | None = None, **fields: Any) -> None:
        t = ts if ts is not None else time.time()
        run.events.append({"t_ms": round((t - run.t0) * 1000, 3), "type": etype, **fields})

    def _log_message(self, run: _Run, msg: Message) -> None:
        run.msg_buffer.append(
            {
                "msg_id": msg.msg_id,
                "type": msg.type,
                "sender": msg.sender,
                "recipient": msg.recipient,
                "node_id": msg.node_id,
                "assignment_id": msg.assignment_id,
                "ts": msg.ts,
            }
        )

    def _snapshot(self, run: _Run) -> dict[str, Any]:
        return {"status": dict(run.status), "outputs": dict(run.outputs), "attempts": dict(run.attempts)}

    def _checkpoint(
        self,
        run: _Run,
        node_id: str | None,
        *,
        output: tuple[str, Any] | None = None,
        status: str | None = None,
        error: str | None = None,
    ) -> None:
        run.ckpt_seq += 1
        self._event(run, "checkpoint_written", seq=run.ckpt_seq, node=node_id)
        new_events = list(enumerate(run.events))[run.flushed :]
        self.store.commit_checkpoint(
            run.spec.workflow_id,
            run.ckpt_seq,
            node_id,
            self._snapshot(run),
            output=output,
            events=new_events,
            messages=run.msg_buffer,
            status=status,
            error=error,
        )
        run.flushed = len(run.events)
        run.msg_buffer = []

    def _finish(self, run: _Run, status: str, error: str | None) -> None:
        run.wf_status = status
        run.error = error
        run.finished_at = time.time()
        self._event(run, "workflow_finished", status=status, error=error)
        self._checkpoint(run, None, status=status, error=error)
