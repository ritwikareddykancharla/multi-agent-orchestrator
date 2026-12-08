"""Agent pools: the transport between the coordinator and specialist agents.

`ProcessAgentPool` runs each agent as an operating-system process connected by a
pipe. `InlineAgentPool` runs agents inside the coordinator's thread and is used by
the planning strategies and by fast unit tests. Both expose the same four calls:
`ready_agents`, `send`, `poll`, `kill`.
"""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.connection as mpc
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

from . import faults as F
from .agents import Handler, handle_assignment, tool_handler, worker_main
from .models import ASSIGN, FAULT_MARK, PEER, PEER_ACK, READY, ROLES, SHUTDOWN, STARTED, AgentDied, Message
from .store import Store
from .tools import MockBackend, ToolBox

PoolEvent = Message | AgentDied


class AgentPool(Protocol):
    def ready_agents(self, role: str) -> list[str]: ...
    def roles(self) -> set[str]: ...
    def send(self, agent_id: str, msg: Message) -> None: ...
    def poll(self, timeout: float) -> list[PoolEvent]: ...
    def kill(self, agent_id: str, reason: str = "killed") -> None: ...
    def shutdown(self) -> None: ...


@dataclass
class _Proc:
    agent_id: str
    role: str
    slot: int
    proc: Any
    conn: Any
    ready: bool = False


class ProcessAgentPool:
    """One process per agent. A dead agent is replaced by a new process in the same
    role; the replacement becomes assignable once it reports READY."""

    def __init__(
        self,
        db_path: str,
        backend_path: str,
        *,
        roles: tuple[str, ...] = ROLES,
        per_role: int = 2,
        tool_latency_s: float = 0.0,
    ) -> None:
        self._ctx = mp.get_context("spawn")
        self._db_path = db_path
        self._backend_path = backend_path
        self._latency = tool_latency_s
        self._roles = set(roles)
        self._agents: dict[str, _Proc] = {}
        self._gen: dict[tuple[str, int], int] = {}
        self._pending: deque[PoolEvent] = deque()
        self._closed = False
        for role in roles:
            for slot in range(1, per_role + 1):
                self._spawn(role, slot)

    def _spawn(self, role: str, slot: int) -> str:
        gen = self._gen.get((role, slot), 0) + 1
        self._gen[(role, slot)] = gen
        agent_id = f"{role}-{slot}" if gen == 1 else f"{role}-{slot}.r{gen - 1}"
        parent, child = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=worker_main,
            args=(agent_id, role, child, self._db_path, self._backend_path, self._latency),
            daemon=True,
        )
        proc.start()
        child.close()
        self._agents[agent_id] = _Proc(agent_id, role, slot, proc, parent)
        return agent_id

    def roles(self) -> set[str]:
        return set(self._roles)

    def ready_agents(self, role: str) -> list[str]:
        return [a.agent_id for a in self._agents.values() if a.role == role and a.ready]

    def pid(self, agent_id: str) -> int | None:
        a = self._agents.get(agent_id)
        return a.proc.pid if a else None

    def wait_ready(self, timeout: float = 20.0) -> list[PoolEvent]:
        """Block until every agent has reported READY. Returns events seen meanwhile."""
        seen: list[PoolEvent] = []
        deadline = time.time() + timeout
        while not all(a.ready for a in self._agents.values()):
            if time.time() > deadline:
                raise TimeoutError("agents did not become ready")
            seen.extend(self.poll(0.05))
        return seen

    def send(self, agent_id: str, msg: Message) -> None:
        a = self._agents.get(agent_id)
        if a is None:
            return
        try:
            a.conn.send(msg)
        except (BrokenPipeError, OSError):
            pass  # the death is reported by the next poll

    def _drain(self, a: _Proc) -> bool:
        """Read everything available. Returns False when the pipe is closed."""
        try:
            while a.conn.poll():
                msg = a.conn.recv()
                if msg.type == READY:
                    a.ready = True
                self._pending.append(msg)
        except (EOFError, OSError):
            return False
        return True

    def _reap(self, a: _Proc, reason: str) -> None:
        if a.agent_id not in self._agents:
            return
        self._drain(a)  # messages sent just before death are delivered first
        del self._agents[a.agent_id]
        try:
            a.conn.close()
        except OSError:
            pass
        a.proc.join(timeout=1.0)
        self._pending.append(AgentDied(a.agent_id, reason))
        if not self._closed:
            self._spawn(a.role, a.slot)

    def poll(self, timeout: float) -> list[PoolEvent]:
        if not self._pending:
            by_handle: dict[Any, _Proc] = {}
            for a in self._agents.values():
                by_handle[a.conn] = a
                by_handle[a.proc.sentinel] = a
            ready = mpc.wait(list(by_handle), timeout=max(0.0, timeout))
            dead: dict[str, _Proc] = {}
            for h in ready:
                a = by_handle[h]
                if h is a.conn:
                    if not self._drain(a):
                        dead[a.agent_id] = a
                else:
                    dead[a.agent_id] = a
            for a in dead.values():
                self._reap(a, "exit")
        out = list(self._pending)
        self._pending.clear()
        return out

    def kill(self, agent_id: str, reason: str = "killed") -> None:
        a = self._agents.get(agent_id)
        if a is None:
            return
        a.proc.kill()
        a.proc.join(timeout=2.0)
        self._reap(a, reason)

    def shutdown(self) -> None:
        self._closed = True
        for a in list(self._agents.values()):
            self.send(a.agent_id, Message(SHUTDOWN, sender="coordinator", recipient=a.agent_id))
        for a in list(self._agents.values()):
            a.proc.join(timeout=1.0)
            if a.proc.is_alive():
                a.proc.kill()
                a.proc.join(timeout=1.0)
            try:
                a.conn.close()
            except OSError:
                pass
        self._agents.clear()


class _Killed(BaseException):
    """Simulated process death; BaseException so the agent's catch-all does not absorb it."""


class _Hung(BaseException):
    """Simulated hang: the agent never replies."""


class InlineAgentPool:
    """Agents run synchronously inside `send`. A kill directive removes the agent and
    reports its death; a hang directive produces no reply, so the coordinator's
    timeout has to fire, exactly as with a real process."""

    def __init__(
        self,
        store: Store,
        backend: MockBackend,
        *,
        roles: tuple[str, ...] = ROLES,
        per_role: int = 2,
        handler: Handler = tool_handler,
        tool_latency_s: float = 0.0,
    ) -> None:
        self._store = store
        self._toolbox = ToolBox(backend, latency_s=tool_latency_s)
        self._handler = handler
        self._roles = set(roles)
        self._agents: dict[str, tuple[str, int]] = {}
        self._gen: dict[tuple[str, int], int] = {}
        self._pending: deque[PoolEvent] = deque()
        for role in roles:
            for slot in range(1, per_role + 1):
                self._spawn(role, slot)

    def _spawn(self, role: str, slot: int) -> str:
        gen = self._gen.get((role, slot), 0) + 1
        self._gen[(role, slot)] = gen
        agent_id = f"{role}-{slot}" if gen == 1 else f"{role}-{slot}.r{gen - 1}"
        self._agents[agent_id] = (role, slot)
        self._pending.append(Message(READY, sender=agent_id, recipient="coordinator"))
        return agent_id

    def roles(self) -> set[str]:
        return set(self._roles)

    def ready_agents(self, role: str) -> list[str]:
        return [a for a, (r, _) in self._agents.items() if r == role]

    def send(self, agent_id: str, msg: Message) -> None:
        if agent_id not in self._agents:
            return
        role, _ = self._agents[agent_id]
        if msg.type == PEER:
            self._pending.append(
                Message(
                    PEER_ACK,
                    sender=agent_id,
                    recipient=msg.sender,
                    workflow_id=msg.workflow_id,
                    payload={"ack_of": msg.msg_id, "echo": msg.payload},
                )
            )
            return
        if msg.type != ASSIGN:
            return
        ids = dict(workflow_id=msg.workflow_id, node_id=msg.node_id, assignment_id=msg.assignment_id)
        self._pending.append(Message(STARTED, sender=agent_id, recipient="coordinator", **ids))

        def on_fault(fault: dict[str, Any]) -> None:
            self._pending.append(
                Message(
                    FAULT_MARK,
                    sender=agent_id,
                    recipient="coordinator",
                    payload={"kind": fault["kind"], "point": fault["point"], "pid": None},
                    **ids,
                )
            )
            if fault["kind"] == F.KILL:
                raise _Killed
            if fault["kind"] == F.HANG:
                raise _Hung

        try:
            reply = handle_assignment(
                msg,
                agent_id=agent_id,
                role=role,
                toolbox=self._toolbox,
                read_state=self._store.get_state,
                handler=self._handler,
                on_fault=on_fault,
            )
        except _Killed:
            self.kill(agent_id, "exit")
            return
        except _Hung:
            return
        self._pending.append(reply)

    def poll(self, timeout: float) -> list[PoolEvent]:
        if not self._pending and timeout > 0:
            time.sleep(min(timeout, 0.01))
        out = list(self._pending)
        self._pending.clear()
        return out

    def kill(self, agent_id: str, reason: str = "killed") -> None:
        if agent_id not in self._agents:
            return
        role, slot = self._agents.pop(agent_id)
        self._pending.append(AgentDied(agent_id, reason))
        self._spawn(role, slot)

    def shutdown(self) -> None:
        self._agents.clear()
