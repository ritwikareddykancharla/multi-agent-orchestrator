"""Fault injection plan. The coordinator attaches a directive to an assignment; the
agent acts on it at the named point inside the node."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

KILL = "kill"  # SIGKILL the worker process
HANG = "hang"  # tool blocks past the node timeout
MALFORMED = "malformed"  # tool returns output that breaks its contract

BEFORE_TOOL = "before_tool"
AFTER_TOOL = "after_tool"  # after the side effect is committed, before the result is reported


@dataclass
class FaultSpec:
    kind: str
    node_id: str
    point: str = BEFORE_TOOL
    fail_attempts: int = 1  # the fault fires on attempts 1..fail_attempts
    hang_s: float = 30.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FaultSpec:
        return cls(
            kind=d["kind"],
            node_id=d["node_id"],
            point=d.get("point", BEFORE_TOOL),
            fail_attempts=int(d.get("fail_attempts", 1)),
            hang_s=float(d.get("hang_s", 30.0)),
        )


class FaultInjector:
    def __init__(self) -> None:
        self._plan: dict[str, list[FaultSpec]] = {}

    def add(self, workflow_id: str, fault: FaultSpec) -> None:
        self._plan.setdefault(workflow_id, []).append(fault)

    def directive(self, workflow_id: str, node_id: str, attempt: int) -> dict[str, Any] | None:
        for f in self._plan.get(workflow_id, []):
            if f.node_id == node_id and attempt <= f.fail_attempts:
                return f.to_dict()
        return None
