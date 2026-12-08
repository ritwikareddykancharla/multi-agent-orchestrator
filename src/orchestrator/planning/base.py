"""The single interface all planning strategies implement, plus shared plumbing."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from .. import dag
from ..llm import LLMClient, LLMTransientError, price_for, step_signature
from ..models import NodeSpec, WorkflowSpec
from ..tasks import Task, check_outcome
from ..tools import MalformedOutput, MockBackend, ToolBox, ToolError, validate_output
from . import prompts

TOOLS = ("lookup", "compute", "write_record")
# Simulated duration of each mock tool, used only for the latency comparison.
SIM_TOOL_MS = {"lookup": 40.0, "compute": 5.0, "write_record": 60.0}


@dataclass
class StrategyResult:
    strategy: str
    task_id: str
    success: bool
    reason: str | None
    llm_calls: int
    llm_failures: int  # calls that raised or returned unparseable JSON (included in llm_calls)
    tool_calls: int
    steps: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float  # serial for single-agent strategies, critical path for parallel ones
    latency_serial_ms: float
    model: str
    simulated: bool
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, with_trace: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_trace:
            d.pop("trace")
        return d


@dataclass
class Meter:
    llm_calls: int = 0
    llm_failures: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)


def extract_json(text: str) -> Any:
    """Parse a JSON object from a model reply, tolerating code fences and stray prose."""
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(cleaned[start : end + 1])


def parse_step(obj: Any) -> dict[str, Any] | None:
    """Normalise one tool call; None if it is not usable at all."""
    if not isinstance(obj, dict):
        return None
    node, tool = obj.get("node"), obj.get("tool")
    if not isinstance(node, str) or not isinstance(tool, str):
        return None
    args = obj.get("args")
    deps = obj.get("deps")
    return {
        "node": node,
        "tool": tool,
        "args": args if isinstance(args, dict) else {},
        "deps": [d for d in deps if isinstance(d, str)] if isinstance(deps, list) else [],
    }


def parse_plan(obj: Any) -> list[dict[str, Any]]:
    raw = obj.get("plan") if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        return []
    return [s for s in (parse_step(x) for x in raw) if s is not None]


def plan_problem(steps: list[dict[str, Any]]) -> str | None:
    """Structural check of a plan: None if it is a valid DAG over known tools."""
    if not steps:
        return "the plan is empty"
    for s in steps:
        if s["tool"] not in TOOLS:
            return f"step {s['node']} uses unknown tool {s['tool']}"
    try:
        dag.validate(plan_to_spec("check", steps))
    except dag.ValidationError as exc:
        return str(exc)
    return None


def plan_to_spec(workflow_id: str, steps: list[dict[str, Any]]) -> WorkflowSpec:
    return WorkflowSpec(
        workflow_id, [NodeSpec(s["node"], s["tool"], dict(s["args"]), list(s["deps"])) for s in steps]
    )


def critical_path_ms(deps: dict[str, list[str]], duration: dict[str, float]) -> float:
    """Length of the longest dependency chain, i.e. latency with unlimited parallelism."""
    finish: dict[str, float] = {}

    def f(n: str, stack: tuple[str, ...] = ()) -> float:
        if n in finish:
            return finish[n]
        if n in stack or n not in deps:
            return 0.0
        finish[n] = duration.get(n, 0.0) + max((f(d, stack + (n,)) for d in deps[n]), default=0.0)
        return finish[n]

    return max((f(n) for n in deps), default=0.0)


class PlanningStrategy(ABC):
    """Solve a task end to end: decide the tool calls, run them, report cost."""

    name: str = "strategy"

    def __init__(self, llm: LLMClient, backend: MockBackend, *, run_tag: str = "plan") -> None:
        self.llm = llm
        self.backend = backend
        self.toolbox = ToolBox(backend)
        self.run_tag = run_tag

    @abstractmethod
    def _solve(self, task: Task, wid: str, m: Meter) -> tuple[dict[str, Any], float]:
        """Run the task. Return (node outputs, latency in ms as this strategy would
        experience it: serial, or critical path where it runs steps in parallel)."""

    def solve(self, task: Task) -> StrategyResult:
        wid = f"{self.run_tag}:{self.name}:{task.task_id}"
        self.backend.clear(wid)
        m = Meter()
        reason: str | None = None
        outputs: dict[str, Any] = {}
        latency = 0.0
        try:
            outputs, latency = self._solve(task, wid, m)
        except Exception as exc:  # noqa: BLE001 - a strategy failure is a result, not a crash
            reason = f"strategy error: {exc!r}"
        ok = False
        if reason is None:
            ok, reason = check_outcome(task, outputs, self.backend.records(wid))
        price = price_for(self.llm.model)
        cost = (m.input_tokens * price["input"] + m.output_tokens * price["output"]) / 1_000_000
        return StrategyResult(
            strategy=self.name,
            task_id=task.task_id,
            success=ok,
            reason=reason,
            llm_calls=m.llm_calls,
            llm_failures=m.llm_failures,
            tool_calls=m.tool_calls,
            steps=m.llm_calls + m.tool_calls,
            input_tokens=m.input_tokens,
            output_tokens=m.output_tokens,
            cost_usd=round(cost, 6),
            latency_ms=round(latency, 2),
            latency_serial_ms=round(m.llm_ms + m.tool_ms, 2),
            model=self.llm.model,
            simulated=self.llm.simulated,
            trace=m.trace,
        )

    # ---- shared helpers
    def ask(
        self, m: Meter, mode: str, prompt: str, meta: dict[str, Any], tries: int = 3
    ) -> tuple[Any, float]:
        """Call the model and parse JSON, retrying on transient errors and bad JSON.
        Returns (parsed object or None, latency spent in ms)."""
        spent = 0.0
        meta = {**meta, "mode": mode, "strategy": self.name}
        for attempt in range(1, tries + 1):
            m.llm_calls += 1
            try:
                r = self.llm.complete(prompts.SYSTEM, prompt, meta=meta)
            except LLMTransientError as exc:
                m.llm_failures += 1
                m.trace.append({"kind": "llm", "mode": mode, "attempt": attempt, "error": str(exc)})
                continue
            m.input_tokens += r.input_tokens
            m.output_tokens += r.output_tokens
            m.llm_ms += r.latency_ms
            spent += r.latency_ms
            entry = {
                "kind": "llm",
                "mode": mode,
                "attempt": attempt,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "latency_ms": r.latency_ms,
                "reply": r.text[:600],
            }
            m.trace.append(entry)
            try:
                return extract_json(r.text), spent
            except ValueError:
                m.llm_failures += 1
                entry["error"] = "reply is not valid JSON"
        return None, spent

    def call_tool(self, m: Meter, wid: str, step: dict[str, Any], inputs: list[Any]) -> int:
        """Run one tool call directly (single-agent strategies). No idempotency key:
        if a strategy repeats a write, the duplicate is real."""
        m.tool_calls += 1
        m.tool_ms += SIM_TOOL_MS.get(step["tool"], 0.0)
        try:
            out = self.toolbox.call(step["tool"], step["args"], inputs, workflow_id=wid, idempotency_key=None)
            value = validate_output(step["tool"], out)
        except (ToolError, MalformedOutput) as exc:
            m.trace.append({"kind": "tool", "node": step["node"], "tool": step["tool"], "error": str(exc)})
            raise
        m.trace.append({"kind": "tool", "node": step["node"], "tool": step["tool"], "value": value})
        return value

    def make_plan(self, task: Task, m: Meter, max_replans: int = 2) -> tuple[list[dict[str, Any]], float]:
        """Ask for a full plan; re-ask with feedback while it is structurally invalid."""
        spent = 0.0
        feedback: str | None = None
        steps: list[dict[str, Any]] = []
        for _ in range(max_replans + 1):
            obj, ms = self.ask(
                m, "plan", prompts.plan(task.task_id, task.goal, feedback), {"task_id": task.task_id}
            )
            spent += ms
            steps = parse_plan(obj)
            feedback = plan_problem(steps)
            if feedback is None:
                return steps, spent
        raise RuntimeError(f"no valid plan: {feedback}")

    def execute_plan(
        self,
        m: Meter,
        wid: str,
        steps: list[dict[str, Any]],
        done: dict[str, tuple[str, int]],
    ) -> tuple[tuple[str, str] | None, float]:
        """Run plan steps in dependency order. `done` maps node -> (signature, value)
        and persists across re-plans, so an unchanged, already-run step is not run
        again. Returns (first failure or None, critical-path latency of what ran)."""
        spec = plan_to_spec(wid, steps)
        by_node = {s["node"]: s for s in steps}
        ran: dict[str, float] = {}
        dirty: set[str] = set()
        failure: tuple[str, str] | None = None
        for nid in dag.topo_order(spec):
            step = by_node[nid]
            sig = step_signature(step)
            unchanged = nid in done and done[nid][0] == sig and not (set(step["deps"]) & dirty)
            if unchanged:
                continue
            dirty.add(nid)
            try:
                value = self.call_tool(m, wid, step, [done[d][1] for d in step["deps"]])
            except (ToolError, MalformedOutput) as exc:
                failure = (nid, str(exc))
                break
            done[nid] = (sig, value)
            ran[nid] = SIM_TOOL_MS.get(step["tool"], 0.0)
        deps = {n: [d for d in by_node[n]["deps"] if d in ran] for n in ran}
        return failure, critical_path_ms(deps, ran)
