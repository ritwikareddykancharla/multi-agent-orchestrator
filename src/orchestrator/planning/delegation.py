"""Multi-agent delegation: a coordinator plans the DAG and the orchestrator engine
delegates each node to a specialist agent.

Each specialist derives the tool call for its own step from the task statement
without seeing the coordinator's version. The two are compared in code. When they
differ the specialist escalates, the coordinator makes one tie-break call, and the
node is repaired in place before it is reassigned.
"""

from __future__ import annotations

from typing import Any

from .. import dag
from ..agents import Escalation, NodeContext, run_tool
from ..engine import Engine, EngineConfig
from ..llm import step_signature
from ..models import WF_COMPLETED, NodeSpec
from ..pool import InlineAgentPool
from ..store import Store
from ..tasks import Task
from ..tools import ToolError
from . import prompts
from .base import SIM_TOOL_MS, TOOLS, Meter, PlanningStrategy, critical_path_ms, parse_step, plan_to_spec


class DelegationStrategy(PlanningStrategy):
    name = "multi_agent_delegation"

    def _solve(self, task: Task, wid: str, m: Meter) -> tuple[dict[str, Any], float]:
        steps, plan_ms = self.make_plan(task, m)
        spec = plan_to_spec(wid, steps)
        node_ms: dict[str, float] = {}
        store = Store(":memory:")

        def as_step(node: dict[str, Any]) -> dict[str, Any]:
            return {"node": node["id"], "tool": node["tool"], "args": node["args"], "deps": node["deps"]}

        def specialist(ctx: NodeContext) -> dict[str, Any]:
            nid = ctx.node["id"]
            line = task.goal_lines.get(nid)
            if line is None:
                raise ToolError(f"step {nid} is not part of the task")
            if ctx.extra.get("resolved_attempt") != ctx.attempt - 1:
                obj, ms = self.ask(
                    m,
                    "specialist",
                    prompts.specialist(ctx.role, task.task_id, line),
                    {"task_id": task.task_id, "node": nid},
                )
                node_ms[nid] = node_ms.get(nid, 0.0) + ms
                mine = parse_step(obj)
                if mine is None:
                    raise ToolError("specialist returned no usable tool call")
                planned = as_step(ctx.node)
                if step_signature(mine) != step_signature(planned):
                    raise Escalation({"planned": planned, "specialist": mine, "attempt": ctx.attempt})
            m.tool_calls += 1
            m.tool_ms += SIM_TOOL_MS.get(ctx.node["tool"], 0.0)
            node_ms[nid] = node_ms.get(nid, 0.0) + SIM_TOOL_MS.get(ctx.node["tool"], 0.0)
            try:
                value = run_tool(ctx)
            except Exception as exc:
                m.trace.append(
                    {
                        "kind": "tool",
                        "node": nid,
                        "tool": ctx.node["tool"],
                        "agent": ctx.agent_id,
                        "error": str(exc),
                    }
                )
                raise
            m.trace.append(
                {"kind": "tool", "node": nid, "tool": ctx.node["tool"], "agent": ctx.agent_id, "value": value}
            )
            return {"value": value}

        def resolve(_wid: str, node: NodeSpec, payload: dict[str, Any]) -> dict[str, Any]:
            line = task.goal_lines.get(node.id, "")
            obj, ms = self.ask(
                m,
                "tiebreak",
                prompts.tiebreak(task.task_id, line, payload["planned"], payload["specialist"]),
                {"task_id": task.task_id, "node": node.id},
            )
            node_ms[node.id] = node_ms.get(node.id, 0.0) + ms
            fixed = parse_step(obj)
            if fixed is not None and fixed["tool"] in TOOLS:
                old = (node.tool, node.args, node.deps)
                node.tool, node.args = fixed["tool"], fixed["args"]
                known = {n.id for n in spec.nodes}
                if all(d in known for d in fixed["deps"]):
                    node.deps = fixed["deps"]
                try:
                    dag.validate(spec)
                except dag.ValidationError:
                    node.tool, node.args, node.deps = old
            m.trace.append(
                {"kind": "repair", "node": node.id, "tool": node.tool, "args": node.args, "deps": node.deps}
            )
            return {"resolved_attempt": payload["attempt"]}

        pool = InlineAgentPool(store, self.backend, handler=specialist)
        engine = Engine(store, pool, EngineConfig(max_attempts=4, backoff_base_s=0.0, poll_interval_s=0.001))
        engine.escalation_handler = resolve
        result = engine.run_workflow(spec)
        store.close()
        m.trace.append(
            {"kind": "engine", "status": result.status, "error": result.error, "attempts": result.attempts}
        )
        deps = {n.id: list(n.deps) for n in spec.nodes}
        latency = plan_ms + critical_path_ms(deps, node_ms)
        if result.status != WF_COMPLETED:
            raise RuntimeError(f"workflow {result.status}: {result.error}")
        return result.outputs, latency
