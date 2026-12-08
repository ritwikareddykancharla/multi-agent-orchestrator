"""ReAct: one model call per step, each seeing the full history so far."""

from __future__ import annotations

import json
from typing import Any

from ..tasks import Task
from ..tools import MalformedOutput, ToolError
from . import prompts
from .base import TOOLS, Meter, PlanningStrategy, parse_step


class ReActStrategy(PlanningStrategy):
    name = "react"

    def _solve(self, task: Task, wid: str, m: Meter) -> tuple[dict[str, Any], float]:
        history: list[str] = []
        done: dict[str, int] = {}
        for _ in range(2 * len(task.nodes) + 4):
            obj, _ms = self.ask(
                m,
                "react",
                prompts.react(task.task_id, task.goal, history),
                {"task_id": task.task_id, "done": list(done)},
            )
            if obj is None:
                break
            if isinstance(obj, dict) and obj.get("final"):
                break
            step = parse_step(obj.get("action") if isinstance(obj, dict) else None)
            if step is None or step["tool"] not in TOOLS:
                history.append("- invalid reply: expected a tool call with node, tool, args and deps")
                continue
            call = f"- {step['node']} = {step['tool']}({json.dumps(step['args'])}) using {step['deps']}"
            missing = [d for d in step["deps"] if d not in done]
            if missing:
                history.append(f"{call} -> ERROR: no result yet for {missing}")
                continue
            try:
                value = self.call_tool(m, wid, step, [done[d] for d in step["deps"]])
            except (ToolError, MalformedOutput) as exc:
                history.append(f"{call} -> ERROR: {exc}")
                continue
            done[step["node"]] = value
            history.append(f"{call} -> {value}")
        return dict(done), m.llm_ms + m.tool_ms
