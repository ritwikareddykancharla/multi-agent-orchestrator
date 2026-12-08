"""Reflection loop: plan, critique the plan, revise, then execute.

The critique runs before anything executes because a wrong write cannot be undone
afterwards.
"""

from __future__ import annotations

from typing import Any

from ..tasks import Task
from . import prompts
from .base import Meter, parse_plan, plan_problem
from .planner_executor import PlannerExecutorStrategy


class ReflectionStrategy(PlannerExecutorStrategy):
    name = "reflection"
    max_rounds = 2

    def _initial_plan(self, task: Task, m: Meter) -> tuple[list[dict[str, Any]], float]:
        steps, latency = self.make_plan(task, m)
        for _ in range(self.max_rounds):
            obj, ms = self.ask(
                m,
                "critique",
                prompts.critique(task.task_id, task.goal, steps),
                {"task_id": task.task_id, "plan": steps},
            )
            latency += ms
            raw = obj.get("issues") if isinstance(obj, dict) else None
            issues = [i for i in raw if isinstance(i, dict)] if isinstance(raw, list) else []
            if not issues:
                break
            obj, ms = self.ask(
                m,
                "revise",
                prompts.revise(task.task_id, task.goal, steps, issues),
                {"task_id": task.task_id, "plan": steps, "issues": [i.get("node") for i in issues]},
            )
            latency += ms
            revised = parse_plan(obj)
            if plan_problem(revised) is None:
                steps = revised
        return steps, latency
