"""Planner-executor: one model call writes the whole plan, code executes it."""

from __future__ import annotations

from typing import Any

from ..tasks import Task
from . import prompts
from .base import Meter, PlanningStrategy, parse_plan, plan_problem


class PlannerExecutorStrategy(PlanningStrategy):
    name = "planner_executor"
    max_repairs = 3

    def _initial_plan(self, task: Task, m: Meter) -> tuple[list[dict[str, Any]], float]:
        return self.make_plan(task, m)

    def _solve(self, task: Task, wid: str, m: Meter) -> tuple[dict[str, Any], float]:
        steps, latency = self._initial_plan(task, m)
        done: dict[str, tuple[str, int]] = {}
        for _ in range(self.max_repairs + 1):
            failure, exec_ms = self.execute_plan(m, wid, steps, done)
            latency += exec_ms
            if failure is None:
                break
            # A tool rejected a step. Ask for a corrected plan; completed steps are kept.
            nid, err = failure
            obj, ms = self.ask(
                m,
                "plan",
                prompts.plan(task.task_id, task.goal, f"step {nid} failed with: {err}"),
                {"task_id": task.task_id, "fix_nodes": [nid], "prev_plan": steps},
            )
            latency += ms
            new_steps = parse_plan(obj)
            if plan_problem(new_steps) is None:
                steps = new_steps
        return {n: v for n, (_, v) in done.items()}, latency
