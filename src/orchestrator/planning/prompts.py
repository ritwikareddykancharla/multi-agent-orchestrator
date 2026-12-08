"""Prompt templates shared by the planning strategies."""

from __future__ import annotations

import json
from typing import Any

SYSTEM = """You complete multi-step tasks by calling tools. Each step of a task has an id such as n3.

Tools:
- lookup: read a reference value. args: {"key": "<key>"}. deps: [].
- compute: combine the results of earlier steps. args: {"op": "<op>"} where op is one of
  sum (add up), max (largest), min (smallest), prod_mod (multiply together modulo 9973),
  scale (add up, then multiply by k; args are {"op": "scale", "k": <integer>}).
  deps: the ids of the steps whose results are the inputs.
- write_record: store the result of one earlier step. args: {"record_id": "<id>"}.
  deps: exactly one step id.

A tool call for a step is a JSON object:
{"node": "<step id>", "tool": "<tool>", "args": {...}, "deps": ["<step id>", ...]}

Reply with a single JSON object and nothing else. No prose outside the JSON, no code fences."""


def task_block(task_id: str, goal: str) -> str:
    return (
        f"Task {task_id}. Complete every step below exactly once. The steps are listed in no "
        f"particular order; a step can only run after the steps it uses.\n{goal}"
    )


def react(task_id: str, goal: str, history: list[str]) -> str:
    done = "\n".join(history) if history else "(nothing yet)"
    return (
        f"{task_block(task_id, goal)}\n\nSteps run so far and what they returned:\n{done}\n\n"
        "Decide the single next step to run. Reply with\n"
        '{"thought": "<one sentence>", "action": <tool call>}\n'
        "or, when every step has a result,\n"
        '{"thought": "<one sentence>", "final": true}'
    )


def plan(task_id: str, goal: str, feedback: str | None = None) -> str:
    extra = (
        f"\n\nYour previous plan had a problem: {feedback}\nReply with the full corrected plan."
        if feedback
        else ""
    )
    return (
        f"{task_block(task_id, goal)}\n\nWrite the complete plan: one tool call per step, for every step. "
        'Reply with {"plan": [<tool call>, ...]}' + extra
    )


def critique(task_id: str, goal: str, steps: list[dict[str, Any]]) -> str:
    return (
        f"{task_block(task_id, goal)}\n\nProposed plan:\n{json.dumps(steps)}\n\n"
        "Check every tool call in the plan against the task statement: the tool, its args and its deps. "
        "Also check that no step is missing. "
        'Reply with {"issues": [{"node": "<step id>", "problem": "<what is wrong>"}]}. '
        "Use an empty list if the plan is correct."
    )


def revise(task_id: str, goal: str, steps: list[dict[str, Any]], issues: list[dict[str, Any]]) -> str:
    return (
        f"{task_block(task_id, goal)}\n\nCurrent plan:\n{json.dumps(steps)}\n\n"
        f"A review found these issues:\n{json.dumps(issues)}\n\n"
        'Fix the issues and reply with the full plan: {"plan": [<tool call>, ...]}'
    )


def specialist(role: str, task_id: str, line: str) -> str:
    return (
        f"You are the {role} agent. You handle one step of task {task_id}.\n"
        f"Your step: {line}\n\n"
        "Reply with the tool call for this step only."
    )


def tiebreak(task_id: str, line: str, planned: dict[str, Any], proposed: dict[str, Any]) -> str:
    return (
        f"Two agents disagree about one step of task {task_id}.\n"
        f"The step: {line}\n\n"
        f"Coordinator's tool call: {json.dumps(planned)}\n"
        f"Specialist's tool call: {json.dumps(proposed)}\n\n"
        "Reply with the correct tool call for this step."
    )
