"""Benchmark tasks: seeded generator, reference evaluator and dataset loader.

A task is a DAG of 3-12 tool calls over three mock tools with a known correct
outcome: the output of every node and the exact set of records written.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import dag
from .models import NodeSpec, WorkflowSpec
from .tools import compute

DATASET_PATH = Path(__file__).resolve().parents[2] / "bench" / "dataset" / "tasks.json"


@dataclass
class Task:
    task_id: str
    nodes: list[NodeSpec]
    goal: str
    goal_lines: dict[str, str]
    expected_outputs: dict[str, int]
    expected_records: dict[str, int]

    def spec(self, workflow_id: str | None = None) -> WorkflowSpec:
        return WorkflowSpec(
            workflow_id or self.task_id, [NodeSpec.from_dict(n.to_dict()) for n in self.nodes]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "nodes": [{"id": n.id, "tool": n.tool, "args": n.args, "deps": n.deps} for n in self.nodes],
            "goal": self.goal,
            "goal_lines": self.goal_lines,
            "expected_outputs": self.expected_outputs,
            "expected_records": self.expected_records,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Task:
        return cls(
            task_id=d["task_id"],
            nodes=[NodeSpec.from_dict(n) for n in d["nodes"]],
            goal=d["goal"],
            goal_lines=dict(d["goal_lines"]),
            expected_outputs={k: int(v) for k, v in d["expected_outputs"].items()},
            expected_records={k: int(v) for k, v in d["expected_records"].items()},
        )


def evaluate(nodes: list[NodeSpec], kv: dict[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    """Reference evaluator, independent of the orchestrator and the tool process."""
    spec = WorkflowSpec("ref", nodes)
    outputs: dict[str, int] = {}
    records: dict[str, int] = {}
    for nid in dag.topo_order(spec):
        n = spec.node(nid)
        inputs = [outputs[d] for d in n.deps]
        if n.tool == "lookup":
            outputs[nid] = kv[n.args["key"]]
        elif n.tool == "compute":
            outputs[nid] = compute(n.args["op"], inputs, n.args)
        else:
            outputs[nid] = inputs[0]
            records[n.args["record_id"]] = inputs[0]
    return outputs, records


def _refs(deps: list[str]) -> str:
    if len(deps) == 1:
        return f"the result of {deps[0]}"
    return "the results of " + ", ".join(deps[:-1]) + " and " + deps[-1]


def describe(n: NodeSpec) -> str:
    """One plain-English line for a node, used as the task statement for planners."""
    if n.tool == "lookup":
        return f"{n.id}: look up the reference value stored under key {n.args['key']}."
    if n.tool == "write_record":
        return f"{n.id}: store {_refs(n.deps)} as record {n.args['record_id']}."
    op = n.args["op"]
    if op == "sum":
        return f"{n.id}: add up {_refs(n.deps)}."
    if op == "max":
        return f"{n.id}: take the largest value among {_refs(n.deps)}."
    if op == "min":
        return f"{n.id}: take the smallest value among {_refs(n.deps)}."
    if op == "prod_mod":
        return f"{n.id}: multiply {_refs(n.deps)} together, modulo 9973."
    return f"{n.id}: add up {_refs(n.deps)} and multiply the total by {n.args['k']}."


def generate_kv(rng: random.Random, size: int = 64) -> dict[str, int]:
    return {f"K{i:02d}": rng.randint(1, 99) for i in range(size)}


def generate_task(rng: random.Random, index: int, kv: dict[str, int]) -> Task:
    task_id = f"t{index:03d}"
    n = rng.randint(3, 12)
    n_lookup = rng.randint(1, min(4, n - 2))
    n_write = rng.randint(1, max(1, min(3, (n - n_lookup) // 2)))
    n_compute = n - n_lookup - n_write
    nodes: list[NodeSpec] = []
    keys = rng.sample(sorted(kv), n_lookup)
    for i in range(n_lookup):
        nodes.append(NodeSpec(f"n{len(nodes) + 1}", "lookup", {"key": keys[i]}))
    value_nodes = [x.id for x in nodes]
    compute_nodes: list[str] = []
    for _ in range(n_compute):
        fan_in = rng.randint(1, min(3, len(value_nodes)))
        recent = value_nodes[-4:]
        deps = rng.sample(recent, min(fan_in, len(recent)))
        op = (
            rng.choice(["sum", "max", "min", "prod_mod", "scale"])
            if len(deps) > 1
            else rng.choice(["sum", "scale", "prod_mod"])
        )
        args: dict[str, Any] = {"op": op}
        if op == "scale":
            args["k"] = rng.randint(2, 5)
        nid = f"n{len(nodes) + 1}"
        nodes.append(NodeSpec(nid, "compute", args, sorted(deps, key=lambda s: int(s[1:]))))
        value_nodes.append(nid)
        compute_nodes.append(nid)
    targets = [compute_nodes[-1]] + rng.sample(compute_nodes, min(len(compute_nodes), n_write))
    seen: list[str] = []
    for t in targets:
        if t not in seen:
            seen.append(t)
    for i in range(n_write):
        src = seen[i] if i < len(seen) else rng.choice(compute_nodes)
        nodes.append(
            NodeSpec(f"n{len(nodes) + 1}", "write_record", {"record_id": f"R-{task_id}-{i + 1}"}, [src])
        )
    outputs, records = evaluate(nodes, kv)
    lines = {x.id: describe(x) for x in nodes}
    order = list(lines)
    rng.shuffle(order)
    goal = "\n".join(f"- {lines[i]}" for i in order)
    return Task(task_id, nodes, goal, lines, outputs, records)


def generate_fault_plan(rng: random.Random, task: Task) -> dict[str, Any]:
    """One seeded fault per scenario for a task."""
    ids = [n.id for n in task.nodes]
    spec = task.spec()
    with_children = [i for i in ids if dag.descendants(spec, i)]
    u = rng.choice(with_children)
    v = rng.choice(sorted(dag.descendants(spec, u)))

    def attempts(transient: list[int]) -> int:
        return 99 if rng.random() < 0.10 else rng.choice(transient)

    return {
        "kill": {
            "kind": "kill",
            "node_id": rng.choice(ids),
            "point": rng.choice(["before_tool", "after_tool"]),
        },
        "hang": {
            "kind": "hang",
            "node_id": rng.choice(ids),
            "point": rng.choice(["before_tool", "after_tool"]),
            "fail_attempts": attempts([1]),
        },
        "malformed": {"kind": "malformed", "node_id": rng.choice(ids), "fail_attempts": attempts([1, 2])},
        "cycle": {"node_id": u, "add_dep": v},
        "coordinator_crash": {"after_checkpoints": rng.randint(1, len(ids) - 1)},
    }


def generate_dataset(seed: int, count: int) -> dict[str, Any]:
    rng = random.Random(seed)
    kv = generate_kv(rng)
    tasks = [generate_task(rng, i, kv) for i in range(count)]
    frng = random.Random(seed + 1)
    plans = {t.task_id: generate_fault_plan(frng, t) for t in tasks}
    return {
        "seed": seed,
        "count": count,
        "generator": "bench/generate_dataset.py",
        "kv": kv,
        "tasks": [t.to_dict() for t in tasks],
        "fault_plans": plans,
    }


@dataclass
class Dataset:
    seed: int
    kv: dict[str, int]
    tasks: list[Task]
    fault_plans: dict[str, dict[str, Any]]

    def task(self, task_id: str) -> Task:
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        raise KeyError(task_id)


def load_dataset(path: str | Path = DATASET_PATH) -> Dataset:
    raw = json.loads(Path(path).read_text())
    return Dataset(
        seed=raw["seed"],
        kv={k: int(v) for k, v in raw["kv"].items()},
        tasks=[Task.from_dict(t) for t in raw["tasks"]],
        fault_plans=raw["fault_plans"],
    )


def check_outcome(
    task: Task, outputs: dict[str, Any], records: list[tuple[str, int]]
) -> tuple[bool, str | None]:
    """Compare a run against the known correct outcome."""
    for nid, want in task.expected_outputs.items():
        if outputs.get(nid) != want:
            return False, f"node {nid}: expected {want}, got {outputs.get(nid)}"
    if len(records) != len(task.expected_records):
        return False, f"expected {len(task.expected_records)} records, found {len(records)}"
    if dict(records) != task.expected_records:
        return False, "record contents differ"
    return True, None
