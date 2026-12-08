"""Benchmark runner.

Fault scenarios and the load test use real worker processes and measure the
orchestration code itself; no model is involved. The planner comparison uses the
scripted model by default (`--llm scripted`) or Amazon Bedrock (`--llm bedrock`).

    uv run python bench/run_benchmark.py                      # everything, scripted model
    uv run python bench/run_benchmark.py --only planners --llm bedrock --subset 40 \
        --out bench/results/results_bedrock.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from orchestrator import dag
from orchestrator.baseline import SequentialBaseline
from orchestrator.engine import Engine, EngineConfig
from orchestrator.faults import FaultInjector, FaultSpec
from orchestrator.llm import SCRIPTED_MODEL_NAME, BedrockClient, LLMClient, ScriptedClient, price_for
from orchestrator.metrics import aggregate, dist, run_metrics, with_cycle
from orchestrator.models import WF_REJECTED
from orchestrator.planning import STRATEGIES
from orchestrator.pool import ProcessAgentPool
from orchestrator.store import Store
from orchestrator.tasks import Dataset, Task, load_dataset
from orchestrator.tools import MockBackend

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
UI_DATA = ROOT / "ui" / "data"

TOOL_LATENCY_S = 0.005
NODE_TIMEOUT_S = 0.25
MAX_ATTEMPTS = 4
FAULT_SCENARIOS = ["none", "kill", "hang", "malformed", "cycle", "coordinator_crash"]

DESCRIPTIONS = {
    "none": "No fault. Reference run.",
    "kill": "SIGKILL delivered to the agent process inside one node, either before the tool call or "
    "after its side effect is committed but before the result is reported.",
    "hang": "One tool call blocks for 30 s, far past the 0.25 s node timeout. In 10% of workflows "
    "the hang repeats on every attempt and cannot be recovered.",
    "malformed": "One tool returns truncated JSON instead of its output object, for 1 or 2 attempts. "
    "In 10% of workflows it does so on every attempt and cannot be recovered.",
    "cycle": "One extra dependency edge is added so the workflow contains a cycle. No valid execution exists; "
    "the correct behaviour is to reject it without side effects.",
    "coordinator_crash": "The coordinator process state is discarded after k checkpoints, then a new "
    "coordinator resumes from the store. The baseline supervisor is stopped after k nodes and run again.",
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Bench:
    def __init__(self, ds: Dataset, workdir: Path, tool_latency_s: float = TOOL_LATENCY_S) -> None:
        self.ds = ds
        self.workdir = workdir
        self.store = Store(str(workdir / "orchestrator.db"))
        self.backend = MockBackend(str(workdir / "backend.db"))
        self.backend.seed_kv(ds.kv)
        self.pool = ProcessAgentPool(self.store.path, self.backend.path, tool_latency_s=tool_latency_s)
        self.base_pool = ProcessAgentPool(
            str(workdir / "baseline.db"),
            self.backend.path,
            roles=("generalist",),
            per_role=1,
            tool_latency_s=tool_latency_s,
        )
        self.pool.wait_ready()
        self.base_pool.wait_ready()
        self.cfg = EngineConfig(node_timeout_s=NODE_TIMEOUT_S, max_attempts=MAX_ATTEMPTS, seed=ds.seed)

    def close(self) -> None:
        self.pool.shutdown()
        self.base_pool.shutdown()
        self.store.close()
        self.backend.close()

    def _injector(self, wid: str, scenario: str, plan: dict[str, Any]) -> FaultInjector:
        inj = FaultInjector()
        if scenario in ("kill", "hang", "malformed"):
            inj.add(wid, FaultSpec.from_dict(plan[scenario]))
        return inj

    def run_orchestrator(
        self, task: Task, scenario: str, plan: dict[str, Any], tag: str = ""
    ) -> tuple[dict, Any]:
        wid = f"orch{tag}:{scenario}:{task.task_id}"
        self.backend.clear(wid)
        self.pool.wait_ready()
        spec = task.spec(wid)
        if scenario == "cycle":
            spec = with_cycle(spec, plan["cycle"]["node_id"], plan["cycle"]["add_dep"])
        engine = Engine(self.store, self.pool, self.cfg, self._injector(wid, scenario, plan))
        extra: dict[str, Any] = {}
        if scenario == "coordinator_crash":
            engine.crash_after_checkpoints = plan["coordinator_crash"]["after_checkpoints"]
            engine.submit(spec)
            engine.run_until_idle()
            done_before = sorted(n for n, s in engine.runs[wid].status.items() if s == "COMPLETED")
            t_resume = time.time()
            engine = Engine(self.store, self.pool, self.cfg)  # a new coordinator with no memory
            engine.resume(wid)
            engine.run_until_idle()
            result = engine.result(wid)
            extra = {
                "resume_to_done_ms": round((time.time() - t_resume) * 1000, 3),
                "completed_before_crash": len(done_before),
            }
        else:
            result = engine.run_workflow(spec)
        row = run_metrics(task, result, self.backend)
        row.update(extra)
        row["system"] = "orchestrator"
        if scenario == "cycle":
            cyc = next((e for e in result.events if e["type"] == "workflow_rejected"), None)
            row["cycle_detected"] = result.status == WF_REJECTED and bool(cyc and cyc.get("cycle"))
        return row, result

    def run_baseline(
        self, task: Task, scenario: str, plan: dict[str, Any], tag: str = ""
    ) -> tuple[dict, Any]:
        wid = f"base{tag}:{scenario}:{task.task_id}"
        self.backend.clear(wid)
        self.base_pool.wait_ready()
        spec = task.spec(wid)
        if scenario == "cycle":
            spec = with_cycle(spec, plan["cycle"]["node_id"], plan["cycle"]["add_dep"])
        base = SequentialBaseline(
            self.base_pool,
            node_timeout_s=NODE_TIMEOUT_S,
            max_restarts=MAX_ATTEMPTS - 1,
            injector=self._injector(wid, scenario, plan),
        )
        extra: dict[str, Any] = {}
        if scenario == "coordinator_crash":
            k = plan["coordinator_crash"]["after_checkpoints"]
            first = base.run(spec, abort_after_nodes=k)
            t_resume = time.time()
            second = base.run(spec)
            offset = first.duration_ms
            second.events = first.events + [
                {**e, "t_ms": round(e["t_ms"] + offset, 3)} for e in second.events
            ]
            second.duration_ms = round(first.duration_ms + second.duration_ms, 3)
            result = second
            extra = {
                "resume_to_done_ms": round((time.time() - t_resume) * 1000, 3),
                "completed_before_crash": k,
            }
        else:
            result = base.run(spec)
        row = run_metrics(task, result, self.backend)
        row.update(extra)
        row["system"] = "baseline"
        if scenario == "cycle":
            row["cycle_detected"] = False
        return row, result

    # ------------------------------------------------------------ scenarios
    def fault_scenarios(self, tasks: list[Task], scenarios: list[str]) -> tuple[dict, list[dict]]:
        out: dict[str, Any] = {}
        raw: list[dict] = []
        for sc in scenarios:
            t0 = time.time()
            rows: dict[str, list[dict]] = {"orchestrator": [], "baseline": []}
            for task in tasks:
                plan = self.ds.fault_plans[task.task_id]
                unrecoverable = (
                    sc in ("hang", "malformed") and plan[sc].get("fail_attempts", 1) >= MAX_ATTEMPTS
                )
                for system, fn in (("orchestrator", self.run_orchestrator), ("baseline", self.run_baseline)):
                    row, _ = fn(task, sc, plan)
                    row["scenario"] = sc
                    row["expected_unrecoverable"] = unrecoverable or sc == "cycle"
                    rows[system].append(row)
                    raw.append(row)
            entry: dict[str, Any] = {"description": DESCRIPTIONS[sc]}
            for system in rows:
                agg = aggregate(rows[system])
                if sc == "cycle":
                    agg["cycles_detected"] = sum(1 for r in rows[system] if r.get("cycle_detected"))
                    agg["workflows_with_partial_side_effects"] = sum(
                        1 for r in rows[system] if r["records_written"] > 0
                    )
                    agg["nodes_executed_before_stop"] = sum(r["executions"] for r in rows[system])
                if sc == "coordinator_crash":
                    agg["resume_to_done_ms"] = dist([r["resume_to_done_ms"] for r in rows[system]])
                entry[system] = agg
            out[sc] = entry
            o, b = entry["orchestrator"], entry["baseline"]
            log(
                f"[{sc}] {time.time() - t0:.1f}s  orchestrator: completed {o['completed']}/{o['workflows']} "
                f"rerun {o['reexecuted_nodes_total']} dup {o['duplicate_side_effects']} "
                f"recovery p50 {o['recovery_ms']['p50']} | baseline: completed {b['completed']}/{b['workflows']} "
                f"rerun {b['reexecuted_nodes_total']} dup {b['duplicate_side_effects']} "
                f"recovery p50 {b['recovery_ms']['p50']}"
            )
        return out, raw

    def load_test(self, tasks: list[Task]) -> dict[str, Any]:
        """Submit every workflow at once to one coordinator and six agents."""
        out: dict[str, Any] = {}
        for label in ("no_faults", "mixed_faults"):
            self.pool.wait_ready()
            inj = FaultInjector()
            engine = Engine(self.store, self.pool, self.cfg, inj)
            mix = {"kill": 0, "malformed": 0, "hang": 0, "none": 0}
            unrecoverable: set[str] = set()
            wids: dict[str, Task] = {}
            for i, task in enumerate(tasks):
                wid = f"load:{label}:{task.task_id}"
                self.backend.clear(wid)
                kind = "none"
                if label == "mixed_faults":
                    kind = (
                        "kill"
                        if i % 4 == 0
                        else "malformed"
                        if i % 4 == 1
                        else "hang"
                        if i % 10 == 2
                        else "none"
                    )
                if kind != "none":
                    f = FaultSpec.from_dict(self.ds.fault_plans[task.task_id][kind])
                    inj.add(wid, f)
                    if f.fail_attempts >= MAX_ATTEMPTS:
                        unrecoverable.add(wid)
                mix[kind] += 1
                wids[wid] = task
            t0 = time.time()
            for wid, task in wids.items():
                engine.submit(task.spec(wid))
            engine.run_until_idle()
            wall = time.time() - t0
            rows = []
            for wid, task in wids.items():
                row = run_metrics(task, engine.result(wid), self.backend)
                row["expected_unrecoverable"] = wid in unrecoverable
                rows.append(row)
            agg = aggregate(rows)
            agg.update(
                {
                    "concurrent_workflows": len(rows),
                    "agents": 6,
                    "fault_mix": mix,
                    "wall_s": round(wall, 3),
                    "workflows_per_s": round(len(rows) / wall, 2),
                    "node_executions_per_s": round(agg["node_executions"] / wall, 2),
                }
            )
            out[label] = agg
            log(
                f"[load:{label}] {wall:.2f}s {agg['workflows_per_s']} wf/s completed {agg['completed']}/"
                f"{len(rows)} dup {agg['duplicate_side_effects']}"
            )
        return out


# ------------------------------------------------------------------ planners
def planner_agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)

    def mean(key: str) -> float:
        return round(sum(r[key] for r in rows) / n, 3)

    return {
        "tasks": n,
        "success": sum(1 for r in rows if r["success"]),
        "success_rate": round(sum(1 for r in rows if r["success"]) / n, 4),
        "llm_calls_mean": mean("llm_calls"),
        "llm_failures_total": sum(r["llm_failures"] for r in rows),
        "tool_calls_mean": mean("tool_calls"),
        "steps_mean": mean("steps"),
        "input_tokens_mean": mean("input_tokens"),
        "output_tokens_mean": mean("output_tokens"),
        "cost_usd_mean": round(sum(r["cost_usd"] for r in rows) / n, 6),
        "cost_usd_total": round(sum(r["cost_usd"] for r in rows), 4),
        "latency_ms": dist([r["latency_ms"] for r in rows]),
        "latency_serial_ms": dist([r["latency_serial_ms"] for r in rows]),
    }


def run_planners_scripted(ds: Dataset, tasks: list[Task], workdir: Path) -> tuple[dict, list[dict], dict]:
    backend = MockBackend(str(workdir / "planner_backend.db"))
    backend.seed_kv(ds.kv)
    by_id = {t.task_id: t for t in ds.tasks}

    def run(wrong_rate: float, keep_trace_for: str | None = None) -> tuple[dict, list[dict], dict, dict]:
        llm = ScriptedClient(by_id, list(ds.kv), seed=ds.seed, wrong_rate=wrong_rate)
        res: dict[str, Any] = {}
        raw: list[dict] = []
        traces: dict[str, Any] = {}
        for name, cls in STRATEGIES.items():
            rows = []
            for task in tasks:
                r = cls(llm, backend, run_tag=f"plan{wrong_rate}").solve(task)
                rows.append(r.to_dict())
                if keep_trace_for == task.task_id:
                    traces[name] = r.to_dict(with_trace=True)
            res[name] = planner_agg(rows)
            raw.extend(rows)
        return res, raw, traces, llm.params()

    main, raw, traces, params = run(0.06, keep_trace_for=tasks[min(5, len(tasks) - 1)].task_id)
    sensitivity = []
    for wr in (0.0, 0.03, 0.06, 0.12):
        res, _, _, _ = run(wr)
        sensitivity.append(
            {
                "wrong_rate": wr,
                **{
                    name: {"success_rate": a["success_rate"], "cost_usd_mean": a["cost_usd_mean"]}
                    for name, a in res.items()
                },
            }
        )
    backend.close()
    price = price_for(SCRIPTED_MODEL_NAME)
    out = {
        "model": SCRIPTED_MODEL_NAME,
        "simulated": True,
        "label": "scripted model (deterministic simulation)",
        "note": "Success, tokens, cost and latency here come from a seeded simulation of model behaviour. "
        "They compare the structure of the strategies under identical per-decision error rates; they say "
        "nothing about any real model.",
        "scripted_params": params,
        "price_usd_per_1m_tokens": price,
        "tool_latency_model_ms": {"lookup": 40, "compute": 5, "write_record": 60},
        "tasks": len(tasks),
        "strategies": main,
        "sensitivity_to_wrong_rate": sensitivity,
    }
    for name, a in main.items():
        log(
            f"[planners:scripted] {name}: success {a['success']}/{a['tasks']} steps {a['steps_mean']} "
            f"cost ${a['cost_usd_mean']} latency p50 {a['latency_ms']['p50']}"
        )
    return out, raw, traces


def run_planners_bedrock(
    ds: Dataset, tasks: list[Task], workdir: Path, budget_usd: float, threads: int, max_minutes: float = 0.0
) -> tuple[dict, list[dict]]:
    """Real model calls. Finished tasks are appended to a JSONL file as they complete, so
    an interrupted run continues where it stopped and never pays for a task twice."""
    llm: LLMClient = BedrockClient()
    rows_path = RESULTS / "raw_planner_runs_bedrock.jsonl"
    prior: list[dict] = []
    if rows_path.exists():
        prior = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
        prior = [r for r in prior if r["model"] == llm.model]
    done_ids = {r["task_id"] for r in prior}
    lock = threading.Lock()
    spent = {"usd": sum(r["cost_usd"] for r in prior), "stopped": False, "timed_out": False}
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    local = threading.local()

    def backend() -> MockBackend:
        if not hasattr(local, "be"):
            local.be = MockBackend(str(workdir / "bedrock_backend.db"))
        return local.be

    MockBackend(str(workdir / "bedrock_backend.db")).seed_kv(ds.kv)

    def one(task: Task) -> list[dict]:
        with lock:
            if spent["usd"] >= budget_usd:
                spent["stopped"] = True
                return []
            if deadline is not None and time.monotonic() >= deadline:
                spent["timed_out"] = True
                return []
        rows = [cls(llm, backend(), run_tag="bedrock").solve(task).to_dict() for cls in STRATEGIES.values()]
        with lock:
            spent["usd"] += sum(r["cost_usd"] for r in rows)
            with rows_path.open("a") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            log(f"[planners:bedrock] {task.task_id} done, spend so far ${spent['usd']:.4f}")
        return rows

    todo = [t for t in tasks if t.task_id not in done_ids]
    log(f"[planners:bedrock] model {llm.model}: {len(done_ids)} tasks already recorded, {len(todo)} to run")
    with ThreadPoolExecutor(max_workers=threads) as ex:
        new = [r for rows in ex.map(one, todo) for r in rows]
    wanted = {t.task_id for t in tasks}
    raw = [r for r in prior + new if r["task_id"] in wanted]
    ids = sorted({r["task_id"] for r in raw})
    res = {name: planner_agg([r for r in raw if r["strategy"] == name]) for name in STRATEGIES} if raw else {}
    out = {
        "model": llm.model,
        "simulated": False,
        "label": f"Amazon Bedrock Converse, {llm.model}",
        "region": getattr(llm, "region_name", None),
        "note": "Real model calls, temperature 0, one run per task. Token counts and per-call latency are "
        "as reported by Bedrock. Latency for the parallel strategies is the critical path over measured "
        "per-call latencies (calls were issued serially); latency_serial_ms is the measured serial total. "
        "Tool latency is the same mock constant as in the scripted run.",
        "price_usd_per_1m_tokens": price_for(llm.model),
        "tasks": len(ids),
        "task_ids": ids,
        "tasks_requested": len(tasks),
        "stopped_by_budget": spent["stopped"],
        "stopped_by_time_limit": spent["timed_out"],
        "budget_usd": budget_usd,
        "total_cost_usd": round(sum(r["cost_usd"] for r in raw), 4),
        "strategies": res,
    }
    return out, raw


# ---------------------------------------------------------------------- traces
def record_traces(ds: Dataset, workdir: Path) -> dict[str, Any]:
    """Record the runs the UI replays. Tools take 30 ms here so the timeline is legible."""
    task = next(
        t for t in ds.tasks if len(t.nodes) == 10 and sum(1 for n in t.nodes if n.tool == "write_record") >= 2
    )
    lvl = dag.levels(task.spec())
    writes = sorted((n.id for n in task.nodes if n.tool == "write_record"), key=lambda i: lvl[i])
    computes = [n.id for n in task.nodes if n.tool == "compute"]
    plan = dict(ds.fault_plans[task.task_id])
    plan["kill"] = {"kind": "kill", "node_id": writes[0], "point": "after_tool"}
    plan["hang"] = {
        "kind": "hang",
        "node_id": computes[len(computes) // 2],
        "point": "before_tool",
        "fail_attempts": 1,
    }
    plan["malformed"] = {"kind": "malformed", "node_id": computes[-1], "fail_attempts": 2}
    plan["coordinator_crash"] = {"after_checkpoints": len(task.nodes) // 2}
    bench = Bench(ds, workdir, tool_latency_s=0.03)
    index = []
    try:
        for system, scenario in [
            ("orchestrator", "kill"),
            ("baseline", "kill"),
            ("orchestrator", "hang"),
            ("orchestrator", "malformed"),
            ("orchestrator", "coordinator_crash"),
            ("orchestrator", "cycle"),
            ("baseline", "cycle"),
        ]:
            fn = bench.run_orchestrator if system == "orchestrator" else bench.run_baseline
            row, result = fn(task, scenario, plan, tag="-trace")
            spec = task.spec()
            if scenario == "cycle":
                spec = with_cycle(spec, plan["cycle"]["node_id"], plan["cycle"]["add_dep"])
            name = f"trace_{system}_{scenario}"
            trace = {
                "name": name,
                "system": system,
                "scenario": scenario,
                "fault": plan.get(scenario),
                "task_id": task.task_id,
                "config": {
                    "tool_latency_ms": 30,
                    "node_timeout_ms": NODE_TIMEOUT_S * 1000,
                    "max_attempts": MAX_ATTEMPTS,
                    "agents": "2 per role (retriever, analyst, writer)"
                    if system == "orchestrator"
                    else "1 generalist",
                },
                "nodes": [
                    {"id": n.id, "tool": n.tool, "args": n.args, "deps": n.deps, "role": n.role}
                    for n in spec.nodes
                ],
                "summary": {
                    k: row[k]
                    for k in (
                        "status",
                        "completed",
                        "executions",
                        "reexecuted_nodes",
                        "completed_nodes_rerun",
                        "duplicate_side_effects",
                        "records_written",
                        "recovery_ms",
                        "detect_ms",
                        "duration_ms",
                        "error",
                    )
                },
                "events": result.events,
            }
            (UI_DATA / f"{name}.json").write_text(json.dumps(trace) + "\n")
            index.append({"name": name, "system": system, "scenario": scenario, "file": f"{name}.json"})
            log(
                f"[trace] {name}: {row['status']} dup {row['duplicate_side_effects']} rerun {row['reexecuted_nodes']}"
            )
    finally:
        bench.close()
    return {"task_id": task.task_id, "traces": index}


def environment() -> dict[str, Any]:
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "faults", "load", "planners", "traces"], default="all")
    ap.add_argument("--llm", choices=["scripted", "bedrock"], default="scripted")
    ap.add_argument("--subset", type=int, default=0, help="use N evenly spaced tasks (0 = all)")
    ap.add_argument("--budget-usd", type=float, default=1.8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="bedrock: start no new task after this")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    ds = load_dataset()
    tasks = ds.tasks
    if a.subset and a.subset < len(tasks):
        stride = len(tasks) // a.subset
        tasks = tasks[::stride][: a.subset]
    RESULTS.mkdir(parents=True, exist_ok=True)
    UI_DATA.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="orch-bench-"))
    try:
        if a.llm == "bedrock":
            res, raw = run_planners_bedrock(ds, tasks, workdir, a.budget_usd, a.threads, a.max_minutes)
            out = a.out or RESULTS / "results_bedrock.json"
            payload = {"meta": {**environment(), "dataset_seed": ds.seed}, "planners": res}
            out.write_text(json.dumps(payload, indent=1) + "\n")
            shutil.copy(out, UI_DATA / "results_bedrock.json")
            print(json.dumps(res["strategies"], indent=1))
            log(f"wrote {out} (total cost ${res['total_cost_usd']})")
            return

        out = a.out or RESULTS / "results.json"
        payload: dict[str, Any] = json.loads(out.read_text()) if out.exists() and a.only != "all" else {}
        payload["meta"] = {
            **environment(),
            "dataset": {
                "path": "bench/dataset/tasks.json",
                "seed": ds.seed,
                "tasks": len(tasks),
                "nodes": sum(len(t.nodes) for t in tasks),
            },
            "config": {
                "agents": "6 worker processes: 2 retriever, 2 analyst, 2 writer",
                "baseline_agents": "1 worker process",
                "tool_latency_ms": TOOL_LATENCY_S * 1000,
                "node_timeout_ms": NODE_TIMEOUT_S * 1000,
                "max_attempts": MAX_ATTEMPTS,
                "baseline_max_restarts": MAX_ATTEMPTS - 1,
                "backoff": "20 ms base, factor 2, 25% jitter, 500 ms cap",
            },
            "model_note": "Fault and load results involve no model. Planner results use the "
            "scripted model (deterministic simulation).",
        }
        if a.only in ("all", "faults", "load"):
            bench = Bench(ds, workdir)
            try:
                if a.only in ("all", "faults"):
                    payload["fault_scenarios"], raw = bench.fault_scenarios(tasks, FAULT_SCENARIOS)
                    (RESULTS / "raw_fault_runs.json").write_text(json.dumps(raw) + "\n")
                if a.only in ("all", "load"):
                    payload["load"] = bench.load_test(tasks)
            finally:
                bench.close()
        if a.only in ("all", "planners"):
            payload["planners"], raw, traces = run_planners_scripted(ds, tasks, workdir)
            (RESULTS / "raw_planner_runs_scripted.json").write_text(json.dumps(raw) + "\n")
            (UI_DATA / "planner_traces.json").write_text(json.dumps(traces) + "\n")
        if a.only in ("all", "traces"):
            payload["recorded_traces"] = record_traces(ds, Path(tempfile.mkdtemp(prefix="orch-trace-")))
        out.write_text(json.dumps(payload, indent=1) + "\n")
        shutil.copy(out, UI_DATA / "results.json")
        log(f"wrote {out}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
