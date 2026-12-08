"""Render the results tables in README.md from bench/results/*.json.

Everything between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` is replaced,
so no number in the README is typed by hand.

    uv run python bench/render_results.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

FAULTS = [
    ("kill", "Agent process killed mid-node"),
    ("hang", "Tool hangs past its timeout"),
    ("malformed", "Tool returns malformed output"),
    ("coordinator_crash", "Coordinator restarted"),
    ("none", "No fault"),
]
STRATEGIES = {
    "react": "ReAct",
    "planner_executor": "Planner-executor",
    "reflection": "Reflection loop",
    "multi_agent_delegation": "Multi-agent delegation",
}


def n(v: Any, d: int = 0) -> str:
    return "n/a" if v is None else f"{v:,.{d}f}"


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def fault_tables(res: dict[str, Any]) -> list[str]:
    fs, meta = res["fault_scenarios"], res["meta"]
    ds, cfg = meta["dataset"], meta["config"]
    out = [
        "### Fault recovery against the baseline (no model involved)",
        "",
        f"{ds['tasks']} workflows ({ds['nodes']:,} nodes) per scenario, one injected fault per workflow, dataset seed "
        f"`{ds['seed']}`. Orchestrator: {cfg['agents']}. Baseline: {cfg['baseline_agents']}, no checkpoints, "
        f"restarts the whole workflow on any failure. Both get a {cfg['node_timeout_ms']:.0f} ms node timeout and "
        f"{cfg['max_attempts']} tries. Mock tool latency {cfg['tool_latency_ms']:.0f} ms. "
        f"Source: `bench/results/results.json`, generated {meta['generated_at']}.",
        "",
        "| Injected fault | System | Workflows completed | Completed, every record written exactly once | "
        "Node runs repeated | Completed nodes run again | Recovery p50 / p95 (ms) | Duplicate writes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in FAULTS:
        for system in ("orchestrator", "baseline"):
            a = fs[key][system]
            rec = a.get("resume_to_done_ms") if key == "coordinator_crash" else a["recovery_ms"]
            rec_s = f"{n(rec['p50'], 1)} / {n(rec['p95'], 1)}" if rec and rec["n"] else "n/a"
            out.append(
                f"| {label if system == 'orchestrator' else ''} | {system} | {a['completed']} / {a['workflows']} | "
                f"{a['exactly_once_correct']} / {a['workflows']} | {a['reexecuted_nodes_total']:,} | "
                f"{a['completed_nodes_rerun_total']:,} | {rec_s} | {a['duplicate_side_effects']:,} |"
            )
    h, m = fs["hang"]["orchestrator"], fs["malformed"]["orchestrator"]
    out += [
        "",
        f"Recovery time runs from the moment the fault fires until the affected node is complete again. For a hung "
        f"tool it includes the {cfg['node_timeout_ms']:.0f} ms timeout. For the coordinator restart it is the time "
        f"from resume until the workflow is done. In the hang and malformed-output scenarios the fault repeats on "
        f"every attempt in {h['unrecoverable_workflows']} and {m['unrecoverable_workflows']} workflows "
        f"respectively; those cannot complete under any recovery strategy. The orchestrator failed "
        f"{h['unrecoverable_failed_cleanly']} of {h['unrecoverable_workflows']} and "
        f"{m['unrecoverable_failed_cleanly']} of {m['unrecoverable_workflows']} of them without leaving a duplicate "
        f"write; the baseline {fs['hang']['baseline']['unrecoverable_failed_cleanly']} of "
        f"{fs['hang']['baseline']['unrecoverable_workflows']} and "
        f"{fs['malformed']['baseline']['unrecoverable_failed_cleanly']} of "
        f"{fs['malformed']['baseline']['unrecoverable_workflows']}.",
        "",
        "**Dependency cycle** (no valid execution exists; the correct behaviour is to reject the workflow):",
        "",
        "| System | Cycles reported | Nodes run before stopping | Workflows left with partial writes | Time to decision p50 (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for system in ("orchestrator", "baseline"):
        a = fs["cycle"][system]
        out.append(
            f"| {system} | {a['cycles_detected']} / {a['workflows']} | {a['nodes_executed_before_stop']:,} | "
            f"{a['workflows_with_partial_side_effects']} | {n(a['duration_ms']['p50'], 1)} |"
        )
    load = res["load"]
    out += [
        "",
        "### Load test (no model involved)",
        "",
        "All workflows submitted at once to one coordinator and six agent processes.",
        "",
        "| Run | Workflows | Wall time (s) | Workflows / s | Node runs / s | Completed | Completed nodes run again | Duplicate writes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("no_faults", "No faults"), ("mixed_faults", "Mixed faults")):
        a = load[key]
        out.append(
            f"| {label} | {a['concurrent_workflows']} | {n(a['wall_s'], 2)} | {n(a['workflows_per_s'], 1)} | "
            f"{n(a['node_executions_per_s'], 1)} | {a['completed']} / {a['workflows']} | "
            f"{a['completed_nodes_rerun_total']} | {a['duplicate_side_effects']} |"
        )
    mix, mf = load["mixed_faults"]["fault_mix"], load["mixed_faults"]
    out += [
        "",
        f"Mixed-fault run: {mix['kill']} kills, {mix['malformed']} malformed outputs, {mix['hang']} hangs, "
        f"{mix['none']} clean workflows; {mf['unrecoverable_workflows']} of them carry a fault that repeats on "
        f"every attempt and are expected to fail.",
    ]
    return out


def planner_table(p: dict[str, Any]) -> list[str]:
    out = [
        "| Strategy | Tasks solved | Model calls / task | Tool calls / task | Steps / task | Input tokens | "
        "Output tokens | Cost / task (USD) | Latency p50 (ms) | Latency mean (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in STRATEGIES.items():
        a = p["strategies"][key]
        out.append(
            f"| {label} | {a['success']} / {a['tasks']} ({pct(a['success_rate'])}) | {n(a['llm_calls_mean'], 2)} | "
            f"{n(a['tool_calls_mean'], 2)} | {n(a['steps_mean'], 2)} | {n(a['input_tokens_mean'])} | "
            f"{n(a['output_tokens_mean'])} | {a['cost_usd_mean']:.4f} | {n(a['latency_ms']['p50'])} | "
            f"{n(a['latency_ms']['mean'])} |"
        )
    return out


def planner_sections(res: dict[str, Any], bedrock: dict[str, Any] | None) -> list[str]:
    p = res["planners"]
    sp = p["scripted_params"]
    out = [
        "",
        "### Planner comparison: scripted model (deterministic simulation)",
        "",
        f"> These rows were produced **without a real model**. A seeded stand-in returns the correct tool call and "
        f"gets each decision wrong {pct(sp['wrong_rate'])} of the time (half of those are rejected by the tool, half "
        f"silently produce a wrong value); {pct(sp['error_rate'])} of calls fail outright; a critique call catches "
        f"{pct(sp['critic_detect_rate'])} of wrong steps. Tokens are estimated from the real prompt text "
        f"({sp['token_estimate']}), latency from `{sp['latency_model_ms']}`, cost from list prices of "
        f"${p['price_usd_per_1m_tokens']['input']:.2f} / ${p['price_usd_per_1m_tokens']['output']:.2f} per million "
        f"tokens. The table compares the structure of the strategies under one shared error rate. It says nothing "
        f"about any real model.",
        "",
        f"{p['tasks']} tasks, seed `{sp['seed']}`.",
        "",
        *planner_table(p),
        "",
        "Tasks solved as the simulated per-decision error rate changes (scripted model, deterministic simulation):",
        "",
        "| Chance one decision is wrong | " + " | ".join(STRATEGIES.values()) + " |",
        "| ---: | " + " | ".join("---:" for _ in STRATEGIES) + " |",
    ]
    for row in p["sensitivity_to_wrong_rate"]:
        out.append(
            f"| {pct(row['wrong_rate'])} | "
            + " | ".join(pct(row[k]["success_rate"]) for k in STRATEGIES)
            + " |"
        )
    out += ["", "### Planner comparison: real model on Amazon Bedrock", ""]
    if bedrock is None:
        out.append(
            "**Bedrock results: not yet run.** `bench/run_bedrock.sh` reruns this comparison against Bedrock."
        )
        return out
    b = bedrock["planners"]
    b["llm_failures_total"] = sum(a["llm_failures_total"] for a in b["strategies"].values())
    out += [
        f"Model `{b['model']}`, region `{b['region']}`, temperature 0, one run per task, on {b['tasks']} tasks from a "
        f"subset of the same dataset (taken from every {res['meta']['dataset']['tasks'] // b['tasks_requested']}th task, "
        f"{b['llm_failures_total']} model calls in total failed or returned unparseable JSON and were retried). "
        f"Total spend ${b['total_cost_usd']:.2f}. Token "
        f"counts and call latency are as reported by Bedrock; latency for the strategies that run steps in parallel "
        f"is the critical path over measured call latencies, because the benchmark issued calls one at a time. "
        f"Source: `bench/results/results_bedrock.json`, generated {bedrock['meta']['generated_at']}.",
        "",
        *planner_table(b),
    ]
    if b.get("stopped_by_time_limit"):
        out += [
            "",
            f"Only {b['tasks']} of the {b['tasks_requested']} requested tasks ran: Bedrock throttled the account "
            "for most of the session and the run was stopped on a time limit. The runner is resumable; "
            "`bench/run_bedrock.sh` continues from the recorded tasks.",
        ]
    if b.get("stopped_by_budget"):
        out += [
            "",
            f"The run stopped at its ${b['budget_usd']:.2f} budget before all {b['tasks_requested']} requested tasks ran.",
        ]
    return out


def main() -> None:
    res = json.loads((RESULTS / "results.json").read_text())
    bpath = RESULTS / "results_bedrock.json"
    bedrock = json.loads(bpath.read_text()) if bpath.exists() else None
    block = "\n".join(fault_tables(res) + planner_sections(res, bedrock))
    text = README.read_text()
    a, b = text.index(START) + len(START), text.index(END)
    README.write_text(text[:a] + "\n" + block + "\n" + text[b:])
    for name in ("results.json", "results_bedrock.json"):
        if (RESULTS / name).exists():
            shutil.copy(RESULTS / name, ROOT / "ui" / "data" / name)
    print(block)


if __name__ == "__main__":
    main()
