import json

import pytest

from orchestrator.llm import LLMClient, LLMResponse, LLMTransientError, ScriptedClient, step_signature
from orchestrator.planning import STRATEGIES, PlanningStrategy
from orchestrator.planning.base import critical_path_ms, extract_json, parse_plan, parse_step, plan_problem


@pytest.fixture
def planner_backend(backend, dataset):
    backend.seed_kv(dataset.kv)
    return backend


def scripted(dataset, **kw):
    return ScriptedClient({t.task_id: t for t in dataset.tasks}, list(dataset.kv), **kw)


def test_all_strategies_share_one_interface():
    assert set(STRATEGIES) == {"react", "planner_executor", "reflection", "multi_agent_delegation"}
    for cls in STRATEGIES.values():
        assert issubclass(cls, PlanningStrategy)


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_strategy_solves_tasks_when_the_model_is_always_right(name, dataset, planner_backend):
    llm = scripted(dataset, wrong_rate=0.0, error_rate=0.0, critic_false_positive_rate=0.0)
    for task in dataset.tasks[:25]:
        r = STRATEGIES[name](llm, planner_backend).solve(task)
        assert r.success, r.reason
        assert r.tool_calls == len(task.nodes)
        assert r.simulated and "scripted" in r.model
        assert r.input_tokens > 0 and r.cost_usd > 0


def test_call_counts_follow_strategy_structure(dataset, planner_backend):
    llm = scripted(dataset, wrong_rate=0.0, error_rate=0.0, critic_false_positive_rate=0.0)
    task = dataset.tasks[3]
    n = len(task.nodes)
    calls = {name: cls(llm, planner_backend).solve(task).llm_calls for name, cls in STRATEGIES.items()}
    assert calls == {"react": n + 1, "planner_executor": 1, "reflection": 2, "multi_agent_delegation": n + 1}


def test_scripted_client_is_deterministic(dataset, planner_backend):
    def run():
        llm = scripted(dataset, seed=11, wrong_rate=0.1, error_rate=0.05)
        return [
            cls(llm, planner_backend).solve(t).to_dict()
            for t in dataset.tasks[:15]
            for cls in STRATEGIES.values()
        ]

    assert run() == run()


def test_scripted_client_error_and_wrong_rates_take_effect(dataset):
    llm = scripted(dataset, seed=1, wrong_rate=0.5, error_rate=0.5)
    task = dataset.tasks[0]
    outcomes = {"transient": 0, "bad_json": 0, "ok": 0}
    for _ in range(200):
        try:
            r = llm.complete("s", "p", meta={"task_id": task.task_id, "mode": "plan", "strategy": "x"})
            try:
                json.loads(r.text)
                outcomes["ok"] += 1
            except ValueError:
                outcomes["bad_json"] += 1
        except LLMTransientError:
            outcomes["transient"] += 1
    assert 25 < outcomes["transient"] < 80 and 25 < outcomes["bad_json"] < 80
    with pytest.raises(ValueError):
        llm.complete("s", "p")


def test_extract_json_and_step_parsing():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": {"b": 2}} thanks') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json('{"a": 1')
    assert parse_step({"node": "n1", "tool": "lookup"}) == {
        "node": "n1",
        "tool": "lookup",
        "args": {},
        "deps": [],
    }
    assert parse_step("nope") is None and parse_step({"tool": "lookup"}) is None
    assert parse_plan({"plan": [{"node": "n1", "tool": "lookup"}, 7]}) == [
        {"node": "n1", "tool": "lookup", "args": {}, "deps": []}
    ]
    a = {"tool": "compute", "args": {"op": "sum"}, "deps": ["n2", "n1"]}
    assert step_signature(a) == step_signature({**a, "deps": ["n1", "n2"]})


def test_plan_problem_catches_cycles_and_unknown_tools():
    ok = [{"node": "n1", "tool": "lookup", "args": {"key": "K"}, "deps": []}]
    assert plan_problem(ok) is None
    assert plan_problem([]) == "the plan is empty"
    assert "unknown tool" in plan_problem([{**ok[0], "tool": "email"}])
    cyc = [
        {"node": "n1", "tool": "compute", "args": {}, "deps": ["n2"]},
        {"node": "n2", "tool": "compute", "args": {}, "deps": ["n1"]},
    ]
    assert "cycle" in plan_problem(cyc)


def test_critical_path():
    deps = {"a": [], "b": [], "c": ["a", "b"], "d": ["c"]}
    assert critical_path_ms(deps, {"a": 10, "b": 30, "c": 5, "d": 1}) == 36


class FakeLLM(LLMClient):
    """Returns queued replies per mode; records what it was asked."""

    simulated = True
    model = "fake"

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def complete(self, system, prompt, *, max_tokens=1200, meta=None):
        mode = meta["mode"]
        self.calls.append(mode)
        reply = (
            self.replies[mode].pop(0) if isinstance(self.replies[mode], list) else self.replies[mode](meta)
        )
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(text, 10, 10, 100.0, self.model, True)


def truth(task):
    return [{"node": n.id, "tool": n.tool, "args": n.args, "deps": n.deps} for n in task.nodes]


def test_react_recovers_from_a_tool_error_and_bad_json(dataset, planner_backend):
    task = dataset.tasks[0]
    steps = truth(task)
    bad = {**steps[0], "args": {"key": "K99"}}
    replies = [LLMTransientError("throttled"), '{"thought": "x", "action": ', {"thought": "t", "action": bad}]
    replies += [{"thought": "t", "action": s} for s in steps] + [{"thought": "done", "final": True}]
    r = STRATEGIES["react"](FakeLLM({"react": replies}), planner_backend).solve(task)
    assert r.success
    assert r.tool_calls == len(steps) + 1 and r.llm_calls == len(steps) + 4


def test_react_silent_wrong_step_fails_the_task(dataset, planner_backend):
    task = dataset.tasks[0]
    steps = truth(task)
    other = next(k for k in dataset.kv if dataset.kv[k] != dataset.kv[steps[0]["args"]["key"]])
    steps[0] = {**steps[0], "args": {"key": other}}
    replies = [{"thought": "t", "action": s} for s in steps] + [{"final": True}]
    r = STRATEGIES["react"](FakeLLM({"react": replies}), planner_backend).solve(task)
    assert not r.success


def test_planner_executor_replans_after_tool_error_without_rerunning_done_steps(dataset, planner_backend):
    task = dataset.tasks[0]
    good = truth(task)
    broken = [dict(s) for s in good]
    broken[-1] = {**broken[-1], "deps": []}  # the final write has no input: the tool rejects it
    r = STRATEGIES["planner_executor"](
        FakeLLM({"plan": [{"plan": broken}, {"plan": good}]}), planner_backend
    ).solve(task)
    assert r.success and r.llm_calls == 2
    assert r.tool_calls == len(good) + 1  # only the failed step ran twice


def test_reflection_fixes_a_step_the_critic_flags_before_anything_executes(dataset, planner_backend):
    task = dataset.tasks[0]
    good = truth(task)
    wrong = [dict(s) for s in good]
    wrong[-1] = {**wrong[-1], "args": {"record_id": "WRONG"}}
    llm = FakeLLM(
        {
            "plan": [{"plan": wrong}],
            "critique": [
                {"issues": [{"node": wrong[-1]["node"], "problem": "wrong record"}]},
                {"issues": []},
            ],
            "revise": [{"plan": good}],
        }
    )
    r = STRATEGIES["reflection"](llm, planner_backend).solve(task)
    assert r.success and llm.calls == ["plan", "critique", "revise", "critique"]
    assert r.tool_calls == len(good)  # the wrong write never ran


def test_delegation_specialist_disagreement_is_escalated_and_the_node_repaired(dataset, planner_backend):
    task = dataset.tasks[0]
    good = {s["node"]: s for s in truth(task)}
    wrong_plan = [dict(s) for s in good.values()]
    wrong_plan[-1] = {**wrong_plan[-1], "args": {"record_id": "WRONG"}}
    llm = FakeLLM(
        {
            "plan": [{"plan": wrong_plan}],
            "specialist": lambda meta: good[meta["node"]],
            "tiebreak": lambda meta: good[meta["node"]],
        }
    )
    r = STRATEGIES["multi_agent_delegation"](llm, planner_backend).solve(task)
    assert r.success, r.reason
    assert llm.calls.count("tiebreak") == 1
    assert any(t["kind"] == "repair" for t in r.trace)
    assert r.tool_calls == len(good)


def test_delegation_fails_when_coordinator_and_specialist_agree_on_a_wrong_step(dataset, planner_backend):
    task = dataset.tasks[0]
    wrong = {s["node"]: s for s in truth(task)}
    last = list(wrong)[-1]
    wrong[last] = {**wrong[last], "args": {"record_id": "WRONG"}}
    llm = FakeLLM({"plan": [{"plan": list(wrong.values())}], "specialist": lambda meta: wrong[meta["node"]]})
    r = STRATEGIES["multi_agent_delegation"](llm, planner_backend).solve(task)
    assert not r.success and "tiebreak" not in llm.calls
