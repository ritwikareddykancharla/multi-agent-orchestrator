"""Real worker processes, real SIGKILL."""

from __future__ import annotations

import os

import pytest

from orchestrator import faults as F
from orchestrator.baseline import SequentialBaseline
from orchestrator.engine import Engine, EngineConfig
from orchestrator.faults import FaultInjector, FaultSpec
from orchestrator.metrics import run_metrics, with_cycle
from orchestrator.models import COMPLETED, WF_COMPLETED, WF_FAILED, WF_REJECTED
from orchestrator.pool import ProcessAgentPool
from orchestrator.store import Store
from orchestrator.tools import MockBackend
from tests.conftest import KV, diamond

EXPECTED = {"a": 3, "b": 4, "c": 7, "d": 7, "e": 14, "f": 14}
CFG = dict(node_timeout_s=0.4, backoff_base_s=0.01, poll_interval_s=0.02)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("proc")
    store = Store(str(d / "orch.db"))
    backend = MockBackend(str(d / "backend.db"))
    backend.seed_kv(KV)
    pool = ProcessAgentPool(store.path, backend.path, tool_latency_s=0.005)
    base_pool = ProcessAgentPool(
        str(d / "base.db"), backend.path, roles=("generalist",), per_role=1, tool_latency_s=0.005
    )
    pool.wait_ready()
    base_pool.wait_ready()
    yield store, backend, pool, base_pool
    pool.shutdown()
    base_pool.shutdown()
    store.close()
    backend.close()


def engine(env, wid=None, **fault):
    store, _, pool, _ = env
    pool.wait_ready()
    inj = FaultInjector()
    if fault:
        inj.add(wid, FaultSpec(**fault))
    return Engine(store, pool, EngineConfig(**CFG), inj)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def ev(result, t):
    return [e for e in result.events if e["type"] == t]


def test_workflow_runs_across_six_processes(env):
    r = engine(env).run_workflow(diamond("p-ok"))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    assert {e["agent"].split("-")[0] for e in ev(r, "node_assigned")} == {"retriever", "analyst", "writer"}


@pytest.mark.parametrize("point", [F.BEFORE_TOOL, F.AFTER_TOOL])
def test_sigkill_mid_node_is_recovered_without_rerunning_completed_nodes(env, point):
    _, backend, pool, _ = env
    wid = f"p-kill-{point}"
    r = engine(env, wid, kind=F.KILL, node_id="d", point=point).run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    mark = ev(r, "fault_injected")[0]
    assert mark["kind"] == "kill" and mark["pid"] and not pid_alive(mark["pid"])  # the process is really gone
    died = [e for e in ev(r, "agent_died") if e["agent"] == mark["agent"]]
    assert died and died[0]["reason"] == "exit"
    assert r.attempts == {"a": 1, "b": 1, "c": 1, "d": 2, "e": 1, "f": 1}
    runs = [e for e in ev(r, "node_assigned") if e["node"] == "d"]
    assert runs[1]["agent"] != runs[0]["agent"] and runs[1]["reassigned_from"] == runs[0]["agent"]
    assert sorted(backend.records(wid)) == [("R1", 7), ("R2", 14)]
    assert backend.duplicate_count(wid) == 0
    rec = ev(r, "node_recovered")[0]
    assert 0 < rec["recovery_ms"] < 2000
    pool.wait_ready()  # a replacement process took the dead agent's place
    assert len(pool.ready_agents("writer")) == 2
    assert mark["agent"] not in pool.ready_agents("writer")


def test_hung_tool_process_is_killed_at_the_timeout(env):
    _, backend, _, _ = env
    wid = "p-hang"
    r = engine(env, wid, kind=F.HANG, node_id="f", point=F.AFTER_TOOL, hang_s=20).run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    mark = ev(r, "fault_injected")[0]
    assert not pid_alive(mark["pid"])
    assert ev(r, "node_timeout")[0]["node"] == "f"
    assert r.duration_ms < 5000  # nowhere near the 20 s hang
    assert backend.duplicate_count(wid) == 0  # the write had already landed before the hang


def test_malformed_output_retried(env):
    _, backend, _, _ = env
    wid = "p-mal"
    r = engine(env, wid, kind=F.MALFORMED, node_id="d", fail_attempts=2).run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED and r.attempts["d"] == 3 and backend.duplicate_count(wid) == 0


def test_cycle_rejected(env):
    _, backend, _, _ = env
    r = engine(env).run_workflow(with_cycle(diamond("p-cyc"), "c", "f"))
    assert r.status == WF_REJECTED and backend.records("p-cyc") == []


def test_coordinator_crash_and_resume_from_checkpoint(env):
    store, backend, pool, _ = env
    wid = "p-crash"
    first = engine(env)
    first.crash_after_checkpoints = 2
    first.submit(diamond(wid))
    first.run_until_idle()
    done = {n for n, s in store.latest_checkpoint(wid)["snapshot"]["status"].items() if s == COMPLETED}
    second = Engine(store, pool, EngineConfig(**CFG))
    second.resume(wid)
    second.run_until_idle()
    r = second.result(wid)
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    at = next(i for i, e in enumerate(r.events) if e["type"] == "workflow_resumed")
    assert {e["node"] for e in r.events[at:] if e["type"] == "node_assigned"}.isdisjoint(done)
    assert backend.duplicate_count(wid) == 0


def test_baseline_duplicates_where_orchestrator_does_not(env, dataset):
    store, backend, pool, base_pool = env
    # Kill the last node after its tool ran: every earlier write is repeated by the baseline.
    for system in ("orchestrator", "baseline"):
        wid = f"p-cmp-{system}"
        inj = FaultInjector()
        inj.add(wid, FaultSpec(F.KILL, "f", F.AFTER_TOOL))
        if system == "orchestrator":
            pool.wait_ready()
            r = Engine(store, pool, EngineConfig(**CFG), inj).run_workflow(diamond(wid))
            assert r.executions == 7 and backend.duplicate_count(wid) == 0
        else:
            base_pool.wait_ready()
            r = SequentialBaseline(base_pool, node_timeout_s=0.4, injector=inj).run(diamond(wid))
            assert r.executions == 12 and backend.duplicate_count(wid) == 2
        assert r.status == WF_COMPLETED and r.outputs == EXPECTED


def test_peer_message_is_relayed_between_agent_processes(env):
    eng = engine(env)
    acks = []
    route = eng._route
    eng._route = lambda m: (acks.append(m) if m.type == "PEER_ACK" else None, route(m))[1]
    eng.submit(diamond("p-peer"))
    eng.send_peer("analyst-1", "writer", "p-peer", {"q": 1})
    eng.run_until_idle()
    assert len(acks) == 1 and acks[0].sender.startswith("writer") and acks[0].payload["echo"] == {"q": 1}


def test_concurrent_workflows_with_mixed_faults_complete_exactly_once(env, dataset):
    """Adversarial load: 40 workflows at once, faults in most of them."""
    store, backend, pool, _ = env
    backend.seed_kv(dataset.kv)
    pool.wait_ready()
    inj = FaultInjector()
    eng = Engine(store, pool, EngineConfig(**CFG), inj)
    tasks = dataset.tasks[:40]
    unrecoverable = set()
    for i, t in enumerate(tasks):
        wid = f"p-load-{t.task_id}"
        kind = ("kill", "malformed", "hang", None)[i % 4]
        if kind == "hang" and i % 8 != 2:
            kind = "kill"
        if kind:
            f = FaultSpec.from_dict(dataset.fault_plans[t.task_id][kind])
            inj.add(wid, f)
            if f.fail_attempts >= 4:
                unrecoverable.add(wid)
        eng.submit(t.spec(wid))
    eng.run_until_idle()
    for t in tasks:
        wid = f"p-load-{t.task_id}"
        row = run_metrics(t, eng.result(wid), backend)
        assert row["duplicate_side_effects"] == 0, wid
        assert row["completed_nodes_rerun"] == 0, wid
        if wid in unrecoverable:
            assert row["status"] == WF_FAILED
        else:
            assert row["exactly_once_correct"], (wid, row)
    backend.seed_kv(KV)
