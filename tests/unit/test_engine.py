"""Engine behaviour on the in-thread agent pool (fast, deterministic)."""

from orchestrator import faults as F
from orchestrator.engine import Engine, EngineConfig
from orchestrator.faults import FaultInjector, FaultSpec
from orchestrator.models import (
    CANCELLED,
    COMPLETED,
    FAILED,
    RESULT,
    SKIPPED,
    WF_COMPLETED,
    WF_DEADLOCKED,
    WF_FAILED,
    WF_PAUSED,
    WF_REJECTED,
    Message,
    NodeSpec,
    WorkflowSpec,
)
from tests.conftest import FAST, diamond

EXPECTED = {"a": 3, "b": 4, "c": 7, "d": 7, "e": 14, "f": 14}


def types(result, t):
    return [e for e in result.events if e["type"] == t]


def inject(wid, **kw):
    inj = FaultInjector()
    inj.add(wid, FaultSpec(**kw))
    return inj


def test_runs_dag_and_produces_expected_outputs(make_engine, backend):
    r = make_engine().run_workflow(diamond())
    assert r.status == WF_COMPLETED
    assert r.outputs == EXPECTED
    assert sorted(backend.records("wf")) == [("R1", 7), ("R2", 14)]
    assert r.executions == 6


def test_no_node_is_assigned_before_its_dependencies_complete(make_engine):
    r = make_engine().run_workflow(diamond())
    spec = diamond()
    done: set[str] = set()
    for e in r.events:  # log order is the coordinator's decision order
        if e["type"] == "node_assigned":
            assert set(spec.node(e["node"]).deps) <= done
        if e["type"] == "node_completed":
            done.add(e["node"])


def test_nodes_go_to_the_agent_role_that_owns_the_tool(make_engine):
    r = make_engine().run_workflow(diamond())
    spec = diamond()
    for e in types(r, "node_assigned"):
        assert e["agent"].startswith(spec.node(e["node"]).role)


def test_checkpoint_after_every_node(make_engine, store):
    make_engine().run_workflow(diamond())
    cps = store.list_checkpoints("wf")
    per_node = [c["node_id"] for c in cps if c["node_id"]]
    assert sorted(per_node) == list("abcdef")
    # each node checkpoint already contains that node's output
    for c in cps:
        if c["node_id"]:
            assert c["snapshot"]["status"][c["node_id"]] == COMPLETED
            assert c["node_id"] in c["snapshot"]["outputs"]
    assert store.get_workflow("wf")["status"] == WF_COMPLETED


def test_killed_agent_node_is_reassigned_and_only_that_node_reruns(make_engine, backend):
    for point in (F.BEFORE_TOOL, F.AFTER_TOOL):
        wid = f"kill-{point}"
        r = make_engine(inject(wid, kind=F.KILL, node_id="d", point=point)).run_workflow(diamond(wid))
        assert r.status == WF_COMPLETED and r.outputs == EXPECTED
        assert r.attempts == {"a": 1, "b": 1, "c": 1, "d": 2, "e": 1, "f": 1}
        d_runs = [e for e in types(r, "node_assigned") if e["node"] == "d"]
        assert d_runs[1]["reassigned_from"] == d_runs[0]["agent"]
        assert d_runs[1]["agent"] != d_runs[0]["agent"]
        assert backend.duplicate_count(wid) == 0
        assert sorted(backend.records(wid)) == [("R1", 7), ("R2", 14)]
        assert len(types(r, "node_recovered")) == 1


def test_kill_after_side_effect_does_not_duplicate_the_write(make_engine, backend):
    wid = "kill-after"
    make_engine(inject(wid, kind=F.KILL, node_id="d", point=F.AFTER_TOOL)).run_workflow(diamond(wid))
    assert [r for r in backend.records(wid) if r[0] == "R1"] == [("R1", 7)]


def test_hung_tool_times_out_and_node_is_retried(make_engine, backend):
    wid = "hang"
    r = make_engine(inject(wid, kind=F.HANG, node_id="c", point=F.BEFORE_TOOL)).run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    to = types(r, "node_timeout")
    assert len(to) == 1 and to[0]["node"] == "c" and to[0]["waited_ms"] >= FAST["node_timeout_s"] * 1000
    assert any(e["reason"] == "timeout" for e in types(r, "agent_died"))
    assert backend.duplicate_count(wid) == 0


def test_per_node_timeout_override(make_engine):
    spec = diamond("hang2")
    spec.node("c").timeout_s = 0.03
    r = make_engine(inject("hang2", kind=F.HANG, node_id="c"), node_timeout_s=5.0).run_workflow(spec)
    assert r.status == WF_COMPLETED
    assert types(r, "node_timeout")[0]["waited_ms"] < 1000


def test_malformed_output_is_retried_with_growing_backoff(make_engine, backend):
    wid = "mal"
    eng = make_engine(inject(wid, kind=F.MALFORMED, node_id="d", fail_attempts=3), backoff_jitter=0.0)
    r = eng.run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED and r.attempts["d"] == 4
    fails = [e for e in types(r, "node_failed") if e["node"] == "d"]
    assert [e["kind"] for e in fails] == ["malformed_output"] * 3
    backoffs = [e["backoff_ms"] for e in types(r, "retry_scheduled")]
    assert backoffs == [5.0, 10.0, 20.0]
    assert backend.duplicate_count(wid) == 0  # the write ran four times, applied once


def test_backoff_is_capped_and_jittered(make_engine):
    wid = "mal2"
    eng = make_engine(
        inject(wid, kind=F.MALFORMED, node_id="c", fail_attempts=5),
        max_attempts=6,
        backoff_base_s=0.01,
        backoff_max_s=0.03,
        backoff_jitter=0.25,
    )
    r = eng.run_workflow(diamond(wid))
    assert r.status == WF_COMPLETED
    for nominal, e in zip([10, 20, 30, 30, 30], types(r, "retry_scheduled"), strict=True):
        assert nominal * 0.75 <= e["backoff_ms"] <= nominal * 1.25


def test_persistent_fault_fails_cleanly_after_max_attempts(make_engine, backend):
    wid = "dead"
    r = make_engine(
        inject(wid, kind=F.MALFORMED, node_id="c", fail_attempts=99), max_attempts=3
    ).run_workflow(diamond(wid))
    assert r.status == WF_FAILED and "c" in (r.error or "")
    assert r.attempts["c"] == 3
    assert r.node_status["c"] == FAILED
    assert {r.node_status[n] for n in "def"} == {CANCELLED}
    assert backend.records(wid) == []


def test_cycle_is_rejected_before_any_agent_is_involved(make_engine, backend):
    spec = diamond("cyc")
    spec.node("c").deps.append("f")
    r = make_engine().run_workflow(spec)
    assert r.status == WF_REJECTED
    rej = types(r, "workflow_rejected")[0]
    assert set(rej["cycle"]) == {"c", "e", "f"}
    assert r.executions == 0 and backend.records("cyc") == []


def test_runtime_deadlock_detection_when_validation_is_bypassed(make_engine, backend):
    spec = diamond("dl")
    spec.node("c").deps.append("f")
    r = make_engine().run_workflow(spec, validate=False)
    assert r.status == WF_DEADLOCKED
    ev = types(r, "deadlock_detected")[0]
    assert set(ev["cycle"]) == {"c", "e", "f"}
    assert r.node_status["a"] == COMPLETED and r.node_status["b"] == COMPLETED  # acyclic prefix ran
    assert {r.node_status[n] for n in "cdef"} == {CANCELLED}
    assert backend.records("dl") == []


def test_deadlock_on_dependency_that_can_never_complete(make_engine):
    spec = WorkflowSpec(
        "dl2", [NodeSpec("a", "lookup", {"key": "K1"}), NodeSpec("b", "compute", {"op": "sum"}, ["ghost"])]
    )
    r = make_engine().run_workflow(spec, validate=False)
    assert r.status == WF_DEADLOCKED and "never complete" in r.error


def test_unknown_role_is_rejected(store, backend):
    from orchestrator.pool import InlineAgentPool

    pool = InlineAgentPool(store, backend, roles=("retriever",))
    r = Engine(store, pool, EngineConfig(**FAST)).run_workflow(diamond("norole"))
    assert r.status == WF_REJECTED and "no agent for role" in r.error


def test_coordinator_crash_then_resume_does_not_rerun_completed_nodes(make_engine, store, pool, backend):
    wid = "crash"
    first = make_engine()
    first.crash_after_checkpoints = 3
    first.submit(diamond(wid))
    first.run_until_idle()
    assert first.crashed
    assert store.get_workflow(wid)["status"] == "RUNNING"  # nothing told the store it stopped
    done_before = {n for n, s in store.latest_checkpoint(wid)["snapshot"]["status"].items() if s == COMPLETED}
    assert len(done_before) == 3

    second = Engine(store, pool, EngineConfig(**FAST))
    second.resume(wid)
    second.run_until_idle()
    r = second.result(wid)
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    resumed_at = next(i for i, e in enumerate(r.events) if e["type"] == "workflow_resumed")
    rerun = {e["node"] for e in r.events[resumed_at:] if e["type"] == "node_assigned"}
    assert rerun.isdisjoint(done_before)
    assert rerun == set("abcdef") - done_before
    assert backend.duplicate_count(wid) == 0


def test_resume_reassigns_node_that_was_in_flight(make_engine, store, pool, backend):
    wid = "crash2"
    eng = make_engine()
    eng.submit(diamond(wid))
    # Forge a checkpoint in which d was RUNNING when the coordinator died after writing R1.
    snap = {
        "status": {
            "a": "COMPLETED",
            "b": "COMPLETED",
            "c": "COMPLETED",
            "d": "RUNNING",
            "e": "PENDING",
            "f": "PENDING",
        },
        "outputs": {"a": 3, "b": 4, "c": 7},
        "attempts": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 0, "f": 0},
    }
    store.commit_checkpoint(wid, 50, "c", snap, output=("c", 7))
    backend.write_record(wid, "R1", 7, f"{wid}:d")
    second = Engine(store, pool, EngineConfig(**FAST))
    second.resume(wid)
    second.run_until_idle()
    r = second.result(wid)
    assert r.status == WF_COMPLETED and r.outputs["d"] == 7
    assert sorted(backend.records(wid)) == [("R1", 7), ("R2", 14)]
    assert backend.duplicate_count(wid) == 0


def test_human_approval_gate_pauses_and_resumes(make_engine, store, pool, backend):
    spec = diamond("appr")
    spec.node("d").requires_approval = True
    eng = make_engine()
    r = eng.run_workflow(spec)
    assert r.status == WF_PAUSED
    assert r.node_status["d"] == "WAITING_APPROVAL" and r.node_status["f"] == COMPLETED
    assert ("R1", 7) not in backend.records("appr")
    assert store.get_workflow("appr")["status"] == WF_PAUSED

    second = Engine(store, pool, EngineConfig(**FAST))
    second.approve("appr", "d")
    second.resume("appr")
    second.run_until_idle()
    r2 = second.result("appr")
    assert r2.status == WF_COMPLETED and ("R1", 7) in backend.records("appr")
    assert [e["node"] for e in r2.events if e["type"] == "node_assigned"].count("f") == 1


def test_conditional_branch_skips_node_and_its_dependents(make_engine, backend):
    spec = diamond("cond")
    spec.node("e").when = {"node": "c", "op": ">", "value": 100}
    r = make_engine().run_workflow(spec)
    assert r.status == WF_COMPLETED
    assert r.node_status["e"] == SKIPPED and r.node_status["f"] == SKIPPED
    assert backend.records("cond") == [("R1", 7)]
    spec2 = diamond("cond2")
    spec2.node("e").when = {"node": "c", "op": "==", "value": 7}
    assert make_engine().run_workflow(spec2).node_status["f"] == COMPLETED


def test_stale_and_forged_results_are_ignored(make_engine, pool):
    eng = make_engine()
    eng.submit(diamond("stale"))
    # A result for a node nobody assigned, with a made-up assignment id.
    pool._pending.append(
        Message(
            RESULT,
            sender="analyst-1",
            recipient="coordinator",
            workflow_id="stale",
            node_id="c",
            assignment_id=-1,
            payload={"value": 999},
        )
    )
    eng.run_until_idle()
    r = eng.result("stale")
    assert r.status == WF_COMPLETED and r.outputs["c"] == 7
    assert types(r, "stale_message_ignored")


def test_agents_exchange_messages_through_the_coordinator(make_engine, store):
    eng = make_engine()
    acks = []
    eng.submit(diamond("peer"))
    eng.send_peer("analyst-1", "writer", "peer", {"note": "value for R1 is ready"})
    orig = eng._route

    def spy(msg):
        if msg.type == "PEER_ACK":
            acks.append(msg)
        orig(msg)

    eng._route = spy
    eng.run_until_idle()
    assert len(acks) == 1
    assert acks[0].sender.startswith("writer") and acks[0].recipient == "analyst-1"
    assert acks[0].payload["echo"] == {"note": "value for R1 is ready"}
    routed = [e for e in eng.result("peer").events if e["type"] == "message_routed"]
    assert {e["kind"] for e in routed} == {"PEER", "PEER_ACK"}


def test_message_log_is_persisted(make_engine, store):
    make_engine().run_workflow(diamond("msgs"))
    kinds = [m["type"] for m in store.list_messages("msgs")]
    assert kinds.count("ASSIGN") == 6 and kinds.count("RESULT") == 6


def test_many_workflows_share_one_pool(make_engine, backend):
    eng = make_engine()
    ids = [eng.submit(diamond(f"multi-{i}")) for i in range(25)]
    eng.run_until_idle()
    for wid in ids:
        r = eng.result(wid)
        assert r.status == WF_COMPLETED and r.outputs == EXPECTED
        assert backend.duplicate_count(wid) == 0
