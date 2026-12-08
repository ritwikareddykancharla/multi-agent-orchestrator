import json
from pathlib import Path

from orchestrator import faults as F
from orchestrator.baseline import SequentialBaseline
from orchestrator.faults import FaultInjector, FaultSpec
from orchestrator.metrics import aggregate, percentile, run_metrics, with_cycle
from orchestrator.models import WF_COMPLETED, WF_FAILED
from orchestrator.pool import InlineAgentPool
from orchestrator.tasks import check_outcome, evaluate, generate_dataset
from tests.conftest import diamond

EXPECTED = {"a": 3, "b": 4, "c": 7, "d": 7, "e": 14, "f": 14}


def base(store, backend, wid=None, **fault):
    inj = FaultInjector()
    if fault:
        inj.add(wid, FaultSpec(**fault))
    pool = InlineAgentPool(store, backend, roles=("generalist",), per_role=1)
    return SequentialBaseline(pool, node_timeout_s=0.1, max_restarts=3, injector=inj)


def test_baseline_completes_without_faults(store, backend):
    r = base(store, backend).run(diamond("b0"))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED and r.executions == 6
    assert backend.duplicate_count("b0") == 0


def test_baseline_restarts_from_the_first_node_and_duplicates_writes(store, backend):
    # f is the last node; by the time it fails, d has already written R1.
    r = base(store, backend, "b1", kind=F.KILL, node_id="f", point=F.BEFORE_TOOL).run(diamond("b1"))
    assert r.status == WF_COMPLETED and r.outputs == EXPECTED
    assert [e["type"] for e in r.events].count("workflow_restarted") == 1
    assert r.executions == 12  # five completed nodes and the failed one, all run again
    assert backend.duplicate_count("b1") == 1
    assert [x for x in backend.records("b1") if x[0] == "R1"] == [("R1", 7), ("R1", 7)]


def test_baseline_gives_up_after_max_restarts(store, backend):
    r = base(store, backend, "b2", kind=F.MALFORMED, node_id="c", fail_attempts=99).run(diamond("b2"))
    assert r.status == WF_FAILED and "gave up" in r.error
    assert r.attempts["c"] == 4


def test_baseline_on_a_cycle_stalls_after_running_the_prefix(store, backend):
    spec = with_cycle(diamond("b3"), "e", "f")  # d (a write) is outside the cycle
    r = base(store, backend).run(spec)
    assert r.status == WF_FAILED and "stalled" in r.error
    assert backend.records("b3") == [("R1", 7)]  # partial side effect


def test_dataset_is_reproducible_from_its_seed():
    path = Path(__file__).resolve().parents[2] / "bench" / "dataset" / "tasks.json"
    on_disk = json.loads(path.read_text())
    again = generate_dataset(on_disk["seed"], on_disk["count"])
    assert again == on_disk
    assert len(on_disk["tasks"]) == 200


def test_dataset_shape_and_known_outcomes(dataset):
    for t in dataset.tasks:
        assert 3 <= len(t.nodes) <= 12
        tools = {n.tool for n in t.nodes}
        assert tools == {"lookup", "compute", "write_record"}
        outputs, records = evaluate(t.nodes, dataset.kv)
        assert outputs == t.expected_outputs and records == t.expected_records
        assert set(t.goal_lines) == {n.id for n in t.nodes}
        plan = dataset.fault_plans[t.task_id]
        assert plan["kill"]["node_id"] in t.expected_outputs


def test_check_outcome_flags_wrong_values_and_duplicates(dataset):
    t = dataset.tasks[0]
    recs = list(t.expected_records.items())
    assert check_outcome(t, t.expected_outputs, recs) == (True, None)
    assert not check_outcome(t, t.expected_outputs, recs + recs[:1])[0]
    bad = dict(t.expected_outputs)
    bad[next(iter(bad))] += 1
    assert not check_outcome(t, bad, recs)[0]


def test_metrics_count_wasted_work(store, backend, dataset):
    t = dataset.tasks[0]
    backend.seed_kv(dataset.kv)
    last = t.nodes[-1].id
    b = base(store, backend, "m1", kind=F.KILL, node_id=last, point=F.AFTER_TOOL)
    row = run_metrics(t, b.run(t.spec("m1")), backend)
    n = len(t.nodes)
    assert row["completed"] and not row["exactly_once_correct"]
    assert row["executions"] == 2 * n and row["reexecuted_nodes"] == n
    assert row["completed_nodes_rerun"] == n - 1
    assert row["duplicate_side_effects"] >= 1 and row["recovery_ms"] is not None
    agg = aggregate([{**row, "expected_unrecoverable": False}])
    assert agg["completion_rate"] == 1.0 and agg["workflows_with_duplicates"] == 1


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([], 95) is None
    assert percentile([5], 95) == 5
