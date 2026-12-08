import pytest

from orchestrator.store import VersionConflict
from orchestrator.tools import MalformedOutput, ToolBox, ToolError, compute, validate_output


def test_state_compare_and_set(store):
    assert store.put_state("w", "k", 1, "agent-a", expected_version=0) == 1
    assert store.get_state_versioned("w", "k") == (1, 1)
    with pytest.raises(VersionConflict):
        store.put_state("w", "k", 2, "agent-b", expected_version=0)
    assert store.put_state("w", "k", 2, "agent-b", expected_version=1) == 2
    assert store.get_state("w", "k") == 2
    assert store.state_items("w")["k"]["writer"] == "agent-b"


def test_checkpoint_writes_output_and_events_atomically(store):
    store.save_workflow("w", {"workflow_id": "w", "nodes": []}, "RUNNING")
    snap = {"status": {"a": "COMPLETED"}, "outputs": {"a": 5}, "attempts": {"a": 1}}
    store.commit_checkpoint("w", 1, "a", snap, output=("a", 5), events=[(0, {"type": "x"})], status="RUNNING")
    assert store.get_state("w", "out:a") == 5
    assert store.latest_checkpoint("w")["snapshot"] == snap
    assert store.list_events("w") == [{"type": "x"}]


def test_checkpoint_rolls_back_on_error(store):
    store.save_workflow("w", {"workflow_id": "w", "nodes": []}, "RUNNING")

    class Unserialisable:
        pass

    with pytest.raises(TypeError):
        store.commit_checkpoint(
            "w", 1, "a", {"ok": 1}, output=("a", 5), events=[(0, {"bad": Unserialisable()})]
        )
    assert store.latest_checkpoint("w") is None
    assert store.get_state("w", "out:a") is None


def test_latest_checkpoint_is_highest_seq(store):
    for seq in (1, 2, 3):
        store.commit_checkpoint("w", seq, None, {"seq": seq})
    assert store.latest_checkpoint("w")["seq"] == 3
    assert [c["seq"] for c in store.list_checkpoints("w")] == [1, 2, 3]


def test_compute_ops():
    assert compute("sum", [1, 2, 3]) == 6
    assert compute("max", [1, 9, 3]) == 9
    assert compute("min", [4, 2, 3]) == 2
    assert compute("prod_mod", [9973, 5]) == 0
    assert compute("scale", [1, 2], {"k": 3}) == 9
    for bad in (("avg", [1]), ("sum", []), ("sum", ["1"]), ("scale", [1])):
        with pytest.raises(ToolError):
            compute(*bad)


def test_lookup_and_unknown_key(backend):
    tb = ToolBox(backend)
    assert tb.call("lookup", {"key": "K1"}, [], workflow_id="w", idempotency_key=None) == {"value": 3}
    with pytest.raises(ToolError):
        tb.call("lookup", {"key": "nope"}, [], workflow_id="w", idempotency_key=None)
    with pytest.raises(ToolError):
        tb.call("nonexistent", {}, [], workflow_id="w", idempotency_key=None)


def test_write_with_idempotency_key_applies_once(backend):
    tb = ToolBox(backend)
    first = tb.call("write_record", {"record_id": "R"}, [7], workflow_id="w", idempotency_key="w:n")
    second = tb.call("write_record", {"record_id": "R"}, [7], workflow_id="w", idempotency_key="w:n")
    assert first["applied"] is True and second["applied"] is False
    assert backend.records("w") == [("R", 7)]
    assert backend.duplicate_count("w") == 0


def test_write_without_key_duplicates(backend):
    tb = ToolBox(backend)
    for _ in range(3):
        tb.call("write_record", {"record_id": "R"}, [7], workflow_id="w", idempotency_key=None)
    assert backend.duplicate_count("w") == 2


def test_validate_output_rejects_malformed():
    assert validate_output("compute", {"value": 3}) == 3
    for bad in ('{"value": 1', {"value": "3"}, {"value": True}, {}, None, {"value": 1.5}):
        with pytest.raises(MalformedOutput):
            validate_output("compute", bad)
    with pytest.raises(MalformedOutput):
        validate_output("write_record", {"value": 3})
