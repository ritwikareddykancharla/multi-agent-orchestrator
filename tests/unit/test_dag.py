import pytest

from orchestrator import dag
from orchestrator.models import NodeSpec, WorkflowSpec
from tests.conftest import diamond


def test_valid_dag_passes_and_orders_dependencies_first():
    spec = diamond()
    dag.validate(spec)
    order = dag.topo_order(spec)
    for n in spec.nodes:
        for d in n.deps:
            assert order.index(d) < order.index(n.id)


def test_levels_are_longest_path():
    assert dag.levels(diamond()) == {"a": 0, "b": 0, "c": 1, "d": 2, "e": 2, "f": 3}


def test_cycle_is_reported_with_its_path():
    spec = diamond()
    spec.node("c").deps.append("f")  # c -> e -> f -> c
    with pytest.raises(dag.ValidationError) as exc:
        dag.validate(spec)
    cycle = exc.value.cycle
    assert cycle and cycle[0] == cycle[-1]
    assert set(cycle) == {"c", "e", "f"}


def test_self_dependency_is_a_cycle():
    spec = WorkflowSpec("w", [NodeSpec("a", "lookup", {"key": "K1"}, ["a"])])
    with pytest.raises(dag.ValidationError) as exc:
        dag.validate(spec)
    assert exc.value.cycle == ["a", "a"]


def test_unknown_dependency_and_duplicates_rejected():
    with pytest.raises(dag.ValidationError, match="unknown node"):
        dag.validate(WorkflowSpec("w", [NodeSpec("a", "compute", {"op": "sum"}, ["zz"])]))
    with pytest.raises(dag.ValidationError, match="duplicate"):
        dag.validate(WorkflowSpec("w", [NodeSpec("a", "lookup"), NodeSpec("a", "lookup")]))
    with pytest.raises(dag.ValidationError, match="no nodes"):
        dag.validate(WorkflowSpec("w", []))


def test_find_cycle_handles_deep_chain_without_recursion_error():
    edges = {f"n{i}": [f"n{i + 1}"] for i in range(5000)}
    edges["n5000"] = []
    assert dag.find_cycle(edges) is None
    edges["n5000"] = ["n0"]
    assert dag.find_cycle(edges) is not None


def test_descendants():
    assert dag.descendants(diamond(), "c") == {"d", "e", "f"}
    assert dag.descendants(diamond(), "f") == set()
