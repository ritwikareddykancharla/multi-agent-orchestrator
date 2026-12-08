from __future__ import annotations

import pytest

from orchestrator.engine import Engine, EngineConfig
from orchestrator.faults import FaultInjector
from orchestrator.models import NodeSpec, WorkflowSpec
from orchestrator.pool import InlineAgentPool
from orchestrator.store import Store
from orchestrator.tasks import load_dataset
from orchestrator.tools import MockBackend

KV = {"K1": 3, "K2": 4, "K3": 10}


def diamond(wid: str = "wf") -> WorkflowSpec:
    """a, b -> c -> d (write R1); c -> e -> f (write R2)."""
    return WorkflowSpec(
        wid,
        [
            NodeSpec("a", "lookup", {"key": "K1"}),
            NodeSpec("b", "lookup", {"key": "K2"}),
            NodeSpec("c", "compute", {"op": "sum"}, ["a", "b"]),
            NodeSpec("d", "write_record", {"record_id": "R1"}, ["c"]),
            NodeSpec("e", "compute", {"op": "scale", "k": 2}, ["c"]),
            NodeSpec("f", "write_record", {"record_id": "R2"}, ["e"]),
        ],
    )


FAST = dict(node_timeout_s=0.15, backoff_base_s=0.005, poll_interval_s=0.005)


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "orch.db"))
    yield s
    s.close()


@pytest.fixture
def backend(tmp_path):
    b = MockBackend(str(tmp_path / "backend.db"))
    b.seed_kv(KV)
    yield b
    b.close()


@pytest.fixture
def pool(store, backend):
    return InlineAgentPool(store, backend)


@pytest.fixture
def make_engine(store, pool):
    def make(injector: FaultInjector | None = None, **cfg) -> Engine:
        return Engine(store, pool, EngineConfig(**{**FAST, **cfg}), injector)

    return make


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()
