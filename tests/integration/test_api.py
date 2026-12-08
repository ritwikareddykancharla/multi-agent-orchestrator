from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    os.environ["ORCH_DATA_DIR"] = str(tmp_path_factory.mktemp("api"))
    os.environ["ORCH_POOL"] = "inline"
    from orchestrator.api import app

    with TestClient(app) as c:
        yield c


def test_health_lists_agents(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and set(body["agents"]) == {"retriever", "analyst", "writer"}
    assert body["tasks"] == 200


def test_run_task_and_read_it_back(client):
    r = client.post("/api/workflows", json={"workflow_id": "api-1", "task_id": "t005"})
    assert r.status_code == 201
    body = r.json()
    task = client.get("/api/tasks/t005").json()
    assert body["status"] == "COMPLETED"
    assert body["outputs"] == task["expected_outputs"]
    assert {x["record_id"]: x["value"] for x in body["records"]} == task["expected_records"]
    got = client.get("/api/workflows/api-1").json()
    assert got["status"] == "COMPLETED" and got["checkpoint_seq"] >= len(task["nodes"])
    assert len(client.get("/api/workflows/api-1/checkpoints").json()) == got["checkpoint_seq"]
    assert any(e["type"] == "node_completed" for e in client.get("/api/workflows/api-1/events").json())
    assert "out:n1" in client.get("/api/workflows/api-1/state").json()
    assert any(m["type"] == "ASSIGN" for m in client.get("/api/workflows/api-1/messages").json())
    assert any(w["workflow_id"] == "api-1" for w in client.get("/api/workflows").json())


def test_injected_kill_is_recovered(client):
    body = client.post(
        "/api/workflows",
        json={
            "workflow_id": "api-kill",
            "task_id": "t005",
            "fault": {"kind": "kill", "node_id": "n5", "point": "after_tool"},
        },
    ).json()
    assert body["status"] == "COMPLETED" and body["duplicate_side_effects"] == 0
    assert body["attempts"]["n5"] == 2
    assert any(e["type"] == "node_recovered" for e in body["events"])


def test_custom_dag_with_cycle_is_rejected(client):
    nodes = [
        {"id": "a", "tool": "compute", "args": {"op": "sum"}, "deps": ["b"]},
        {"id": "b", "tool": "compute", "args": {"op": "sum"}, "deps": ["a"]},
    ]
    body = client.post("/api/workflows", json={"nodes": nodes}).json()
    assert body["status"] == "REJECTED" and "cycle" in body["error"]


def test_approval_gate_over_http(client):
    nodes = [
        {"id": "a", "tool": "lookup", "args": {"key": "K00"}},
        {
            "id": "w",
            "tool": "write_record",
            "args": {"record_id": "R"},
            "deps": ["a"],
            "requires_approval": True,
        },
    ]
    body = client.post("/api/workflows", json={"workflow_id": "api-appr", "nodes": nodes}).json()
    assert body["status"] == "PAUSED" and body["records"] == []
    assert client.post("/api/workflows/api-appr/approve", json={"node_id": "zz"}).status_code == 404
    done = client.post("/api/workflows/api-appr/approve", json={"node_id": "w"}).json()
    assert done["status"] == "COMPLETED" and len(done["records"]) == 1
    assert client.post("/api/workflows/api-appr/approve", json={"node_id": "w"}).status_code == 409
    assert client.post("/api/workflows/api-appr/resume").status_code == 409


def test_error_responses(client):
    assert client.get("/api/workflows/nope").status_code == 404
    assert client.get("/api/tasks/nope").status_code == 404
    assert client.post("/api/workflows", json={}).status_code == 422
    assert client.post("/api/workflows", json={"task_id": "t001", "nodes": []}).status_code == 422
    assert client.post("/api/workflows", json={"task_id": "nope"}).status_code == 404
    bad_fault = {"task_id": "t001", "fault": {"kind": "meteor", "node_id": "n1"}}
    assert client.post("/api/workflows", json=bad_fault).status_code == 422
    assert client.post("/api/planner/run", json={"task_id": "t001", "strategy": "magic"}).status_code == 422


@pytest.mark.parametrize("strategy", ["react", "planner_executor", "reflection", "multi_agent_delegation"])
def test_planner_endpoint(client, strategy):
    body = client.post(
        "/api/planner/run", json={"task_id": "t010", "strategy": strategy, "wrong_rate": 0, "error_rate": 0}
    ).json()
    assert body["strategy"] == strategy and body["success"] is True
    assert body["simulated"] is True and body["trace"]


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
