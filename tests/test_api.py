"""HTTP API tests; the investigation endpoint runs with a scripted fake LLM client."""

import copy
import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.agent import investigator
from backend.analytics import config
from backend.api import runs
from backend.api.main import app
from tests.test_agent import GOOD_VERDICT, FakeClient, _call, _resp


@pytest.fixture(scope="module")
def client():
    if not config.BMW_PARQUET.exists() and not config.CASE_JSON.exists():
        pytest.skip("datasets missing")
    with TestClient(app) as c:
        yield c


@pytest.fixture
def tmp_investigations(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATIONS_DIR", tmp_path)
    return tmp_path


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["scenario_ready"] is True


def test_case(client):
    case = client.get("/case").json()
    assert case["symptoms_observed_by_workshop"]["flagged_cell"] == {
        "module": 3,
        "cell": config.SENSOR_CELLS[1],
    }


def test_tools_list_and_run(client):
    names = {t["name"] for t in client.get("/tools").json()}
    assert names == {
        "get_trip_anomalies",
        "check_cell_health",
        "correlate_external_factors",
        "compare_with_history",
    }
    flagged = f"m3c{config.SENSOR_CELLS[1]}"
    r = client.post(
        "/tools/check_cell_health", json={"module": 3, "cell": config.SENSOR_CELLS[1]}
    )
    assert r.status_code == 200 and r.json()["cell"] == flagged
    assert (
        client.post(
            "/tools/check_cell_health", json={"module": 9, "cell": 1}
        ).status_code
        == 422
    )
    assert client.post("/tools/nope", json={}).status_code == 404


def test_series_endpoints(client):
    ev = client.get("/events").json()
    assert len(ev["events"]) > 100 and ev["dtcs"]
    dc_id = next(e["event_id"] for e in reversed(ev["events"]) if e["type"] == "dcfc")
    s = client.get(f"/series/event/{dc_id}", params={"max_points": 50}).json()
    assert s["points"] == 50
    assert len(s["modules"]) == config.N_MODULES
    assert len(s["modules"][2]["temp_c"]) == len(s["t"]) == 50
    assert client.get("/series/event/E999").status_code == 404
    assert (
        client.get("/series/cell", params={"module": config.N_MODULES + 1}).status_code
        == 422
    )
    assert client.get("/series/cell").json()["cell"] == f"m3c{config.SENSOR_CELLS[1]}"
    assert client.get("/series/cooling", params={"module": 3}).json()["sessions"]
    assert client.get("/series/range").json()["weeks"]


def test_investigation_lifecycle(client, tmp_investigations, monkeypatch):
    fake = FakeClient(
        [
            _resp([_call("t1", "check_cell_health", {"module": 3, "cell": 11})]),
            _resp([_call("t2", "submit_verdict", GOOD_VERDICT)]),
        ]
    )
    monkeypatch.setattr(investigator, "make_client", lambda: fake)

    started = client.post("/investigations", json={"effort": "low"})
    assert started.status_code == 202
    inv_id = started.json()["id"]

    deadline = time.monotonic() + 20
    while True:
        body = client.get(f"/investigations/{inv_id}").json()
        if body["status"] not in ("starting", "running") or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    assert body["status"] == "completed"
    assert body["verdict"]["root_cause"]["component"] == "module 3 coolant valve"
    assert body["verdict"]["hypotheses"][1]["confidence_estimate"] == 0.85
    assert body["verdict"]["hypotheses"][1]["confidence_reason"]
    assert "case" not in body
    # Tool results are stripped unless asked for, and `since` pages the trace.
    results = [e for e in body["trace"] if e["type"] == "tool_result"]
    assert results and "result" not in results[0]
    full = client.get(
        f"/investigations/{inv_id}", params={"include_results": True}
    ).json()
    assert "result" in next(e for e in full["trace"] if e["type"] == "tool_result")
    tail = client.get(f"/investigations/{inv_id}", params={"since": 2}).json()
    assert len(tail["trace"]) == body["trace_total"] - 2

    listed = client.get("/investigations").json()
    assert listed[0]["id"] == inv_id and listed[0]["status"] == "completed"
    assert client.get("/investigations/nope").status_code == 404


def test_start_without_key_is_503(client, monkeypatch):
    def no_key():
        raise RuntimeError("No LLM API key")

    monkeypatch.setattr(investigator, "make_client", no_key)
    r = client.post("/investigations", json={})
    assert r.status_code == 503


def test_busy_is_429(client, monkeypatch):
    monkeypatch.setattr(runs, "MAX_CONCURRENT", 0)
    assert client.post("/investigations", json={}).status_code == 429


def test_ml_series(client):
    body = client.get("/series/ml").json()
    assert body["model"]["holdout_r2"] > 0.6
    assert body["onset_by_module"]["3"].startswith("2020-07-01")
    last_dc = [e for e in body["events"] if e["type"] == "dcfc"][-1]
    assert last_dc["residual_k"]["3"] > 5 and last_dc["anomalous"]["3"] is True
    one = client.get("/series/ml", params={"module": 3}).json()
    assert set(one["events"][0]["residual_k"]) == {"3"}
    assert client.get("/series/ml", params={"module": 9}).status_code == 422


def test_modules_endpoint(client):
    body = client.get("/modules").json()
    lay = body["layout"]
    assert (
        lay["modules"] == config.N_MODULES
        and lay["cells_per_module"] == config.CELLS_PER_MODULE
    )
    assert lay["rows"] * lay["cols"] >= lay["modules"]
    assert len(body["modules"]) == config.N_MODULES
    assert body["summary"]["FAULT"] == [3]
    assert {"layout_row", "layout_col", "findings"} <= set(body["modules"][0])


def test_saved_legacy_report_is_returned_without_fabricated_confidence(
    client, tmp_investigations
):
    verdict = copy.deepcopy(GOOD_VERDICT)
    for hypothesis in verdict["hypotheses"]:
        hypothesis.pop("confidence_estimate")
        hypothesis.pop("confidence_reason")
    path = tmp_investigations / "legacy-confidence.json"
    path.write_text(
        json.dumps(
            {
                "id": "legacy-confidence",
                "status": "completed",
                "verdict": verdict,
                "trace": [],
            }
        ),
        encoding="utf-8",
    )
    response = client.get("/investigations/legacy-confidence")
    assert response.status_code == 200
    assert response.json()["verdict"] == verdict
    assert all(
        "confidence_estimate" not in hypothesis
        for hypothesis in response.json()["verdict"]["hypotheses"]
    )
