"""BMS upload endpoints and switching the active case at runtime."""

import gzip
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.analytics import cases, config
from backend.api import runs
from backend.api.main import app
from backend.bms import export

EXAMPLE = Path("docs/examples/minimal.bms.json")


@pytest.fixture(scope="module")
def client():
    if not config.BMW_PARQUET.exists() and not config.CASE_JSON.exists():
        pytest.skip("datasets missing")
    with TestClient(app) as c:
        yield c
    cases.activate(cases.SCENARIO_ID)


@pytest.fixture
def tmp_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CASES_DIR", tmp_path / "cases")
    yield tmp_path / "cases"
    cases.activate(cases.SCENARIO_ID)


def test_validate_example_file(client):
    r = client.post("/bms/validate", content=EXAMPLE.read_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True and body["summary"]["vehicle"]["id"] == "MY-TEST-001"


def test_validate_gzip_body(client):
    r = client.post("/bms/validate", content=gzip.compress(EXAMPLE.read_bytes()))
    assert r.status_code == 200 and r.json()["valid"] is True


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"", 400),
        (b"{not json", 422),
        (
            EXAMPLE.read_bytes().replace(
                b'"cell": 11, "values"', b'"cell": 13, "values"'
            ),
            422,
        ),
    ],
)
def test_validate_rejects_bad_files(client, body, status):
    r = client.post("/bms/validate", content=body)
    assert r.status_code == status
    if status == 422:
        detail = r.json()["detail"]
        assert detail["valid"] is False and detail["errors"]


def test_import_activate_and_switch_back(client, tmp_cases):
    raw = export.build_log()
    raw["vehicle"]["id"] = "TEST-CAR-1"
    payload = gzip.compress(json.dumps(raw).encode())

    r = client.post("/cases", content=payload)
    assert r.status_code == 201
    assert r.json()["case_id"] == "TEST-CAR-1" and r.json()["active"] is False

    ids = [c["case_id"] for c in client.get("/cases").json()]
    assert ids[0] == cases.SCENARIO_ID and "TEST-CAR-1" in ids

    r = client.post("/cases/TEST-CAR-1/activate")
    assert r.status_code == 200 and r.json()["active"] is True
    assert client.get("/cases/active").json()["case_id"] == "TEST-CAR-1"
    assert client.get("/health").json()["scenario_ready"] is True
    # Data endpoints now read the imported case (no answer key there).
    assert client.get("/case").json()["vehicle"].startswith(raw["vehicle"]["model"])
    assert not (tmp_cases / "TEST-CAR-1" / "ground_truth.json").exists()
    assert client.get("/modules").json()["summary"]["FAULT"]

    r = client.post(f"/cases/{cases.SCENARIO_ID}/activate")
    assert r.status_code == 200 and r.json()["case_id"] == cases.SCENARIO_ID


def test_activate_unknown_or_unsafe_case(client):
    assert client.post("/cases/nope/activate").status_code == 404
    assert client.post("/cases/..%2F..%2Fetc/activate").status_code == 404


def test_no_switch_while_investigating(client, monkeypatch):
    monkeypatch.setattr(runs, "running_count", lambda: 1)
    assert client.post(f"/cases/{cases.SCENARIO_ID}/activate").status_code == 409


def test_uploaded_files_isolate_runs_for_the_same_vehicle(client, tmp_cases):
    raw = json.loads(EXAMPLE.read_bytes())

    def upload():
        response = client.post("/cases?by_file=true&activate=true", json=raw)
        assert response.status_code == 201
        return response.json()["case_id"]

    first = upload()
    raw["signals"]["channels"][0]["values"][0] += 1
    second = upload()
    assert first != second and upload() == second
    assert client.post("/investigations", json={"case_id": first}).status_code == 409
    assert client.get("/series/ml", params={"case_id": first}).status_code == 409
