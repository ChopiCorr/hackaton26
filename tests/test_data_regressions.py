"""Regression checks for numerical correctness, incomplete imports and API failures."""

import copy
import gzip
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent import investigator
from backend.agent.prompts import validate_verdict
from backend.analytics import cases, config, module_check, tools
from backend.analytics.numerics import sample_durations
from backend.api import runs
from backend.api.main import app
from backend.bms import parser
from backend.data import parse_external
from backend.storage import write_json
from tests.test_agent import GOOD_VERDICT

EXAMPLE = Path("docs/examples/minimal.bms.json")
COMPLETE = Path("docs/examples/upload-demo.bms.json.gz")


@pytest.fixture
def minimal():
    return json.loads(EXAMPLE.read_bytes())


@pytest.fixture(scope="module")
def complete():
    with gzip.open(COMPLETE, "rt", encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(config, "INVESTIGATIONS_DIR", tmp_path / "investigations")
    with TestClient(app) as client:
        yield client
    cases.activate("scenario")


class LinearCalibration:
    def __init__(self):
        self.nasa_aged_reference = {
            "classic_24c_cells": {},
            "all_cells_with_fade_over_20pct": {},
        }

    def docv_dsoc(self, _soc):
        return 1.0

    def r_ratio_to_25c(self, temperatures):
        return np.ones_like(temperatures)

    def r_cell_ohm(self, _temperature):
        return 0.001


def measured_pack(dt, target_capacity):
    """A controlled cell has a known capacity and the same resistance as its peers."""
    count = 1200 // dt
    current = np.tile([-80.0, -20.0], count // 2)
    ah = np.cumsum(-current * dt) / 3600
    soc = 0.8 - ah / 60.0
    volts = np.broadcast_to(
        (3.0 + soc + current * 0.001)[:, None, None],
        (len(current), config.N_MODULES, config.CELLS_PER_MODULE),
    ).copy()
    volts[:, 2, 10] = 3.0 + (0.8 - ah / target_capacity) + current * 0.001
    times = pd.date_range("2020-01-01", periods=len(current), freq=f"{dt}s")
    telemetry = pd.DataFrame(
        {
            "ts": times,
            "event_id": "E1",
            "event_type": "trip",
            "pack_current_a": current,
            "pack_soc_pct": soc * 100,
            "mod3_t1_c": 25.0,
            "mod3_t2_c": 25.0,
        }
    )
    trips = pd.DataFrame(
        [{"event_id": "E1", "type": "trip", "start": times[0], "end": times[-1]}]
    )
    return SimpleNamespace(
        tel=telemetry,
        ev=trips,
        cal=LinearCalibration(),
        volts=volts,
        dev_mv=(volts - np.median(volts, axis=2, keepdims=True)) * 1000,
    )


@pytest.mark.parametrize("dt", [1, 5, 10])
@pytest.mark.parametrize("capacity", [54.0, 60.0, 66.0])
def test_known_cell_capacity_and_sampling_interval(dt, capacity, monkeypatch):
    scenario = measured_pack(dt, capacity)
    start = scenario.ev["start"].iloc[0]
    stats = module_check._cell_stats(
        scenario,
        3,
        scenario.ev,
        {"E1": np.arange(len(scenario.tel))},
        start - pd.Timedelta(days=30),
        recent_start=start,
    )
    expected = (capacity / 60.0 - 1) * 100
    assert stats["capacity_dev_pct"][10] == pytest.approx(expected, abs=0.1)
    grade = module_check._grade(
        stats["capacity_dev_pct"][10], module_check.T_CAP_PCT, lower=True
    )
    assert grade == ("FAULT" if capacity == 54.0 else "OK")
    monkeypatch.setattr(tools, "load_scenario", lambda: scenario)
    result = tools.check_cell_health(3, 11)
    assert result["capacity_signature"][
        "implied_capacity_deviation_pct"
    ] == pytest.approx(expected, abs=0.1)


def test_duration_does_not_invent_an_interval():
    times = pd.to_datetime(
        ["2020-01-01T00:00:00", "2020-01-01T00:00:05", "2020-01-01T00:00:17"]
    )
    assert sample_durations(times).tolist() == [0, 5, 12]
    with pytest.raises(ValueError, match="increase"):
        sample_durations(times[::-1])


def test_partial_log_is_readable_but_not_ready_for_diagnosis(api, minimal, monkeypatch):
    validation = api.post("/bms/validate", json=minimal)
    assert validation.status_code == 200
    assert validation.json()["summary"]["analysis_ready"] is False
    response = api.post("/logs", json=minimal)
    assert response.status_code == 201
    assert response.json()["agentNote"]
    assert api.get("/cases/active").json()["ready"] is False
    assert api.get("/case").status_code == 200
    monkeypatch.setattr(
        investigator,
        "make_client",
        lambda: pytest.fail("LLM must not start for insufficient data"),
    )
    assert api.post("/investigations", json={}).status_code == 422
    assert api.get("/modules").status_code == 422
    assert api.get("/series/cell").status_code == 422


def test_workspace_accepts_compressed_complete_log(api):
    response = api.post("/logs", content=COMPLETE.read_bytes())
    assert response.status_code == 201
    assert response.json()["agentNote"] is None
    assert api.get("/cases/active").json()["ready"] is True
    assert api.get("/series/ml").status_code == 200


@pytest.mark.parametrize("body", [gzip.compress(b"{}")[:-3], b"\x1f\x8bnot-gzip"])
def test_bad_compressed_upload_returns_422(api, body):
    assert api.post("/logs", content=body).status_code == 422
    assert api.post("/bms/validate", content=body).status_code == 422


def test_chart_uses_normalized_numbers(api, minimal):
    minimal["signals"]["channels"][-1]["values"] = ["3.85", "3.84", "3.85"]
    response = api.post("/logs", json=minimal)
    assert response.status_code == 201
    chart = api.get(
        f"/logs/{response.json()['logId']}/chart",
        params={"event_id": "E1", "channel": 5},
    )
    assert chart.json()["values"] == [3.85, 3.84, 3.85]


def with_utc(raw):
    raw = copy.deepcopy(raw)
    raw["created"] += "Z"
    if raw.get("reported_on"):
        raw["reported_on"] += "Z"
    for event in raw["events"]:
        event["start"] += "Z"
        event["end"] += "Z"
    raw["signals"]["t"] = [t + "Z" for t in raw["signals"]["t"]]
    for dtc in raw["dtcs"]:
        dtc["first_seen"] += "Z"
        dtc["last_seen"] += "Z"
        for occurrence in dtc.get("occurrence_log") or []:
            occurrence["t"] += "Z"
    return raw


def test_utc_case_can_be_analyzed(api, complete):
    assert api.post("/cases?activate=true", json=with_utc(complete)).status_code == 201
    response = api.get("/series/ml")
    assert response.status_code == 200
    assert response.json()["model"]["training_events"] >= 20


def test_backwards_timestamps_are_rejected(minimal):
    minimal["signals"]["t"].reverse()
    with pytest.raises(parser.BmsLogError, match="increase"):
        parser.parse(minimal)


def test_infinite_values_are_rejected(minimal):
    minimal["signals"]["channels"][0]["values"][0] = float("inf")
    with pytest.raises(parser.BmsLogError):
        parser.parse(minimal)


def test_unavailable_range_does_not_crash_import(minimal, tmp_path):
    minimal["signals"]["channels"].append(
        {"name": "bms_range", "unit": "km", "values": [None] * 3}
    )
    directory = parser.install(parser.parse(minimal), tmp_path / "case")
    case = json.loads((directory / "case.json").read_text())
    assert case["symptoms_observed_by_workshop"][
        "range_at_100pct_km_first_10_trips_vs_last_5"
    ] == [None, None]


def test_failed_import_restores_existing_files(minimal, tmp_path, monkeypatch):
    directory = parser.install(parser.parse(minimal), tmp_path / "case")
    previous = {path.name: path.read_bytes() for path in directory.iterdir()}
    minimal["signals"]["channels"][0]["values"][0] = -999
    replace = Path.replace
    published = 0

    def fail_once(path, target):
        nonlocal published
        if path.parent.name == "new":
            published += 1
            if published == 3:
                raise OSError("Simulated publication failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_once)
    with pytest.raises(OSError, match="publication failure"):
        parser.install(parser.parse(minimal), directory)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == previous


def test_occurrence_counts_and_status_survive_import(minimal, tmp_path):
    minimal["dtcs"][0].update(
        occurrences=17, status="history", freeze_frame={"pack_current": -50}
    )
    directory = parser.install(parser.parse(minimal), tmp_path / "case")
    dtcs = pd.read_csv(directory / "dtc_log.csv")
    assert len(dtcs) == 1 and dtcs["occurrences"].sum() == 17
    assert dtcs["status"].iloc[0] == "history"
    assert json.loads(dtcs["freeze_frame"].iloc[0])["pack_current"] == -50
    case = json.loads((directory / "case.json").read_text())
    assert case["symptoms_observed_by_workshop"]["flagged_cell"] is None
    assert (
        case["symptoms_observed_by_workshop"]["dtc_counts"]["CELL_VOLTAGE_DEVIATION"]
        == 17
    )


def test_one_missing_voltage_does_not_erase_peers(api, complete):
    raw = copy.deepcopy(complete)
    channel = next(
        c
        for c in raw["signals"]["channels"]
        if c["name"] == "cell_voltage" and c["module"] == 3 and c["cell"] == 11
    )
    channel["values"][0] = None
    assert api.post("/cases?activate=true", json=raw).status_code == 201
    scenario = tools.load_scenario()
    assert np.isnan(scenario.dev_mv[0, 2, 10])
    assert np.isfinite(np.delete(scenario.dev_mv[0, 2], 10)).all()
    assert (
        api.post("/tools/check_cell_health", json={"module": 3, "cell": 11}).status_code
        == 200
    )


def test_case_switch_waits_for_cached_load(api, complete, monkeypatch):
    for name in ("A", "B"):
        parser.install(parser.parse(complete), cases.case_dir(name))
    cases.activate("A")
    entered, resume, switched = threading.Event(), threading.Event(), threading.Event()
    read = pd.read_parquet
    results = {}

    def delayed(path, *args, **kwargs):
        data = read(path, *args, **kwargs)
        if Path(path).parent.name == "A":
            data["m1c01_v"] = 4.123
            entered.set()
            assert resume.wait(10)
        return data

    monkeypatch.setattr(tools.pd, "read_parquet", delayed)
    monkeypatch.setattr(tools, "load_calibration", lambda: None)
    first = threading.Thread(target=lambda: results.update(a=tools.load_scenario()))
    second = threading.Thread(target=lambda: (cases.activate("B"), switched.set()))
    try:
        first.start()
        assert entered.wait(10)
        second.start()
        assert not switched.wait(0.05)
    finally:
        resume.set()
        first.join(10)
        second.join(10)
    assert switched.is_set()
    actual = tools.load_scenario()
    assert actual is not results["a"]
    assert actual.tel["m1c01_v"].iloc[0] != 4.123


@pytest.mark.parametrize("field", ["supports", "justified", "step", "extra"])
def test_wrong_verdict_types_are_rejected(field):
    verdict = copy.deepcopy(GOOD_VERDICT)
    if field == "supports":
        verdict["hypotheses"][0]["evidence"][0]["supports"] = "false"
    elif field == "justified":
        verdict["workshop_repair_assessment"]["justified"] = "false"
    elif field == "step":
        verdict["causal_chain"][0]["step"] = "one"
    else:
        verdict["unknown_field"] = True
    assert validate_verdict(verdict)


def test_report_write_keeps_old_json_on_failure(tmp_path):
    path = tmp_path / "report.json"
    write_json(path, {"status": "completed"})
    with pytest.raises(ValueError):
        write_json(path, {"value": float("nan")})
    assert json.loads(path.read_text()) == {"status": "completed"}
    assert len(list(tmp_path.iterdir())) == 1


def test_interrupted_and_corrupt_reports_do_not_crash(api):
    config.INVESTIGATIONS_DIR.mkdir(parents=True)
    path = config.INVESTIGATIONS_DIR / "interrupted.json"
    path.write_text(json.dumps({"id": "interrupted", "status": "running", "trace": []}))
    assert runs.get("interrupted")["status"] == "interrupted"
    path.write_text('{"id":')
    response = api.get("/investigations/interrupted")
    assert response.status_code == 200
    assert response.json()["status"] == "error: InvalidRecord"
    assert api.get("/investigations").status_code == 200


def test_missing_nasa_inputs_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(parse_external, "RAW", tmp_path)
    assert parse_external.extract_nasa_mats() == []
    parse_external.parse_nasa()
