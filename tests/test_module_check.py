"""Tests for the module check: measured symptoms per module, never causes."""

import inspect
import json

import pytest

from backend.analytics import config, module_check, tools

CAUSE_WORDS = (
    "valve",
    "stuck",
    "blocked",
    "degrad",
    "fault_start",
    "ground_truth",
    "leak",
)


@pytest.fixture(scope="module")
def result():
    if not config.TELEMETRY_PARQUET.exists():
        if not config.BMW_PARQUET.exists():
            pytest.skip("datasets missing")
        from backend.analytics.scenario import build

        build()
    module_check.run.cache_clear()
    return module_check.run()


@pytest.fixture(scope="module")
def truth():
    return json.loads(config.GROUND_TRUTH_JSON.read_text(encoding="utf-8"))


def test_every_module_is_checked(result):
    assert [m["module"] for m in result["modules"]] == list(
        range(1, config.N_MODULES + 1)
    )
    assert all(m["status"] in ("OK", "WARNING", "FAULT") for m in result["modules"])


def test_faulty_module_is_the_only_fault(result, truth):
    assert result["summary"]["FAULT"] == [truth["fault_module"]]


def test_faulty_module_symptoms(result, truth):
    m = next(x for x in result["modules"] if x["module"] == truth["fault_module"])
    codes = {f["code"] for f in m["findings"] if f["severity"] == "FAULT"}
    assert {
        "HEATING_ABOVE_BASELINE",
        "COOLANT_PICKUP_HIGH",
        "CELL_VOLTAGE_OFFSET",
    } <= codes
    # The flagged cell shows an offset but no resistance or capacity symptom.
    flagged = config.SENSOR_CELLS[1]
    cell_codes = {f["code"] for f in m["findings"] if flagged in f.get("cells", [])}
    assert "CELL_VOLTAGE_OFFSET" in cell_codes
    assert not cell_codes & {"CELL_RESISTANCE_HIGH", "CELL_CAPACITY_LOW"}


def test_onsets_are_dated_near_the_fault(result, truth):
    import pandas as pd

    m = next(x for x in result["modules"] if x["module"] == truth["fault_module"])
    start = pd.Timestamp(truth["fault_start"])
    for f in m["findings"]:
        if (
            f["code"] in ("HEATING_ABOVE_BASELINE", "COOLANT_PICKUP_HIGH")
            and f["onset"]
        ):
            assert abs(pd.Timestamp(f["onset"]) - start) <= pd.Timedelta(days=2)


def test_healthy_modules_have_no_thermal_symptoms(result, truth):
    for m in result["modules"]:
        if m["module"] == truth["fault_module"]:
            continue
        codes = {f["code"] for f in m["findings"]}
        assert not codes & {
            "HEATING_ABOVE_BASELINE",
            "COOLANT_PICKUP_HIGH",
            "HOTTER_THAN_PEERS",
        }


def test_findings_state_symptoms_not_causes(result):
    text = json.dumps(result).lower()
    for word in CAUSE_WORDS:
        assert word not in text
    source = inspect.getsource(module_check)
    assert "GROUND_TRUTH" not in source and "FAULT_MODULE" not in source


def test_tool_carries_compact_module_check(result):
    ranking = tools.get_trip_anomalies()
    mc = ranking["module_check"]
    assert mc["modules_not_ok"][0]["status"] in ("FAULT", "WARNING")
    assert len(json.dumps(ranking)) < 15_000
