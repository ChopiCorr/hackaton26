"""Tests for the agent evidence tools.

They need the scenario in ``artifacts/scenario``; it is generated on first use from the
datasets in ``data/processed`` (the tests are skipped when the datasets are missing).
"""

import inspect
import json

import pytest

from backend.analytics import config, tools

MAX_DIGEST_CHARS = 15_000
FORBIDDEN_WORDS = ("stuck", "ground_truth", "root_cause", "fault_module", "valve fault")


@pytest.fixture(scope="session", autouse=True)
def scenario():
    if not config.TELEMETRY_PARQUET.exists():
        if not config.BMW_PARQUET.exists():
            pytest.skip("datasets missing in data/processed")
        from backend.analytics.scenario import build

        build()
    tools.load_scenario.cache_clear()
    return tools.load_scenario()


CALLS = [
    ("get_trip_anomalies", {"event_id": None, "top_n": None}),
    ("check_cell_health", {"module": 3, "cell": config.SENSOR_CELLS[1]}),
    ("correlate_external_factors", {"module": None, "split_date": None}),
    ("compare_with_history", {"module": None, "split_date": None}),
]


@pytest.mark.parametrize(("name", "args"), CALLS)
def test_tool_returns_compact_json_digest(name, args):
    result = tools.run_tool(name, args)
    text = json.dumps(result)  # must be serialisable without default=
    assert len(text) < MAX_DIGEST_CHARS
    assert {"sources", "units", "limitations"} <= set(result["meta"])


@pytest.mark.parametrize(("name", "args"), CALLS)
def test_tool_output_does_not_leak_answer_key(name, args):
    text = json.dumps(tools.run_tool(name, args)).lower()
    for word in FORBIDDEN_WORDS:
        assert word not in text


def test_tools_never_read_ground_truth():
    assert "GROUND_TRUTH" not in inspect.getsource(tools)


def test_event_detail():
    detail = tools.get_trip_anomalies(event_id="E001")
    assert detail["event"]["event_id"] == "E001"
    assert len(detail["modules"]) == config.N_MODULES
    assert len(detail["series_downsampled"]) <= 12


def test_cell_health_separates_resistance_from_offset():
    r = tools.check_cell_health(3, config.SENSOR_CELLS[1])
    ir = r["internal_resistance_25c"]
    # Resistance close to peers and to the LG healthy reference.
    assert abs(ir["vs_peers_pct"]) < 10
    assert abs(ir["vs_lg_healthy_pct"]) < 15
    latest = r["voltage_deviation_decomposition_latest_trips"][-1]
    assert abs(latest["current_independent_offset_mv"]) > 5 * abs(
        latest["current_dependent_mv_at_rms_current"]
    )


def test_history_finds_module_with_changed_cooling():
    r = tools.compare_with_history()
    assert r["target_module"] == 3
    assert r["split"]["first_dcfc_session_with_heating_over_1_5x_others"] is not None


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("check_cell_health", {"module": config.N_MODULES + 1, "cell": 1}),
        ("check_cell_health", {"module": 1, "cell": config.CELLS_PER_MODULE + 1}),
        ("get_trip_anomalies", {"event_id": "E999"}),
        ("no_such_tool", {}),
    ],
)
def test_invalid_input_raises(name, args):
    with pytest.raises(ValueError):
        tools.run_tool(name, args)


def test_specs_match_functions():
    assert {s["name"] for s in tools.TOOL_SPECS} == set(tools.TOOL_FUNCTIONS)
    for spec in tools.TOOL_SPECS:
        schema = spec["input_schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        params = set(inspect.signature(tools.TOOL_FUNCTIONS[spec["name"]]).parameters)
        assert set(schema["properties"]) <= params
