"""Shared test setup: a reference scenario generated once per test session.

Tests must not depend on whatever scenario a developer last generated in
``artifacts/scenario`` (another fault module or start trip). The session fixture
builds the reference demo case (fault in module 3 from TripA06, BMS flags its
terminal cell) in a temporary folder and points ``config`` at it; nothing under
``artifacts`` is touched.
"""

import pytest

from backend.analytics import cases, config

REFERENCE_FAULT_MODULE = 3
REFERENCE_FAULT_TRIP = "TripA06"


@pytest.fixture(scope="session", autouse=True)
def reference_scenario(tmp_path_factory):
    if not config.BMW_PARQUET.exists():
        pytest.skip("datasets missing in data/processed")
    from backend.analytics.scenario import build

    original_default, original_active = config.DEFAULT_CASE_DIR, config.SCENARIO_DIR
    case_dir = tmp_path_factory.mktemp("reference_case")
    config.DEFAULT_CASE_DIR = case_dir
    config.set_case_dir(case_dir)
    cases.reset_caches()
    build(fault_module=REFERENCE_FAULT_MODULE, fault_start_trip=REFERENCE_FAULT_TRIP)
    cases.reset_caches()
    yield case_dir
    config.DEFAULT_CASE_DIR = original_default
    config.set_case_dir(original_active)
    cases.reset_caches()
