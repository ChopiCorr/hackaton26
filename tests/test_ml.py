"""Tests for the ML core: healthy-baseline heating model and anomaly detector."""

import inspect
import json

import pandas as pd
import pytest

from backend.analytics import config, ml_baseline, tools


@pytest.fixture(scope="module")
def scored():
    if not config.TELEMETRY_PARQUET.exists():
        if not config.BMW_PARQUET.exists():
            pytest.skip("datasets missing")
        from backend.analytics.scenario import build

        build()
    tools.load_scenario.cache_clear()
    ml_baseline.get_baseline.cache_clear()
    ml_baseline.scored_events.cache_clear()
    return ml_baseline.scored_events()


@pytest.fixture(scope="module")
def truth():
    return json.loads(config.GROUND_TRUTH_JSON.read_text(encoding="utf-8"))


def test_model_beats_naive_baseline_on_holdout(scored):
    m = ml_baseline.get_baseline().metrics
    assert m["holdout_r2"] > 0.6
    assert m["holdout_mae_k"] < 0.5 * m["holdout_mae_naive_mean_k"]


def test_no_leakage_into_features_or_training_window(scored):
    # Reactive signals must not be features, and the code never reads the answer key.
    assert not any(
        "valve" in f or "coolant_out" in f for f in ml_baseline.HEAT_FEATURES
    )
    assert "module" not in ml_baseline.HEAT_FEATURES
    assert "GROUND_TRUTH" not in inspect.getsource(ml_baseline)
    case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
    cutoff = pd.Timestamp(case["reported_on"]) - pd.Timedelta(
        days=ml_baseline.BASELINE_GAP_DAYS
    )
    assert ml_baseline.baseline_cutoff(None) == cutoff


def test_residual_separates_faulty_module(scored, truth):
    after = scored[
        (scored["start"] >= truth["fault_start"]) & (scored["type"] == "dcfc")
    ]
    by_module = after.groupby("module")["heating_residual_k"].mean()
    noise = ml_baseline.get_baseline().residual_std_k
    # The faulty module heats far above the healthy prediction; the others stay near it.
    assert by_module[truth["fault_module"]] > 4 * noise
    assert by_module.drop(truth["fault_module"]).abs().max() < 3 * noise


def test_anomaly_detector_rates(scored, truth):
    cutoff = ml_baseline.baseline_cutoff(None)
    healthy = scored[scored["end"] < cutoff]
    assert healthy["anomalous"].mean() <= 0.03
    after = scored[scored["start"] >= truth["fault_start"]]
    faulty = after[after["module"] == truth["fault_module"]]
    others = after[after["module"] != truth["fault_module"]]
    assert faulty["anomalous"].mean() > 0.4
    assert others["anomalous"].mean() < 0.05


def test_ml_onset_matches_fault_start(scored, truth):
    onset = tools._ml_onset(truth["fault_module"])
    assert onset is not None
    assert abs(onset - pd.Timestamp(truth["fault_start"])) <= pd.Timedelta(days=1)


def test_tools_expose_ml_evidence(scored):
    ranking = tools.get_trip_anomalies()
    assert "holdout_r2" in ranking["meta"]["ml_model"]
    assert ranking["summary"]["ml_anomalous_events_by_module"]["3"] > 10
    onset = tools._ml_onset(3)
    first_dc = scored[(scored["type"] == "dcfc") & (scored["start"] >= onset)]
    detail = tools.get_trip_anomalies(event_id=first_dc["event_id"].iloc[0])
    assert detail["modules"][2]["ml_anomalous"] is True
    history = tools.compare_with_history()
    assert history["split"]["source"].startswith("ML")
    m3 = history["ml_heating_residual_by_module"][2]
    noise = ml_baseline.get_baseline().residual_std_k
    assert m3["after"]["dcfc_mean_residual_k"] > 4 * noise
    assert abs(m3["before"]["dcfc_mean_residual_k"]) < noise
