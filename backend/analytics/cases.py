"""Cases: the generated scenario and BMS logs imported as separate vehicles.

One case is *active* at a time for the whole process: the tools, the module check,
the chart series and new investigations read it. ``activate`` switches the paths in
``config`` and drops every cached table and model, so the next request reads (and,
for the ML baseline, trains on) the newly active case.
"""

import json
import re
import threading
from pathlib import Path

from backend.analytics import config

SCENARIO_ID = "scenario"
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_lock = threading.Lock()


def reset_caches() -> None:
    """Forget everything computed for the previously active case."""
    from backend.analytics import cell_model, ml_baseline, module_check, tools

    tools.load_scenario.cache_clear()
    cell_model.load_calibration.cache_clear()
    ml_baseline.get_baseline.cache_clear()
    ml_baseline.scored_events.cache_clear()
    module_check.run.cache_clear()


def case_dir(case_id: str) -> Path:
    if case_id == SCENARIO_ID:
        return config.DEFAULT_CASE_DIR
    if not _ID_RE.match(case_id):
        raise KeyError(case_id)
    return config.CASES_DIR / case_id


def active_id() -> str:
    d = config.SCENARIO_DIR
    if d == config.DEFAULT_CASE_DIR:
        return SCENARIO_ID
    if d.parent == config.CASES_DIR:
        return d.name
    return str(d)  # a folder set through CASE_DIR outside the cases directory


def _ready(d: Path) -> bool:
    return (d / "case.json").exists() and (d / "telemetry.parquet").exists()


def describe(case_id: str) -> dict:
    d = case_dir(case_id)
    info = {"case_id": case_id, "active": case_id == active_id(), "ready": _ready(d)}
    if (d / "case.json").exists():
        case = json.loads((d / "case.json").read_text(encoding="utf-8"))
        symptoms = case.get("symptoms_observed_by_workshop", {})
        info |= {
            "vehicle": case.get("vehicle"),
            "reported_on": case.get("reported_on"),
            "dtc_counts": symptoms.get("dtc_counts"),
            "flagged_cell": symptoms.get("flagged_cell"),
        }
    meta = d / "bms_meta.json"
    info["source"] = (
        json.loads(meta.read_text(encoding="utf-8"))["source"]["kind"]
        if meta.exists()
        else "generated scenario"
    )
    return info


def list_cases() -> list[dict]:
    ids = [SCENARIO_ID]
    if config.CASES_DIR.exists():
        ids += sorted(p.name for p in config.CASES_DIR.iterdir() if p.is_dir())
    return [describe(i) for i in ids]


def activate(case_id: str) -> dict:
    d = case_dir(case_id)
    if not _ready(d):
        raise KeyError(case_id)
    with _lock:
        config.set_case_dir(d)
        reset_caches()
    return describe(case_id)
