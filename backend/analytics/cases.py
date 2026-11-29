"""Cases: the generated scenario and BMS logs imported as separate vehicles.

One case is *active* at a time for the whole process: the tools, the module check,
the chart series and new investigations read it. ``activate`` switches the paths in
``config`` and drops every cached table and model, so the next request reads (and,
for the ML baseline, trains on) the newly active case.
"""

import json
import re
import threading
from functools import wraps
from pathlib import Path

from backend.analytics import config
from backend.analytics.validation import CASE_FILES, analysis_errors

SCENARIO_ID = "scenario"
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
case_lock = threading.RLock()


def locked(function):
    """Keep one case stable through an entire calculation and cache publication."""

    @wraps(function)
    def call(*args, **kwargs):
        with case_lock:
            return function(*args, **kwargs)

    for attribute in ("cache_clear", "cache_info"):
        if hasattr(function, attribute):
            setattr(call, attribute, getattr(function, attribute))
    return call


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
    return not analysis_errors(d)


@locked
def describe(case_id: str) -> dict:
    d = case_dir(case_id)
    errors = analysis_errors(d)
    info = {
        "case_id": case_id,
        "active": case_id == active_id(),
        "ready": not errors,
        "analysis_errors": errors,
    }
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


@locked
def list_cases() -> list[dict]:
    ids = [SCENARIO_ID]
    if config.CASES_DIR.exists():
        ids += sorted(
            p.name
            for p in config.CASES_DIR.iterdir()
            if p.is_dir() and not p.name.startswith(".case-import-")
        )
    return [describe(i) for i in ids]


def activate(case_id: str) -> dict:
    d = case_dir(case_id)
    with case_lock:
        if not all((d / name).is_file() for name in CASE_FILES):
            raise KeyError(case_id)
        config.set_case_dir(d)
        reset_caches()
    return describe(case_id)
