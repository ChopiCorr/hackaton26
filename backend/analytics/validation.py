"""Distinguish a readable case from measurements usable by the current analytics."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from backend.analytics import config

CASE_FILES = ("case.json", "telemetry.parquet", "events.csv", "dtc_log.csv")


def required_columns() -> set[str]:
    columns = {
        "ts",
        "event_id",
        "event_type",
        "pack_current_a",
        "pack_soc_pct",
        "ambient_c",
        "coolant_in_c",
    }
    for module in range(1, config.N_MODULES + 1):
        columns.update(
            f"mod{module}_{suffix}"
            for suffix in (
                "t1_c",
                "t2_c",
                "coolant_out_c",
                "valve_cmd_pct",
                "balancing",
            )
        )
        columns.update(
            f"m{module}c{cell:02d}_v" for cell in range(1, config.CELLS_PER_MODULE + 1)
        )
    return columns


def pack_errors(pack: dict) -> list[str]:
    errors = []
    if not np.isclose(pack["cell_capacity_ah"], config.CELL_CAPACITY_AH):
        errors.append(
            f"Cell calibration supports {config.CELL_CAPACITY_AH:g} Ah, not {pack['cell_capacity_ah']:g} Ah"
        )
    if pack["chemistry"].upper() != "NMC":
        errors.append("Cell calibration supports NMC chemistry only")
    if pack["cooling"] != "liquid":
        errors.append(
            "Cooling diagnostics currently support a per-module liquid loop only"
        )
    for module in pack["modules"]:
        if not module["coolant_valve"] or not module["coolant_outlet_sensor"]:
            errors.append(
                f"Module {module['id']}: cooling diagnostics require a valve and outlet temperature measurement"
            )
        positions = sorted(sensor["near_cell"] for sensor in module["temp_sensors"])
        if positions != list(config.SENSOR_CELLS):
            errors.append(
                f"Module {module['id']}: analysis expects temperature sensors near cells {config.SENSOR_CELLS}"
            )
    return errors


def analysis_errors(directory: Path) -> list[str]:
    missing = [name for name in CASE_FILES if not (directory / name).is_file()]
    if missing:
        return ["Missing case files: " + ", ".join(missing)]
    try:
        json.loads((directory / "case.json").read_text(encoding="utf-8"))
        schema = set(pq.read_schema(directory / "telemetry.parquet").names)
        missing_columns = sorted(required_columns() - schema)
        errors = []
        if missing_columns:
            errors.append("Missing analytical channels: " + ", ".join(missing_columns))
        if pq.read_metadata(directory / "telemetry.parquet").num_rows < 20:
            errors.append(
                "At least 20 measurement samples are needed for cell analysis"
            )
        metadata = directory / "bms_meta.json"
        if metadata.exists():
            errors.extend(
                pack_errors(json.loads(metadata.read_text(encoding="utf-8"))["pack"])
            )
        readiness = directory / "analysis.json"
        if readiness.exists():
            errors.extend(json.loads(readiness.read_text(encoding="utf-8"))["errors"])
        return list(dict.fromkeys(errors))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f"Cannot read case: {error}"]
