"""Paths and physical constants shared by the analytics core.

Data paths follow the ``DATA_DIR`` / ``ARTIFACTS_DIR`` convention from the README.
Every constant that is a modelling assumption (not a measurement) is marked as such;
tools expose these assumptions in their ``limitations`` fields.
"""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "data")).resolve()
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts")).resolve()

PROCESSED = DATA_DIR / "processed"
BMW_PARQUET = PROCESSED / "bmw_i3.parquet"
BMW_TRIPS_CSV = PROCESSED / "bmw_i3_trips.csv"
LG_PARQUET = PROCESSED / "lg_hg2" / "lg_full.parquet"
NASA_SUMMARY_CSV = PROCESSED / "nasa_aging_summary.csv"

# Cases: the generated scenario, and cases imported from BMS logs
# (`python -m backend.bms.parser import <file>` or POST /api/cases).
DEFAULT_CASE_DIR = (ARTIFACTS_DIR / "scenario").resolve()
CASES_DIR = (ARTIFACTS_DIR / "cases").resolve()


def set_case_dir(path) -> None:
    """Point every case-specific path at ``path`` (the active case).

    Modules read these paths as ``config.X`` at call time, so switching here is
    enough; cached data must be reset separately (``backend.analytics.cases``).
    """
    global SCENARIO_DIR, TELEMETRY_PARQUET, EVENTS_CSV, DTC_CSV, CASE_JSON
    global CALIBRATION_JSON, GROUND_TRUTH_JSON, MODEL_DIR
    SCENARIO_DIR = Path(path).resolve()
    # Files the agent tools may read.
    TELEMETRY_PARQUET = SCENARIO_DIR / "telemetry.parquet"
    EVENTS_CSV = SCENARIO_DIR / "events.csv"
    DTC_CSV = SCENARIO_DIR / "dtc_log.csv"
    CASE_JSON = SCENARIO_DIR / "case.json"
    CALIBRATION_JSON = SCENARIO_DIR / "calibration.json"
    MODEL_DIR = SCENARIO_DIR / "models"  # one ML model per case (vehicle history)
    # Hidden answer key: read only by the evaluator, never by the agent tools.
    GROUND_TRUTH_JSON = SCENARIO_DIR / "ground_truth.json"


set_case_dir(os.environ.get("CASE_DIR", DEFAULT_CASE_DIR))

INVESTIGATIONS_DIR = ARTIFACTS_DIR / "investigations"

# --- Pack topology: the real BMW i3 60 Ah pack (8 modules x 12 cells, 96s) ---
# The TUM dataset is pack-level only; the module layout follows the vehicle's
# construction. Module and cell channels are synthetic.
N_MODULES = 8
CELLS_PER_MODULE = 12
N_CELLS = N_MODULES * CELLS_PER_MODULE  # 96s, matches the 302-394 V BMW pack range
SENSOR_CELLS = (2, 11)  # cells next to the two temperature sensors of every module
LAYOUT_COLS = 4  # modules drawn as 2 rows x 4
# The TUM dataset car is a BMW i3 with 60 Ah Samsung SDI cells (96s, ~21.6 kWh).
CELL_CAPACITY_AH = 60.0
LG_CAPACITY_AH = 3.0  # LG 18650HG2 nominal capacity

# --- Thermal model (assumption). Per-module values scale with the cell count so the
# per-cell physics, calibrated against the BMW trips, does not depend on the layout.
_CELL_SCALE = CELLS_PER_MODULE / 16
MODULE_HEAT_CAPACITY_J_PER_K = 32_000.0 * _CELL_SCALE
COOLANT_UA_W_PER_K = 80.0 * _CELL_SCALE  # module-to-coolant heat transfer at full flow
COOLANT_MDOT_CP_MAX_W_PER_K = (
    100.0 * _CELL_SCALE  # coolant capacity rate through one fully open valve
)
AMBIENT_G_W_PER_K = 3.0 * _CELL_SCALE  # passive loss from module to surroundings
INTERCONNECT_OHM = (
    0.0003  # busbar/weld resistance per cell (adds Joule heat, not cell R)
)

# --- BMS policy (assumption, typical values) ---
BALANCING_MAX_TEMP_C = 40.0
CHARGE_DERATE_TEMP_C = 45.0
THERMAL_LATCH_TEMP_C = 47.0  # above this the BMS latches balancing off for the module
THERMAL_LATCH_HOURS = 72.0
DEVIATION_DTC_MV = 40.0
CELL_MIN_V = 2.9
