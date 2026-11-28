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

SCENARIO_DIR = ARTIFACTS_DIR / "scenario"
# Files the agent tools may read.
TELEMETRY_PARQUET = SCENARIO_DIR / "telemetry.parquet"
EVENTS_CSV = SCENARIO_DIR / "events.csv"
DTC_CSV = SCENARIO_DIR / "dtc_log.csv"
CASE_JSON = SCENARIO_DIR / "case.json"
CALIBRATION_JSON = SCENARIO_DIR / "calibration.json"
# Hidden answer key: read only by the evaluator, never by the agent tools.
GROUND_TRUTH_JSON = SCENARIO_DIR / "ground_truth.json"

INVESTIGATIONS_DIR = ARTIFACTS_DIR / "investigations"

# --- Synthetic pack topology (assumption; the BMW dataset is pack-level only) ---
N_MODULES = 6
CELLS_PER_MODULE = 16
N_CELLS = N_MODULES * CELLS_PER_MODULE  # 96s, matches the 302-394 V BMW pack range
CELL_CAPACITY_AH = 120.0  # BMW i3 (2019) 120 Ah cell
LG_CAPACITY_AH = 3.0  # LG 18650HG2 nominal capacity

# --- Thermal model (assumption, order-of-magnitude for a ~32 kg module) ---
MODULE_HEAT_CAPACITY_J_PER_K = 32_000.0
COOLANT_UA_W_PER_K = 80.0  # module-to-coolant heat transfer at full flow
COOLANT_MDOT_CP_MAX_W_PER_K = (
    100.0  # coolant capacity rate through one fully open valve
)
AMBIENT_G_W_PER_K = 3.0  # passive loss from module to surroundings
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
