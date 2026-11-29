"""Write the synthetic scenario as an ``ev-bms-log`` JSON file.

This turns ``artifacts/scenario`` (telemetry, events, DTC log, case file) into the
same format a converted workshop export would have, so the parser and the agent can
be exercised on a realistic BMS file. The answer key is never exported.

Run from the repository root::

    python -m backend.bms.export            # artifacts/bms/scenario.bms.json.gz
    python -m backend.bms.export --plain    # uncompressed .json
"""

import argparse
import gzip
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from backend.analytics import config
from backend.bms.schema import CHANNELS, FORMAT, VERSION

OUT_DIR = config.ARTIFACTS_DIR / "bms"
SENSOR_CELLS = {"t1": config.SENSOR_CELLS[0], "t2": config.SENSOR_CELLS[1]}
LAYOUT_COLS = config.LAYOUT_COLS


def _clean(x, nd: int | None = None):
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, (pd.Timestamp, datetime)):
        return pd.Timestamp(x).isoformat(timespec="seconds")
    if nd is not None:
        return round(float(x), nd)
    return x


def pack_topology() -> dict:
    """The scenario pack as described in ``backend/analytics/config.py``."""
    return {
        "chemistry": "NMC",
        "cell_capacity_ah": config.CELL_CAPACITY_AH,
        "cells_in_series": config.N_CELLS,
        "nominal_energy_kwh": round(
            config.N_CELLS * config.CELL_CAPACITY_AH * 3.7 / 1000, 1
        ),
        "cooling": "liquid",
        "modules": [
            {
                "id": m,
                "cells": config.CELLS_PER_MODULE,
                "temp_sensors": [
                    {"id": s, "near_cell": c} for s, c in SENSOR_CELLS.items()
                ],
                "coolant_valve": True,
                "coolant_outlet_sensor": True,
                "layout_row": (m - 1) // LAYOUT_COLS,
                "layout_col": (m - 1) % LAYOUT_COLS,
                "coolant_order": m,
            }
            for m in range(1, config.N_MODULES + 1)
        ],
    }


def _channels(tel: pd.DataFrame) -> list[dict]:
    """Map telemetry columns to addressed channels."""

    def ch(name, column, nd, **address):
        values = [_clean(v, nd) for v in tel[column].to_numpy(dtype=float)]
        return {"name": name, "unit": CHANNELS[name][1], **address, "values": values}

    out = [
        ch("pack_current", "pack_current_a", 2),
        ch("pack_voltage", "pack_voltage_v", 2),
        ch("pack_soc", "pack_soc_pct", 2),
        ch("bms_range", "bms_range_km", 1),
        ch("coolant_inlet_temp", "coolant_in_c", 1),
        ch("ambient_temp", "ambient_c", 1),
        ch("vehicle_speed", "speed_kmh", 1),
        ch("elevation", "elevation_m", 1),
        ch("power_limit", "power_limit_kw", 1),
        ch("charge_current_limit", "charge_limit_a", 1),
    ]
    for m in range(1, config.N_MODULES + 1):
        for i, sensor in enumerate(SENSOR_CELLS, start=1):
            out.append(ch("module_temp", f"mod{m}_t{i}_c", 1, module=m, sensor=sensor))
        out.append(ch("coolant_outlet_temp", f"mod{m}_coolant_out_c", 1, module=m))
        out.append(ch("valve_command", f"mod{m}_valve_cmd_pct", 1, module=m))
        out.append(ch("balancing_active", f"mod{m}_balancing", 0, module=m))
        for c in range(1, config.CELLS_PER_MODULE + 1):
            out.append(ch("cell_voltage", f"m{m}c{c:02d}_v", 4, module=m, cell=c))
    return out


def _dtcs(dtc: pd.DataFrame, tel: pd.DataFrame) -> list[dict]:
    """One entry per code and location, with status and a freeze frame at first_seen."""
    if dtc.empty:
        return []
    end = tel["ts"].max()
    frame_cols = {
        "pack_current": "pack_current_a",
        "pack_voltage": "pack_voltage_v",
        "pack_soc": "pack_soc_pct",
        "coolant_inlet_temp": "coolant_in_c",
        "ambient_temp": "ambient_c",
        "vehicle_speed": "speed_kmh",
    }
    ts_index = tel.set_index("ts").sort_index()
    out = []
    keys = dtc.assign(
        module=dtc["module"].astype("Int64"), cell=dtc["cell"].astype("Int64")
    )
    for (code, module, cell), g in keys.groupby(
        ["code", "module", "cell"], dropna=False
    ):
        g = g.sort_values("ts")
        first, last = g.iloc[0], g.iloc[-1]
        row = ts_index.iloc[
            ts_index.index.get_indexer([first["ts"]], method="nearest")[0]
        ]
        if last["ts"] >= end - pd.Timedelta(hours=24):
            status = "active"
        else:
            status = "confirmed" if len(g) >= 2 else "pending"
        out.append(
            {
                "code": code,
                "status": status,
                "first_seen": _clean(first["ts"]),
                "last_seen": _clean(last["ts"]),
                "occurrences": len(g),
                "module": None if pd.isna(module) else int(module),
                "cell": None if pd.isna(cell) else int(cell),
                "detail": _clean(last["detail"]),
                "event_id": _clean(first["event_id"]),
                "freeze_frame": {k: _clean(row[c], 2) for k, c in frame_cols.items()},
                "occurrence_log": [
                    {
                        "t": _clean(r.ts),
                        "event_id": _clean(r.event_id),
                        "detail": _clean(r.detail),
                    }
                    for r in g.itertuples()
                ],
            }
        )
    return sorted(out, key=lambda d: d["first_seen"])


def build_log() -> dict:
    tel = pd.read_parquet(config.TELEMETRY_PARQUET)
    ev = pd.read_csv(config.EVENTS_CSV, parse_dates=["start", "end"])
    dtc = pd.read_csv(config.DTC_CSV, parse_dates=["ts"])
    case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
    event_fields = [
        "event_id", "type", "start", "end", "route", "elevation_gain_m",
        "ambient_c", "soc_start_pct", "soc_end_pct", "gap_after_trip_min",
    ]  # fmt: skip
    return {
        "format": FORMAT,
        "version": VERSION,
        "created": datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds"),
        "vehicle": {"id": "SIM-I3-0001", "model": "BMW i3 60 Ah (synthetic replay)"},
        "source": {
            "kind": "synthetic",
            "description": "Real BMW i3 drive cycles (TUM) replayed through a "
            f"{config.N_CELLS}-cell digital twin calibrated on LG 18650HG2 and NASA data; "
            "module and cell channels, BMS behaviour and the fault are synthetic.",
        },
        "pack": pack_topology(),
        "reported_on": _clean(pd.Timestamp(case["reported_on"])),
        "customer_complaint": case["customer_complaint"],
        "workshop_preliminary_diagnosis": case["workshop_preliminary_diagnosis"],
        "events": [
            {
                k: _clean(r[k], 1 if isinstance(r[k], float) else None)
                for k in event_fields
            }
            for _, r in ev.iterrows()
        ],
        "dtcs": _dtcs(dtc, tel),
        "signals": {
            "sample_period_s": 5.0,
            "t": [_clean(t) for t in tel["ts"]],
            "event_id": tel["event_id"].astype(str).tolist(),
            "channels": _channels(tel),
        },
    }


def write(path: Path | None = None, compress: bool = True) -> Path:
    log = build_log()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = path or OUT_DIR / (
        "scenario.bms.json.gz" if compress else "scenario.bms.json"
    )
    text = json.dumps(log, separators=(",", ":"), ensure_ascii=False)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="Export the scenario as an ev-bms-log file")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--plain", action="store_true", help="write uncompressed .json")
    args = p.parse_args()
    path = write(args.out, compress=not args.plain)
    print(f"saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
