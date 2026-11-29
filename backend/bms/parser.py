"""Read an ``ev-bms-log`` file and install it as a case for the tools and the agent.

The parser validates the file against ``backend/bms/schema.py``, converts the
addressed channels into the analytics tables (telemetry, events, DTC log, case file)
and writes them into a case folder. Point ``CASE_DIR`` at that folder to investigate
it; the generated scenario in ``artifacts/scenario`` stays untouched.

Usage (repository root)::

    python -m backend.bms.parser validate artifacts/bms/scenario.bms.json.gz
    python -m backend.bms.parser import artifacts/bms/scenario.bms.json.gz
    # then, in PowerShell:  $env:CASE_DIR = "artifacts/cases/SIM-I3-0001"
"""

import argparse
import gzip
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from backend.analytics import cases, config
from backend.analytics.validation import pack_errors, required_columns
from backend.bms.schema import BmsLog

CASES_DIR = config.CASES_DIR
CHARGING_CURRENT_A = 0.5  # above this a charging event is actively charging


class BmsLogError(ValueError):
    """The file is not a valid ev-bms-log or does not fit the analytics."""


# ----------------------------------------------------------------- reading


def read(path: str | Path) -> BmsLog:
    """Load and validate a ``.json`` or ``.json.gz`` file."""
    path = Path(path)
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BmsLogError(f"cannot read {path}: {e}") from None
    return parse(raw)


def parse(raw: dict) -> BmsLog:
    try:
        return BmsLog.model_validate(raw)
    except ValidationError as e:
        lines = [
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:10]
        ]
        raise BmsLogError("invalid ev-bms-log:\n  " + "\n  ".join(lines)) from None


# ----------------------------------------------------------------- conversion


def check_topology(log: BmsLog) -> None:
    """The analytics expect identical modules with two temperature sensors each."""
    mods = sorted(log.pack.modules, key=lambda m: m.id)
    if [m.id for m in mods] != list(range(1, len(mods) + 1)):
        raise BmsLogError("module ids must be 1..N")
    if len({m.cells for m in mods}) != 1:
        raise BmsLogError("all modules must have the same number of cells")
    if any(len(m.temp_sensors) != 2 for m in mods):
        raise BmsLogError("each module needs exactly two temperature sensors")
    if (len(mods), mods[0].cells) != (config.N_MODULES, config.CELLS_PER_MODULE):
        raise BmsLogError(
            f"pack has {len(mods)} x {mods[0].cells} cells; the analytics are configured "
            f"for {config.N_MODULES} x {config.CELLS_PER_MODULE}"
        )


def telemetry_frame(log: BmsLog) -> pd.DataFrame:
    """Channels -> one wide table with the analytics column names."""
    sig = log.signals
    df = pd.DataFrame({"ts": pd.to_datetime(sig.t), "event_id": sig.event_id})
    etype = {e.event_id: e.type for e in log.events}
    pack_cols = {
        "pack_current": "pack_current_a",
        "pack_voltage": "pack_voltage_v",
        "pack_soc": "pack_soc_pct",
        "bms_range": "bms_range_km",
        "coolant_inlet_temp": "coolant_in_c",
        "ambient_temp": "ambient_c",
        "vehicle_speed": "speed_kmh",
        "elevation": "elevation_m",
        "power_limit": "power_limit_kw",
        "charge_current_limit": "charge_limit_a",
    }
    module_cols = {
        "coolant_outlet_temp": "coolant_out_c",
        "valve_command": "valve_cmd_pct",
        "balancing_active": "balancing",
    }
    # Sensors are numbered t1, t2 by their position along the module.
    sensor_rank = {
        (m.id, s.id): i
        for m in log.pack.modules
        for i, s in enumerate(
            sorted(m.temp_sensors, key=lambda s: s.near_cell), start=1
        )
    }
    cols = {}
    for c in sig.channels:
        values = np.array([np.nan if v is None else v for v in c.values], dtype=float)
        if c.name in pack_cols:
            cols[pack_cols[c.name]] = values
        elif c.name == "module_temp":
            cols[f"mod{c.module}_t{sensor_rank[(c.module, c.sensor)]}_c"] = values
        elif c.name in module_cols:
            cols[f"mod{c.module}_{module_cols[c.name]}"] = values
        elif c.name == "cell_voltage":
            cols[f"m{c.module}c{c.cell:02d}_v"] = values
    df = pd.concat([df, pd.DataFrame(cols)], axis=1)
    required = ["pack_current_a", "pack_soc_pct", "ambient_c", "coolant_in_c"]
    missing = [c for c in required if c not in df]
    if missing:
        raise BmsLogError(f"required pack channels missing: {missing}")
    for optional in pack_cols.values():
        if optional not in df:
            df[optional] = np.nan
    # Charging events: actively charging vs rest after charging.
    kind = df["event_id"].map(etype)
    charging = kind.isin(["dcfc", "ac"])
    resting = charging & (df["pack_current_a"] <= CHARGING_CURRENT_A)
    df["event_type"] = np.where(resting, kind + "_rest", kind)
    return df


def events_frame(log: BmsLog) -> pd.DataFrame:
    df = pd.DataFrame([e.model_dump() for e in log.events])
    df["source"] = df["route"].fillna("")
    return df.sort_values("start").reset_index(drop=True)


def dtc_frame(log: BmsLog) -> pd.DataFrame:
    """One row per occurrence (from occurrence_log, else first_seen)."""
    rows = []
    for d in log.dtcs:
        occ = d.occurrence_log or [None]
        for index, o in enumerate(occ):
            rows.append(
                {
                    "ts": pd.Timestamp(o.t if o else d.first_seen),
                    "code": d.code,
                    "module": d.module,
                    "cell": d.cell,
                    "detail": (o.detail if o and o.detail else d.detail),
                    "event_id": (o.event_id if o and o.event_id else d.event_id),
                    "occurrences": 1 + max(0, d.occurrences - len(occ))
                    if index == 0
                    else 1,
                    "status": d.status,
                    "first_seen": d.first_seen,
                    "last_seen": d.last_seen,
                    "freeze_frame": json.dumps(d.freeze_frame)
                    if d.freeze_frame
                    else None,
                }
            )
    cols = [
        "ts",
        "code",
        "module",
        "cell",
        "detail",
        "event_id",
        "occurrences",
        "status",
        "first_seen",
        "last_seen",
        "freeze_frame",
    ]
    return pd.DataFrame(rows, columns=cols).sort_values("ts").reset_index(drop=True)


def case_file(
    log: BmsLog, tel: pd.DataFrame, ev: pd.DataFrame, dtc: pd.DataFrame
) -> dict:
    """What the workshop knows: complaint, symptoms and the preliminary diagnosis."""
    trips = ev[ev["type"] == "trip"]
    drive = tel[tel["event_type"] == "trip"]

    def full_range(ids) -> int | None:
        d = drive[drive["event_id"].isin(ids)]
        if d.empty or "bms_range_km" not in d:
            return None
        value = float(
            (d["bms_range_km"] / d["pack_soc_pct"].clip(lower=5)).median() * 100
        )
        return round(value) if np.isfinite(value) else None

    dev = dtc[dtc["code"] == "CELL_VOLTAGE_DEVIATION"].dropna(subset=["module", "cell"])
    dev = dev[dev["status"] != "history"]
    flagged = dev.sort_values("last_seen").iloc[-1] if len(dev) else None
    p = log.pack
    mods = p.modules
    reported = log.reported_on or ev["end"].max()
    return {
        "vehicle": f"{log.vehicle.model}; {p.cells_in_series}s {p.chemistry} pack, "
        f"{len(mods)} {p.cooling}-cooled modules x {mods[0].cells} cells "
        f"(source: {log.source.kind})",
        "reported_on": str(pd.Timestamp(reported).date()),
        "customer_complaint": log.customer_complaint,
        "symptoms_observed_by_workshop": {
            "range_at_100pct_km_first_10_trips_vs_last_5": [
                full_range(trips["event_id"].iloc[:10]),
                full_range(trips["event_id"].iloc[-5:]),
            ],
            "dtc_counts": dtc.groupby("code")["occurrences"].sum().to_dict(),
            "flagged_cell": (
                {"module": int(flagged["module"]), "cell": int(flagged["cell"])}
                if flagged is not None
                else None
            ),
            "last_cell_deviation_dtc": str(flagged["last_seen"])
            if flagged is not None
            else None,
        },
        "workshop_preliminary_diagnosis": log.workshop_preliminary_diagnosis,
        "data_available": {
            "events": "trip and charging-session log",
            "telemetry": f"{len(log.signals.channels)} BMS channels: module temperatures, "
            "coolant, valve command, balancing flag, cell voltages",
            "dtc_log": "BMS diagnostic trouble codes with status and freeze frames",
            "calibration": "healthy-cell R(T) and OCV(SOC) from LG 18650HG2; NASA aging reference",
        },
    }


# ----------------------------------------------------------------- install


def case_dir_for(log: BmsLog) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", log.vehicle.id)
    return CASES_DIR / safe


def install(log: BmsLog, case_dir: Path | None = None) -> Path:
    """Prepare every output first, then publish with rollback under the case lock."""
    check_topology(log)
    case_dir = Path(case_dir or case_dir_for(log))
    tel = telemetry_frame(log)
    ev = events_frame(log)
    dtc = dtc_frame(log)
    float_cols = tel.select_dtypes("float64").columns
    tel[float_cols] = tel[float_cols].astype("float32")
    case = case_file(log, tel, ev, dtc)
    meta = {
        "vehicle": log.vehicle.model_dump(),
        "source": log.source.model_dump(),
        "pack": log.pack.model_dump(),
    }
    case_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".case-import-", dir=case_dir.parent
    ) as temporary:
        staged = Path(temporary) / "new"
        backup = Path(temporary) / "previous"
        staged.mkdir()
        backup.mkdir()
        tel.to_parquet(staged / "telemetry.parquet", index=False)
        ev.to_csv(staged / "events.csv", index=False)
        dtc.to_csv(staged / "dtc_log.csv", index=False)
        (staged / "case.json").write_text(
            json.dumps(case, indent=2, default=str), encoding="utf-8"
        )
        (staged / "bms_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        (staged / "analysis.json").write_text(
            json.dumps({"errors": analytical_errors(log, tel)}), encoding="utf-8"
        )
        with cases.case_lock:
            case_dir.mkdir(parents=True, exist_ok=True)
            outputs = list(staged.iterdir())
            for output in outputs:
                previous = case_dir / output.name
                if previous.exists():
                    shutil.copy2(previous, backup / output.name)
            published = []
            try:
                for output in outputs:
                    output.replace(case_dir / output.name)
                    published.append(output.name)
            except OSError:
                for name in reversed(published):
                    if (backup / name).exists():
                        (backup / name).replace(case_dir / name)
                    else:
                        (case_dir / name).unlink(missing_ok=True)
                raise
            # Model fingerprints invalidate derived models without deleting unrelated files.
            (case_dir / "ground_truth.json").unlink(missing_ok=True)
            if case_dir.resolve() == config.SCENARIO_DIR:
                cases.reset_caches()
    return case_dir


def analytical_errors(log: BmsLog, telemetry: pd.DataFrame | None = None) -> list[str]:
    """A valid export can still be insufficient for the current diagnostic tools."""
    errors = pack_errors(log.pack.model_dump())
    try:
        telemetry = telemetry_frame(log) if telemetry is None else telemetry
    except BmsLogError as error:
        return errors + [str(error)]
    missing = sorted(required_columns() - set(telemetry.columns))
    if missing:
        errors.append("Missing analytical channels: " + ", ".join(missing))
    for column in required_columns() - {"ts", "event_id", "event_type"}:
        if column in telemetry and not np.isfinite(telemetry[column]).any():
            errors.append(f"Channel {column} has no usable samples")
    trips = telemetry[telemetry["event_type"] == "trip"]
    if trips.empty or trips.groupby("event_id").size().max() < 20:
        errors.append("Cell analysis needs a driving event with at least 20 samples")
    return errors


def summary(log: BmsLog) -> dict:
    sig = log.signals
    errors = analytical_errors(log)
    return {
        "analysis_ready": not errors,
        "analysis_errors": errors,
        "vehicle": log.vehicle.model_dump(),
        "source": log.source.kind,
        "pack": f"{log.pack.cells_in_series}s, {len(log.pack.modules)} modules, "
        f"{log.pack.cell_capacity_ah} Ah {log.pack.chemistry}, {log.pack.cooling} cooling",
        "period": [str(sig.t[0]), str(sig.t[-1])] if sig.t else None,
        "events": pd.Series([e.type for e in log.events]).value_counts().to_dict(),
        "samples": len(sig.t),
        "channels": len(sig.channels),
        "dtcs": [
            {
                "code": d.code,
                "status": d.status,
                "module": d.module,
                "cell": d.cell,
                "n": d.occurrences,
            }
            for d in log.dtcs
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Validate or import an ev-bms-log file")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check the file and print a summary")
    v.add_argument("path", type=Path)
    i = sub.add_parser("import", help="install the file as a case for the agent")
    i.add_argument("path", type=Path)
    i.add_argument("--case-dir", type=Path, default=None)
    args = p.parse_args()
    try:
        log = read(args.path)
        if args.cmd == "validate":
            check_topology(log)
            print(json.dumps(summary(log), indent=2, default=str))
            print("OK: valid ev-bms-log")
        else:
            case_dir = install(log, args.case_dir)
            print(json.dumps(summary(log), indent=2, default=str))
            print(f"installed: {case_dir}")
            print(f'activate it (PowerShell):  $env:CASE_DIR = "{case_dir}"')
    except BmsLogError as e:
        raise SystemExit(f"ERROR: {e}") from None


if __name__ == "__main__":
    main()
