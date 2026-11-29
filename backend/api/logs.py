"""File-scoped imports and chart preparation for the React workspace."""

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache

from backend.analytics import config

BMW_COLUMNS = {
    "battery_voltage_v": ("Battery voltage", "V"),
    "battery_current_a": ("Battery current", "A"),
    "battery_temperature_c": ("Battery temperature", "degC"),
    "max_battery_temperature_c": ("Maximum battery temperature", "degC"),
    "soc_pct": ("State of charge", "%"),
    "velocity_km_per_h": ("Vehicle speed", "km/h"),
    "elevation_m": ("Elevation", "m"),
    "ambient_temperature_c": ("Outside temperature", "degC"),
    "coolant_temperature_inlet_c": ("Coolant inlet", "degC"),
    "heating_power_can_kw": ("Heating power", "kW"),
    "aircon_power_kw": ("Air conditioning power", "kW"),
}


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def day_of(value):
    return value[:10] if isinstance(value, str) else ""


def time_value(value):
    return (
        datetime.fromisoformat(value).timestamp() if isinstance(value, str) else value
    )


def read_bmw(rows):
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a non-empty array of BMW measurement rows.")
    channels = [
        {
            "name": name,
            "unit": unit,
            "values": [row[key] if finite(row.get(key)) else None for row in rows],
        }
        for key, (name, unit) in BMW_COLUMNS.items()
        if any(finite(row.get(key)) for row in rows)
    ]
    if not channels:
        raise ValueError("No BMW measurement columns found, e.g. battery_voltage_v.")
    events, times, ids = {}, [], []
    for i, row in enumerate(rows):
        stamp = next(
            (row[k] for k in ("timestamp", "ts", "t") if row.get(k) is not None), None
        )
        time = stamp if stamp is not None else row.get("time_s")
        try:
            if isinstance(time, str):
                if not re.match(r"^\d{4}-\d{2}-\d{2}T", time):
                    raise ValueError()
                time_value(time)
            elif stamp is not None or not finite(time):
                raise ValueError()
        except ValueError, TypeError, OverflowError:
            raise ValueError(
                f"Row {i + 1} needs an ISO timestamp or numeric time_s."
            ) from None
        event_id = str(row.get("event_id") or row.get("trip") or "Drive")
        event = events.setdefault(
            event_id,
            {
                "event_id": event_id,
                "type": "trip",
                "start": time,
                "end": time,
            },
        )
        if isinstance(event["start"], str) != isinstance(time, str):
            raise ValueError("Use a consistent time format within each trip.")
        if time_value(time) < time_value(event["start"]):
            event["start"] = time
        if time_value(time) > time_value(event["end"]):
            event["end"] = time
        times.append(time)
        ids.append(event_id)
    return {
        "vehicle": {"model": "BMW i3"},
        "source": {"kind": "Driving measurements"},
        "events": list(events.values()),
        "dtcs": [],
        "signals": {"t": times, "event_id": ids, "channels": channels},
        "agentNote": "Agent investigations require a BMS export with module and cell channels.",
    }


def path_for(log_id):
    if not re.fullmatch(r"[0-9a-f]{64}", log_id):
        raise KeyError(log_id)
    return config.ARTIFACTS_DIR / "uploads" / f"{log_id}.json"


@lru_cache(maxsize=4)
def load(log_id):
    data = json.loads(path_for(log_id).read_text(encoding="utf-8"))
    indices = defaultdict(list)
    for i, event_id in enumerate(data["signals"]["event_id"]):
        indices[event_id].append(i)
    for rows in indices.values():
        rows.sort(key=lambda i: time_value(data["signals"]["t"][i]))
    return data, indices


def save(log_id, data):
    import os
    import tempfile

    path = path_for(log_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace atomically so concurrent reads always see a complete upload.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(data, f)
        temporary = f.name
    try:
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    load.cache_clear()


def metadata(log_id):
    data, indices = load(log_id)
    signals = data["signals"]
    counts = Counter()
    event_codes = defaultdict(set)
    for dtc in data.get("dtcs", []):
        counts[dtc["code"]] += dtc["occurrences"]
        for event_id in [
            dtc.get("event_id"),
            *[o.get("event_id") for o in dtc.get("occurrence_log") or []],
        ]:
            if event_id:
                event_codes[event_id].add(dtc["code"])
    events = []
    for event in data["events"]:
        days = sorted(
            {day_of(signals["t"][i]) for i in indices[event["event_id"]]} - {""}
        )
        events.append(
            {**event, "days": days, "dtc_codes": sorted(event_codes[event["event_id"]])}
        )
    flagged = next(
        (
            d
            for d in reversed(data.get("dtcs", []))
            if d["code"] == "CELL_VOLTAGE_DEVIATION"
            and d.get("module")
            and d.get("cell")
        ),
        None,
    )
    return {
        **{k: v for k, v in data.items() if k not in ("signals", "events", "dtcs")},
        "logId": log_id,
        "events": events,
        "counts": dict(counts),
        "flag": flagged,
        "recordCount": sum(counts.values()),
        "days": sorted({day for e in events for day in e["days"]}),
        "signals": {
            "channels": [
                {k: v for k, v in c.items() if k != "values"}
                for c in signals["channels"]
            ]
        },
    }


def chart(log_id, event_id, channel, day):
    data, indices = load(log_id)
    if event_id not in indices:
        raise KeyError(event_id)
    channels = data["signals"]["channels"]
    if not 0 <= channel < len(channels):
        raise ValueError("Unknown channel")
    times, values = data["signals"]["t"], channels[channel]["values"]
    rows = [i for i in indices[event_id] if not day or day_of(times[i]) == day]
    selected = rows
    if len(rows) > 800:
        selected = []
        step = math.ceil(len(rows) / 200)
        for offset in range(0, len(rows), step):
            batch = rows[offset : offset + step]
            valid = [i for i in batch if finite(values[i])]
            keep = {batch[0], batch[-1]}
            if valid:
                keep.update(
                    (
                        min(valid, key=lambda i: values[i]),
                        max(valid, key=lambda i: values[i]),
                    )
                )
            gaps = [i for i in batch if values[i] is None]
            if gaps:
                keep.add(gaps[0])
            selected.extend(i for i in batch if i in keep)
    return {"t": [times[i] for i in selected], "values": [values[i] for i in selected]}
