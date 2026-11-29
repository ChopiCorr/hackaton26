# BMS log format (`ev-bms-log` 1.0)

One JSON file (optionally gzip-compressed, `.json.gz`) holds what a workshop
diagnostic export of a battery management system contains. The backend reads it with
`backend/bms/parser.py`; the schema with all validation rules is
`backend/bms/schema.py`.

The format is ours: manufacturers do not publish a common export format. It is
modelled on what service testers show (fault memory with status and freeze frames,
live cell voltages and module temperatures) so that a real export can be converted
into it.

For a complete, compact upload fixture, use
[`examples/upload-demo.bms.json.gz`](examples/upload-demo.bms.json.gz).
See [`examples/README.md`](examples/README.md) for upload commands, contents, and
expected evidence. The separate `minimal.bms.json` file demonstrates syntax only.

## Top level

| Field | Type | Meaning |
| --- | --- | --- |
| `format` | `"ev-bms-log"` | format id |
| `version` | `"1.0"` | format version |
| `created` | datetime | when the file was written |
| `vehicle` | object | `id` (anonymised, never a real VIN), `model`, `model_year` |
| `source` | object | `kind`: `synthetic`, `vehicle` or `bench`; `description` |
| `pack` | object | battery topology, see below |
| `reported_on` | datetime | workshop visit (optional) |
| `customer_complaint` | list of strings | what the customer reported |
| `workshop_preliminary_diagnosis` | string | the workshop's first diagnosis (optional) |
| `events` | list | trips and charging sessions |
| `dtcs` | list | diagnostic trouble codes |
| `signals` | object | time-aligned sensor channels |

Datetimes are ISO 8601 (`2020-07-01T13:44:16`). Offset-aware timestamps (including
`Z`) are normalized to UTC and stored without a timezone suffix. Timestamps without
an offset are kept as supplied; use one consistent clock for the whole file.
Samples must increase strictly within each event and lie within that event's
start/end interval. Event IDs must be unique, and every event needs samples.

## Pack topology

```json
"pack": {
  "chemistry": "NMC", "cell_capacity_ah": 60.0, "cells_in_series": 96,
  "nominal_energy_kwh": 21.6, "cooling": "liquid",
  "modules": [
    {"id": 1, "cells": 16,
     "temp_sensors": [{"id": "t1", "near_cell": 2}, {"id": "t2", "near_cell": 14}],
     "coolant_valve": true, "coolant_outlet_sensor": true,
     "layout_row": 0, "layout_col": 0, "coolant_order": 1}
  ]
}
```

Validation: module ids are unique, module cells add up to `cells_in_series`, and every
temperature sensor sits next to an existing cell. `layout_row/col` place the module in
a pack drawing; `coolant_order` is its position along the coolant loop.

## Events

```json
{"event_id": "E106", "type": "dcfc", "start": "2020-07-01T13:43:50", "end": "...",
 "route": null, "elevation_gain_m": null, "ambient_c": 29.2,
 "soc_start_pct": 43.1, "soc_end_pct": 90.0, "gap_after_trip_min": 6.4}
```

`type` is `trip`, `dcfc` (DC fast charging) or `ac` (AC charging).

## Diagnostic trouble codes

```json
{"code": "CELL_VOLTAGE_DEVIATION", "status": "confirmed",
 "first_seen": "2020-07-08T13:33:36", "last_seen": "2020-07-22T13:03:29",
 "occurrences": 15, "module": 3, "cell": 14,
 "detail": "-41 mV vs module median", "event_id": "E117",
 "freeze_frame": {"pack_current": -86.2, "pack_soc": 58.1, "ambient_temp": 18.0}}
```

`occurrence_log` (optional) lists every occurrence as `{"t", "event_id", "detail"}`,
like the extended fault data some BMS keep; without it only `first_seen` is known.

One entry per code and location. `status`: `pending` (seen once, not confirmed),
`confirmed`, `active` (condition present at export time) or `history` (cleared).
A DTC states that a threshold was exceeded (a symptom), not the cause.

## Signals

Columnar: one shared time axis and one array per channel.

```json
"signals": {
  "sample_period_s": 5,
  "t": ["2019-06-25T13:21:14", "..."],
  "event_id": ["E001", "..."],
  "channels": [
    {"name": "pack_current", "unit": "A", "values": [-12.3, "..."]},
    {"name": "module_temp", "unit": "degC", "module": 3, "sensor": "t2", "values": [24.5, null]},
    {"name": "cell_voltage", "unit": "V", "module": 3, "cell": 14, "values": [3.912, "..."]}
  ]
}
```

`null` is a dropped sample. Every channel has exactly as many values as `t`.
Non-finite numbers (`NaN` and infinity) are rejected; use `null` for missing data.

Format validity is separate from analytical readiness. The validation summary
contains `analysis_ready` and `analysis_errors`. Partial files can be imported and
charted, but diagnostic endpoints return `422` until the required measurements
are present. The current calibration supports the configured NMC pack and sensor
positions; incompatible capacity/sensor metadata is reported as unavailable for
analysis instead of silently applying the wrong physical constants.

| Channel | Level (address) | Unit |
| --- | --- | --- |
| `pack_current` | pack | A (negative = discharge) |
| `pack_voltage` | pack | V |
| `pack_soc` | pack | % |
| `bms_range` | pack | km |
| `coolant_inlet_temp` | pack | degC |
| `ambient_temp` | pack | degC |
| `vehicle_speed` | pack | km/h |
| `elevation` | pack | m |
| `power_limit` | pack | kW |
| `charge_current_limit` | pack | A |
| `module_temp` | sensor (`module` + `sensor`) | degC |
| `coolant_outlet_temp` | module (`module`) | degC |
| `valve_command` | module (`module`) | % |
| `balancing_active` | module (`module`) | 0/1 |
| `cell_voltage` | cell (`module` + `cell`) | V |

Pack-level channels have no address fields; module-level ones need `module`;
sensor-level ones need `module` and `sensor`; cell-level ones need `module` and `cell`.
Unknown channel names, wrong units, wrong address fields, misaligned arrays and
references to missing modules, cells, sensors or events are rejected.
