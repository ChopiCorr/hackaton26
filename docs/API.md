# API for the frontend

The backend is a FastAPI app (`backend/api/main.py`). Behind the frontend's Caddy
proxy every route is reachable with an `/api` prefix: the browser calls
`/api/case`, Caddy strips `/api` and forwards `/case` to the backend.

Interactive docs with "Try it out": <http://127.0.0.1:8000/docs> (open the backend
port directly; the docs page does not work through the `/api` proxy).

All responses are JSON. Timestamps are ISO 8601 strings without a timezone
(scenario time). Missing values are `null`.

## Running it

```powershell
python -m uvicorn backend.api.main:app --reload --port 8000
```

or `docker compose up --build`. On first start the backend generates the synthetic
scenario in `artifacts/scenario` from `data/processed` (about 12 s). The LLM key is
read from `.env` (`OPENCODE_API_KEY` / `API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | status, `scenario_ready`, `llm_configured`, `llm_model` |
| GET | `/case` | the case file: complaint, DTC counts, flagged cell, workshop diagnosis |
| POST | `/investigations` | start an investigation in the background (202) |
| GET | `/investigations` | list of investigations, newest first (no traces) |
| GET | `/investigations/{id}` | status, trace (incremental), verdict |
| GET | `/modules` | module check: status and measured symptoms per module/cell, pack layout |
| GET | `/events` | trip / charging log with per-module peak temperatures, all DTCs |
| GET | `/series/event/{event_id}` | one event as time series (charts; default cell: the flagged one) |
| GET | `/series/cell` | per-trip voltage deviation of a cell vs its peers (default: the cell the BMS flagged) |
| GET | `/series/cooling?module=3` | per DC session: heating vs median module, coolant pickup |
| GET | `/series/range` | weekly range extrapolated to 100 % SOC |
| GET | `/series/ml?module=3` | ML: heating residual vs healthy-baseline model, anomaly flags, onset |
| POST | `/bms/validate` | check an `ev-bms-log` file (request body); nothing is stored |
| POST | `/cases?activate=false` | upload an `ev-bms-log` file and install it as a case |
| GET | `/cases` | all cases (generated scenario + uploaded); `active` marks the one in use |
| GET | `/cases/active` | the active case |
| POST | `/cases/{case_id}/activate` | switch the active case |
| GET | `/tools` | evidence tools with their input schemas |
| POST | `/tools/{name}` | run one tool directly; body = its arguments |

Errors: `400` empty upload, `404` unknown id or event, `409` case switch while an
investigation runs, `413` upload over 200 MB, `422` invalid parameters or BMS file,
`429` two runs already in progress, `503` scenario missing or no LLM key. Error bodies are
`{"detail": "message"}`.

## BMS files and cases

A *case* is one vehicle's data: the generated scenario (`case_id` `scenario`) or an
uploaded `ev-bms-log` file (`docs/BMS_FORMAT.md`), stored under its `vehicle.id`. One
case is active at a time; `/case`, `/modules`, `/events`, `/series/*`, `/tools/*` and
new investigations use it. Investigation records carry `case_id`.

Upload the file as the raw request body (`.json` or `.json.gz`), no multipart form:

```js
const file = input.files[0];
const r = await fetch("/api/bms/validate", { method: "POST", body: file });
// 200 {"valid": true, "summary": {...}}  or  422 {"detail": {"valid": false, "errors": [...]}}
await fetch("/api/cases?activate=true", { method: "POST", body: file });  // 201 case info
```

The React importer adds `by_file=true` to use the SHA-256 of the uploaded bytes
as the case ID. Reopening the same file retrieves its investigation history.
Supplying this `case_id` in the body of `POST /investigations`, or as a query
parameter to `GET /series/ml`, returns 409 if another case is active.

`POST /cases` response (also the shape of every item of `GET /cases`):

```json
{"case_id": "SIM-I3-0001", "active": true, "ready": true,
 "vehicle": "BMW i3 60 Ah ...", "reported_on": "2020-07-22",
 "dtc_counts": {"CELL_VOLTAGE_DEVIATION": 16}, "flagged_cell": {"module": 3, "cell": 11},
 "source": "synthetic", "summary": {"pack": "96s, 8 modules, 60.0 Ah NMC, liquid cooling", "...": "..."}}
```

`422` errors list what is wrong, e.g. `"module 3 has no cell 13"` or
`"pack_current: unit must be A"`. Switching (`activate`) is refused with `409` while an
investigation runs. The first request after a switch retrains the ML baseline for that
vehicle (a few seconds).

Validation checks the file format; its `summary.analysis_ready` and
`summary.analysis_errors` describe whether the current diagnostic tools can use it.
Case metadata also carries `ready` and `analysis_errors`. A partial file remains
available through the workspace chart API, but starting an investigation or calling
diagnostic endpoints returns `422` with missing-channel/compatibility details.
Twenty historical events are additionally needed to train ML; physical tools
report unavailable ML evidence when that history is insufficient.

Both `/logs` and the BMS upload endpoints accept `.json` and `.json.gz` bodies.
They share JSON/gzip decoding and return `422` for invalid or truncated compressed
files. Chart data uses normalized numerical values and timestamps from the schema.

## Investigations

### Start

```http
POST /api/investigations
Content-Type: application/json

{"effort": "low"}
```

`effort` is `low` (default, about 1 min), `high` or `max` (slower, about 10 min).

```json
{"id": "20261128T194605-701d99", "status": "starting", "effort": "low", "model": "glm-5.3-flash"}
```

### Poll

```http
GET /api/investigations/20261128T194605-701d99?since=0
```

Poll every 2-3 s. Pass `since=<trace_total from the previous response>` to receive only
new trace events. Add `include_results=true` to get the full tool outputs (large).

```json
{
  "id": "20261128T194605-701d99",
  "status": "running",
  "model_requested": "glm-5.3-flash",
  "models_used": ["glm-5.3-flash"],
  "effort": "low",
  "turns": 2,
  "tool_calls": 4,
  "duration_s": 21.4,
  "usage_tokens": {"input": 16006, "output": 2552},
  "verdict": null,
  "error": null,
  "trace_total": 9,
  "trace_since": 0,
  "trace": [ ... ]
}
```

`status`: `starting` -> `running` -> one of `completed` (verdict present),
`no_verdict`, `truncated`, `refused`, `max_turns`, `interrupted`, `error: <Type>`
(`error` holds the message).

### Trace events

Every event has `t` (UTC time) and `type`:

| `type` | Fields | Show as |
| --- | --- | --- |
| `start` | `model`, `effort` | run header |
| `reasoning` | `turn`, `text` | the agent's thinking (collapsible) |
| `text` | `turn`, `text` | what the agent says, Markdown |
| `tool_call` | `tool`, `input` | "calls check_cell_health(module=3, cell=11)" |
| `tool_result` | `tool`, `chars` (+ `result` with `include_results=true`) | result received |
| `tool_error` | `tool`, `error` | failed call |
| `verdict_rejected` | `problems` (list of strings) | verdict sent back for fixes |
| `truncated` | `turn` | answer hit the output limit, retried |
| `verdict` | `verdict` | the final verdict |
| `aborted` | `status` | run stopped with an error |

### Verdict

```json
{
  "case_summary": "string",
  "hypotheses": [
    {
      "id": "H1",
      "kind": "obvious | systemic | external | other",
      "statement": "Cell m3c11 has degraded ...",
      "expected_if_true": ["string"],
      "evidence": [
        {
          "tool": "check_cell_health",
          "finding": "m3c11 internal resistance 0.453 mOhm vs peers 0.448 (+1.1%) ...",
          "when": "full history to 2020-07-22",
          "supports": false
        }
      ],
      "status": "supported | refuted | contributing | inconclusive",
      "reasoning": "string",
      "confidence_estimate": 0.05,
      "confidence_reason": "Normal resistance and contradictory historical evidence make cell degradation unlikely."
    }
  ],
  "root_cause": {
    "statement": "string",
    "component": "string",
    "onset": "string or null",
    "trigger": "string or null",
    "confidence": "high | medium | low"
  },
  "causal_chain": [
    {"step": 1, "description": "string", "when": "string or null", "evidence": "string"}
  ],
  "workshop_repair_assessment": {"quoted_repair": "string", "justified": false, "reason": "string"},
  "recommended_actions": ["string"],
  "missing_data": ["string"],
  "charts": [
    {"title": "string", "event_id": "E106 or null", "signals": ["string"], "why": "string"}
  ]
}
```

`evidence.supports = false` means the finding argues against the hypothesis; show it
as contradicting evidence. `charts` are the agent's suggestions; map `event_id` to
`/series/event/{event_id}` and module-level signals to `/series/cooling` or
`/series/cell`.

New verdicts add `confidence_estimate` and `confidence_reason` to every hypothesis.
The estimate is a finite number from **0 to 1**, or `null` when the evidence does
not allow an assessment. The UI displays it as an integer **percentage**: `0.8`
becomes **80%**. The explanation describes the supporting/contradicting evidence
and limitations behind the estimate.

This is **subjective, uncalibrated agent confidence in the hypothesis itself**,
not a measured fault probability, an anomaly score, or confidence in refuting a
hypothesis. Causes and contributing factors can overlap, so estimates do not
have to sum to 1. Do not derive percentages from status or the root cause's
`high/medium/low` label.

Existing URLs, request bodies and response fields are unchanged; the two nested
verdict properties are additive. Older saved reports are returned unchanged and
display **Not assessed** without an invented percentage. An explicitly `null`
estimate displays **Insufficient evidence**. A new live run is needed to obtain
agent estimates for a legacy report.

## Module check (battery map)

### `GET /api/modules`

Measured symptoms per module and cell, compared with the vehicle's own healthy history
and with the other modules (`backend/analytics/module_check.py`). Findings are
symptoms, not causes; the agent's verdict says which symptom causes which.

```json
{
  "layout": {"modules": 8, "cells_per_module": 12, "rows": 2, "cols": 4, "sensor_cells": [2, 11]},
  "windows": {"healthy_reference_until": "2020-06-22 00:00", "recent_from": "2020-07-02 00:00"},
  "summary": {"FAULT": [3], "WARNING": [4], "OK": [1, 2, 5, 6, 7, 8]},
  "modules": [
    {"module": 3, "status": "FAULT", "layout_row": 0, "layout_col": 2,
     "findings": [
       {"code": "COOLANT_PICKUP_HIGH", "severity": "FAULT",
        "text": "coolant leaves the module at nearly module temperature ...",
        "measured": {"recent_pickup_ratio": 1.0}, "reference": {"healthy_pickup_ratio": 0.57},
        "onset": "2020-07-01 13:43"},
       {"code": "CELL_VOLTAGE_OFFSET", "severity": "FAULT", "cells": [11],
        "text": "voltage offset from the module median that does not depend on current",
        "measured": {"recent_offset_mv": -35.3}, "reference": {"healthy_offset_mv": -0.5},
        "onset": "2020-07-02 17:36"}
     ]}
  ],
  "thresholds": {"cell_offset_mv": [15.0, 30.0], "...": "..."},
  "note": "Findings are measured symptoms ... They do not state causes."
}
```

| `code` | Measured symptom |
| --- | --- |
| `HEATING_ABOVE_BASELINE` | heats more than the healthy-baseline ML model predicts |
| `HOTTER_THAN_PEERS` | hotter than the other modules during DC fast charging |
| `COOLANT_PICKUP_HIGH` | coolant leaves at nearly module temperature while cooling is requested |
| `CELL_VOLTAGE_OFFSET` | cell voltage offset that does not depend on current (`cells`) |
| `CELL_RESISTANCE_HIGH` | cell resistance at 25 degC above the other cells (`cells`) |
| `CELL_CAPACITY_LOW` | implied cell capacity below the other cells (`cells`) |
| `BALANCING_REDUCED` | balancing active for a smaller share of rest periods |
| `SENSOR_DROPOUTS` | a temperature sensor misses samples |
| `BMS_DTC` | a BMS code that points at this module (reported as is) |

Suggested view: a `rows x cols` grid of modules coloured by `status` (OK green,
WARNING amber, FAULT red); clicking a module lists its findings, and cells listed in
`cells` are highlighted inside the module (`cells_per_module` cells per module).

## Chart data

### `GET /series/event/{event_id}?module=3&cell=11&max_points=400`

Arrays are aligned with `t`:

```json
{
  "event_id": "E106", "type": "dcfc", "start": "...", "end": "...", "points": 400,
  "t": ["2020-07-01T13:44:16", "..."],
  "pack_current_a": [180.0, "..."],
  "pack_soc_pct": [26.2, "..."],
  "speed_kmh": [0.0, "..."],
  "coolant_in_c": [26.0, "..."],
  "modules": [
    {"module": 1, "temp_c": [], "coolant_out_c": [], "valve_cmd_pct": [], "balancing": []}
  ],
  "...": "one entry per module (8 for the BMW i3 pack)",
  "cell": {"id": "m3c11", "voltage_v": [], "deviation_mv": []},
  "units": {"current": "A (negative = discharge)", "temperature": "degC", "deviation": "mV vs module median"}
}
```

Good default views (ids of the current scenario; find them in `/events`): `E106`
(first overheated DC session), `E139` (last one), `E105` (hill trip before E106).

Recommended dashboard: `/series/ml` (when and where behaviour left the healthy norm),
`/series/cooling?module=3` (coolant stopped flowing), `/series/cell` (flagged cell offset
appears after the fault, not gradually), `/series/event/E139` (one overheated session),
`/series/range` (the customer's symptom).

### `GET /series/cell?module=3&cell=11`

```json
{"cell": "m3c11", "unit": "mV vs module median",
 "trips": [{"event_id": "E115", "start": "...", "cell_mean_dev_mv": -50.6,
            "peers_p10_mv": -15.2, "peers_p90_mv": 1.4}]}
```

Plot `cell_mean_dev_mv` as a line and the peer band between `peers_p10_mv` and
`peers_p90_mv`; the jump in the week of 2020-06-29 is the key visual.

### `GET /series/cooling?module=3`

```json
{"sessions": [{"event_id": "E139", "start": "...",
               "heating_vs_median": {"3": 2.51},
               "coolant_pickup": {"3": 1.0},
               "peak_rise_k": {"3": 19.8}}]}
```

Without `module` every module "1".."8" is present. `heating_vs_median = 1.0` is
normal; module 3 jumps to 1.6-2.5 after the fault. `coolant_pickup` near 1.0 means no
coolant flow.

### `GET /series/ml?module=3`

The ML layer (`backend/analytics/ml_baseline.py`): a scikit-learn model trained on the
vehicle's healthy history predicts each module's temperature rise per event; the
residual is *measured minus predicted*. An Isolation Forest flags anomalous
(event, module) pairs. Without `module` all modules "1".."8" are present.

```json
{
  "model": {"heat_model": "...", "training_window": "events ending before 2020-06-22 ...",
            "holdout_r2": 0.839, "holdout_mae_k": 0.95, "holdout_mae_naive_mean_k": 3.49},
  "anomaly_threshold": 0.62,
  "residual_std_k": 1.51,
  "onset_by_module": {"3": "2020-07-01T09:05:25", "1": null},
  "events": [
    {"event_id": "E139", "type": "dcfc", "start": "...",
     "residual_k": {"3": 11.19}, "predicted_rise_k": {"3": 8.64}, "measured_rise_k": {"3": 19.83},
     "anomaly_score": {"3": 0.81}, "anomalous": {"3": true}}
  ]
}
```

Suggested chart: x = `start`, y = `residual_k`, one line per module, a band of
±`residual_std_k` around 0 as "healthy", red markers where `anomalous` is true, and a
vertical line at `onset_by_module["3"]`. Show the model card (R², MAE, training window)
next to the chart.

### `GET /events`

```json
{"events": [{"event_id": "E106", "type": "trip | dcfc | ac", "route": "R-A07 or null",
             "start": "...", "end": "...", "elevation_gain_m": null, "ambient_c": 29.2,
             "soc_start_pct": 26.0, "soc_end_pct": 90.0,
             "peak_module_temp_c": [33.0, 33.0, 47.5, 33.5, 33.0, 33.0],
             "dtc_codes": ["CHARGE_CURRENT_DERATED", "MODULE_TEMP_HIGH"]}],
 "dtcs": [{"ts": "...", "code": "MODULE_TEMP_HIGH", "module": 3, "cell": null,
           "detail": "max cell 47.0 degC", "event_id": "E106"}]}
```

### `GET /series/range`

```json
{"unit": "km at 100% SOC", "weeks": [{"week": "2020-06-29", "km": 271}]}
```

## Workspace log processing

POST /logs accepts a raw JSON file containing an ev-bms-log export or prepared
BMW measurement rows. Validation, event grouping, diagnostic counts and available
recording days are computed on the server. The response contains logId, optional
caseId, events, days, counts and channel metadata without sample arrays.

GET /logs/{log_id}/chart?event_id=E1&channel=0&day=2020-07-01 returns t and values
for the selected event, channel and optional recording day. Long series are reduced
on the server while preserving bucket extrema and missing samples. Uploaded logs
are stored under artifacts/uploads and remain available after backend restarts.
