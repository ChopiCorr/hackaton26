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
| GET | `/events` | trip / charging log with per-module peak temperatures, all DTCs |
| GET | `/series/event/{event_id}` | one event as time series (charts) |
| GET | `/series/cell?module=3&cell=14` | per-trip voltage deviation of a cell vs its peers |
| GET | `/series/cooling?module=3` | per DC session: heating vs median module, coolant pickup |
| GET | `/series/range` | weekly range extrapolated to 100 % SOC |
| GET | `/series/ml?module=3` | ML: heating residual vs healthy-baseline model, anomaly flags, onset |
| GET | `/tools` | evidence tools with their input schemas |
| POST | `/tools/{name}` | run one tool directly; body = its arguments |

Errors: `404` unknown id or event, `422` invalid parameters, `429` two runs already
in progress, `503` scenario missing or no LLM key. Error bodies are
`{"detail": "message"}`.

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
| `tool_call` | `tool`, `input` | "calls check_cell_health(module=3, cell=14)" |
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
      "statement": "Cell m3c14 has degraded ...",
      "expected_if_true": ["string"],
      "evidence": [
        {
          "tool": "check_cell_health",
          "finding": "m3c14 internal resistance 0.453 mOhm vs peers 0.448 (+1.1%) ...",
          "when": "full history to 2020-07-22",
          "supports": false
        }
      ],
      "status": "supported | refuted | contributing | inconclusive",
      "reasoning": "string"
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
    {"title": "string", "event_id": "E088 or null", "signals": ["string"], "why": "string"}
  ]
}
```

`evidence.supports = false` means the finding argues against the hypothesis; show it
as contradicting evidence. `charts` are the agent's suggestions; map `event_id` to
`/series/event/{event_id}` and module-level signals to `/series/cooling` or
`/series/cell`.

## Chart data

### `GET /series/event/{event_id}?module=3&cell=14&max_points=400`

Arrays are aligned with `t`:

```json
{
  "event_id": "E088", "type": "dcfc", "start": "...", "end": "...", "points": 400,
  "t": ["2020-07-01T13:44:16", "..."],
  "pack_current_a": [180.0, "..."],
  "pack_soc_pct": [26.2, "..."],
  "speed_kmh": [0.0, "..."],
  "coolant_in_c": [26.0, "..."],
  "modules": [
    {"module": 1, "temp_c": [], "coolant_out_c": [], "valve_cmd_pct": [], "balancing": []}
  ],
  "cell": {"id": "m3c14", "voltage_v": [], "deviation_mv": []},
  "units": {"current": "A (negative = discharge)", "temperature": "degC", "deviation": "mV vs module median"}
}
```

Good default views: `E088` (first overheated DC session), `E116` (last one),
`E087` (hill trip before E088).

Recommended dashboard: `/series/ml` (when and where behaviour left the healthy norm),
`/series/cooling?module=3` (coolant stopped flowing), `/series/cell` (cell 14 offset
appears after the fault, not gradually), `/series/event/E116` (one overheated session),
`/series/range` (the customer's symptom).

### `GET /series/cell?module=3&cell=14`

```json
{"cell": "m3c14", "unit": "mV vs module median",
 "trips": [{"event_id": "E115", "start": "...", "cell_mean_dev_mv": -50.6,
            "peers_p10_mv": -15.2, "peers_p90_mv": 1.4}]}
```

Plot `cell_mean_dev_mv` as a line and the peer band between `peers_p10_mv` and
`peers_p90_mv`; the jump in the week of 2020-06-29 is the key visual.

### `GET /series/cooling?module=3`

```json
{"sessions": [{"event_id": "E116", "start": "...",
               "heating_vs_median": {"3": 2.51},
               "coolant_pickup": {"3": 1.0},
               "peak_rise_k": {"3": 19.8}}]}
```

Without `module` every module "1".."6" is present. `heating_vs_median = 1.0` is
normal; module 3 jumps to 1.6-2.5 after the fault. `coolant_pickup` near 1.0 means no
coolant flow.

### `GET /series/ml?module=3`

The ML layer (`backend/analytics/ml_baseline.py`): a scikit-learn model trained on the
vehicle's healthy history predicts each module's temperature rise per event; the
residual is *measured minus predicted*. An Isolation Forest flags anomalous
(event, module) pairs. Without `module` all modules "1".."6" are present.

```json
{
  "model": {"heat_model": "...", "training_window": "events ending before 2020-06-22 ...",
            "holdout_r2": 0.839, "holdout_mae_k": 0.95, "holdout_mae_naive_mean_k": 3.49},
  "anomaly_threshold": 0.62,
  "residual_std_k": 1.51,
  "onset_by_module": {"3": "2020-07-01T09:05:25", "1": null},
  "events": [
    {"event_id": "E116", "type": "dcfc", "start": "...",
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
{"events": [{"event_id": "E088", "type": "trip | dcfc | ac", "route": "R-A07 or null",
             "start": "...", "end": "...", "elevation_gain_m": null, "ambient_c": 29.2,
             "soc_start_pct": 26.0, "soc_end_pct": 90.0,
             "peak_module_temp_c": [33.0, 33.0, 47.5, 33.5, 33.0, 33.0],
             "dtc_codes": ["CHARGE_CURRENT_DERATED", "MODULE_TEMP_HIGH"]}],
 "dtcs": [{"ts": "...", "code": "MODULE_TEMP_HIGH", "module": 3, "cell": null,
           "detail": "max cell 47.0 degC", "event_id": "E088"}]}
```

### `GET /series/range`

```json
{"unit": "km at 100% SOC", "weeks": [{"week": "2020-06-29", "km": 271}]}
```
