"""HTTP API for the EV Battery Forensics frontend.

Behind the frontend's Caddy proxy every route here is reachable under ``/api``
(``/api/case`` -> ``/case``). Interactive docs: ``/docs`` (``/api/docs`` via the proxy).
The contract is described in ``docs/API.md``.
"""

import json
import os
import zlib
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.agent import investigator
from backend.agent.cli import load_dotenv
from backend.analytics import cases, config, module_check, tools
from backend.analytics.validation import analysis_errors
from backend.api import runs, series


def _ensure_scenario() -> None:
    """Generate the synthetic scenario on first start if the datasets are present."""
    if config.SCENARIO_DIR != config.DEFAULT_CASE_DIR:
        return
    if not analysis_errors(config.SCENARIO_DIR):
        return
    if not all(
        path.exists()
        for path in (
            config.BMW_PARQUET,
            config.BMW_TRIPS_CSV,
            config.LG_PARQUET,
            config.NASA_SUMMARY_CSV,
        )
    ):
        return  # /health reports it; data endpoints answer 503
    from backend.analytics.scenario import build

    build()
    cases.reset_caches()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv()
    _ensure_scenario()
    yield


app = FastAPI(
    title="EV Battery Forensics",
    version="0.2.0",
    description="Dr. House battery investigation: case, evidence tools, LLM agent runs, "
    "and chart data. Behind the frontend proxy, prefix every path with /api.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173",
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
GZIP_MAGIC = bytes([0x1F, 0x8B])


async def _read_json(request: Request):
    """Decode JSON/gzip consistently for both workspace and BMS uploads."""
    import gzip

    if hasattr(request.state, "decoded_json"):
        return request.state.decoded_json
    body = await request.body()
    if not body:
        raise HTTPException(400, "empty body: send the file as the request body")
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file larger than 200 MB")
    try:
        if body[:2] == GZIP_MAGIC:
            body = gzip.decompress(body)
        raw = json.loads(body.decode("utf-8-sig"))
    except (
        OSError,
        EOFError,
        zlib.error,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as e:
        raise HTTPException(
            422, {"valid": False, "errors": [f"not JSON: {e}"]}
        ) from None
    request.state.decoded_json = raw
    return raw


async def _read_log(request: Request):
    """Parse an ev-bms-log from the decoded upload."""
    from backend.bms import parser

    raw = await _read_json(request)
    try:
        log = parser.parse(raw)
        parser.check_topology(log)
    except parser.BmsLogError as e:
        errors = [line.strip() for line in str(e).splitlines()[1:]] or [str(e)]
        raise HTTPException(422, {"valid": False, "errors": errors}) from None
    return log


def _scenario_ready() -> bool:
    return not analysis_errors(config.SCENARIO_DIR)


def _require_scenario() -> None:
    errors = analysis_errors(config.SCENARIO_DIR)
    if errors:
        raise HTTPException(
            422 if config.CASE_JSON.exists() else 503,
            "Case is not ready for analysis: " + "; ".join(errors),
        )


# ----------------------------------------------------------------- health


@app.get("/health", tags=["health"])
def health() -> dict[str, Any]:
    """API status, whether the scenario exists and whether an LLM key is configured."""
    return {
        "status": "ok",
        "scenario_ready": _scenario_ready(),
        "llm_configured": investigator.resolve_api_key() is not None,
        "llm_model": os.environ.get("LLM_MODEL", investigator.DEFAULT_MODEL),
    }


# ----------------------------------------------------------------- case & tools


@app.get("/case", tags=["case"])
def get_case() -> dict:
    """What the workshop knows: complaint, DTC counts, flagged cell, preliminary diagnosis."""
    with cases.case_lock:
        if not config.CASE_JSON.exists():
            raise HTTPException(503, "No case is active")
        return json.loads(config.CASE_JSON.read_text(encoding="utf-8"))


@app.post("/logs", status_code=201, tags=["cases"])
async def upload_log(request: Request):
    import hashlib

    from backend.api import logs

    body = await request.body()
    try:
        raw = await _read_json(request)
        if isinstance(raw, list):
            data = logs.read_bmw(raw)
        else:
            log = await _read_log(request)
            imported = await import_case(request, activate=True, by_file=True)
            data = log.model_dump(mode="json")
            data["caseId"] = hashlib.sha256(body).hexdigest()
            data["agentNote"] = "; ".join(imported["analysis_errors"]) or None
        if not data["events"] or not data["signals"]["t"]:
            raise ValueError("The log needs events and measurement samples.")
        log_id = hashlib.sha256(body).hexdigest()
        logs.save(log_id, data)
        return logs.metadata(log_id)
    except (ValueError, UnicodeDecodeError) as e:
        raise HTTPException(422, str(e)) from None


@app.get("/logs/{log_id}/chart", tags=["series"])
def log_chart(log_id: str, event_id: str, channel: int = Query(0, ge=0), day: str = ""):
    from backend.api import logs

    try:
        return logs.chart(log_id, event_id, channel, day)
    except KeyError, FileNotFoundError:
        raise HTTPException(404, "Log or event not found") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


# ----------------------------------------------------------------- BMS files & cases


@app.post("/bms/validate", tags=["cases"])
async def validate_bms(request: Request) -> dict:
    """Check an ev-bms-log file (raw body, .json or .json.gz) without storing it.

    422 with ``{"valid": false, "errors": [...]}`` when the file is invalid."""
    from backend.bms import parser

    log = await _read_log(request)
    return {"valid": True, "summary": parser.summary(log)}


@app.post("/cases", status_code=201, tags=["cases"])
async def import_case(
    request: Request, activate: bool = Query(False), by_file: bool = Query(False)
) -> dict:
    """Validate an ev-bms-log file (raw body) and install it as a case.

    The case id comes from ``vehicle.id``; uploading the same vehicle again replaces it.
    With ``activate=true`` the new case becomes the active one."""
    from backend.bms import parser

    log = await _read_log(request)
    if by_file:
        # File-scoped cases keep reports for different exports of one vehicle separate.
        import hashlib

        case_id = hashlib.sha256(await request.body()).hexdigest()
    else:
        case_id = parser.case_dir_for(log).name

    def install():
        with cases.case_lock:
            if runs.running_count() and (activate or case_id == cases.active_id()):
                raise HTTPException(
                    409, "An investigation is running. Try again when it finishes."
                )
            try:
                parser.install(log, cases.case_dir(case_id))
            except parser.BmsLogError as e:
                raise HTTPException(422, str(e)) from None
            if activate:
                cases.activate(case_id)
            return {**cases.describe(case_id), "summary": parser.summary(log)}

    return await run_in_threadpool(install)


@app.get("/cases", tags=["cases"])
def list_cases() -> list[dict]:
    """The generated scenario and every imported case; ``active`` marks the one in use."""
    return cases.list_cases()


@app.get("/cases/active", tags=["cases"])
def active_case() -> dict:
    return cases.describe(cases.active_id())


@app.post("/cases/{case_id}/activate", tags=["cases"])
def activate_case(case_id: str) -> dict:
    """Make a case active: /case, /modules, /events, /series and new investigations use it.

    The first request after switching retrains the ML baseline (a few seconds)."""
    with cases.case_lock:
        if runs.running_count():
            raise HTTPException(
                409, "an investigation is running; wait until it finishes"
            )
        try:
            return cases.activate(case_id)
        except KeyError:
            raise HTTPException(
                404, f"case {case_id} not found or incomplete"
            ) from None


@app.get("/tools", tags=["tools"])
def list_tools() -> list[dict]:
    """The evidence tools the agent can call, with their JSON input schemas."""
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["input_schema"],
        }
        for t in tools.TOOL_SPECS
    ]


@app.post("/tools/{name}", tags=["tools"])
def run_tool(name: str, arguments: dict[str, Any] | None = None) -> dict:
    """Run one evidence tool directly (same digest the agent receives)."""
    with cases.case_lock:
        _require_scenario()
        if name not in tools.TOOL_FUNCTIONS:
            raise HTTPException(404, f"unknown tool {name}")
        try:
            return tools.run_tool(name, arguments or {})
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(422, str(e)) from None


# ----------------------------------------------------------------- investigations


class StartInvestigation(BaseModel):
    case_id: str | None = None
    effort: Literal["low", "high", "max"] = Field(
        "low", description="Model reasoning effort; low takes ~1-2 min, high ~10 min"
    )


@app.post("/investigations", status_code=202, tags=["investigations"])
def start_investigation(body: StartInvestigation | None = None) -> dict:
    """Start an investigation in the background; poll GET /investigations/{id}."""
    body = body or StartInvestigation()
    with cases.case_lock:
        if body.case_id is not None and body.case_id != cases.active_id():
            raise HTTPException(
                409,
                "The active log has changed. Reopen this file before starting a run.",
            )
        _require_scenario()
        try:
            inv = runs.start(body.effort)
        except RuntimeError as e:  # missing API key
            if isinstance(e, runs.Busy):
                raise HTTPException(429, str(e)) from None
            raise HTTPException(503, str(e)) from None
    return {
        "id": inv.id,
        "status": "starting",
        "effort": inv.effort,
        "model": inv.model,
    }


@app.get("/investigations", tags=["investigations"])
def list_investigations() -> list[dict]:
    """All investigations (running and saved), newest first, without traces."""
    return runs.list_all()


@app.get("/investigations/{investigation_id}", tags=["investigations"])
def get_investigation(
    investigation_id: str,
    since: int = Query(0, ge=0, description="return trace events from this index on"),
    include_results: bool = Query(
        False, description="include full tool results (large) in tool_result events"
    ),
) -> dict:
    """Status, trace (incrementally via ``since``) and, when completed, the verdict."""
    record = runs.get(investigation_id)
    if record is None:
        raise HTTPException(404, f"investigation {investigation_id} not found")
    trace = record.get("trace", [])
    events = trace[since:]
    if not include_results:
        events = [
            {k: v for k, v in e.items() if k != "result"}
            if e.get("type") == "tool_result"
            else e
            for e in events
        ]
    return {
        **{k: v for k, v in record.items() if k not in ("trace", "case")},
        "trace_total": len(trace),
        "trace_since": since,
        "trace": events,
    }


# ----------------------------------------------------------------- chart data


def _series(fn, *args):
    with cases.case_lock:
        _require_scenario()
        try:
            return fn(*args)
        except KeyError as e:
            raise HTTPException(404, f"unknown event {e.args[0]}") from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None


@app.get("/events", tags=["series"])
def get_events() -> dict:
    """Trip and charging-session log with per-module peak temperatures, plus all DTCs."""
    return _series(series.events)


@app.get("/series/event/{event_id}", tags=["series"])
def get_event_series(
    event_id: str,
    module: int | None = Query(
        None, ge=1, le=config.N_MODULES, description="default: flagged"
    ),
    cell: int | None = Query(None, ge=1, le=config.CELLS_PER_MODULE),
    max_points: int = Query(400, ge=10, le=5000),
) -> dict:
    """One event as time series: current, SOC, module temps, coolant, valve, one cell."""
    return _series(series.event_series, event_id, module, cell, max_points)


@app.get("/series/cell", tags=["series"])
def get_cell_trend(
    module: int | None = Query(
        None, ge=1, le=config.N_MODULES, description="default: flagged"
    ),
    cell: int | None = Query(None, ge=1, le=config.CELLS_PER_MODULE),
) -> dict:
    """Per-trip mean voltage deviation of one cell vs the band of its module peers."""
    return _series(series.cell_trend, module, cell)


@app.get("/series/cooling", tags=["series"])
def get_cooling_trend(
    module: int | None = Query(None, ge=1, le=config.N_MODULES),
) -> dict:
    """Per DC session: each module's heating vs the median module and coolant pickup."""
    return _series(series.cooling_trend, module)


@app.get("/modules", tags=["modules"])
def get_modules() -> dict:
    """Module check: status (OK / WARNING / FAULT) and measured symptoms per module and
    cell, with the pack layout for a battery map. Symptoms only; causes are the agent's."""
    result = _series(module_check.run)
    return {
        "layout": {
            "modules": config.N_MODULES,
            "cells_per_module": config.CELLS_PER_MODULE,
            "rows": -(-config.N_MODULES // config.LAYOUT_COLS),
            "cols": config.LAYOUT_COLS,
            "sensor_cells": list(config.SENSOR_CELLS),
        },
        **result,
    }


@app.get("/series/ml", tags=["series"])
def get_ml_trend(
    case_id: str | None = None,
    module: int | None = Query(None, ge=1, le=config.N_MODULES),
) -> dict:
    """ML healthy-baseline residual and anomaly flags per event and module, the model
    card and the ML-detected onset per module."""
    if case_id is not None and case_id != cases.active_id():
        raise HTTPException(409, "This file is no longer the active case")
    result = _series(series.ml_trend, module)
    if case_id is not None and case_id != cases.active_id():
        raise HTTPException(409, "The active case changed during analysis")
    return result


@app.get("/series/range", tags=["series"])
def get_range_trend() -> dict:
    """Weekly displayed range extrapolated to 100 % SOC."""
    return _series(series.range_trend)
