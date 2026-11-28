"""HTTP API for the EV Battery Forensics frontend.

Behind the frontend's Caddy proxy every route here is reachable under ``/api``
(``/api/case`` -> ``/case``). Interactive docs: ``/docs`` (``/api/docs`` via the proxy).
The contract is described in ``docs/API.md``.
"""

import json
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agent import investigator
from backend.agent.cli import load_dotenv
from backend.analytics import config, ml_baseline, tools
from backend.api import runs, series


def _ensure_scenario() -> None:
    """Generate the synthetic scenario on first start if the datasets are present."""
    if config.CASE_JSON.exists() and config.TELEMETRY_PARQUET.exists():
        return
    if not config.BMW_PARQUET.exists():
        return  # /health reports it; data endpoints answer 503
    from backend.analytics.scenario import build

    build()
    tools.load_scenario.cache_clear()
    ml_baseline.get_baseline.cache_clear()
    ml_baseline.scored_events.cache_clear()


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


def _scenario_ready() -> bool:
    return config.CASE_JSON.exists() and config.TELEMETRY_PARQUET.exists()


def _require_scenario() -> None:
    if not _scenario_ready():
        raise HTTPException(
            503, "Scenario not generated; datasets missing in data/processed"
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
    _require_scenario()
    return json.loads(config.CASE_JSON.read_text(encoding="utf-8"))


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
    _require_scenario()
    if name not in tools.TOOL_FUNCTIONS:
        raise HTTPException(404, f"unknown tool {name}")
    try:
        return tools.run_tool(name, arguments or {})
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e)) from None


# ----------------------------------------------------------------- investigations


class StartInvestigation(BaseModel):
    effort: Literal["low", "high", "max"] = Field(
        "low", description="Model reasoning effort; low takes ~1-2 min, high ~10 min"
    )


@app.post("/investigations", status_code=202, tags=["investigations"])
def start_investigation(body: StartInvestigation | None = None) -> dict:
    """Start an investigation in the background; poll GET /investigations/{id}."""
    _require_scenario()
    body = body or StartInvestigation()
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
    module: int = Query(3, ge=1, le=config.N_MODULES),
    cell: int = Query(14, ge=1, le=config.CELLS_PER_MODULE),
    max_points: int = Query(400, ge=10, le=5000),
) -> dict:
    """One event as time series: current, SOC, module temps, coolant, valve, one cell."""
    return _series(series.event_series, event_id, module, cell, max_points)


@app.get("/series/cell", tags=["series"])
def get_cell_trend(
    module: int = Query(3, ge=1, le=config.N_MODULES),
    cell: int = Query(14, ge=1, le=config.CELLS_PER_MODULE),
) -> dict:
    """Per-trip mean voltage deviation of one cell vs the band of its module peers."""
    return _series(series.cell_trend, module, cell)


@app.get("/series/cooling", tags=["series"])
def get_cooling_trend(
    module: int | None = Query(None, ge=1, le=config.N_MODULES),
) -> dict:
    """Per DC session: each module's heating vs the median module and coolant pickup."""
    return _series(series.cooling_trend, module)


@app.get("/series/ml", tags=["series"])
def get_ml_trend(
    module: int | None = Query(None, ge=1, le=config.N_MODULES),
) -> dict:
    """ML healthy-baseline residual and anomaly flags per event and module, the model
    card and the ML-detected onset per module."""
    return _series(series.ml_trend, module)


@app.get("/series/range", tags=["series"])
def get_range_trend() -> dict:
    """Weekly displayed range extrapolated to 100 % SOC."""
    return _series(series.range_trend)
