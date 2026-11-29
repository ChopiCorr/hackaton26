# EV Battery Forensics

An AI agent prototype for in-depth forensic diagnosis of electric vehicle
traction batteries. Built for the hackathon track
**Challenge #2 — "Dr. House is live!"**.

The system aims to identify hidden root causes behind obvious but misleading
symptoms by correlating heterogeneous, noisy data, testing competing hypotheses,
and explaining its findings through physical evidence and operating history.

## Quick start

Install Docker with Docker Compose and start the Docker daemon. Run the following
command in a terminal from the project root:

```bash
docker compose -f compose.yaml -f compose.dev.yaml up --build -d --wait
```

On the first run, the one-shot `data-setup` service downloads the pinned
[`data-v1` release](https://github.com/ChopiCorr/hackaton26/releases/tag/data-v1)
(approximately 128 MB), verifies its SHA-256 checksum, and installs the prepared
datasets into `data/`. The backend starts only after setup succeeds. Later runs
reuse the installed version. Caddy and Python run inside Docker; no local
installation or manual directory creation is required.

Once the services are running, open the [frontend](http://localhost:3000) or
the [API documentation](http://localhost:8000/docs).

## Diagnostic scenario

The subject is a liquid-cooled **NMC** lithium-ion battery consisting of multiple
modules and cells.

**Symptoms:** reduced driving range, emergency power limitation (*Turtle Mode*),
voltage sag, and a BMS error pointing to a specific cell, such as cell #14
in module #3.

**Obvious but incorrect hypothesis:** cell #14 has degraded or failed, requiring
an expensive battery repair.

**Hidden root cause defined for the demo scenario:** the cell is physically healthy.
A sticking solenoid valve impairs cooling in module #3, while the driver regularly
uses DC fast charging immediately after a prolonged uphill drive. Local overheating
triggers BMS protection measures that mimic cell failure in the scenario, including
current and balancing restrictions.

**Implementation note.** The pack follows the real BMW i3 60 Ah from the TUM dataset:
96 cells in series as **8 modules × 12 cells**. A module has no cell #14, so in our
scenario the BMS flags **cell #11 in module #3** (the cell next to the module terminal);
the story is otherwise unchanged. Cooling follows the task description (liquid cooling
with a valve per module); the real i3 pack is refrigerant-cooled.

BMS data can be supplied as an `ev-bms-log` JSON file (`docs/BMS_FORMAT.md`), validated
and imported with `python -m backend.bms.parser import <file>`; the generated scenario
can be exported in that format with `python -m backend.bms.export`.

This is the intended synthetic scenario, not an established finding from the real
datasets. The agent must infer the root cause from evidence; the known scenario
ground truth must not appear in its inputs. The specific valve failure and BMS
behavior must be supported by available measurements or explicitly identified
synthetic channels. When evidence is insufficient, the conclusion must remain
a hypothesis.

## Data

We use four public datasets, prepared as **Parquet** for analysis with pandas and DuckDB.
Columns, caveats and rebuild commands are in [`docs/DATA.md`](docs/DATA.md);
sources, licenses and citations are in [`docs/SOURCES.md`](docs/SOURCES.md).

| Dataset | Role in the project |
| --- | --- |
| **Battery and Heating Data in Real Driving Cycles** — BMW i3, 70 trips (TU Munich) | Healthy baseline: voltage, current, battery temperature, speed, GPS altitude, ambient temperature, and thermal management signals. Used to calibrate battery heating. Synthetic anomalies and sensor noise will be injected into the final trips. |
| **LG 18650HG2 Li-ion Battery Data** — McMaster University | Laboratory cycles of an NMC cell at −20 to +40 °C, used to calibrate how resistance and voltage depend on temperature and current. |
| **NASA PCoE Battery Data Set** | Measured capacity fade and resistance growth during cell aging, used only as relative degradation for the "genuinely degraded cell" scenario. |
| **Vehicle Energy Dataset (VED)** — 27 EV/PHEV, 4,107 trips | Additional real driving load profiles. |

Channel availability and measurement units must be verified during data preparation.
LG laboratory characteristics require validation of their applicability and scaling
before being used for the BMW battery.

Large datasets are stored locally in the root-level `data/` directory; processing
outputs go into `artifacts/`. Both directories are excluded from Git.
The `backend/data/` package contains data handling code, not the datasets themselves.

## Architecture

**Raw CSV files, Parquet files, and time series are not passed directly to the LLM.
LLM weights are not fine-tuned on numerical measurements.**

```text
BMW i3 + LG → Parquet / DuckDB → Analytics core
                                      ↕ Compact JSON evidence / tool calls
                                  LLM agent
                                      ↓
                                API → Frontend
```

### 1. Analytics and ML core

Stack: Python, pandas/DuckDB, NumPy, scikit-learn (`backend/analytics/`).

- **Healthy-cell model** (`cell_model.py`): internal resistance `R(T)` fitted with an
  Arrhenius law on LG 18650HG2 HPPC pulses, `OCV(SOC)` from the C/20 discharge, and
  the NASA PCoE aged-cell signature as the degradation reference.
- **Synthetic scenario** (`scenario.py`): real BMW i3 drive cycles replayed through a
  96-cell, 6-module digital twin with charging sessions, BMS logic, sensor noise and
  one injected fault. All module and cell channels are synthetic and labelled so.
- **Healthy-baseline ML model** (`ml_baseline.py`): a scikit-learn
  `GradientBoostingRegressor` predicts each module's temperature rise per event from
  the causes of heating only (I²t, RMS current, duration, ambient and coolant-inlet
  temperature, start temperature, SOC, elevation gain, event type). It is trained on
  the vehicle's own history older than 30 days before the workshop visit, without
  module ids or the fault date. Valve command and coolant outlet are excluded because
  they react to temperature. Hold-out metrics (R², MAE vs a naive mean) are reported
  with every tool result. The residual *measured − predicted* is the heating anomaly
  in kelvin.
- **Anomaly detector** (`ml_baseline.py`): a scikit-learn `IsolationForest` on
  one-sided deviations from healthy medians (heating residual, excess over other
  modules, coolant pickup, worst cell deviation). It flags anomalous (event, module)
  pairs without labels, and the start of a run of anomalies dates the onset.
- **Physical features** (`tools.py`): `R_int` at 25 °C from current steps,
  separation of SOC offset from resistance growth, heating per kA²·s relative to the
  other modules, coolant pickup ratio, change points, Spearman correlations with
  elevation gain, charging power and weather, like-for-like routes before/after.
- Every tool returns a compact JSON digest with sources, time intervals, units,
  limitations and the ML model card.

Train the ML models and print their metrics:

```bash
uv run python -m backend.analytics.ml_baseline
```

### 2. "Dr. House" AI agent

An LLM with tool calling in a hand-written loop (`backend/agent/`), so every step is
recorded in an investigation trace. The model is GLM 5.3 Flash, called through an
OpenAI-compatible API (`LLM_BASE_URL`, `LLM_MODEL`, key in `.env`).

- Calls `get_trip_anomalies`, `check_cell_health`,
  `correlate_external_factors`, `compare_with_history`.
- Tests at least three hypotheses: the obvious cell failure, a systemic cooling
  failure, and external operating conditions. A verdict without them is sent back.
- Searches for both supporting and contradicting evidence.
- Refutes incorrect hypotheses using physics, the ML baseline and trip history.
- Produces a step-by-step verdict (JSON schema in `docs/API.md`) linked to evidence
  and identifies missing data.
- `python -m backend.agent.cli --effort low --evaluate` runs one investigation and
  scores it against the hidden answer key; `--smoke` is a cheap connectivity test.

### 3. User interface

Start by dropping a JSON file on the import screen, choosing a file, or opening
the bundled example. The recording-day filter applies to both the event log and
the plotted samples. The workspace accepts the project's `ev-bms-log` v1.0
exports and arrays of prepared BMW i3 measurement rows, for example:

```json
[
  {"trip":"TripA01","time_s":0,"battery_current_a":-12,"battery_voltage_v":375},
  {"trip":"TripA01","time_s":1,"battery_current_a":-18,"battery_voltage_v":374}
]
```

For dated rows, supply an ISO datetime in `timestamp` (or `ts`). With elapsed
seconds only, select by trip. BMW row exports are validated and prepared for charting by the backend.
Agent runs use full BMS exports and are associated with the uploaded file.

The React workspace shows the workshop case, event telemetry, healthy-baseline
comparisons and BMS codes. **Overview** keeps the whole-file summary and previews
the five latest sessions. Open **Event log** to filter the full session list, then
choose **Analyze** to view a session's measurements and diagnostic codes. Charts
are displayed only after a session is selected.
**Investigations** loads saved agent reports from the backend and polls active
runs. Starting a new run requires a configured LLM API key in the backend.
When the run history is empty, telemetry and baseline analysis remain available.

Vite serves the UI in development. In the standard image Caddy serves the
compiled React assets. Both expose the FastAPI backend under the same
relative `/api` prefix.
## Current status

- Synthetic fault scenario (`backend/analytics/scenario.py`), healthy-cell model
  calibrated on LG/NASA data, scikit-learn healthy-baseline model and anomaly
  detector (`backend/analytics/ml_baseline.py`), and four evidence tools
  (`backend/analytics/tools.py`).
- Dr. House LLM agent (`backend/agent/`) on GLM 5.3 Flash through an
  OpenAI-compatible API; run it with `python -m backend.agent.cli --effort low --evaluate`.
- HTTP API for the frontend: case, investigations (background runs with a live
  trace), chart series and tools. Contract: [`docs/API.md`](docs/API.md).
- A React dashboard displays case evidence and agent investigations.
- Two long-running services, `backend` and `frontend`, are configured with health
  checks and a separate development mode that mounts local source files.
- A one-shot `data-setup` service installs the pinned dataset release before
  the backend starts. It exits successfully after installing or checking the data.
- Dataset download and preparation are implemented in `backend/data/`
  (see `docs/DATA.md`).

## Project structure

```text
backend/                   # Backend Python packages
├── __init__.py
├── Dockerfile             # Python 3.14, dependencies from uv.lock
├── api/main.py            # FastAPI: /health, /docs, /openapi.json
├── data/                  # Release downloader, manifest, and dataset preparation
├── analytics/             # Physical metrics, baseline models, JSON digests
└── agent/                 # LLM agent, tools, hypotheses, verdict
docs/
├── DATA.md                # Datasets, columns, caveats, rebuild commands
└── SOURCES.md             # Data sources, licenses, citations
frontend/
├── Dockerfile             # Node build and Caddy runtime
├── Caddyfile              # Static file serving and /api/ proxy to backend
├── src/main.jsx           # React workspace entry
└── index.html             # Vite HTML entry
compose.yaml               # Standard run with source code baked into images
compose.dev.yaml           # Development override with local source mounts
.dockerignore              # Build context exclusions
.env.example               # Example local configuration
.python-version            # Python 3.14
pyproject.toml             # Python project configuration and dependencies
uv.lock                    # Locked dependency versions
```

## Running the project with Docker

Requires **Docker Engine / Docker Desktop** and **Docker Compose v2.24.0+**
(or a newer major version). The Docker daemon must be running.
Local installations of Python, uv, and Node.js are not required for this mode.

Compose creates the local `data/` and `artifacts/` directories automatically.
The `data-setup` service has write access to `data/`; the backend has read-only
access. The setup image uses only Python's standard library and does not install
the analytics dependencies.

If needed, copy `.env.example` to `.env` and change the host ports.
The `.env` file is optional; the default ports are 8000 and 3000.

Standard run with source code baked into the images:

```bash
docker compose up --build -d --wait
```

Once the services are running:

| URL | Purpose |
| --- | --- |
| http://localhost:3000 | React diagnostic workspace |
| http://localhost:3000/api/health | Frontend → Caddy → backend connectivity check |
| http://localhost:8000/health | Direct API health check |
| http://localhost:8000/docs | Backend Swagger UI |

Use `docker compose logs -f data-setup` to follow the first download. An
`Exited (0)` status for `data-setup` is expected: it is a completed preparation
step, not a continuously running server. If download or validation fails, setup
exits with an error and Compose does not start the backend.

These URLs use the default ports. Services are exposed only on the host's loopback
interface. Containers communicate through `backend:8000`, independently of the
host-side `BACKEND_PORT`. The browser requests the relative URL `/api/health`;
Caddy uses `handle_path` to strip the `/api` prefix and forward the request
to the backend. CORS is not required for this setup.

In the standard image, Caddy listens for HTTP on port 80 inside the container.
HTTPS and a domain name are not required. The `/healthz` endpoint checks Caddy
availability; `/api/health` also checks backend availability through the proxy.

DuckDB will run as a library inside the backend. There are currently no separate
database, queue, or LLM containers. An LLM API key is not required to start the project.

### Development mode

```bash
docker compose -f compose.yaml -f compose.dev.yaml up --build -d --wait
```

- Changes in `backend/` automatically restart Uvicorn.
- Vite reloads the UI when frontend source files change.
- After changing frontend dependencies, rebuild the development service:
  `docker compose -f compose.yaml -f compose.dev.yaml up --build -d frontend`.
- After changing dependencies, update `uv.lock` using `uv add ...` and rerun
  the startup command with `--build`.

`compose.dev.yaml` extends the main file and is not intended to run on its own.
The local `.venv` is not mounted into the container: the container has its own
environment built from `uv.lock`, without dependencies from the `dev` group.

### Data and configuration

| Local path | Path inside the backend container | Access |
| --- | --- | --- |
| `data/` | `/app/data` | Read-only |
| `artifacts/` | `/app/artifacts` | Read/write |

`backend/data/release.json` pins the release version, asset URL, archive SHA-256,
and expected file sizes. The downloader strips the archive's top-level `data/`
directory, so files are installed into `data/processed/`, not `data/data/processed/`.
The archive and extraction staging files are removed after setup.

`data/.release.json` records the completed installation. On later runs, setup
checks this marker and the expected file sizes without network requests. Missing
or truncated files trigger a new download. Files are not fully rehashed on every
startup; use `--force` to restore a release after local modifications:

```bash
docker compose run --rm data-setup python download_release.py --force
```

Stop the backend before replacing data it is actively using. To publish a new
dataset version, update the URL, version, checksum, and file sizes in the tracked
manifest, then rebuild and run Compose. The release is pinned, not selected via
`latest`. Existing unrelated files under `data/` are preserved.

Outputs remain on the host after containers are removed. Future data processing
code will use the `DATA_DIR` and `ARTIFACTS_DIR` environment variables, already
defined in Compose. Place prepared Parquet files in `data/` and generated files,
including writable DuckDB databases, in `artifacts/`.

The local `.env` file supplies environment variables to the backend. Secrets,
datasets, artifacts, and the local Python environment are excluded from the
Docker build context.

### Managing containers

For standard mode:

```bash
docker compose ps
docker compose logs -f data-setup
docker compose logs -f backend frontend
docker compose down
```

For development mode, use the same commands with both files, for example:

```bash
docker compose -f compose.yaml -f compose.dev.yaml logs -f backend frontend
docker compose -f compose.yaml -f compose.dev.yaml down
```

## Local Python development and PyCharm

Requires **Python 3.14** and **uv**. From the project root:

```bash
uv sync
```

This command creates `.venv` and installs dependencies from `uv.lock`, including
development tools. Current dependencies include **FastAPI**, **Uvicorn** with
standard extras for development, the data processing libraries, **Ruff**, and
**pytest**. Agent libraries will be added during implementation.

To install the same pinned dataset without Docker, run from the project root:

```bash
uv run python -m backend.data.download_release
```

The downloader respects `DATA_DIR` and also accepts `--data-dir`, `--manifest`,
and `--force`. A public GitHub release is used, so no GitHub CLI or token is needed.

In PyCharm, select the existing interpreter at `.venv/bin/python`:
**Settings → Python Interpreter → Add Interpreter → Add Local Interpreter**.

To start the API from a terminal:

```bash
uv run uvicorn backend.api.main:app --reload --host 127.0.0.1 --port 8000
```

To debug in PyCharm, create a Python run configuration using the `uvicorn` module,
the arguments `backend.api.main:app --host 127.0.0.1 --port 8000`, and the repository
root as the working directory. The `--reload` flag is not needed for debugging.
Before starting the local API, stop the containerized backend if it occupies
the same port. For future local data processing, set `DATA_DIR=./data`
and `ARTIFACTS_DIR=./artifacts`.

The containerized frontend is configured to reach the containerized backend.
When running the backend separately in PyCharm, access it directly through
`/health` and `/docs`.

Check the environment and code style:

```bash
uv run python --version
uv run ruff check .
uv run ruff format --check .
```

Run the dataset downloader tests with `uv run pytest`. They use small ZIP fixtures
and a local HTTP server; they do not download the real dataset.

Use English for all project documentation, comments, docstrings, and user-facing text.

## Hackathon evaluation criteria

| Criterion | Weight | How the project should address it |
| --- | --- | --- |
| Root cause accuracy | 35% | Reconstruct the causal chain from measurements and operating history |
| Overcoming cognitive bias | 25% | Test alternatives and refute the obvious hypothesis with evidence |
| Explainability | 20% | Provide a step-by-step evidence chain, timestamps, and charts |
| Technical implementation | 20% | Deliver a working prototype with separate analytics and LLM investigation layers |
