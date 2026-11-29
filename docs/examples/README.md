# BMS upload examples

## Complete integration demo

The compact fixture is **`upload-demo.bms.json.gz`**. The API accepts the compressed
file directly; do not wrap it in a multipart form.

The current frontend file picker accepts **plain `.json` only**. For a browser
upload, decompress this fixture or generate `artifacts/bms/upload-demo.bms.json`
with the command under "Regenerate the fixture" below, then select that file.

This is an explicitly **synthetic** fixture, generated from real BMW i3 drive
profiles using the project's current simulator. It is suitable for checking
upload, case activation, analytics, ML, chart data, and subsequent investigation.
It is not an independent real-vehicle diagnostic benchmark.

| Property | Value |
| --- | --- |
| Format | `ev-bms-log` 1.0 |
| Vehicle / case ID | `UPLOAD-DEMO-001` |
| Pack | 8 modules × 12 cells, 96s NMC, 60 Ah |
| Compressed size | 2,292,274 bytes, approximately 2.29 MB |
| Uncompressed JSON size | Approximately 12.57 MB |
| Events | 43 trips, 9 AC sessions, 4 DC fast-charge sessions |
| Healthy training history | 32 events before the reference cutoff |
| Samples | 14,890 |
| Channels | 146, including all 96 cell voltages and 16 module temperature sensors |

Complete events retain their original sampling intervals. The fixture includes
normal history, later symptoms, DTCs, and charging context. No hidden answer key
is included. The preliminary workshop diagnosis is a hypothesis to investigate.

### Check and upload without the frontend

Run from the repository root while the project is running:

```bash
curl --fail-with-body http://localhost:3000/api/bms/validate \
  -H "Content-Type: application/octet-stream" \
  --data-binary @docs/examples/upload-demo.bms.json.gz

curl --fail-with-body "http://localhost:3000/api/cases?activate=true" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @docs/examples/upload-demo.bms.json.gz
```

The first request returns `200` with `valid: true`. The second returns `201` and
activates `UPLOAD-DEMO-001`. Subsequent `/api/modules`, `/api/series/*`, tool calls,
and new investigations use the imported case. Activation returns `409` while an
investigation is running.

Start an LLM investigation from the UI or through `POST /api/investigations`
with `{"effort":"low"}`. A working provider key is needed for this step.
The fixture was checked against the upload, analytics, ML, and chart endpoints
using an isolated FastAPI TestClient; no live LLM request was made for that check.

### Expected evidence

- The cell flagged by the BMS is module 3, cell 11.
- Module 3's heating relative to the other modules increases after the change.
- Its coolant pickup ratio approaches 1 despite a high cooling command.
- The flagged cell's resistance remains close to its peers, while its voltage
  offset changes. This gives the agent evidence to test cell degradation against
  a cooling-system explanation.
- Other modules can have warnings from noise; they are not additional injected
  faults.

These are expected diagnostic signatures, not a guaranteed LLM verdict. Cooling
hardware and cell-level channels are simulated; real ECU exports require their
own signal mapping and validation.

### Regenerate the fixture

Install the project dependencies and prepared datasets, then run:

```bash
uv run python -m backend.bms.demo
```

The generator builds the current reference scenario in a temporary directory,
selects complete events, validates the result, and writes the fixture. Existing
active-case artifacts are preserved. To generate an uncompressed JSON instead:

```bash
uv run python -m backend.bms.demo --out artifacts/bms/upload-demo.bms.json
```

## Minimal format example

`minimal.bms.json` illustrates the schema only. It has three samples and partial
channels, so it is not sufficient for a complete ML-assisted investigation.
