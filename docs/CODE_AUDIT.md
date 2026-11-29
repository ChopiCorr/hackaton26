# Code audit — 2026-11-29

Reviewed revision: `8e69cdb` (`main`). This report records findings; application
source code was not changed during the audit.

## Scope and verification

Reviewed the BMS schema/importer, HTTP API, upload/chart pipeline, case management,
analytics tools, cell calibration, synthetic simulator, ML training/scoring,
LLM orchestration/evaluation, React UI, dataset preparation/downloader, tests,
Dockerfiles, Compose files, and project documentation.

Verification performed:

- `uv sync --locked`: successful.
- `uv run pytest -q`: **82 passed**, with the prepared datasets available.
- `uv run ruff check .`: **failed**, `I001` at `backend/api/main.py:130`.
- `uv run ruff format --check .`: **failed**, three files need formatting.
- Both Compose configurations pass `docker compose ... config --quiet`.
- `docker compose --progress plain build frontend`: successful production React/Caddy
  build. This did not replace the user's running frontend container.
- 26 targeted probes exercised invalid uploads, case isolation, verdict validation,
  numerical behavior, persistence, and a separate healthy ML holdout. All writes
  were isolated under temporary directories in `/tmp/opencode`.
- A separate no-dataset run produced **82 skipped**, not a meaningful test pass.
- No live LLM requests were made. Agent reproductions used the scripted fake client.

The current happy path and existing tests work. They do not establish correctness
for arbitrary uploaded vehicle logs or for alternative physical root causes.

Priority meanings: **P1** = fix before relying on uploaded cases or diagnostic
conclusions; **P2** = important correctness/reliability work; **P3** = maintenance.

## P1 findings

### A01. Capacity-loss calculation has the wrong sign and mapping

Locations: `backend/analytics/module_check.py:108-120,283-285`;
`backend/analytics/tools.py:503-509`.

The code computes `-slope * CELL_CAPACITY_AH * 100` but treats negative values as
capacity loss. For a weaker cell, its SOC offset falls with discharged Ah, so this
formula produces a positive number. It also represents a reciprocal-capacity
difference rather than the declared percentage capacity deviation.

Reproduction: a noiseless linear-OCV fixture had 60 Ah reference cells and one
54 Ah cell, with identical resistance and temperature. The implementation returned
**+11.111%** and classified the capacity finding as **OK**, although the cell had
lost 10% of capacity. With 10-second samples it returned +22.222% (see A08).

There is a further coverage problem: `module_check._cell_stats()` accumulates
capacity estimates only when `e.end < ref_end` (line 109). Its capacity finding
therefore does not use new capacity loss occurring in the recent window.

Suggested fix: derive the conversion from `d(SOC offset)/d(Ah)` consistently. Under
the simple reference model, `C_target = 1 / (1/C_reference - slope)`, then report
`100 * (C_target/C_reference - 1)`. Validate this with known weaker and stronger
cells at multiple sampling intervals, rather than only reversing a sign.

### A02. Uploaded vehicle IDs can escape the cases folder or overwrite the demo

Locations: `backend/bms/parser.py:218-220,223-252`;
`backend/analytics/cases.py:32-37`; `backend/api/main.py:186-222`.

The ID sanitizer permits `..`; the case-ID regex does too. The reserved ID
`scenario` resolves to the generated demo directory. This affects `POST /cases`
without file-scoped IDs; the newer `/logs` path uses a hash, but the original
endpoint remains exposed.

Reproductions, using isolated directories:

- `vehicle.id = ".."`: HTTP **201**, files were written in the parent of `cases/`.
- `vehicle.id = "scenario"`: HTTP **201**, the demo was overwritten and its
  `ground_truth.json` was deleted by the import cleanup.

Suggested fix: reject dot/reserved identifiers, resolve paths and enforce containment,
or generate opaque case IDs independently of uploaded vehicle identifiers. Keep
the generated scenario outside the import namespace.

### A03. A completed diagnosis does not require any actual investigation

Location: `backend/agent/investigator.py:264-272,405-411`.

`submit_verdict` checks output structure but does not check executed tools or the
provenance of its evidence. The model can invent tool names and measured values.
The prompt asks for hypotheses before investigation, but no structured state or
event enforces that sequence.

Reproduction: a scripted first response containing only a structurally valid
`submit_verdict` resulted in **`status = completed`, `tool_calls = 0`**.

This directly weakens the challenge's evidence-based root-cause and bias criteria.

Suggested fix: register actual evidence with stable IDs, require verdict references
to resolve to that registry, and reject unsupported final claims. Record initial
hypotheses and their tests explicitly. Do not require that the obvious hypothesis
always be refuted: real uploaded cases may support it.

### A04. The verdict validator does not enforce primitive types or extra-field rules

Location: `backend/agent/prompts.py:226-275`.

`_schema_problems()` checks object/array shape and enums, but does not enforce
string, integer, or boolean types, or `additionalProperties: false`.

Reproduction: a verdict with an integer summary, `step = "one"`,
`supports = "false"`, `justified = "false"`, and an unknown top-level field returned
an empty problem list. The UI treats non-empty strings as true, so `"false"` would
invert the displayed evidence/repair meaning. Object-valued strings can also break
React rendering.

Suggested fix: use strict Pydantic models or a complete JSON Schema validator;
validate tool arguments as well as the final verdict.

### A05. Format-valid and `ready` do not mean the case can be analyzed

Locations: `backend/api/main.py:65-90,175-183`;
`backend/bms/parser.py:122-125`; `backend/analytics/cases.py:49-50`;
`backend/analytics/tools.py:71-78`.

Validation checks the schema/topology, while installation requires only four pack
channels. Analytics expect all cell voltages, module temperatures and additional
signals. `ready` checks only two files, not their contents or available analyses.

Reproductions:

- The bundled partial example: validation **200**, import **201**, `ready: true`,
  then `/modules` **500** and `/series/cell` **404** for missing columns.
- A file with zero channels still passes `/bms/validate`.
- An installed file without cell channels reaches LLM client creation when starting
  an investigation; no analysis-readiness guard blocks it.

Suggested fix: add per-analysis capabilities and data-quality checks. Missing channels,
too few transitions, or insufficient history should return explicit unavailability,
not a successful readiness flag followed by a server error. The UI's cell-count
check alone is insufficient.

### A06. Failed reimports can corrupt an existing case

Location: `backend/bms/parser.py:223-252`.

Telemetry, events and DTC files are overwritten before `case_file()` and metadata
generation finish. There is no staging transaction or rollback.

Reproduction: import a complete case, then reimport its vehicle ID with an all-null
`bms_range` and a changed current sample. The second request returned **500**,
but the stored current was already changed to **-999 A** and the case still reported
`ready: true` using its old `case.json`.

Suggested fix: validate and generate every output in a staging directory, then
publish a complete version atomically. Do not remove old calibration/models until
the new version is ready.

### A07. Global case switching can populate the new case's cache with old data

Locations: `backend/analytics/cases.py:21-29,81-88`;
`backend/analytics/tools.py:65-85`;
`backend/analytics/ml_baseline.py:254-281`.

Paths and zero-argument caches are process-global. The activation lock protects
only the switch, not in-flight analytical requests. Clearing an LRU cache does not
cancel a computation already running in another thread. Investigation guards do
not cover background chart/ML requests in FastAPI's thread pool.

Reproduction: pause loading case A after reading its telemetry, activate B and clear
caches, then finish A's load. With **B active**, the next `load_scenario()` returned
the **same cached A object**. Model saves can similarly use paths changed mid-job.

Suggested fix: pass an immutable case context/version into tools, key caches by it,
and bind every run to that context. A short-term lock must cover complete reads and
computations, not only the setter. Per-process active state also precludes safe
multi-worker deployment as currently implemented.

### A08. Physics calculations assume five-second samples despite variable timestamps

Locations: `backend/analytics/tools.py:503` and the current/time integrations in
`correlate_external_factors()` and `_session_cooling()`;
`backend/analytics/module_check.py:108`.

Ah and some durations are calculated with fixed 5/60-second factors instead of the
uploaded time axis. The schema explicitly allows varying sampling intervals.

Reproduction: equivalent synthetic tests with the same 54/60 Ah physical capacity
ratio returned capacity deviations of **+11.111% at 5 s** and **+22.222% at 10 s**.
This is independent of A01's sign problem.

Suggested fix: integrate using validated per-event timestamps, including explicit
gap handling and a defined treatment of the last sample. Use time-weighted RMS
where intervals vary, and reject unsupported gaps for step-resistance estimation.

### A09. Timestamp validity and timezone consistency are not enforced

Locations: `backend/bms/schema.py:105-115,175-196,213-244`;
`backend/bms/parser.py:80-134`; `backend/analytics/ml_baseline.py:94-96,146-149,191`.

Aligned array lengths do not establish chronological order. The schema does not
require increasing per-event timestamps, unique event IDs, sensible event ranges,
or samples within their declared event. The parser preserves input row order.
Timezone-aware values are accepted, but the baseline cutoff is timezone-naive.

Reproductions:

- Reverse timestamps and all aligned sample arrays: the file is accepted and
  produces **448 feature rows with negative I²t**, which is physically impossible.
- Add valid UTC `Z` offsets consistently: import returns **201**, but ML raises
  `TypeError: Invalid comparison between dtype=datetime64[us, UTC] and Timestamp`.

Suggested fix: normalize timezone policy, validate/sort per-event samples with clear
duplicate/gap rules, and validate event ranges/references before installation.

### A10. One missing cell value contaminates an entire module's evidence

Locations: `backend/analytics/tools.py:75-76`;
`backend/analytics/ml_baseline.py:102`; `backend/analytics/module_check.py:47-55`.

`null` is documented as a dropped measurement, but module medians and cell-deviation
percentiles are not NaN-aware. Missing anomaly features are later filled with healthy
medians; missing numerical findings may also be graded `OK` rather than unknown.

Reproduction: one null cell voltage produces **12 missing module-relative deviations**
at that sample and a missing event-level worst-cell feature.

Suggested fix: use NaN-aware reductions with minimum coverage requirements and
explicit unknown/insufficient-data states. Do not silently substitute healthy
evidence for an unobservable signal.

### A11. Uploaded pack metadata and source provenance are not respected by analytics

Locations: `backend/bms/parser.py:64-77,240-247`;
`backend/analytics/config.py:53-60`;
`backend/analytics/cell_model.py:38-42`;
`backend/analytics/tools.py:35-50,102-108`.

Imports preserve metadata but calculations keep the global 60 Ah capacity, fixed
sensor locations and reference assumptions. Topology validation only checks counts.
Tool source paths always point at `artifacts/scenario`, and all inputs are described
as synthetic even when their source is a real vehicle.

Reproduction: a 120 Ah, air-cooled, `source.kind = vehicle` file passes topology
validation, while calculations retain **60 Ah** and tool metadata still declares
synthetic liquid-cooled scenario channels.

Suggested fix: derive physical parameters, sensor mapping, capabilities, calibration
and source metadata from the case context, or reject unsupported variants explicitly.
Preserve the current LG-to-BMW scaling as an assumption, not a verified measurement
of an uploaded vehicle's absolute resistance.

## P2 findings

### A12. Gzip support differs between upload paths and has incomplete error/size handling

Locations: `frontend/src/log.js:33-38`; `frontend/src/ImportLog.jsx:83-86`;
`backend/api/main.py:65-83,128-156`.

- The UI allows only `.json`; the provided complete `.json.gz` fixture is rejected.
- `/logs` decodes the body as UTF-8 JSON without decompression, while `/cases` and
  `/bms/validate` support gzip.
- Truncated gzip raises uncaught `EOFError` and returns **500** instead of 422.
- The size check follows `request.body()` and limits compressed bytes only. Decoded
  content is not bounded and can exceed the intended limit substantially.

Reproductions: the same gzip fixture validates with **200**, but `/logs` returns
**422**; truncated gzip returns **500**. With a test limit of **824 bytes**, a
compressed request expanding to **52,584 bytes** was accepted with **200**.

Suggested fix: share a bounded streaming body/decompression reader across routes,
handle truncation, and align file picker/extensions with the API contract.

### A13. The workspace stores raw values instead of the validated representation

Location: `backend/api/main.py:141-153`; `backend/api/logs.py:143-166`.

After Pydantic validation/coercion, `/logs` stores `raw`, not the normalized model
or analytical tables. Numbers represented as strings therefore differ between
the agent's analytical tables and the UI chart response.

Reproduction: a file with voltage values `"3.85"`, `"3.84"`, `"3.85"` uploads with
**201**; its chart response contains those same strings. React filters them out
with `Number.isFinite`, so validly accepted measurements are invisible.

Suggested fix: persist/use the validated normalized representation, or make the
input schema strictly reject scalar coercion consistently.

### A14. DTC counts, status and freeze-frame information are lost in conversion

Locations: `backend/bms/parser.py:143-160,178-202`;
`backend/api/logs.py:124-128`.

Without `occurrence_log`, the parser writes one occurrence regardless of
`occurrences`. It drops active/history status and freeze frames. The workspace counts
raw occurrences, whereas the agent counts stored rows, giving inconsistent evidence.

Reproduction: a historical DTC with **17 occurrences** becomes **one row** with no
status or freeze-frame columns. Historical codes may also become the flagged-cell
symptom without distinguishing them from current faults.

Suggested fix: preserve aggregate counts and diagnostic metadata. Do not invent
unknown occurrence times; expose counts and known temporal bounds separately.

### A15. Investigation files can be read partially, and interrupted runs remain running

Locations: `backend/agent/investigator.py:351-356,416-421`;
`backend/api/runs.py:64-72,92-106`;
`frontend/src/Investigations.jsx:126-142`.

Reports are overwritten non-atomically while clients poll. `get()` does not catch
JSON decode errors. After a process restart, saved `running` records are not
reconciled with the absent worker; the frontend keeps polling them. A single polling
error also stops the current polling loop instead of retrying.

Reproductions: a partially written report returns **500**; a saved `running` record
returns **running** with **zero active workers**.

Suggested fix: atomic report writes and consistent snapshots; mark abandoned jobs
interrupted during startup; add bounded polling retries and a total run deadline.
The current UI always requests `effort: max`; make the effort/budget deliberate for
the demo instead of silently selecting the slowest mode.

### A16. Scenario/model reuse lacks a versioned compatibility fingerprint

Locations: `backend/api/main.py:23-32,93-94`;
`backend/analytics/ml_baseline.py:250-265`.

Startup trusts two existing files. Model reuse checks telemetry mtime only, while
in-memory caches do not recheck even that until manually cleared. Changes to pack
layout, case dates, calibration, hyperparameters or code can reuse incompatible data.

Observed locally: `artifacts/scenario/case.json` still describes **6 × 16**, including
cell 14, while current code expects **8 × 12**. Startup accepts these artifacts when
the default case is selected; the fresh generated test fixture hides the mismatch.

Suggested fix: version scenario artifacts and key model/cache reuse by a fingerprint
of input data, topology/calibration, schema and model configuration. Validate all
required files before declaring readiness. Regenerate stale demo artifacts in an
isolated staging directory.

### A17. Evaluation rewards keywords and uses the currently active answer key

Location: `backend/agent/evaluate.py:26-98,115-123`.

The score rewards cooling-related words, a refuted obvious hypothesis, and an
unjustified repair irrespective of a general case's true cause. It does not verify
measurements, negation, source references, or the tool trace. Saved report `case_id`
is not used to choose the answer key.

Reproduction: changing the root-cause statement to **"Module 3 has no valve or
cooling fault"** still yielded **80/80** with the otherwise complete example verdict.

Suggested fix: evaluate structured, case-specific labels plus actual evidence
references. Select the matching answer key by case/version. Describe this as a local
heuristic score, not proof of diagnostic accuracy or an actual jury score.

### A18. ML and scenario evaluation do not establish general diagnostic accuracy

Locations: `backend/analytics/ml_baseline.py:188-221`;
`tests/test_ml.py:62-70`; `tests/conftest.py:14-29`;
`backend/analytics/scenario.py:407-423`.

This is a methodological limitation, not a reproduced model failure:

- Heating holdout evaluation properly separates whole events, which is good.
- Isolation Forest thresholds and the healthy false-alarm test use its training
  window, not an independent validation set; the claimed 1% threshold is an empirical
  training quantile, not a guaranteed future false-positive rate.
- Replayed routes can share source driving profiles; a route/source-trip holdout is
  needed to measure generalization beyond those profiles.
- Automated scenario coverage centers on a cooling fault in module 3. A real degraded
  cell, sensor fault, no-fault case and insufficient-data case are not established
  independent diagnostic benchmarks.

An additional chronological healthy check (24 training events, 8 held-out events)
had **1.04% training flags and 0% held-out flags**. This check did not reveal a new
false-alarm failure and must not be represented as one.

Suggested fix: add independent healthy/fault controls, physically grounded cell
degradation tests (A01), and event/route/time holdouts. Keep simulator validation
separate from real-vehicle validation. The README correctly discloses that the real
i3 is refrigerant-cooled while the valve-per-module liquid loop is a task assumption.

### A19. Missing NASA input crashes the raw-data rebuild

Location: `backend/data/parse_external.py:165-168,228-245`.

`_mat.mkdir(exist_ok=True)` does not create its missing parents, so a fresh raw-data
directory never reaches the advertised "no files, skipping" behavior. If every
cell fails parsing, concatenation of the empty result lists also needs handling.

Reproduction: `extract_nasa_mats()` with a missing NASA directory raises
**FileNotFoundError**. This does not affect the prepared GitHub Release path.

Suggested fix: explicitly handle absent inputs and zero successfully parsed cells;
validate CLI sampling-rate arguments before BMW resampling as well.

### A20. Missing datasets skip all tests, including independent unit tests

Location: `tests/conftest.py:18-29`.

The session-wide autouse reference-scenario fixture skips every test when BMW data
is absent, including the standard-library release downloader and schema tests.

Reproduction:

```bash
DATA_DIR=/tmp/opencode/no-audit-datasets uv run pytest -q
```

Result: **82 skipped**, exit success. A CI run can therefore appear successful
without executing any checks.

Suggested fix: apply the scenario fixture only to scenario-dependent tests and
fail explicitly when required integration-test data is absent. Keep small generated
unit fixtures independent of the 128 MB dataset.

## Additional maintenance observations

- Ruff reports an unsorted import block at `backend/api/main.py:130`.
- Formatting checks fail for `backend/api/logs.py`, `backend/api/main.py`, and
  `tests/test_log_import.py`.
- README still calls the digital twin six-module at line 107 despite the corrected
  eight-module implementation note. It also describes agent libraries as future
  work and the test command as downloader-only.
- The module map, temporal evidence links and chart suggestions are only partially
  represented in the current React workspace: it does not consume `/modules`, and
  causal-chain evidence and repair reasoning are not displayed in full.
- The default provider URL in `investigator.py` differs from `.env.example`; its
  module docstring names another default. Consolidate configuration to avoid a key
  being sent to the wrong intended gateway when `LLM_BASE_URL` is omitted.
- CLI `MAX_TOKENS` is read when `investigator.py` is imported, before CLI `.env`
  loading. Setting only `LLM_MAX_TOKENS` in a local `.env` therefore does not update
  that constant; Compose's `env_file` loads it earlier and behaves differently.
- No raw dataset files are directly fed to the LLM in the normal path, and the LLM
  weights are not trained on telemetry. Those core architectural requirements are
  preserved. Ground-truth separation is also present in the intended tool path.
- The release downloader's checksum/layout checks and fresh-case happy path worked;
  no additional critical downloader defect was established by this audit. Its
  file-size-only cache integrity check is documented as a deliberate tradeoff.

## Recommended fix order

1. Prevent path escape/reserved-case overwrite and publish imports atomically
   (A02, A06).
2. Correct capacity math and real-time integration; add known-capacity controls
   (A01, A08).
3. Validate analytical readiness, chronology, coverage and case-specific metadata
   (A05, A09-A11, A14).
4. Bind analytical work and caches to immutable case versions (A07, A16).
5. Enforce actual evidence-backed verdicts and strict output validation (A03-A04).
6. Unify workspace/BMS upload support and repair report persistence (A12-A15).
7. Strengthen independent evaluation and prevent vacuous test success (A17-A20).

Before judging real ECU data, rerun the integration path on independently diagnosed
real-vehicle cases. A passing synthetic demo is valuable integration evidence, but
not a calibrated statement of real diagnostic reliability.
