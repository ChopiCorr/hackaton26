"""Background investigation runs: start in a thread, poll the live record.

A running investigation lives in memory; every turn and the final record are also
written to ``artifacts/investigations/<id>.json``, so finished runs survive restarts.
"""

import json
import logging
import threading

from backend.agent import investigator
from backend.analytics import config

MAX_CONCURRENT = 2
log = logging.getLogger(__name__)

_lock = threading.Lock()
_running: dict[str, investigator.Investigation] = {}


class Busy(RuntimeError):
    """Too many investigations are running."""


def start(effort: str) -> investigator.Investigation:
    """Create the LLM client now (fails fast on a missing key), then run in a thread."""
    with _lock:
        if len(_running) >= MAX_CONCURRENT:
            raise Busy(f"{MAX_CONCURRENT} investigations already running")
        inv = investigator.Investigation(effort=effort)
        _running[inv.id] = inv

    def work():
        try:
            inv.run()
        except BaseException:  # the error is also stored in the saved record
            log.exception("investigation %s failed", inv.id)
        finally:
            with _lock:
                _running.pop(inv.id, None)

    threading.Thread(target=work, name=f"investigation-{inv.id}", daemon=True).start()
    return inv


def live_record(inv: investigator.Investigation) -> dict:
    """Snapshot of a running investigation in the same shape as the saved file."""
    state = getattr(inv, "_state", None)
    if state is None:  # the thread has not reached run() yet
        return {
            "id": inv.id,
            "case_id": inv.case_id,
            "status": "starting",
            "model_requested": inv.model,
            "effort": inv.effort,
            "turns": 0,
            "tool_calls": 0,
            "verdict": None,
            "trace": [],
        }
    return inv._record(inv._case, inv._started)


def get(investigation_id: str) -> dict | None:
    with _lock:
        inv = _running.get(investigation_id)
    if inv is not None:
        return live_record(inv)
    path = config.INVESTIGATIONS_DIR / f"{investigation_id}.json"
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or "id" not in record
            or "status" not in record
            or not isinstance(record.get("trace", []), list)
        ):
            raise ValueError("missing report fields")
    except (OSError, ValueError) as error:
        return {
            "id": investigation_id,
            "status": "error: InvalidRecord",
            "error": f"Cannot read saved report: {error}",
            "trace": [],
        }
    if record["status"] in ("starting", "running"):
        record = {
            **record,
            "status": "interrupted",
            "error": "Backend restarted before this investigation finished.",
        }
    return record


def summary(record: dict) -> dict:
    v = record.get("verdict")
    v = v if isinstance(v, dict) else {}
    rc = v.get("root_cause")
    rc = rc if isinstance(rc, dict) else {}
    return {
        "id": record["id"],
        "case_id": record.get("case_id"),
        "status": record["status"],
        "model": record.get("model_requested"),
        "effort": record.get("effort"),
        "turns": record.get("turns"),
        "tool_calls": record.get("tool_calls"),
        "duration_s": record.get("duration_s"),
        "root_cause": rc.get("statement"),
        "confidence": rc.get("confidence"),
    }


def list_all() -> list[dict]:
    """Running investigations first, then saved ones, newest first."""
    with _lock:
        live = [live_record(inv) for inv in _running.values()]
    ids = {r["id"] for r in live}
    saved = []
    if config.INVESTIGATIONS_DIR.exists():
        for path in sorted(config.INVESTIGATIONS_DIR.glob("*.json"), reverse=True):
            if path.stem in ids or path.stat().st_size == 0:
                continue
            record = get(path.stem)
            if record is not None:
                saved.append(record)
    return [summary(r) for r in live + saved]


def running_count() -> int:
    with _lock:
        return len(_running)
