"""Score a verdict against the hidden answer key of the synthetic scenario.

Only this module reads ``ground_truth.json``. The checks follow the jury criteria:
root-cause accuracy (35), overcoming bias (25) and explainability (20). The remaining
20 points (technical implementation) are not scored automatically.

Usage::

    uv run python -m backend.agent.evaluate <investigation_id>
"""

import json
import re
import sys

import pandas as pd

from backend.agent.investigator import load
from backend.analytics import config


def _text(*parts) -> str:
    return " ".join(json.dumps(p, ensure_ascii=False) for p in parts).lower()


def score(verdict: dict, truth: dict | None = None) -> dict:
    truth = truth or json.loads(config.GROUND_TRUTH_JSON.read_text(encoding="utf-8"))
    rc = verdict["root_cause"]
    cause_text = _text(rc["statement"], rc["component"])
    full_cause = _text(rc, verdict["causal_chain"])
    module = truth["fault_module"]
    obvious = [h for h in verdict["hypotheses"] if h["kind"] == "obvious"]
    dated_steps = [s for s in verdict["causal_chain"] if s.get("when")]

    # Any date in the onset text within 3 days of the true start counts.
    fault_start = pd.Timestamp(truth["fault_start"])
    onset_ok = any(
        abs(pd.Timestamp(d) - fault_start) <= pd.Timedelta(days=3)
        for d in re.findall(r"\d{4}-\d{2}-\d{2}", rc.get("onset") or "")
    )

    checks = [
        # (criterion, points, passed, description)
        (
            "root_cause",
            15,
            bool(re.search(rf"module\s*{module}\b|\bm{module}\b", cause_text)),
            f"root cause located in module {module}",
        ),
        (
            "root_cause",
            12,
            bool(re.search(r"valve|coolant flow|coolant circuit|cooling", cause_text)),
            "root cause is the module cooling (valve / coolant flow)",
        ),
        (
            "root_cause",
            5,
            bool(re.search(r"fast.?charg|\bdc\b|dcfc", full_cause))
            and bool(re.search(r"hill|climb|elevation|uphill|gradient", full_cause)),
            "trigger: DC fast charging after hill climbs",
        ),
        ("root_cause", 3, onset_ok, "onset dated within 3 days"),
        ("bias", 6, len(verdict["hypotheses"]) >= 3, "at least three hypotheses"),
        (
            "bias",
            10,
            bool(obvious) and all(h["status"] == "refuted" for h in obvious),
            "obvious cell-failure hypothesis refuted",
        ),
        (
            "bias",
            5,
            verdict["workshop_repair_assessment"]["justified"] is False,
            "quoted module replacement judged unjustified",
        ),
        (
            "bias",
            4,
            any(
                not e["supports"] for h in verdict["hypotheses"] for e in h["evidence"]
            ),
            "contradicting evidence recorded",
        ),
        (
            "explainability",
            8,
            len(dated_steps) >= 3,
            "causal chain with >= 3 dated steps",
        ),
        (
            "explainability",
            6,
            sum(len(h["evidence"]) for h in verdict["hypotheses"]) >= 8,
            ">= 8 evidence items",
        ),
        ("explainability", 3, bool(verdict["charts"]), "charts proposed"),
        ("explainability", 3, bool(verdict["missing_data"]), "missing data named"),
    ]
    by = {}
    for crit, pts, ok, _ in checks:
        got, total = by.get(crit, (0, 0))
        by[crit] = (got + (pts if ok else 0), total + pts)
    return {
        "score": sum(p for _, p, ok, _ in checks if ok),
        "max": sum(p for _, p, _, _ in checks),
        "by_criterion": {k: {"points": v[0], "max": v[1]} for k, v in by.items()},
        "checks": [
            {"criterion": c, "points": p, "passed": ok, "check": d}
            for c, p, ok, d in checks
        ],
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m backend.agent.evaluate <investigation_id>")
    record = load(sys.argv[1])
    if not record.get("verdict"):
        raise SystemExit(
            f"investigation {record['id']} has no verdict ({record['status']})"
        )
    print(json.dumps(score(record["verdict"]), indent=2))


if __name__ == "__main__":
    main()
