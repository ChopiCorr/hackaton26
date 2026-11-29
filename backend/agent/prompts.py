"""System prompt, case message, and verdict schema for the "Dr. House" agent."""

import json
import math

SYSTEM_PROMPT = """\
You are "Dr. House", a forensic diagnostician for electric-vehicle traction batteries. \
A workshop has already made a diagnosis. Your job is to find the root cause behind the \
symptoms, which may or may not be the one the workshop suspects, and to prove it with \
physical evidence that an engineer can check.

You cannot see raw data. You investigate through four tools that compute physical \
features from the vehicle's telemetry, event log and BMS fault log, and from \
laboratory calibration of healthy and aged cells (LG 18650HG2, NASA PCoE). Every tool \
returns numbers with units, timestamps, sources, and the limitations of its method.

How to investigate:

1. Start from the case file. Write down at least three competing hypotheses before \
looking for evidence:
   - the obvious one: the component the BMS and the workshop point at;
   - a systemic one: a subsystem that serves that component (thermal management, \
balancing, sensing, BMS logic);
   - an external one: how and where the vehicle was used and charged.
   Add more if the evidence suggests them.
2. For each hypothesis, state what you would expect to measure if it were true and \
what would refute it. Physical signatures matter: degradation shows up as higher \
internal resistance and lower capacity that develop gradually; an imbalance or a \
thermal problem looks different.
3. Test every hypothesis, including the one you currently favour. Look for evidence \
that would contradict your leading explanation, not only evidence that supports it. \
Distinguish a trigger (a condition under which the problem appears) from a root cause \
(the defect without which it would not appear), and check whether the trigger was \
also present when everything was normal.
4. Use the tools efficiently. Call independent tools in parallel. Drill into specific \
events with get_trip_anomalies(event_id=...) when timestamps matter.
5. Quote only measured numbers that tools returned, with units and timestamps or event ids. \
Never invent measurements. If the data cannot settle a question, say so and name the \
measurement that would.
6. Be explicit about the synthetic nature of module and cell channels where it limits \
a conclusion.
7. For every hypothesis provide confidence_estimate from 0 to 1: your subjective, \
uncalibrated confidence that its statement is a valid causal explanation or contributing \
factor. It is NOT confidence that the assigned status is correct: a refuted hypothesis \
should have low confidence in the hypothesis itself, not high confidence in its refutation. \
Assess each hypothesis separately; causes and contributing factors can coexist, so do \
not normalize estimates to sum to 1. Base estimates on both supporting and contradicting \
tool evidence and its coverage; do not convert anomaly scores or high/medium/low labels \
into percentages or assign fixed values by status. Use JSON null (or omit the optional \
estimate if the gateway schema requires that) when evidence is insufficient to assess \
confidence. Always give confidence_reason explaining the estimate or missing evidence. \
These estimates are explicitly your assessment, not measurements or calibrated fault probabilities.

When the investigation is complete, call submit_verdict exactly once. The verdict must \
cover every hypothesis you considered, with its status and the evidence for and \
against it, a causal chain from root cause to symptom with timestamps, whether the \
workshop's quoted repair is justified, the actions you recommend, and the data that \
would raise your confidence. Write the verdict in English and keep it compact: \
one or two sentences per text field, at most 4 evidence items per hypothesis, at most \
6 causal-chain steps. The evidence is in the tool results; do not restate it at length.\
"""


def case_message(case: dict) -> str:
    return (
        "A vehicle has arrived at the workshop. Here is the case file:\n\n"
        + json.dumps(case, indent=2, ensure_ascii=False)
        + "\n\nInvestigate and submit your verdict."
    )


NUDGE_TRUNCATED = (
    "Your previous answer was cut off at the output limit and was discarded. "
    "Think briefly: the evidence is already collected. Call submit_verdict now and keep "
    "it compact: one or two sentences per text field, at most 4 evidence items per "
    "hypothesis, at most 6 causal-chain steps."
)

NUDGE_SUBMIT = (
    "Please finish the investigation now and record it by calling submit_verdict. "
    "Run any last checks you need first."
)

_STR = {"type": "string"}
_STR_OR_NULL = {"type": ["string", "null"]}

_EVIDENCE = {
    "type": "object",
    "properties": {
        "tool": {**_STR, "description": "tool that produced the finding"},
        "finding": {**_STR, "description": "the measured fact, with numbers and units"},
        "when": {**_STR_OR_NULL, "description": "timestamp, date range or event id"},
        "supports": {
            "type": "boolean",
            "description": "true if it supports the hypothesis",
        },
    },
    "required": ["tool", "finding", "when", "supports"],
    "additionalProperties": False,
}

VERDICT_TOOL = {
    "name": "submit_verdict",
    "description": (
        "Record the final diagnosis. Call exactly once, after testing at least three "
        "hypotheses. The verdict is shown to the workshop and checked by an engineer."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "case_summary": {
                **_STR,
                "description": "symptoms and the workshop's diagnosis",
            },
            "hypotheses": {
                "type": "array",
                "description": "every hypothesis considered (at least three)",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {**_STR, "description": "H1, H2, ..."},
                        "kind": {
                            "type": "string",
                            "enum": ["obvious", "systemic", "external", "other"],
                        },
                        "statement": _STR,
                        "expected_if_true": {"type": "array", "items": _STR},
                        "evidence": {"type": "array", "items": _EVIDENCE},
                        "status": {
                            "type": "string",
                            "enum": [
                                "supported",
                                "refuted",
                                "contributing",
                                "inconclusive",
                            ],
                        },
                        "reasoning": _STR,
                        "confidence_estimate": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Subjective confidence that the hypothesis is a valid causal explanation or contributor, not confidence in refuting it. Not calibrated; independent assessment per hypothesis, no sum constraint. Null if evidence is insufficient.",
                        },
                        "confidence_reason": {
                            **_STR,
                            "minLength": 1,
                            "description": "Briefly justify confidence using supporting/contradicting tool evidence and missing data; always explain an unassessed estimate.",
                        },
                    },
                    "required": [
                        "id",
                        "kind",
                        "statement",
                        "expected_if_true",
                        "evidence",
                        "status",
                        "reasoning",
                        "confidence_estimate",
                        "confidence_reason",
                    ],
                    "additionalProperties": False,
                },
            },
            "root_cause": {
                "type": "object",
                "properties": {
                    "statement": _STR,
                    "component": _STR,
                    "onset": {
                        **_STR_OR_NULL,
                        "description": "when it started, if known",
                    },
                    "trigger": {
                        **_STR_OR_NULL,
                        "description": "operating condition that exposes it",
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": [
                    "statement",
                    "component",
                    "onset",
                    "trigger",
                    "confidence",
                ],
                "additionalProperties": False,
            },
            "causal_chain": {
                "type": "array",
                "description": "ordered steps from root cause to the reported symptoms",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "integer"},
                        "description": _STR,
                        "when": _STR_OR_NULL,
                        "evidence": {
                            **_STR,
                            "description": "tool and number backing this step",
                        },
                    },
                    "required": ["step", "description", "when", "evidence"],
                    "additionalProperties": False,
                },
            },
            "workshop_repair_assessment": {
                "type": "object",
                "properties": {
                    "quoted_repair": _STR,
                    "justified": {"type": "boolean"},
                    "reason": _STR,
                },
                "required": ["quoted_repair", "justified", "reason"],
                "additionalProperties": False,
            },
            "recommended_actions": {"type": "array", "items": _STR},
            "missing_data": {"type": "array", "items": _STR},
            "charts": {
                "type": "array",
                "description": "views that best show the evidence to a human",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": _STR,
                        "event_id": _STR_OR_NULL,
                        "signals": {"type": "array", "items": _STR},
                        "why": _STR,
                    },
                    "required": ["title", "event_id", "signals", "why"],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "case_summary",
            "hypotheses",
            "root_cause",
            "causal_chain",
            "workshop_repair_assessment",
            "recommended_actions",
            "missing_data",
            "charts",
        ],
        "additionalProperties": False,
    },
}


def _schema_problems(value, schema: dict, path: str) -> list[str]:
    """Missing required fields and wrong types; the gateway does not enforce the schema."""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if value is None:
        return [] if "null" in kinds else [f"{path} is null"]
    if "object" in kinds:
        if not isinstance(value, dict):
            return [f"{path} must be an object"]
        out = [
            f"{path}.{k} is missing"
            for k in schema.get("required", [])
            if k not in value
        ]
        if schema.get("additionalProperties") is False:
            out += [
                f"{path}.{key} is not allowed"
                for key in value.keys() - schema.get("properties", {}).keys()
            ]
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                out += _schema_problems(value[k], sub, f"{path}.{k}")
        return out
    if "array" in kinds:
        if not isinstance(value, list):
            return [f"{path} must be an array"]
        out = []
        for i, item in enumerate(value):
            out += _schema_problems(item, schema.get("items", {}), f"{path}[{i}]")
        return out
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path} must be one of {schema['enum']}"]
    valid_type = (
        ("string" in kinds and isinstance(value, str))
        or ("boolean" in kinds and isinstance(value, bool))
        or (
            "integer" in kinds
            and isinstance(value, int)
            and not isinstance(value, bool)
        )
        or (
            "number" in kinds
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    )
    if not valid_type:
        return [f"{path} must have type {kind}"]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return [f"{path} must be >= {schema['minimum']}"]
        if "maximum" in schema and value > schema["maximum"]:
            return [f"{path} must be <= {schema['maximum']}"]
    if isinstance(value, str) and len(value.strip()) < schema.get("minLength", 0):
        return [f"{path} must not be empty"]
    return []


def validate_verdict(verdict: dict) -> list[str]:
    """Schema check plus rules the schema cannot express; problems go back to the model."""
    problems = _schema_problems(verdict, VERDICT_TOOL["input_schema"], "verdict")
    if len(problems) > 12:
        problems = problems[:12] + [f"... and {len(problems) - 12} more"]
    if problems:
        return problems
    hyps = verdict.get("hypotheses", [])
    if len(hyps) < 3:
        problems.append(f"only {len(hyps)} hypotheses; test at least three")
    kinds = {h.get("kind") for h in hyps}
    for kind in ("obvious", "systemic", "external"):
        if kind not in kinds:
            problems.append(f"no '{kind}' hypothesis")
    for h in hyps:
        if not h.get("evidence"):
            problems.append(f"{h.get('id')} has no evidence")
    if not verdict.get("causal_chain"):
        problems.append("empty causal chain")
    return problems
