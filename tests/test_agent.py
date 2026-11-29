"""Tests for the investigation loop with a scripted fake OpenAI-compatible client (no API calls)."""

import copy
import json
from types import SimpleNamespace as NS

import pytest

from backend.agent import investigator
from backend.agent.evaluate import score
from backend.agent.prompts import VERDICT_TOOL, validate_verdict
from backend.analytics import config


def _hyp(hid, kind, status, supports=True):
    return {
        "id": hid,
        "kind": kind,
        "statement": f"{kind} hypothesis",
        "expected_if_true": ["something measurable"],
        "evidence": [
            {
                "tool": "check_cell_health",
                "finding": "R25 +1.1% vs peers",
                "when": "E115",
                "supports": supports,
            },
            {
                "tool": "compare_with_history",
                "finding": "pickup 0.77 -> 1.00",
                "when": "E088",
                "supports": True,
            },
            {
                "tool": "correlate_external_factors",
                "finding": "+9.1 K after split",
                "when": "2020-07-01",
                "supports": True,
            },
        ],
        "status": status,
        "reasoning": "because",
        "confidence_estimate": {
            "refuted": 0.05,
            "supported": 0.85,
            "contributing": 0.75,
        }.get(status),
        "confidence_reason": "Scripted assessment based on the supporting and contradicting test evidence.",
    }


GOOD_VERDICT = {
    "case_summary": "range drop, turtle mode, DTC on m3c14",
    "hypotheses": [
        _hyp("H1", "obvious", "refuted", supports=False),
        _hyp("H2", "systemic", "supported"),
        _hyp("H3", "external", "contributing"),
    ],
    "root_cause": {
        "statement": "Coolant valve of module 3 stuck nearly closed: no coolant flow",
        "component": "module 3 coolant valve",
        "onset": "2020-07-01",
        "trigger": "DC fast charging right after hill climbs",
        "confidence": "high",
    },
    "causal_chain": [
        {
            "step": 1,
            "description": "valve stuck",
            "when": "2020-07-01",
            "evidence": "pickup 1.0",
        },
        {
            "step": 2,
            "description": "overheating on DCFC",
            "when": "E088",
            "evidence": "47.5 C",
        },
        {
            "step": 3,
            "description": "balancing latched off",
            "when": "2020-07-01 14:10",
            "evidence": "MODULE_TEMP_HIGH",
        },
        {
            "step": 4,
            "description": "SOC offset of cell 14",
            "when": "2020-07-06",
            "evidence": "-50 mV",
        },
    ],
    "workshop_repair_assessment": {
        "quoted_repair": "replace module 3",
        "justified": False,
        "reason": "cell healthy",
    },
    "recommended_actions": ["replace valve", "full balancing charge"],
    "missing_data": ["per-module coolant flow"],
    "charts": [
        {
            "title": "Module temps on DCFC",
            "event_id": "E088",
            "signals": ["mod3_t2_c"],
            "why": "shows overheating",
        }
    ],
}


def _resp(tool_calls=None, content="", finish="tool_calls", reasoning=None):
    msg = NS(
        content=content, tool_calls=tool_calls or None, reasoning_content=reasoning
    )
    return NS(
        choices=[NS(message=msg, finish_reason=finish)],
        model="glm-5.3-flash",
        usage=NS(prompt_tokens=100, completion_tokens=50),
    )


def _call(cid, name, args):
    """Tool call in OpenAI format: arguments are a JSON string."""
    return NS(
        id=cid, type="function", function=NS(name=name, arguments=json.dumps(args))
    )


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(
            copy.deepcopy({k: v for k, v in kwargs.items() if k != "messages"})
            | {"messages": list(kwargs["messages"])}
        )
        resp = self.responses.pop(0)
        return _as_stream(resp) if kwargs.get("stream") else resp


def _as_stream(resp):
    """Split a scripted response into OpenAI-style stream chunks."""
    choice = resp.choices[0]
    msg = choice.message
    deltas = []
    if msg.reasoning_content:
        deltas.append(
            NS(content=None, reasoning_content=msg.reasoning_content, tool_calls=None)
        )
    if msg.content:
        deltas.append(NS(content=msg.content, reasoning_content=None, tool_calls=None))
    for i, c in enumerate(msg.tool_calls or []):
        half = len(c.function.arguments) // 2
        for part, first in (
            (c.function.arguments[:half], True),
            (c.function.arguments[half:], False),
        ):
            fn = NS(name=c.function.name if first else None, arguments=part)
            tc = NS(index=i, id=c.id if first else None, function=fn)
            deltas.append(NS(content=None, reasoning_content=None, tool_calls=[tc]))
    chunks = [
        NS(model=resp.model, usage=None, choices=[NS(delta=d, finish_reason=None)])
        for d in deltas
    ]
    chunks.append(
        NS(
            model=resp.model,
            usage=None,
            choices=[NS(delta=None, finish_reason=choice.finish_reason)],
        )
    )
    chunks.append(NS(model=resp.model, usage=resp.usage, choices=[]))
    return iter(chunks)


@pytest.fixture(autouse=True)
def tmp_investigations(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATIONS_DIR", tmp_path)
    if not config.CASE_JSON.exists() and not config.BMW_PARQUET.exists():
        pytest.skip("datasets missing")


def test_loop_runs_tools_rejects_incomplete_verdict_and_finishes():
    weak = {**GOOD_VERDICT, "hypotheses": GOOD_VERDICT["hypotheses"][:2]}
    client = FakeClient(
        [
            _resp(
                [
                    _call("t1", "get_trip_anomalies", {"top_n": 5}),
                    _call("t2", "check_cell_health", {"module": 3, "cell": 11}),
                ],
                reasoning="Start with the flagged cell and the event ranking.",
            ),
            _resp([_call("t3", "submit_verdict", weak)]),
            _resp([_call("t4", "submit_verdict", GOOD_VERDICT)]),
        ]
    )
    record = investigator.Investigation(client=client).run()

    assert record["status"] == "completed"
    assert record["tool_calls"] == 2
    assert record["verdict"] == GOOD_VERDICT
    assert any(e["type"] == "reasoning" for e in record["trace"])
    assert any(e["type"] == "verdict_rejected" for e in record["trace"])
    assert (config.INVESTIGATIONS_DIR / f"{record['id']}.json").exists()

    # The assistant turn with both calls is echoed, then one tool message per call.
    sent = client.calls[1]["messages"]
    assert [c["id"] for c in sent[-3]["tool_calls"]] == ["t1", "t2"]
    assert [m["role"] for m in sent[-2:]] == ["tool", "tool"]
    assert [m["tool_call_id"] for m in sent[-2:]] == ["t1", "t2"]
    # The rejected verdict is answered with an error message.
    third = client.calls[2]["messages"][-1]
    assert third["tool_call_id"] == "t3" and third["content"].startswith("Error")


def test_request_shape():
    client = FakeClient([_resp([_call("t1", "submit_verdict", GOOD_VERDICT)])])
    investigator.Investigation(client=client).run()
    req = client.calls[0]
    assert req["model"] == "glm-5.3-flash"
    assert req["tool_choice"] == "auto"
    assert req["messages"][0]["role"] == "system"
    assert all(t["type"] == "function" for t in req["tools"])
    assert req["extra_body"]["reasoning_effort"] in investigator.EFFORTS
    assert "thinking" not in req["extra_body"]  # fake client: not z.ai


def test_tool_schemas_have_no_nullable_type_arrays():
    def walk(node):
        assert not isinstance(node.get("type"), list)
        for child in node.get("properties", {}).values():
            walk(child)
        if "items" in node:
            walk(node["items"])

    for tool in investigator.TOOLS:
        walk(tool["function"]["parameters"])


def test_text_only_turn_gets_nudged():
    client = FakeClient(
        [
            _resp(content="I think it is the cooling.", finish="stop"),
            _resp([_call("t1", "submit_verdict", GOOD_VERDICT)]),
        ]
    )
    record = investigator.Investigation(client=client).run()
    assert record["status"] == "completed"
    assert client.calls[1]["messages"][-1]["role"] == "user"


def test_tool_error_and_bad_json_are_reported_to_model():
    bad_json = NS(
        id="t2",
        type="function",
        function=NS(name="compare_with_history", arguments="{oops"),
    )
    client = FakeClient(
        [
            _resp(
                [_call("t1", "check_cell_health", {"module": 9, "cell": 1}), bad_json]
            ),
            _resp([_call("t3", "submit_verdict", GOOD_VERDICT)]),
        ]
    )
    investigator.Investigation(client=client).run()
    results = client.calls[1]["messages"][-2:]
    assert all(m["content"].startswith("Error") for m in results)


def test_missing_api_key_is_explained(monkeypatch):
    for var in investigator.API_KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="OPENCODE_API_KEY"):
        investigator.make_client()


def test_validate_verdict_requires_three_kinds():
    assert validate_verdict(GOOD_VERDICT) == []
    only_cell = {**GOOD_VERDICT, "hypotheses": [GOOD_VERDICT["hypotheses"][0]]}
    assert validate_verdict(only_cell)


def test_verdict_schema_is_strict():
    def walk(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for child in node["properties"].values():
                walk(child)
        if node.get("type") == "array":
            walk(node["items"])

    walk(VERDICT_TOOL["input_schema"])


def test_evaluator_rewards_correct_and_penalises_workshop_verdict():
    good = score(GOOD_VERDICT)
    bad = copy.deepcopy(GOOD_VERDICT)
    bad["root_cause"] = {
        "statement": "Cell 14 degraded",
        "component": "cell 14",
        "onset": None,
        "trigger": None,
        "confidence": "high",
    }
    bad["hypotheses"][0]["status"] = "supported"
    bad["workshop_repair_assessment"]["justified"] = True
    assert good["score"] >= 0.9 * good["max"]
    assert score(bad)["score"] < 0.5 * good["max"]


def test_truncated_turn_is_dropped_and_retried():
    cut = _resp([_call("t1", "submit_verdict", {"case_summary": "x"})], finish="length")
    client = FakeClient([cut, _resp([_call("t2", "submit_verdict", GOOD_VERDICT)])])
    record = investigator.Investigation(client=client).run()
    assert record["status"] == "completed"
    retry = client.calls[1]["messages"]
    # The truncated assistant turn is not echoed back; a user nudge follows instead.
    assert retry[-1]["role"] == "user" and "cut off" in retry[-1]["content"]
    assert not any(m.get("tool_calls") for m in retry)


def test_repeated_truncation_stops():
    cut = _resp([_call("t1", "submit_verdict", {"case_summary": "x"})], finish="length")
    client = FakeClient([cut, cut, cut])
    record = investigator.Investigation(client=client).run()
    assert record["status"] == "truncated"


def test_validator_reports_missing_nested_fields():
    broken = copy.deepcopy(GOOD_VERDICT)
    broken["causal_chain"] = [{"step": 1, "evidence": "pickup 1.0"}]
    problems = validate_verdict(broken)
    assert "verdict.causal_chain[0].description is missing" in problems
    assert "verdict.causal_chain[0].when is missing" in problems


def test_onset_range_counts_if_any_date_is_close():
    v = copy.deepcopy(GOOD_VERDICT)
    v["root_cause"]["onset"] = "Between 2020-06-22 and 2020-07-01"
    assert next(c for c in score(v)["checks"] if "onset" in c["check"])["passed"]


@pytest.mark.parametrize("estimate", [0, 1, 0.8, None])
def test_hypothesis_confidence_accepts_bounds_and_unknown(estimate):
    verdict = copy.deepcopy(GOOD_VERDICT)
    verdict["hypotheses"][1]["confidence_estimate"] = estimate
    assert validate_verdict(verdict) == []


@pytest.mark.parametrize(
    "estimate", [-0.1, 1.01, 80, "0.8", True, float("nan"), float("inf")]
)
def test_hypothesis_confidence_rejects_invalid_estimates(estimate):
    verdict = copy.deepcopy(GOOD_VERDICT)
    verdict["hypotheses"][1]["confidence_estimate"] = estimate
    assert any(
        "confidence_estimate" in problem for problem in validate_verdict(verdict)
    )


def test_hypothesis_confidences_are_not_normalized_across_overlapping_causes():
    verdict = copy.deepcopy(GOOD_VERDICT)
    verdict["hypotheses"][1]["confidence_estimate"] = 0.9
    verdict["hypotheses"][2]["confidence_estimate"] = 0.8
    assert validate_verdict(verdict) == []


@pytest.mark.parametrize("reason", ["", "   ", None, 42])
def test_hypothesis_confidence_requires_an_explanation(reason):
    verdict = copy.deepcopy(GOOD_VERDICT)
    verdict["hypotheses"][1]["confidence_reason"] = reason
    assert any("confidence_reason" in problem for problem in validate_verdict(verdict))


def test_agent_rejects_invalid_confidence_and_preserves_valid_estimates():
    invalid = copy.deepcopy(GOOD_VERDICT)
    invalid["hypotheses"][1]["confidence_estimate"] = 85
    client = FakeClient(
        [
            _resp([_call("first", "submit_verdict", invalid)]),
            _resp([_call("retry", "submit_verdict", GOOD_VERDICT)]),
        ]
    )
    record = investigator.Investigation(client=client).run()
    assert record["status"] == "completed"
    assert record["verdict"]["hypotheses"][1]["confidence_estimate"] == 0.85
    assert any(event["type"] == "verdict_rejected" for event in record["trace"])
    saved = investigator.load(record["id"])
    assert saved["verdict"] == GOOD_VERDICT


def test_gateway_can_omit_an_unassessed_nullable_estimate():
    verdict = copy.deepcopy(GOOD_VERDICT)
    for hypothesis in verdict["hypotheses"]:
        hypothesis.pop("confidence_estimate")
        hypothesis["confidence_reason"] = "Not enough evidence to assess confidence."
    client = FakeClient([_resp([_call("submit", "submit_verdict", verdict)])])
    record = investigator.Investigation(client=client).run()
    assert record["status"] == "completed"
    assert all(
        hypothesis["confidence_estimate"] is None
        for hypothesis in record["verdict"]["hypotheses"]
    )
