"""The "Dr. House" investigation loop on an OpenAI-compatible chat API (Z.ai GLM).

The default target is Z.ai's GLM API (``https://api.z.ai/api/paas/v4/``) with the
``glm-5.3-flash`` model, called through the official ``openai`` SDK. Any other
OpenAI-compatible endpoint works by changing ``LLM_BASE_URL`` and ``LLM_MODEL``.

The loop is written by hand so that every step is recorded in an investigation trace
for the UI and the jury: reasoning text, each tool call with its arguments, and each
tool result.
"""

import copy
import json
import os
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace

import openai

from backend.agent.prompts import (
    NUDGE_SUBMIT,
    NUDGE_TRUNCATED,
    SYSTEM_PROMPT,
    VERDICT_TOOL,
    case_message,
    validate_verdict,
)
from backend.analytics import config
from backend.analytics.tools import TOOL_SPECS, run_tool
from backend.storage import write_json

# OpenCode inference API (OpenAI-compatible); Z.ai direct: https://api.z.ai/api/paas/v4/
DEFAULT_BASE_URL = "https://opencode.ai/inference/openai/v1"
DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_EFFORT = "high"  # GLM-5.3 / 5.3-Flash accept low, high, max
EFFORTS = ("low", "high", "max")
# Long reasoning plus a full verdict can exceed 16k output tokens.
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "32000"))
API_KEY_VARS = ("OPENCODE_API_KEY", "ZAI_API_KEY", "LLM_API_KEY", "API_KEY")


def _flatten_nullable(schema: dict) -> dict:
    """Turn ``{"type": ["x", "null"]}`` into ``{"type": "x"}`` and make it optional.

    Z.ai documents tool parameters only as plain JSON Schema, so nullable type
    arrays are replaced by optional fields; a missing value means "not given".
    """
    node = copy.deepcopy(schema)
    if isinstance(node.get("type"), list):
        node["type"] = next(t for t in node["type"] if t != "null")
    if node.get("type") == "object" and "properties" in node:
        optional = {
            k for k, v in node["properties"].items() if isinstance(v.get("type"), list)
        }
        node["properties"] = {
            k: _flatten_nullable(v) for k, v in node["properties"].items()
        }
        node["required"] = [k for k in node.get("required", []) if k not in optional]
    if node.get("type") == "array" and "items" in node:
        node["items"] = _flatten_nullable(node["items"])
    return node


def _as_function(spec: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": _flatten_nullable(spec["input_schema"]),
        },
    }


TOOLS = [_as_function(s) for s in [*TOOL_SPECS, VERDICT_TOOL]]


def resolve_api_key() -> str | None:
    for var in API_KEY_VARS:
        if os.environ.get(var):
            return os.environ[var]
    return None


def make_client() -> openai.OpenAI:
    key = resolve_api_key()
    if not key:
        raise RuntimeError(
            "No LLM API key: set OPENCODE_API_KEY (or API_KEY / ZAI_API_KEY) in .env"
        )
    return openai.OpenAI(
        api_key=key,
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        # One model turn rarely needs more than a few minutes; fail instead of hanging.
        timeout=float(os.environ.get("LLM_TIMEOUT_S", "300")),
        max_retries=1,
    )


def load_case() -> dict:
    if not config.CASE_JSON.exists():
        from backend.analytics.scenario import build

        build()
    return json.loads(config.CASE_JSON.read_text(encoding="utf-8"))


def _parse_arguments(raw) -> dict:
    """Tool arguments arrive as a JSON string (OpenAI style) or an object."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError("tool arguments must be a JSON object")
    return value


class Investigation:
    def __init__(
        self,
        client=None,
        model: str | None = None,
        effort: str = DEFAULT_EFFORT,
        max_turns: int = 25,
        on_event: Callable[[dict], None] | None = None,
    ):
        self.client = client or make_client()
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.effort = effort
        self.max_turns = max_turns
        self.on_event = on_event or (lambda _e: None)
        self.id = (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        )
        self.trace: list[dict] = []
        self.usage = {"input": 0, "output": 0}
        self.models_used: set[str] = set()
        from backend.analytics.cases import active_id

        self.case_id = active_id()

    def _emit(self, event: dict) -> None:
        event = {"t": datetime.now(UTC).isoformat(timespec="seconds"), **event}
        self.trace.append(event)
        self.on_event(event)

    def _request(self, messages: list):
        """Stream one model turn and rebuild it as a non-streaming response object.

        Streaming keeps the connection alive on long turns and lets the CLI show
        progress (reasoning and output characters) while the model works.
        """
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=MAX_TOKENS,
            extra_body=self._extra_body(),
            stream=True,
            stream_options={"include_usage": True},
        )
        content, reasoning, calls = [], [], {}
        finish, usage, model = None, None, None
        last_report, t0 = 0.0, time.monotonic()
        for chunk in stream:
            model = chunk.model or model
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for ch in chunk.choices or []:
                if ch.finish_reason:
                    finish = ch.finish_reason
                d = ch.delta
                if d is None:
                    continue
                if d.content:
                    content.append(d.content)
                extra = getattr(d, "model_extra", None) or {}
                r = getattr(d, "reasoning_content", None) or extra.get(
                    "reasoning_content"
                )
                if r:
                    reasoning.append(r)
                for tc in d.tool_calls or []:
                    slot = calls.setdefault(
                        tc.index, {"id": None, "name": "", "args": []}
                    )
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["args"].append(tc.function.arguments)
                if ch.finish_reason:
                    finish = ch.finish_reason
            now = time.monotonic()
            if now - last_report >= 10:
                last_report = now
                self.on_event(
                    {
                        "type": "progress",
                        "seconds": round(now - t0),
                        "reasoning_chars": sum(map(len, reasoning)),
                        "output_chars": sum(map(len, content))
                        + sum(len("".join(c["args"])) for c in calls.values()),
                    }
                )
        tool_calls = [
            SimpleNamespace(
                id=c["id"] or f"call_{i}",
                type="function",
                function=SimpleNamespace(name=c["name"], arguments="".join(c["args"])),
            )
            for i, c in sorted(calls.items())
        ]
        message = SimpleNamespace(
            content="".join(content),
            reasoning_content="".join(reasoning) or None,
            tool_calls=tool_calls or None,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)],
            usage=usage,
            model=model,
        )

    def _extra_body(self) -> dict:
        """Reasoning controls. ``reasoning_effort`` is honoured by Z.ai and the hackathon
        gateway (low effort cut a probe answer from 317 s to 1.6 s); ``thinking`` is
        Z.ai-only. Set LLM_SEND_EFFORT=0 for a gateway that rejects the field."""
        body = {}
        if os.environ.get("LLM_SEND_EFFORT", "1") != "0":
            body["reasoning_effort"] = self.effort
        base = str(getattr(self.client, "base_url", ""))
        if "z.ai" in base or "bigmodel" in base:
            body["thinking"] = {"type": "enabled"}
        return body

    def _account(self, response) -> None:
        u = getattr(response, "usage", None)
        if u is not None:
            self.usage["input"] += getattr(u, "prompt_tokens", 0) or 0
            self.usage["output"] += getattr(u, "completion_tokens", 0) or 0
        if getattr(response, "model", None):
            self.models_used.add(response.model)

    def _run_tool_call(self, call) -> tuple[dict, dict | None]:
        """Execute one tool call; return (tool message, verdict or None)."""
        name = call.function.name
        try:
            args = _parse_arguments(call.function.arguments)
        except (TypeError, ValueError) as e:  # JSONDecodeError is a ValueError
            self._emit(
                {"type": "tool_error", "tool": name, "error": f"bad arguments: {e}"}
            )
            return self._tool_msg(
                call.id, f"Error: arguments are not valid JSON ({e})"
            ), None

        if name == VERDICT_TOOL["name"]:
            # Nullable fields become optional in the gateway schema. Omission is unknown,
            # never a fabricated numerical confidence or a conversion from status.
            if isinstance(args.get("hypotheses"), list):
                for hypothesis in args["hypotheses"]:
                    if isinstance(hypothesis, dict):
                        hypothesis.setdefault("confidence_estimate", None)
            problems = validate_verdict(args)
            if problems:
                self._emit({"type": "verdict_rejected", "problems": problems})
                return self._tool_msg(
                    call.id, "Error: verdict incomplete: " + "; ".join(problems)
                ), None
            self._emit({"type": "verdict", "verdict": args})
            return self._tool_msg(call.id, "Verdict recorded."), args

        self._emit({"type": "tool_call", "tool": name, "input": args})
        try:
            digest = run_tool(name, args)
        except (ValueError, KeyError, TypeError) as e:
            self._emit({"type": "tool_error", "tool": name, "error": str(e)})
            return self._tool_msg(call.id, f"Error: {e}"), None
        text = json.dumps(digest, ensure_ascii=False)
        self._emit(
            {"type": "tool_result", "tool": name, "chars": len(text), "result": digest}
        )
        return self._tool_msg(call.id, text), None

    @staticmethod
    def _tool_msg(call_id: str, content: str) -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    @staticmethod
    def _assistant_msg(msg) -> dict:
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.function.name,
                        "arguments": c.function.arguments
                        if isinstance(c.function.arguments, str)
                        else json.dumps(c.function.arguments, ensure_ascii=False),
                    },
                }
                for c in msg.tool_calls
            ]
        return out

    def run(self, case: dict | None = None) -> dict:
        started = time.monotonic()
        self._case, self._started = case or {}, started
        self._state = {"verdict": None, "status": "running", "turn": 0, "error": None}
        try:
            case = case or load_case()
            self._case = case
            messages: list = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": case_message(case)},
            ]
            self._emit({"type": "start", "model": self.model, "effort": self.effort})
            self._loop(messages)
        except BaseException as e:  # keep a partial report on Ctrl+C or API errors
            self._state["status"] = (
                "interrupted"
                if isinstance(e, KeyboardInterrupt)
                else f"error: {type(e).__name__}"
            )
            self._state["error"] = str(e)[:500] or type(e).__name__
            self._emit({"type": "aborted", "status": self._state["status"]})
            save(self._record(self._case, started))
            raise
        return save(self._record(case, started))

    def _record(self, case: dict, started: float) -> dict:
        return {
            "id": self.id,
            "status": self._state["status"],
            "case_id": self.case_id,
            "model_requested": self.model,
            "models_used": sorted(self.models_used),
            "effort": self.effort,
            "turns": self._state["turn"],
            "tool_calls": sum(1 for e in self.trace if e["type"] == "tool_call"),
            "duration_s": round(time.monotonic() - started, 1),
            "usage_tokens": self.usage,
            "case": case,
            "verdict": self._state["verdict"],
            "error": self._state.get("error"),
            "trace": list(self.trace),
        }

    def _loop(self, messages: list) -> None:
        verdict, status, nudges, truncations = None, "max_turns", 0, 0
        for turn in range(1, self.max_turns + 1):
            self._state["turn"] = turn
            if turn > 1:
                save(self._record(self._case, self._started))  # keep progress on disk
            self.on_event({"type": "waiting", "turn": turn})
            t0 = time.monotonic()
            response = self._request(messages)
            self._account(response)
            self.on_event(
                {
                    "type": "answered",
                    "turn": turn,
                    "seconds": round(time.monotonic() - t0),
                    "tokens_in": getattr(response.usage, "prompt_tokens", None),
                    "tokens_out": getattr(response.usage, "completion_tokens", None),
                    "finish": response.choices[0].finish_reason,
                }
            )
            choice = response.choices[0]
            msg = choice.message
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning:
                self._emit({"type": "reasoning", "turn": turn, "text": reasoning})
            if msg.content and msg.content.strip():
                self._emit({"type": "text", "turn": turn, "text": msg.content})
            messages.append(self._assistant_msg(msg))

            if choice.finish_reason == "sensitive":
                status = "refused"
                self._emit({"type": "refusal", "details": "provider content filter"})
                break

            calls = msg.tool_calls or []
            if choice.finish_reason == "length":
                # Truncated turn: its tool-call JSON may be incomplete, and some servers
                # stall on invalid JSON in history. Drop the turn and ask for a shorter one.
                messages.pop()
                truncations += 1
                self._emit({"type": "truncated", "turn": turn})
                if truncations > 2:
                    status = "truncated"
                    break
                messages.append({"role": "user", "content": NUDGE_TRUNCATED})
                continue
            if not calls:
                if nudges < 2:
                    nudges += 1
                    messages.append({"role": "user", "content": NUDGE_SUBMIT})
                    continue
                status = "no_verdict"
                break

            for call in calls:
                tool_msg, v = self._run_tool_call(call)
                messages.append(tool_msg)
                verdict = verdict or v
            if verdict:
                status = "completed"
                break

        self._state.update(verdict=verdict, status=status)


def save(record: dict) -> dict:
    config.INVESTIGATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.INVESTIGATIONS_DIR / f"{record['id']}.json"
    write_json(path, record, indent=2, ensure_ascii=False, default=str)
    return record


def load(investigation_id: str) -> dict:
    path = config.INVESTIGATIONS_DIR / f"{investigation_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
