"""Run one investigation from the terminal and print its progress and verdict.

Usage (from the repository root)::

    uv run python -m backend.agent.cli
    uv run python -m backend.agent.cli --effort low --evaluate

The API key is read from ``.env`` (OPENCODE_API_KEY, API_KEY, ZAI_API_KEY or LLM_API_KEY).
"""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import openai

from backend.agent.evaluate import score
from backend.agent.investigator import (
    API_KEY_VARS,
    DEFAULT_BASE_URL,
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    EFFORTS,
    TOOLS,
    Investigation,
    make_client,
)
from backend.analytics import config


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from .env without overriding variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _print_event(e: dict) -> None:
    kind = e["type"]
    if kind == "waiting":
        print(f"[wait]  turn {e['turn']}: waiting for the model...", flush=True)
    elif kind == "answered":
        print(
            f"        model answered in {e['seconds']} s "
            f"(tokens in {e.get('tokens_in')}, out {e.get('tokens_out')}, "
            f"finish={e.get('finish')})",
            flush=True,
        )
    elif kind == "progress":
        print(
            f"        ... {e['seconds']} s: thinking {e['reasoning_chars']} chars, "
            f"writing {e['output_chars']} chars",
            flush=True,
        )
    elif kind == "truncated":
        print(
            "[cut]   answer hit the output limit; asking for a compact verdict",
            flush=True,
        )
    elif kind == "aborted":
        print(f"[stop]  {e['status']}; partial report saved", flush=True)
    elif kind == "start":
        print(f"[start] model={e['model']} effort={e['effort']}")
    elif kind == "reasoning":
        print("[think] " + textwrap.shorten(e["text"].replace("\n", " "), 220))
    elif kind == "text":
        print("[say]   " + textwrap.shorten(e["text"].replace("\n", " "), 220))
    elif kind == "tool_call":
        args = ", ".join(f"{k}={v}" for k, v in e["input"].items() if v is not None)
        print(f"[tool]  {e['tool']}({args})")
    elif kind == "tool_result":
        print(f"        -> {e['chars']} chars")
    elif kind == "tool_error":
        print(f"        -> error: {e['error']}")
    elif kind == "verdict_rejected":
        print("[check] verdict sent back: " + "; ".join(e["problems"]))
    elif kind == "refusal":
        print(f"[stop]  refusal: {e['details']}")


def _print_verdict(v: dict) -> None:
    rc = v["root_cause"]
    print("\n=== VERDICT ===")
    print(f"Root cause ({rc.get('confidence')}): {rc.get('statement')}")
    print(
        f"Component: {rc.get('component')} | onset: {rc.get('onset')} "
        f"| trigger: {rc.get('trigger')}"
    )
    print("\nHypotheses:")
    for h in v["hypotheses"]:
        print(f"  {h['id']} [{h['kind']}] {h['status'].upper()}: {h['statement']}")
    print("\nCausal chain:")
    for s in v["causal_chain"]:
        print(f"  {s.get('step')}. {s.get('description')} ({s.get('when')})")
    w = v["workshop_repair_assessment"]
    print(
        f"\nWorkshop repair '{w['quoted_repair']}' justified: {w['justified']} - {w['reason']}"
    )
    print("\nRecommended actions:")
    for a in v["recommended_actions"]:
        print(f"  - {a}")


def smoke_test(model: str | None, effort: str) -> None:
    """One small tool-calling round trip: checks tool calls, timing and tokens cheaply."""
    import time

    from backend.analytics.tools import run_tool

    inv = Investigation(model=model, effort=effort, max_turns=1)
    tool = next(t for t in TOOLS if t["function"]["name"] == "check_cell_health")
    from backend.api.series import flagged_cell

    module, cell = flagged_cell()
    messages = [
        {"role": "system", "content": "You are a battery diagnostician. Use the tool."},
        {
            "role": "user",
            "content": f"Call check_cell_health for module {module}, cell {cell}.",
        },
    ]
    total_in = total_out = 0
    for step in (1, 2):
        t0 = time.monotonic()
        r = inv.client.chat.completions.create(
            model=inv.model,
            messages=messages,
            tools=[tool],
            tool_choice="auto",
            max_tokens=2000,
            extra_body=inv._extra_body(),
        )
        dt = time.monotonic() - t0
        u = r.usage
        total_in += u.prompt_tokens or 0
        total_out += u.completion_tokens or 0
        msg = r.choices[0].message
        print(
            f"step {step}: {dt:.1f} s, tokens in {u.prompt_tokens} out {u.completion_tokens}, "
            f"finish={r.choices[0].finish_reason}"
        )
        if step == 1:
            if not msg.tool_calls:
                print(f"FAIL: model did not call the tool; said {msg.content!r:.200}")
                return
            call = msg.tool_calls[0]
            args = json.loads(call.function.arguments or "{}")
            print(f"  tool call OK: {call.function.name}({args})")
            digest = run_tool(call.function.name, args)
            messages.append(Investigation._assistant_msg(msg))
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(digest)}
            )
            messages.append(
                {
                    "role": "user",
                    "content": "In one sentence: is this cell's internal resistance "
                    "normal compared with its peers? Quote the number.",
                }
            )
        else:
            print(f"  answer: {(msg.content or '').strip()[:300]}")
    print(f"total tokens in {total_in}, out {total_out}")
    print("OK: tool calling works end to end")


def check_connection(model: str | None) -> None:
    """Send one tiny request and report which key, URL and model were used."""
    var = next((v for v in API_KEY_VARS if os.environ.get(v)), None)
    key = os.environ.get(var, "") if var else ""
    base = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
    model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    print(
        f"key from {var}: {len(key)} chars, starts {key[:3]!r}"
        if var
        else "key: not set"
    )
    print(f"base URL: {base}\nmodel: {model}")
    reply = make_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with: ok"}],
        max_tokens=1000,
    )
    print(f"OK: {reply.model} answered {reply.choices[0].message.content!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run the Dr. House battery investigation")
    p.add_argument("--model", default=None, help="default: LLM_MODEL or glm-5.3-flash")
    p.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument(
        "--evaluate", action="store_true", help="score against the answer key"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="cheap test: one tool call and a one-sentence answer",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="send one short request to test key/URL/model",
    )
    args = p.parse_args()
    # Windows consoles (cp1252) cannot print symbols like the ohm sign; never crash on it.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    load_dotenv()

    try:
        if args.check:
            check_connection(args.model)
            return
        if args.smoke:
            smoke_test(args.model, args.effort)
            return
        inv = Investigation(
            model=args.model,
            effort=args.effort,
            max_turns=args.max_turns,
            on_event=_print_event,
        )
        record = inv.run()
    except RuntimeError as e:  # missing API key
        raise SystemExit(str(e)) from None
    except openai.AuthenticationError:
        raise SystemExit(
            f"API key rejected by {os.environ.get('LLM_BASE_URL', DEFAULT_BASE_URL)}. "
            "Check the key, and that LLM_BASE_URL is the API of the service that issued it."
        ) from None
    except openai.NotFoundError as e:
        raise SystemExit(
            f"Model or endpoint not found ({e}); check LLM_MODEL"
        ) from None
    except openai.RateLimitError as e:
        raise SystemExit(f"Rate limit or no balance on the API account: {e}") from None
    except openai.APITimeoutError:
        raise SystemExit(
            "The model did not answer within LLM_TIMEOUT_S (default 300 s). "
            "Try --effort low or a larger LLM_TIMEOUT_S in .env."
        ) from None
    except KeyboardInterrupt:
        raise SystemExit(
            "Interrupted; partial report saved in artifacts/investigations/"
        ) from None
    except openai.APIConnectionError as e:
        raise SystemExit(f"Cannot reach the LLM API: {e}") from None

    print(
        f"\nstatus={record['status']} turns={record['turns']} tool_calls={record['tool_calls']} "
        f"duration={record['duration_s']}s tokens={record['usage_tokens']} "
        f"models={record['models_used']}"
    )
    print(f"saved: {config.INVESTIGATIONS_DIR / (record['id'] + '.json')}")
    if record["verdict"]:
        _print_verdict(record["verdict"])
        if args.evaluate:
            print("\n=== SCORE vs answer key ===")
            print(json.dumps(score(record["verdict"]), indent=2))


if __name__ == "__main__":
    main()
