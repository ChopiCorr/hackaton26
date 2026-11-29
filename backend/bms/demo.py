"""Generate a compact, complete BMS upload fixture without changing the active case.

Run from the repository root: ``uv run python -m backend.bms.demo``.
The output uses complete events at their original sampling rate. All cell and
module channels are synthetic, and the hidden answer key is never exported.
"""

import argparse
import gzip
import json
import tempfile
from pathlib import Path

import pandas as pd

from backend.analytics import config, ml_baseline, scenario
from backend.bms import export, parser

DEFAULT_OUTPUT = Path("docs/examples/upload-demo.bms.json.gz")


def select_events(events: pd.DataFrame, dtcs: pd.DataFrame, cutoff) -> set[str]:
    """Retain a training history, recent symptoms, onset events, and preceding trips."""
    healthy = events[events["end"] < cutoff]
    recent = events[events["end"] >= cutoff]
    if len(healthy) < 20:
        raise ValueError("The reference scenario does not have enough healthy history")
    selected = set(healthy.head(32)["event_id"])
    selected.update(recent.head(12)["event_id"])
    selected.update(recent.tail(10)["event_id"])
    if not dtcs.empty:
        selected.update(dtcs.groupby("code").first()["event_id"].dropna())

    # Charging tools inspect the preceding drive; do not detach sessions from it.
    last_trip = None
    for event in events.itertuples():
        if event.type == "trip":
            last_trip = event.event_id
        elif event.event_id in selected and last_trip is not None:
            selected.add(last_trip)
    return selected


def generate(output: Path = DEFAULT_OUTPUT) -> dict:
    original_case = config.SCENARIO_DIR
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(
            prefix=".upload-demo-", dir=config.ARTIFACTS_DIR
        ) as temporary:
            config.set_case_dir(temporary)
            # Regenerate in isolation: existing artifacts may use an older pack layout.
            scenario.build(seed=26, fault_module=3, fault_start_trip="TripA06")
            events = pd.read_csv(config.EVENTS_CSV, parse_dates=["start", "end"])
            dtcs = pd.read_csv(config.DTC_CSV, parse_dates=["ts"])
            case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
            cutoff = pd.Timestamp(case["reported_on"]) - pd.Timedelta(
                days=ml_baseline.BASELINE_GAP_DAYS
            )
            selected = select_events(events, dtcs, cutoff)
            telemetry = pd.read_parquet(config.TELEMETRY_PARQUET)
            telemetry = telemetry[telemetry["event_id"].isin(selected)].reset_index(
                drop=True
            )
            events = events[events["event_id"].isin(selected)].reset_index(drop=True)
            dtcs = dtcs[dtcs["event_id"].isin(selected)].reset_index(drop=True)
            telemetry.to_parquet(config.TELEMETRY_PARQUET, index=False)
            events.to_csv(config.EVENTS_CSV, index=False)
            dtcs.to_csv(config.DTC_CSV, index=False)
            config.CASE_JSON.write_text(
                json.dumps(scenario._case_file(telemetry, events, dtcs), default=str),
                encoding="utf-8",
            )

            raw = export.build_log()
            raw["vehicle"]["id"] = "UPLOAD-DEMO-001"
            raw["source"]["description"] += (
                " Compact integration fixture: complete selected events, no time downsampling."
            )
            # Fix metadata as well as the random seed for reproducible fixture bytes.
            raw["created"] = "2026-11-29T12:00:00"
            log = parser.parse(raw)
            parser.check_topology(log)
            payload = json.dumps(raw, separators=(",", ":"), allow_nan=False).encode()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(
                gzip.compress(payload, mtime=0) if output.suffix == ".gz" else payload
            )
            return {
                "file": str(output),
                "bytes": output.stat().st_size,
                "uncompressed_bytes": len(payload),
                "healthy_events": int((events["end"] < cutoff).sum()),
                **parser.summary(log),
            }
    finally:
        config.set_case_dir(original_case)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = argument_parser.parse_args()
    print(json.dumps(generate(args.out), indent=2, default=str))


if __name__ == "__main__":
    main()
