"""Tests for the ev-bms-log format: export, validation, parsing and install."""

import copy
import gzip
import json

import pandas as pd
import pytest

from backend.analytics import config
from backend.bms import export, parser


@pytest.fixture(scope="module")
def raw():
    if not config.TELEMETRY_PARQUET.exists():
        if not config.BMW_PARQUET.exists():
            pytest.skip("datasets missing")
        from backend.analytics.scenario import build

        build()
    return export.build_log()


def test_export_is_valid_and_matches_the_pack(raw):
    log = parser.parse(raw)
    assert len(log.pack.modules) == config.N_MODULES
    assert log.pack.cells_in_series == config.N_CELLS
    cells = [c for c in log.signals.channels if c.name == "cell_voltage"]
    assert len(cells) == config.N_CELLS
    assert {d.status for d in log.dtcs} <= {"pending", "confirmed", "active", "history"}


def test_export_does_not_leak_the_answer_key(raw):
    text = json.dumps(raw).lower()
    for word in ("stuck", "ground_truth", "fault_start", "root_cause", "hotspot"):
        assert word not in text


def test_roundtrip_install_reproduces_tables(raw, tmp_path):
    case_dir = parser.install(parser.parse(raw), tmp_path / "case")
    tel = pd.read_parquet(case_dir / "telemetry.parquet")
    orig = pd.read_parquet(config.TELEMETRY_PARQUET)
    assert len(tel) == len(orig)
    assert (
        tel["event_type"].value_counts().to_dict()
        == orig["event_type"].value_counts().to_dict()
    )
    pd.testing.assert_series_equal(
        tel["m3c01_v"], orig["m3c01_v"], check_exact=False, atol=1e-3, check_names=False
    )
    dtc = pd.read_csv(case_dir / "dtc_log.csv")
    assert len(dtc) == len(pd.read_csv(config.DTC_CSV))
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    orig_case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
    flagged = case["symptoms_observed_by_workshop"]["flagged_cell"]
    assert flagged == orig_case["symptoms_observed_by_workshop"]["flagged_cell"]
    assert not (case_dir / "ground_truth.json").exists()


def test_gzip_file_roundtrip(raw, tmp_path):
    path = tmp_path / "log.bms.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(raw, f)
    assert parser.read(path).vehicle.id == raw["vehicle"]["id"]


def _broken(raw, mutate):
    bad = copy.deepcopy(raw)
    bad["signals"]["t"] = bad["signals"]["t"][:3]
    bad["signals"]["event_id"] = bad["signals"]["event_id"][:3]
    for c in bad["signals"]["channels"]:
        c["values"] = c["values"][:3]
    mutate(bad)
    return bad


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("pack"),
        lambda b: b["pack"].update(cells_in_series=95),
        lambda b: b["signals"]["channels"][0].update(unit="mA"),
        lambda b: b["signals"]["channels"][0].update(values=[1.0]),
        lambda b: b["signals"]["channels"][0].update(name="pack_magic"),
        lambda b: b["dtcs"][0].update(module=99),
        lambda b: b["signals"]["channels"][-1].update(cell=99),
    ],
)
def test_invalid_files_are_rejected(raw, mutate):
    with pytest.raises(parser.BmsLogError):
        parser.parse(_broken(raw, mutate))


def test_unsupported_topology_is_rejected(raw):
    log = parser.parse(_broken(raw, lambda b: None))
    mods = log.pack.modules
    mods[0].temp_sensors = mods[0].temp_sensors[:1]
    with pytest.raises(parser.BmsLogError):
        parser.check_topology(log)


def test_unreadable_file(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(parser.BmsLogError):
        parser.read(path)
