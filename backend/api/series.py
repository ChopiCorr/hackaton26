"""Chart-ready data for the frontend, computed from the synthetic scenario.

All values are plain JSON: timestamps as ISO strings, NaN as ``null``.
"""

import math

import numpy as np
import pandas as pd

from backend.analytics import config
from backend.analytics.tools import _session_cooling, load_scenario

N_MOD = config.N_MODULES
N_CPM = config.CELLS_PER_MODULE


def _num(x, nd=2):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, nd)


def _iso(ts) -> str:
    return pd.Timestamp(ts).isoformat(timespec="seconds")


def _event_rows(s) -> dict[str, np.ndarray]:
    return {
        k: np.asarray(v)
        for k, v in s.tel.groupby("event_id", sort=False).indices.items()
    }


def flagged_cell() -> tuple[int, int]:
    """The cell the BMS points at in the case file (default view for charts)."""
    import json

    try:
        case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
        fc = case["symptoms_observed_by_workshop"]["flagged_cell"]
        return int(fc["module"]), int(fc["cell"])
    except OSError, KeyError, TypeError, ValueError:
        return 1, 1


def _resolve(module: int | None, cell: int | None) -> tuple[int, int]:
    fm, fc = flagged_cell()
    return (fm if module is None else module), (fc if cell is None else cell)


def _check_cell(module: int, cell: int) -> None:
    if not 1 <= module <= N_MOD:
        raise ValueError(f"module must be 1..{N_MOD}")
    if not 1 <= cell <= N_CPM:
        raise ValueError(f"cell must be 1..{N_CPM}")


def events() -> dict:
    """Event log (trips and charging sessions) with per-event peaks and DTCs."""
    s = load_scenario()
    rows_by_event = _event_rows(s)
    dtc_by_event = s.dtc.groupby("event_id")["code"].apply(list).to_dict()
    out = []
    for e in s.ev.itertuples():
        rows = rows_by_event[e.event_id]
        peaks = np.nanmax(s.mod_temp[rows], axis=0)
        out.append(
            {
                "event_id": e.event_id,
                "type": e.type,
                "route": e.route if isinstance(e.route, str) else None,
                "start": _iso(e.start),
                "end": _iso(e.end),
                "elevation_gain_m": _num(e.elevation_gain_m, 0),
                "ambient_c": _num(e.ambient_c, 1),
                "soc_start_pct": _num(e.soc_start_pct, 1),
                "soc_end_pct": _num(e.soc_end_pct, 1),
                "peak_module_temp_c": [_num(x, 1) for x in peaks],
                "dtc_codes": dtc_by_event.get(e.event_id, []),
            }
        )
    dtcs = [
        {
            "ts": _iso(r.ts),
            "code": r.code,
            "module": None if pd.isna(r.module) else int(r.module),
            "cell": None if pd.isna(r.cell) else int(r.cell),
            "detail": r.detail,
            "event_id": r.event_id,
        }
        for r in s.dtc.itertuples()
    ]
    return {"events": out, "dtcs": dtcs}


def event_series(
    event_id: str,
    module: int | None = None,
    cell: int | None = None,
    max_points: int = 400,
) -> dict:
    """Time series of one event: current, SOC, module temperatures, coolant, one cell."""
    module, cell = _resolve(module, cell)
    _check_cell(module, cell)
    s = load_scenario()
    rows_by_event = _event_rows(s)
    if event_id not in rows_by_event:
        raise KeyError(event_id)
    rows = rows_by_event[event_id]
    idx = rows[np.linspace(0, len(rows) - 1, min(max_points, len(rows))).astype(int)]
    tel = s.tel.iloc[idx]

    def col(name, nd=2):
        return [_num(v, nd) for v in tel[name].to_numpy()]

    e = s.ev[s.ev["event_id"] == event_id].iloc[0]
    return {
        "event_id": event_id,
        "type": e["type"],
        "start": _iso(e["start"]),
        "end": _iso(e["end"]),
        "points": len(idx),
        "t": [_iso(t) for t in tel["ts"]],
        "pack_current_a": col("pack_current_a", 1),
        "pack_soc_pct": col("pack_soc_pct", 1),
        "speed_kmh": col("speed_kmh", 1),
        "coolant_in_c": col("coolant_in_c", 1),
        "modules": [
            {
                "module": m,
                "temp_c": [_num(v, 1) for v in s.mod_temp[idx, m - 1]],
                "coolant_out_c": col(f"mod{m}_coolant_out_c", 1),
                "valve_cmd_pct": col(f"mod{m}_valve_cmd_pct", 0),
                "balancing": [
                    None if pd.isna(v) else int(v)
                    for v in tel[f"mod{m}_balancing"].to_numpy()
                ],
            }
            for m in range(1, N_MOD + 1)
        ],
        "cell": {
            "id": f"m{module}c{cell}",
            "voltage_v": [_num(v, 4) for v in s.volts[idx, module - 1, cell - 1]],
            "deviation_mv": [_num(v, 1) for v in s.dev_mv[idx, module - 1, cell - 1]],
        },
        "units": {
            "current": "A (negative = discharge)",
            "temperature": "degC",
            "deviation": "mV vs module median",
        },
    }


def cell_trend(module: int | None = None, cell: int | None = None) -> dict:
    """Per-trip mean voltage deviation of one cell, with its module peers for reference."""
    module, cell = _resolve(module, cell)
    _check_cell(module, cell)
    s = load_scenario()
    rows_by_event = _event_rows(s)
    m, c = module - 1, cell - 1
    points = []
    for e in s.ev[s.ev["type"] == "trip"].itertuples():
        rows = rows_by_event[e.event_id]
        dev = s.dev_mv[rows, m, :]  # rows x cells
        mean = np.nanmean(dev, axis=0)
        peers = np.delete(mean, c)
        points.append(
            {
                "event_id": e.event_id,
                "start": _iso(e.start),
                "cell_mean_dev_mv": _num(mean[c], 1),
                "peers_p10_mv": _num(np.nanpercentile(peers, 10), 1),
                "peers_p90_mv": _num(np.nanpercentile(peers, 90), 1),
            }
        )
    return {"cell": f"m{module}c{cell}", "unit": "mV vs module median", "trips": points}


def cooling_trend(module: int | None = None) -> dict:
    """Per DC session: each module's heating relative to the median module (1.0 = normal)."""
    if module is not None and not 1 <= module <= N_MOD:
        raise ValueError(f"module must be 1..{N_MOD}")
    s = load_scenario()
    cool = _session_cooling(s, _event_rows(s))
    dc = cool[cool["type"] == "dcfc"].copy()
    dc["ratio"] = dc["heating_k_per_ka2s"] / dc.groupby("event_id")[
        "heating_k_per_ka2s"
    ].transform("median")
    sessions = []
    for eid, g in dc.sort_values(["start", "module"]).groupby("event_id", sort=False):
        g = g.set_index("module")
        mods = [module] if module else range(1, N_MOD + 1)
        sessions.append(
            {
                "event_id": eid,
                "start": _iso(g["start"].iloc[0]),
                "heating_vs_median": {
                    str(mm): _num(g.loc[mm, "ratio"], 2) for mm in mods
                },
                "coolant_pickup": {
                    str(mm): _num(g.loc[mm, "coolant_pickup"], 2) for mm in mods
                },
                "peak_rise_k": {str(mm): _num(g.loc[mm, "rise_k"], 1) for mm in mods},
            }
        )
    return {
        "unit_notes": {
            "heating_vs_median": "module K/(kA^2*s) divided by the median module; 1.0 = normal",
            "coolant_pickup": "(T_out - T_in)/(T_module - T_in); near 1.0 = no coolant flow",
        },
        "sessions": sessions,
    }


def range_trend() -> dict:
    """Weekly displayed range extrapolated to 100 % SOC."""
    s = load_scenario()
    drive = s.tel[s.tel["event_type"] == "trip"]
    full = drive["bms_range_km"] / drive["pack_soc_pct"].clip(lower=5) * 100
    weekly = full.groupby(drive["ts"].dt.to_period("W").dt.start_time).median()
    return {
        "unit": "km at 100% SOC",
        "weeks": [
            {"week": w.strftime("%Y-%m-%d"), "km": _num(v, 0)}
            for w, v in weekly.items()
        ],
    }


def ml_trend(module: int | None = None) -> dict:
    """Per event: each module's heating residual vs the healthy-baseline ML model,
    its anomaly score and flag. The chart: residual over time, one line per module."""
    from backend.analytics.ml_baseline import get_baseline, scored_events
    from backend.analytics.tools import _ml_onset

    if module is not None and not 1 <= module <= N_MOD:
        raise ValueError(f"module must be 1..{N_MOD}")
    d = scored_events().sort_values(["start", "module"])
    mods = [module] if module else list(range(1, N_MOD + 1))
    events = []
    for eid, g in d.groupby("event_id", sort=False):
        g = g.set_index("module")
        events.append(
            {
                "event_id": eid,
                "type": g["type"].iloc[0],
                "start": _iso(g["start"].iloc[0]),
                "residual_k": {
                    str(m): _num(g.loc[m, "heating_residual_k"], 2) for m in mods
                },
                "predicted_rise_k": {
                    str(m): _num(g.loc[m, "predicted_rise_k"], 2) for m in mods
                },
                "measured_rise_k": {str(m): _num(g.loc[m, "rise_k"], 2) for m in mods},
                "anomaly_score": {
                    str(m): _num(g.loc[m, "anomaly_score"], 3) for m in mods
                },
                "anomalous": {str(m): bool(g.loc[m, "anomalous"]) for m in mods},
            }
        )
    base = get_baseline()
    onsets = {str(m): _ml_onset(m) for m in mods}
    return {
        "model": base.metrics,
        "anomaly_threshold": _num(base.anomaly_threshold, 3),
        "residual_std_k": _num(base.residual_std_k, 2),
        "onset_by_module": {
            m: (_iso(t) if t is not None else None) for m, t in onsets.items()
        },
        "units": {
            "residual_k": "measured minus predicted temperature rise, K (0 = as healthy)",
            "anomaly_score": "Isolation Forest score; above anomaly_threshold = anomalous",
        },
        "events": events,
    }
