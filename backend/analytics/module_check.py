"""Module check: measured symptoms per battery module and cell, without causes.

For every module the check compares a *recent* window (the last ``RECENT_DAYS``
before the workshop visit) with the vehicle's own *healthy reference* (the ML
baseline window, older than 30 days before the visit) and with the other modules,
and reports findings such as "heats above the healthy-baseline prediction" or
"cell voltage offset that does not depend on current".

Findings are symptoms. They never name a cause (no "valve", "degradation", "blocked"):
linking symptoms into a causal chain is the agent's job. The same thresholds apply to
every module, and nothing here reads the scenario's answer key.

Run ``python -m backend.analytics.module_check`` to print the result.
"""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from backend.analytics import cases, config, ml_baseline
from backend.analytics.numerics import (
    capacity_deviation,
    cumulative_ah,
    event_durations,
    fit_current_offset,
    sample_durations,
    weighted_mean,
)
from backend.analytics.tools import (
    _cell_temps,
    _event_rows,
    _iso,
    _r,
    _session_cooling,
    load_scenario,
)

RECENT_DAYS = 21
SEVERITY = {"OK": 0, "WARNING": 1, "FAULT": 2}

# (warning, fault) thresholds, identical for all modules and cells.
T_ML_SHARE = (0.2, 0.4)  # share of recent events flagged by the anomaly detector
T_ML_DC_Z = (2.0, 4.0)  # recent mean DC residual in units of the model's noise
T_PEER_EXCESS_K = (3.0, 6.0)  # hotter than the median of the other modules (DC)
T_PICKUP_RISE = (0.15, 0.25)  # coolant pickup ratio above the module's own reference
T_OFFSET_MV = (15.0, 30.0)  # |current-independent voltage offset| (BMS DTC is 40 mV)
T_R_PCT = (10.0, 20.0)  # resistance at 25 degC above the module's other cells
T_CAP_PCT = (-3.0, -8.0)  # implied capacity deviation
T_BALANCING_DROP = (0.25, 0.5)  # relative drop of balancing activity during rest
T_DROPOUT = (0.02, 0.10)  # share of missing sensor samples


def _grade(
    value: float | None, thresholds: tuple[float, float], lower: bool = False
) -> str:
    if value is None or not np.isfinite(value):
        return "OK"
    warn, fault = thresholds
    if lower:
        return "FAULT" if value <= fault else "WARNING" if value <= warn else "OK"
    return "FAULT" if value >= fault else "WARNING" if value >= warn else "OK"


def windows(s) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(end of healthy reference window, start of recent window)."""
    case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
    visit = pd.Timestamp(case["reported_on"]) + pd.Timedelta(days=1)
    return ml_baseline.baseline_cutoff(s), visit - pd.Timedelta(days=RECENT_DAYS)


def _onset(dates: pd.Series, values: np.ndarray, threshold: float) -> str | None:
    """First of two consecutive observations at or beyond the threshold (the last
    observation alone counts if it is the only one left). Single outliers do not."""
    over = np.asarray(values) >= threshold
    for i in np.flatnonzero(over):
        if i == len(over) - 1 or over[i + 1]:
            return _iso(dates.iloc[i])
    return None


# ----------------------------------------------------------------- cell statistics


def _cell_stats(
    s, module: int, trips: pd.DataFrame, rows_by_event, ref_end, recent_start=None
) -> dict:
    """Per-trip offsets and resistance/capacity per cell of one module."""
    m = module - 1
    n = config.CELLS_PER_MODULE
    cal = s.cal
    current = s.tel["pack_current_a"].to_numpy(dtype=float)
    soc = s.tel["pack_soc_pct"].to_numpy(dtype=float) / 100.0
    num, den = np.zeros(n), np.zeros(n)
    offsets, dates, cap = [], [], [[] for _ in range(n)]
    for e in trips.itertuples():
        rows = rows_by_event[e.event_id]
        if len(rows) < 20:
            continue
        i = current[rows]
        # Resistance from current steps, normalised to 25 degC.
        di = np.diff(i)
        dt = sample_durations(s.tel["ts"].iloc[rows])[1:]
        mask = (np.abs(di) > 40.0) & (dt <= 15.0)
        if mask.sum() >= 5:
            dv = np.diff(s.volts[rows, m, :], axis=0)
            ratio = cal.r_ratio_to_25c(_cell_temps(s, rows, module)[1:])
            dvn = dv * ratio
            valid = mask[:, None] & np.isfinite(dvn)
            valid &= (valid.sum(axis=0) >= 5)[None, :]
            num += np.where(valid, dvn * di[:, None], 0).sum(axis=0)
            den += np.where(valid, di[:, None] ** 2, 0).sum(axis=0)
        # Deviation = offset + dR * I  (offset: SOC imbalance, dR: resistance).
        dev = s.dev_mv[rows, m, :] / 1000.0
        coef = fit_current_offset(i, dev)
        offsets.append(coef[0] * 1000.0)
        dates.append(e.start)
        if np.isfinite(i).all() and (recent_start is None or e.start >= recent_start):
            ah = cumulative_ah(i, s.tel["ts"].iloc[rows])
            resid = dev - np.outer(i, coef[1])
            slope = np.array([cal.docv_dsoc(x) for x in soc[rows]])[:, None]
            dsoc = np.divide(
                resid, slope, out=np.full_like(resid, np.nan), where=slope > 1e-6
            )
            estimates = capacity_deviation(ah, dsoc, config.CELL_CAPACITY_AH)
            for j in range(n):
                if np.isfinite(estimates[j]):
                    cap[j].append(estimates[j])
    r25 = np.divide(num, den, out=np.full(n, np.nan), where=den > 0) * 1000.0
    return {
        "r25_mohm": r25,
        "offsets_mv": np.array(offsets).reshape(-1, n),  # trips x cells
        "dates": pd.Series(dates, dtype="datetime64[ns]"),
        "capacity_dev_pct": np.array([np.median(c) if c else np.nan for c in cap]),
    }


# ----------------------------------------------------------------- the check


@cases.locked
@lru_cache(maxsize=1)
def run() -> dict:
    s = load_scenario()
    ref_end, recent_start = windows(s)
    rows_by_event = _event_rows(s)
    ev = s.ev
    trips = ev[ev["type"] == "trip"].sort_values("start")
    base = ml_baseline.get_baseline()
    noise = base.residual_std_k
    ml = ml_baseline.scored_events()
    cool = _session_cooling(s, rows_by_event)
    dtc = s.dtc
    rest = s.tel["event_type"].str.endswith("_rest").to_numpy()
    ts = s.tel["ts"]
    weights = event_durations(s.tel)

    modules = []
    for module in range(1, config.N_MODULES + 1):
        findings = []
        mm = ml[ml["module"] == module].sort_values("start")
        recent = mm[mm["start"] >= recent_start]
        ref = mm[mm["end"] < ref_end]

        # 1. Heating vs the healthy-baseline ML model.
        share = float(recent["anomalous"].mean()) if len(recent) else 0.0
        rdc = recent[recent["type"] == "dcfc"]["heating_residual_k"]
        dc_z = float(rdc.mean() / noise) if len(rdc) else 0.0
        sev = max(_grade(share, T_ML_SHARE), _grade(dc_z, T_ML_DC_Z), key=SEVERITY.get)
        if sev != "OK":
            findings.append(
                {
                    "code": "HEATING_ABOVE_BASELINE",
                    "severity": sev,
                    "text": "heats more than the healthy-baseline model predicts for the "
                    "same load and conditions",
                    "measured": {
                        "recent_anomalous_share": _r(share, 2),
                        "recent_dc_mean_residual_k": _r(rdc.mean(), 1)
                        if len(rdc)
                        else None,
                        "recent_dc_residual_in_noise_units": _r(dc_z, 1),
                    },
                    "reference": {
                        "healthy_anomalous_share": _r(ref["anomalous"].mean(), 2),
                        "model_noise_k": _r(noise, 2),
                    },
                    "onset": _onset(
                        mm["start"], mm["anomalous"].astype(float).to_numpy(), 1
                    ),
                }
            )

        # 2. Hotter than the other modules under DC charging.
        dc_all = mm[mm["type"] == "dcfc"]
        dc_recent = dc_all[dc_all["start"] >= recent_start]
        excess = (
            float(dc_recent["excess_over_other_modules_k"].mean())
            if len(dc_recent)
            else 0
        )
        sev = _grade(excess, T_PEER_EXCESS_K)
        if sev != "OK":
            findings.append(
                {
                    "code": "HOTTER_THAN_PEERS",
                    "severity": sev,
                    "text": "temperature rise above the median of the other modules during "
                    "DC fast charging",
                    "measured": {
                        "recent_dc_excess_k": _r(excess, 1),
                        "sessions": len(dc_recent),
                    },
                    "reference": {
                        "healthy_dc_excess_k": _r(
                            dc_all[dc_all["end"] < ref_end][
                                "excess_over_other_modules_k"
                            ].mean(),
                            1,
                        )
                    },
                    "onset": _onset(
                        dc_all["start"],
                        dc_all["excess_over_other_modules_k"].to_numpy(),
                        T_PEER_EXCESS_K[0],
                    ),
                }
            )

        # 3. Coolant pickup: outlet temperature close to module temperature.
        cm = cool[(cool["module"] == module)].dropna(subset=["coolant_pickup"])
        cm = cm.sort_values("start")
        ref_p = cm[cm["start"] < ref_end]["coolant_pickup"].median()
        rec_p = cm[cm["start"] >= recent_start]["coolant_pickup"].median()
        rise = (
            float(rec_p - ref_p) if np.isfinite(rec_p) and np.isfinite(ref_p) else None
        )
        sev = _grade(rise, T_PICKUP_RISE)
        if sev != "OK":
            findings.append(
                {
                    "code": "COOLANT_PICKUP_HIGH",
                    "severity": sev,
                    "text": "coolant leaves the module at nearly module temperature "
                    "(outlet minus inlet close to module minus inlet)",
                    "measured": {"recent_pickup_ratio": _r(rec_p, 2)},
                    "reference": {"healthy_pickup_ratio": _r(ref_p, 2)},
                    "onset": _onset(
                        cm["start"],
                        cm["coolant_pickup"].to_numpy(),
                        ref_p + T_PICKUP_RISE[0],
                    ),
                }
            )

        # 4-6. Cells: offset, resistance, capacity.
        cs = _cell_stats(s, module, trips, rows_by_event, ref_end, recent_start)
        recent_mask = (cs["dates"] >= recent_start).to_numpy()
        ref_mask = (cs["dates"] < ref_end).to_numpy()
        rec_off = (
            np.nanmedian(cs["offsets_mv"][recent_mask], axis=0)
            if recent_mask.any()
            else np.full(config.CELLS_PER_MODULE, np.nan)
        )
        ref_off = (
            np.nanmedian(cs["offsets_mv"][ref_mask], axis=0)
            if ref_mask.any()
            else np.full(config.CELLS_PER_MODULE, np.nan)
        )
        if not np.isfinite(rec_off).all() or not np.isfinite(cs["r25_mohm"]).all():
            findings.append(
                {
                    "code": "INSUFFICIENT_CELL_DATA",
                    "severity": "WARNING",
                    "text": "some cell measurements or current transitions are insufficient",
                    "measured": {},
                    "reference": {},
                    "onset": None,
                }
            )
        for c in range(config.CELLS_PER_MODULE):
            sev = _grade(abs(rec_off[c]), T_OFFSET_MV)
            if sev != "OK":
                findings.append(
                    {
                        "code": "CELL_VOLTAGE_OFFSET",
                        "severity": sev,
                        "cells": [c + 1],
                        "text": "voltage offset from the module median that does not depend "
                        "on current",
                        "measured": {"recent_offset_mv": _r(rec_off[c], 1)},
                        "reference": {"healthy_offset_mv": _r(ref_off[c], 1)},
                        "onset": _onset(
                            cs["dates"], np.abs(cs["offsets_mv"][:, c]), T_OFFSET_MV[0]
                        ),
                    }
                )
        r25 = cs["r25_mohm"]
        for c in range(config.CELLS_PER_MODULE):
            peers = np.nanmedian(np.delete(r25, c))
            pct = (r25[c] / peers - 1) * 100 if peers else np.nan
            sev = _grade(pct, T_R_PCT)
            if sev != "OK":
                findings.append(
                    {
                        "code": "CELL_RESISTANCE_HIGH",
                        "severity": sev,
                        "cells": [c + 1],
                        "text": "internal resistance at 25 degC above the module's other cells",
                        "measured": {
                            "r25_mohm": _r(r25[c], 3),
                            "vs_peers_pct": _r(pct, 1),
                        },
                        "reference": {"peers_median_mohm": _r(peers, 3)},
                        "onset": None,
                    }
                )
            cap = cs["capacity_dev_pct"][c]
            sev = _grade(cap, T_CAP_PCT, lower=True)
            if sev != "OK":
                findings.append(
                    {
                        "code": "CELL_CAPACITY_LOW",
                        "severity": sev,
                        "cells": [c + 1],
                        "text": "implied capacity below the module's other cells",
                        "measured": {"capacity_deviation_pct": _r(cap, 1)},
                        "reference": {
                            "peers_median_pct": _r(
                                np.nanmedian(cs["capacity_dev_pct"]), 1
                            )
                        },
                        "onset": None,
                    }
                )

        # 7. Balancing activity while it is permitted (rest after charging).
        b = s.tel[f"mod{module}_balancing"].to_numpy()
        reference_rest = rest & (ts < ref_end).to_numpy()
        recent_rest = rest & (ts >= recent_start).to_numpy()
        ref_b = weighted_mean(b[reference_rest], weights[reference_rest])
        rec_b = weighted_mean(b[recent_rest], weights[recent_rest])
        drop = float(1 - rec_b / ref_b) if ref_b > 0 and np.isfinite(rec_b) else None
        sev = _grade(drop, T_BALANCING_DROP)
        if sev != "OK":
            findings.append(
                {
                    "code": "BALANCING_REDUCED",
                    "severity": sev,
                    "text": "balancing active for a smaller share of rest periods than before",
                    "measured": {"recent_active_share": _r(rec_b, 2)},
                    "reference": {"healthy_active_share": _r(ref_b, 2)},
                    "onset": None,
                }
            )

        # 8. Sensor data quality.
        recent_rows = (ts >= recent_start).to_numpy()
        for sensor in (1, 2):
            col = s.tel[f"mod{module}_t{sensor}_c"].to_numpy(dtype=float)[recent_rows]
            dropout = float(np.isnan(col).mean()) if len(col) else 0.0
            sev = _grade(dropout, T_DROPOUT)
            if sev != "OK":
                findings.append(
                    {
                        "code": "SENSOR_DROPOUTS",
                        "severity": sev,
                        "text": f"temperature sensor t{sensor} misses samples",
                        "measured": {"recent_missing_share": _r(dropout, 3)},
                        "reference": {},
                        "onset": None,
                    }
                )

        # 9. BMS codes that point at this module (reported, not re-derived).
        codes = dtc[(dtc["module"] == module) & (dtc["status"] != "history")]
        for (code, cell), g in codes.groupby(["code", codes["cell"].fillna(0)]):
            findings.append(
                {
                    "code": "BMS_DTC",
                    "severity": "WARNING",
                    "cells": [int(cell)] if cell else [],
                    "text": f"BMS reported {code}",
                    "measured": {
                        "bms_code": code,
                        "occurrences": int(g["occurrences"].sum()),
                    },
                    "reference": {},
                    "onset": _iso(g["ts"].min()),
                }
            )

        status = max((f["severity"] for f in findings), key=SEVERITY.get, default="OK")
        modules.append(
            {
                "module": module,
                "status": status,
                "layout_row": (module - 1) // config.LAYOUT_COLS,
                "layout_col": (module - 1) % config.LAYOUT_COLS,
                "findings": sorted(findings, key=lambda f: -SEVERITY[f["severity"]]),
            }
        )

    return {
        "windows": {
            "healthy_reference_until": _iso(ref_end),
            "recent_from": _iso(recent_start),
        },
        "summary": {
            k: [m["module"] for m in modules if m["status"] == k]
            for k in ("FAULT", "WARNING", "OK")
        },
        "modules": modules,
        "thresholds": {
            "ml_anomalous_share": T_ML_SHARE,
            "ml_dc_residual_noise_units": T_ML_DC_Z,
            "dc_excess_over_peers_k": T_PEER_EXCESS_K,
            "coolant_pickup_rise": T_PICKUP_RISE,
            "cell_offset_mv": T_OFFSET_MV,
            "cell_resistance_vs_peers_pct": T_R_PCT,
            "cell_capacity_deviation_pct": T_CAP_PCT,
            "balancing_relative_drop": T_BALANCING_DROP,
            "sensor_missing_share": T_DROPOUT,
        },
        "note": "Findings are measured symptoms compared with the vehicle's own healthy "
        "history and with the other modules. They do not state causes.",
    }


def compact() -> dict:
    """Short digest for the agent: status and findings of modules that are not OK."""
    r = run()
    out = []
    for m in r["modules"]:
        if m["status"] == "OK":
            continue
        out.append(
            {
                "module": m["module"],
                "status": m["status"],
                "findings": [
                    {
                        "code": f["code"],
                        "severity": f["severity"],
                        **({"cells": f["cells"]} if f.get("cells") else {}),
                        "measured": f["measured"],
                        "reference": f["reference"],
                        "onset": f["onset"],
                    }
                    for f in m["findings"]
                ],
            }
        )
    return {
        "windows": r["windows"],
        "modules_ok": r["summary"]["OK"],
        "modules_not_ok": out,
        "note": r["note"],
    }


def main() -> None:
    print(json.dumps(run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
