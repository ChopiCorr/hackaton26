"""Evidence tools for the "Dr. House" agent.

Each tool runs physics computations over the scenario files and returns a compact,
JSON-serialisable digest: numbers with units, time intervals, sources, and the
limitations of the method. Raw time series are never returned to the LLM.

The tools read only what a workshop would have: the event log, the BMS DTC log,
the telemetry, and the healthy-cell calibration. They never read the answer key
(``ground_truth.json``).
"""

import json
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from backend.analytics import cases, config
from backend.analytics.cell_model import Calibration, load_calibration
from backend.analytics.numerics import (
    capacity_deviation,
    cumulative_ah,
    event_durations,
    fit_current_offset,
    sample_durations,
    weighted_mean,
    weighted_rms,
)
from backend.analytics.validation import required_columns

N_MOD = config.N_MODULES
N_CPM = config.CELLS_PER_MODULE
# NaN-aware reductions over dropped sensor samples are expected; keep the digests clean.
warnings.filterwarnings(
    "ignore", message="Mean of empty slice", category=RuntimeWarning
)
warnings.filterwarnings(
    "ignore", message="All-NaN slice encountered", category=RuntimeWarning
)

HILL_GAIN_M = 45.0
QUICK_GAP_MIN = 15.0
# Positions (1-based cells) of the two temperature sensors in every module.
SENSOR_CELLS = config.SENSOR_CELLS

SOURCES = {
    "telemetry": "artifacts/scenario/telemetry.parquet",
    "events": "artifacts/scenario/events.csv",
    "dtc": "artifacts/scenario/dtc_log.csv",
    "calibration": "LG 18650HG2 HPPC + C/20 (McMaster); NASA PCoE aging summary",
}
COMMON_LIMITATIONS = [
    (
        "Module and cell channels are synthetic: real BMW i3 drive cycles replayed through a "
        f"{config.N_CELLS}-cell digital twin ({config.N_MODULES} modules x "
        f"{config.CELLS_PER_MODULE} cells, BMW i3 pack layout)."
    ),
    "Temperature sensors have 0.5 degC resolution and occasional dropped samples.",
]


@dataclass(frozen=True)
class Scenario:
    tel: pd.DataFrame
    ev: pd.DataFrame
    dtc: pd.DataFrame
    cal: Calibration
    volts: np.ndarray  # (rows, module, cell) in V
    dev_mv: np.ndarray  # deviation from module median, mV
    mod_temp: np.ndarray  # (rows, module) max of the two sensors
    mod_temp_mean: np.ndarray  # (rows, module) mean of the two sensors


@cases.locked
@lru_cache(maxsize=1)
def load_scenario() -> Scenario:
    if not config.TELEMETRY_PARQUET.exists():
        raise FileNotFoundError(
            "Scenario not generated; run `uv run python -m backend.analytics.scenario`"
        )
    tel = pd.read_parquet(config.TELEMETRY_PARQUET)
    missing = sorted(required_columns() - set(tel.columns))
    if missing:
        raise ValueError("Missing analytical channels: " + ", ".join(missing))
    tel["ts"] = pd.to_datetime(tel["ts"], utc=True).dt.tz_localize(None)
    tel = tel.sort_values("ts").reset_index(drop=True)
    ev = pd.read_csv(config.EVENTS_CSV, parse_dates=["start", "end"])
    dtc = pd.read_csv(config.DTC_CSV, parse_dates=["ts"])
    for column in ("start", "end"):
        ev[column] = pd.to_datetime(ev[column], utc=True).dt.tz_localize(None)
    ev = ev.sort_values("start").reset_index(drop=True)
    dtc["ts"] = pd.to_datetime(dtc["ts"], utc=True).dt.tz_localize(None)
    if "occurrences" not in dtc:
        dtc["occurrences"] = 1
    if "status" not in dtc:
        dtc["status"] = "confirmed"
    for column in ("first_seen", "last_seen"):
        dtc[column] = (
            pd.to_datetime(dtc[column], utc=True).dt.tz_localize(None)
            if column in dtc
            else dtc["ts"]
        )
    if "freeze_frame" not in dtc:
        dtc["freeze_frame"] = None
    cols = [f"m{m}c{c:02d}_v" for m in range(1, N_MOD + 1) for c in range(1, N_CPM + 1)]
    volts = tel[cols].to_numpy(dtype=float).reshape(len(tel), N_MOD, N_CPM)
    dev_mv = (volts - np.nanmedian(volts, axis=2, keepdims=True)) * 1000.0
    t1 = tel[[f"mod{m}_t1_c" for m in range(1, N_MOD + 1)]].to_numpy(dtype=float)
    t2 = tel[[f"mod{m}_t2_c" for m in range(1, N_MOD + 1)]].to_numpy(dtype=float)
    stacked = np.stack([t1, t2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # both sensors dropped -> NaN
        mod_temp = np.nanmax(stacked, axis=0)
        mod_temp_mean = np.nanmean(stacked, axis=0)
    return Scenario(
        tel, ev, dtc, load_calibration(), volts, dev_mv, mod_temp, mod_temp_mean
    )


# ----------------------------------------------------------------- helpers


def _iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M")


def _r(x, nd=2):
    if x is None or not np.isfinite(float(x)):
        return None
    return round(float(x), nd) + 0.0  # + 0.0 turns -0.0 into 0.0


def _meta(
    sources: list[str], units: dict, limitations: list[str], interval=None, ml=None
) -> dict:
    source_paths = {
        **SOURCES,
        "telemetry": str(config.TELEMETRY_PARQUET),
        "events": str(config.EVENTS_CSV),
        "dtc": str(config.DTC_CSV),
    }
    common = COMMON_LIMITATIONS
    metadata = config.SCENARIO_DIR / "bms_meta.json"
    if metadata.exists():
        source = json.loads(metadata.read_text(encoding="utf-8"))["source"]
        common = [
            f"Input source: {source['kind']}. {source['description']}",
            "Missing sensor samples remain unavailable; they are not healthy measurements.",
        ]
    meta = {
        "sources": [source_paths[s] for s in sources],
        "units": units,
        "limitations": common + limitations,
    }
    if interval is not None:
        meta["interval"] = interval
    if ml is not None:
        meta["ml_model"] = ml
    return meta


def _ml():
    """ML scores indexed by (event_id, module) and a compact model card.

    Returns (None, card_with_error) when the model cannot be trained, so the
    physics evidence still works without the ML layer.
    """
    try:
        from backend.analytics.ml_baseline import get_baseline, scored_events

        m = get_baseline().metrics
        card = {
            k: m[k]
            for k in (
                "heat_model",
                "anomaly_model",
                "training_window",
                "holdout_r2",
                "holdout_mae_k",
                "holdout_mae_naive_mean_k",
                "residual_std_k",
            )
        }
        return scored_events().set_index(["event_id", "module"]), card
    except (ValueError, OSError, KeyError) as e:
        return None, {"error": f"ML baseline unavailable: {e}"}


def _ml_onset(module: int) -> pd.Timestamp | None:
    """First ML-anomalous event of a module that starts a run: at least 2 of the
    module's next 3 events are anomalous too. Isolated false alarms do not count."""
    ml, _ = _ml()
    if ml is None:
        return None
    g = ml.xs(module, level="module").sort_values("start")
    flags = g["anomalous"].to_numpy()
    for i in np.flatnonzero(flags):
        if flags[i + 1 : i + 4].sum() >= 2:
            return pd.Timestamp(g["start"].iloc[i])
    return None


def _module_check() -> dict:
    """Measured symptoms per module (no causes); see module_check.py."""
    try:
        from backend.analytics.module_check import compact

        return compact()
    except (ValueError, OSError, KeyError) as e:
        return {"error": f"module check unavailable: {e}"}


def _event_rows(s: Scenario) -> dict[str, np.ndarray]:
    return {
        k: np.asarray(v)
        for k, v in s.tel.groupby("event_id", sort=False).indices.items()
    }


def _dtc_counts(frame: pd.DataFrame) -> dict:
    if "occurrences" in frame:
        return frame.groupby("code")["occurrences"].sum().to_dict()
    return frame["code"].value_counts().to_dict()


def _cell_temps(s: Scenario, rows: np.ndarray, module: int) -> np.ndarray:
    """Interpolate cell temperatures between the two module sensors (rows x cells)."""
    t1 = s.tel[f"mod{module}_t1_c"].to_numpy(dtype=float)[rows]
    t2 = s.tel[f"mod{module}_t2_c"].to_numpy(dtype=float)[rows]
    t1 = np.where(np.isnan(t1), t2, t1)
    t2 = np.where(np.isnan(t2), t1, t2)
    a, b = SENSOR_CELLS
    w = np.clip((np.arange(1, N_CPM + 1) - a) / (b - a), 0.0, 1.0)
    return t1[:, None] * (1 - w[None, :]) + t2[:, None] * w[None, :]


def _spearman(x, y) -> float:
    """Spearman rank correlation without SciPy."""
    a = pd.Series(np.asarray(x, dtype=float))
    b = pd.Series(np.asarray(y, dtype=float))
    ok = a.notna() & b.notna()
    if ok.sum() < 4:
        return float("nan")
    return float(a[ok].rank().corr(b[ok].rank()))


def _period_split(s: Scenario, split_date: str | None) -> pd.Timestamp | None:
    return pd.Timestamp(split_date) if split_date else None


def _check_module(module: int | None) -> None:
    if module is not None and not 1 <= module <= N_MOD:
        raise ValueError(f"module must be 1..{N_MOD}")


# ----------------------------------------------------------------- tool 1


@cases.locked
def get_trip_anomalies(event_id: str | None = None, top_n: int = 8) -> dict:
    """Rank events by thermal/electrical anomalies, or detail one event."""
    s = load_scenario()
    rows_by_event = _event_rows(s)
    if event_id:
        if event_id not in rows_by_event:
            raise ValueError(f"unknown event_id {event_id}")
        return _event_detail(s, event_id, rows_by_event[event_id])

    ml, ml_card = _ml()
    out = []
    for _, e in s.ev.iterrows():
        rows = rows_by_event[e["event_id"]]
        with np.errstate(all="ignore"):
            peak = np.nanmax(s.mod_temp[rows], axis=0)
        hottest = int(np.nanargmax(peak))
        spread = float(peak[hottest] - np.nanmedian(np.delete(peak, hottest)))
        p95 = np.nanpercentile(np.abs(s.dev_mv[rows]), 95, axis=0)  # (module, cell)
        if not np.isfinite(p95).any():
            raise ValueError(f"No valid cell voltages in event {e['event_id']}")
        wm, wc = np.unravel_index(np.nanargmax(p95), p95.shape)
        codes = _dtc_counts(s.dtc[s.dtc["event_id"] == e["event_id"]])
        dt = sample_durations(s.tel["ts"].iloc[rows])
        limited = float(dt[s.tel["power_limit_kw"].to_numpy()[rows] < 100].sum())
        flags = []
        if spread > 5:
            flags.append(f"module {hottest + 1} {spread:.1f} K above other modules")
        if p95[wm, wc] > config.DEVIATION_DTC_MV:
            flags.append(f"m{wm + 1}c{wc + 1} deviates {p95[wm, wc]:.0f} mV (p95)")
        if codes:
            flags.append("DTC: " + ", ".join(f"{k} x{v}" for k, v in codes.items()))
        score = spread / 3 + p95[wm, wc] / 20 + sum(codes.values())
        ml_entry = None
        if ml is not None and e["event_id"] in ml.index.get_level_values(0):
            g = ml.loc[e["event_id"]]
            resid = g["heating_residual_k"]
            bad = g[g["anomalous"]]
            ml_entry = {
                "heating_residual_k": [
                    _r(resid.get(mm), 1) for mm in range(1, N_MOD + 1)
                ],
                "max_anomaly_score": _r(g["anomaly_score"].max(), 2),
                "anomalous_modules": [int(mm) for mm in bad.index],
            }
            for mm, r in bad.iterrows():
                flags.append(
                    f"ML: module {mm} heated {r['heating_residual_k']:+.1f} K vs "
                    f"healthy-baseline prediction (anomaly score {r['anomaly_score']:.2f})"
                )
            score += max(float(resid.max()), 0.0) / 2 + 2 * len(bad)
        out.append(
            {
                "event_id": e["event_id"],
                "type": e["type"],
                "start": _iso(e["start"]),
                "route": e.get("route") if isinstance(e.get("route"), str) else None,
                "elevation_gain_m": _r(e["elevation_gain_m"], 0),
                "soc_start_end_pct": [
                    _r(e["soc_start_pct"], 0),
                    _r(e["soc_end_pct"], 0),
                ],
                "ambient_c": _r(e["ambient_c"], 1),
                "peak_module_temp_c": [_r(x, 1) for x in peak],
                "hottest_module": hottest + 1,
                "hottest_minus_others_k": _r(spread, 1),
                "worst_cell": f"m{wm + 1}c{wc + 1}",
                "worst_cell_dev_p95_mv": _r(p95[wm, wc], 0),
                "dtc_counts": codes,
                "power_limited_s": limited,
                "ml": ml_entry,
                "flags": flags,
                "_score": score,
            }
        )
    ranked = sorted(out, key=lambda r: -r["_score"])
    for r in out:
        r.pop("_score")
    first = (
        s.dtc.groupby("code")
        .agg(
            first=("first_seen", "min"),
            last=("last_seen", "max"),
            n=("occurrences", "sum"),
        )
        .reset_index()
    )
    flagged = [r for r in out if r["flags"]]
    ml_flagged = [r for r in out if r["ml"] and r["ml"]["anomalous_modules"]]
    return {
        "summary": {
            "events_total": len(out),
            "events_with_flags": len(flagged),
            "first_flagged_event": flagged[0]["event_id"] if flagged else None,
            "first_flagged_start": flagged[0]["start"] if flagged else None,
            "ml_anomalous_events": len(ml_flagged),
            "ml_anomalous_events_by_module": {
                str(mm): sum(mm in r["ml"]["anomalous_modules"] for r in ml_flagged)
                for mm in range(1, N_MOD + 1)
            },
            "period": [_iso(s.ev["start"].min()), _iso(s.ev["end"].max())],
        },
        "module_check": _module_check(),
        "dtc_overview": [
            {
                "code": r.code,
                "n": int(r.n),
                "first": _iso(r.first),
                "last": _iso(r.last),
            }
            for r in first.itertuples()
        ],
        "top_events": ranked[:top_n],
        "meta": _meta(
            ["events", "telemetry", "dtc"],
            {
                "temperature": "degC",
                "deviation": "mV vs module median",
                "power_limited": "s",
            },
            [
                "Cell deviation p95 includes sensor noise (~1.5 mV) and load-dependent terms.",
                (
                    "ML anomaly threshold is the 99th percentile of the healthy window, so "
                    "about 1% of healthy (event, module) pairs are flagged by chance."
                ),
            ],
            ml=ml_card,
        ),
    }


def _ml_module(ml, event_id: str, module: int) -> dict:
    if ml is None or (event_id, module) not in ml.index:
        return {}
    r = ml.loc[(event_id, module)]
    return {
        "ml_predicted_rise_k": _r(r["predicted_rise_k"], 1),
        "ml_measured_rise_k": _r(r["rise_k"], 1),
        "ml_heating_residual_k": _r(r["heating_residual_k"], 1),
        "ml_anomaly_score": _r(r["anomaly_score"], 2),
        "ml_anomalous": bool(r["anomalous"]),
    }


def _event_detail(s: Scenario, event_id: str, rows: np.ndarray) -> dict:
    tel = s.tel.iloc[rows]
    ml, ml_card = _ml()
    e = s.ev[s.ev["event_id"] == event_id].iloc[0]
    temps = s.mod_temp[rows]
    with np.errstate(all="ignore"):
        peak = np.nanmax(temps, axis=0)
        start = np.nanmean(temps[: min(6, len(rows))], axis=0)
    peak_idx = np.nanargmax(np.where(np.isnan(temps), -np.inf, temps), axis=0)
    p95 = np.nanpercentile(np.abs(s.dev_mv[rows]), 95, axis=0)
    flat = np.argsort(np.nan_to_num(p95.ravel(), nan=-np.inf))[::-1][:3]
    worst = []
    for k in flat:
        m, c = np.unravel_index(k, p95.shape)
        d = s.dev_mv[rows, m, c]
        worst.append(
            {
                "cell": f"m{m + 1}c{c + 1}",
                "p95_abs_mv": _r(p95[m, c], 0),
                "mean_mv": _r(np.nanmean(d), 1),
            }
        )
    n_pts = 12
    idx = np.linspace(0, len(rows) - 1, min(n_pts, len(rows))).astype(int)
    hottest = int(np.nanargmax(peak))
    others = np.delete(temps, hottest, axis=1)
    wm, wc = np.unravel_index(flat[0], p95.shape)
    with np.errstate(all="ignore"):
        series = [
            {
                "t": _iso(tel["ts"].iloc[i]),
                "current_a": _r(tel["pack_current_a"].iloc[i], 0),
                "soc_pct": _r(tel["pack_soc_pct"].iloc[i], 1),
                f"mod{hottest + 1}_c": _r(temps[i, hottest], 1),
                "other_modules_median_c": _r(np.nanmedian(others[i]), 1),
                f"m{wm + 1}c{wc + 1}_dev_mv": _r(s.dev_mv[rows[i], wm, wc], 0),
            }
            for i in idx
        ]
    dtcs = s.dtc[s.dtc["event_id"] == event_id]
    return {
        "event": {
            "event_id": event_id,
            "type": e["type"],
            "start": _iso(e["start"]),
            "end": _iso(e["end"]),
            "route": e.get("route") if isinstance(e.get("route"), str) else None,
            "elevation_gain_m": _r(e["elevation_gain_m"], 0),
            "soc_start_end_pct": [_r(e["soc_start_pct"], 0), _r(e["soc_end_pct"], 0)],
            "ambient_c": _r(e["ambient_c"], 1),
            "gap_after_previous_trip_min": _r(e.get("gap_after_trip_min"), 0),
        },
        "modules": [
            {
                "module": m + 1,
                "start_c": _r(start[m], 1),
                "peak_c": _r(peak[m], 1),
                "peak_at": _iso(tel["ts"].iloc[peak_idx[m]]),
                "valve_cmd_mean_pct": _r(tel[f"mod{m + 1}_valve_cmd_pct"].mean(), 0),
                "coolant_out_peak_c": _r(tel[f"mod{m + 1}_coolant_out_c"].max(), 1),
                "balancing_active_min": _r(
                    np.nansum(
                        tel[f"mod{m + 1}_balancing"].to_numpy()
                        * sample_durations(tel["ts"])
                    )
                    / 60,
                    0,
                ),
                **_ml_module(ml, event_id, m + 1),
            }
            for m in range(N_MOD)
        ],
        "coolant_in_mean_c": _r(tel["coolant_in_c"].mean(), 1),
        "current_a": {
            "max_discharge": _r(max(-tel["pack_current_a"].min(), 0.0), 0),
            "max_charge": _r(max(tel["pack_current_a"].max(), 0.0), 0),
        },
        "worst_cells": worst,
        "dtc_timeline": [
            {
                "t": _iso(r.ts),
                "code": r.code,
                "module": None if pd.isna(r.module) else int(r.module),
                "cell": None if pd.isna(r.cell) else int(r.cell),
                "detail": r.detail,
                "status": r.status,
                "occurrences": int(r.occurrences),
                "freeze_frame": json.loads(r.freeze_frame)
                if isinstance(r.freeze_frame, str)
                else None,
            }
            for r in dtcs.itertuples()
        ],
        "series_downsampled": series,
        "meta": _meta(
            ["events", "telemetry", "dtc"],
            {
                "temperature": "degC",
                "current": "A (negative = discharge)",
                "deviation": "mV",
            },
            ["Series are downsampled to 12 points for the digest."],
            interval=[_iso(e["start"]), _iso(e["end"])],
            ml=ml_card,
        ),
    }


def _dt_min(tel: pd.DataFrame) -> float:
    if len(tel) < 2:
        return 0.0
    return float(tel["ts"].diff().dt.total_seconds().median() / 60.0)


# ----------------------------------------------------------------- tool 2


@cases.locked
def check_cell_health(module: int, cell: int) -> dict:
    """Separate resistance growth, capacity loss and SOC offset for one cell vs its peers."""
    _check_module(module)
    if not 1 <= cell <= N_CPM:
        raise ValueError(f"cell must be 1..{N_CPM}")
    s = load_scenario()
    cal = s.cal
    m = module - 1
    rows_by_event = _event_rows(s)
    trips = s.ev[s.ev["type"] == "trip"]
    current = s.tel["pack_current_a"].to_numpy(dtype=float)
    soc = s.tel["pack_soc_pct"].to_numpy(dtype=float) / 100.0

    # --- Resistance from short current steps, normalised to 25 degC.
    num = np.zeros(N_CPM)
    den = np.zeros(N_CPM)
    per_event_r = []
    for eid in trips["event_id"]:
        rows = rows_by_event[eid]
        if len(rows) < 3:
            continue
        di = np.diff(current[rows])
        dv = np.diff(s.volts[rows, m, :], axis=0)
        ratio = cal.r_ratio_to_25c(_cell_temps(s, rows, module)[1:])
        delta_t = sample_durations(s.tel["ts"].iloc[rows])[1:]
        mask = (np.abs(di) > 40.0) & (delta_t <= 15.0)
        if mask.sum() < 5:
            continue
        dvn = dv * ratio
        valid = mask[:, None] & np.isfinite(dvn)
        valid &= (valid.sum(axis=0) >= 5)[None, :]
        event_num = np.where(valid, dvn * di[:, None], 0).sum(axis=0)
        event_den = np.where(valid, di[:, None] ** 2, 0).sum(axis=0)
        num += event_num
        den += event_den
        if event_den[cell - 1] > 0:
            per_event_r.append((eid, event_num[cell - 1] / event_den[cell - 1]))
    r25 = np.divide(num, den, out=np.full(N_CPM, np.nan), where=den > 0) * 1000.0
    peers = np.delete(r25, cell - 1)
    r25_lg = float(cal.r_cell_ohm(25.0) * 1000.0)

    # --- SOC offset and capacity signature from deviation vs current and Ah throughput.
    offset_rows, cap_dev = [], {j: [] for j in range(N_CPM)}
    for _, e in trips.iterrows():
        rows = rows_by_event[e["event_id"]]
        if len(rows) < 20:
            continue
        i = current[rows]
        dev_v = s.dev_mv[rows, m, :] / 1000.0
        coef = fit_current_offset(i, dev_v)
        a_mv = coef[0, cell - 1] * 1000.0
        d_r = coef[1, cell - 1] * 1000.0  # mOhm
        slope = cal.docv_dsoc(float(np.mean(soc[rows])))
        if np.isfinite(i).all():
            ah = cumulative_ah(i, s.tel["ts"].iloc[rows])
            resid = dev_v - np.outer(i, coef[1])
            ocv_slope = np.array([cal.docv_dsoc(x) for x in soc[rows]])[:, None]
            dsoc = np.divide(
                resid,
                ocv_slope,
                out=np.full_like(resid, np.nan),
                where=ocv_slope > 1e-6,
            )
            capacities = capacity_deviation(ah, dsoc, config.CELL_CAPACITY_AH)
            for j in range(N_CPM):
                if np.isfinite(capacities[j]):
                    cap_dev[j].append(capacities[j])
        offset_rows.append(
            {
                "date": e["start"],
                "event_id": e["event_id"],
                "offset_mv": a_mv,
                "soc_offset_pct": a_mv / 1000.0 / slope * 100.0,
                "delta_r_mohm": d_r,
            }
        )
    off = pd.DataFrame(offset_rows)
    if off.empty:
        raise ValueError("Cell health needs a driving event with at least 20 samples")
    off["week"] = off["date"].dt.to_period("W").dt.start_time
    weekly = (
        off.groupby("week")
        .agg(
            events=("event_id", "size"),
            offset_mv=("offset_mv", "mean"),
            soc_offset_pct=("soc_offset_pct", "mean"),
            delta_r_mohm=("delta_r_mohm", "mean"),
        )
        .reset_index()
    )
    cap_target = float(np.median(cap_dev[cell - 1][-5:])) if cap_dev[cell - 1] else None
    cap_peers = [
        float(np.median(v[-5:])) for j, v in cap_dev.items() if j != cell - 1 and v
    ]
    latest = off.tail(5)
    weights = np.zeros(len(current))
    for eid in trips["event_id"]:
        rows = rows_by_event[eid]
        weights[rows] = sample_durations(s.tel["ts"].iloc[rows])
    i_rms = weighted_rms(current, weights)
    third = max(1, len(per_event_r) // 3)
    first_r = (
        np.median([r for _, r in per_event_r[:third]]) * 1000 if per_event_r else np.nan
    )
    last_r = (
        np.median([r for _, r in per_event_r[-third:]]) * 1000
        if per_event_r
        else np.nan
    )
    nasa = cal.nasa_aged_reference
    return {
        "cell": f"m{module}c{cell}",
        "internal_resistance_25c": {
            "cell_mohm": _r(r25[cell - 1], 3),
            "module_peers_median_mohm": _r(np.nanmedian(peers), 3),
            "module_peers_p10_p90_mohm": [
                _r(np.nanpercentile(peers, 10), 3),
                _r(np.nanpercentile(peers, 90), 3),
            ],
            "vs_peers_pct": _r((r25[cell - 1] / np.nanmedian(peers) - 1) * 100, 1),
            "lg_healthy_reference_mohm": _r(r25_lg, 3),
            "vs_lg_healthy_pct": _r((r25[cell - 1] / r25_lg - 1) * 100, 1),
            "first_third_vs_last_third_of_history_mohm": [
                _r(first_r, 3),
                _r(last_r, 3),
            ],
        },
        "capacity_signature": {
            "implied_capacity_deviation_pct": _r(cap_target, 1),
            "module_peers_median_pct": _r(np.median(cap_peers), 1)
            if cap_peers
            else None,
            "module_peers_p10_p90_pct": (
                [
                    _r(np.percentile(cap_peers, 10), 1),
                    _r(np.percentile(cap_peers, 90), 1),
                ]
                if cap_peers
                else None
            ),
            "method": "slope of SOC offset vs discharged Ah within trips; a weaker cell "
            "loses SOC faster, so its offset grows with Ah throughput",
        },
        "voltage_deviation_decomposition_latest_trips": [
            {
                "date": _iso(r.date),
                "event_id": r.event_id,
                "current_independent_offset_mv": _r(r.offset_mv, 1),
                "current_dependent_mv_at_rms_current": _r(r.delta_r_mohm * i_rms, 1),
                "equivalent_soc_offset_pct": _r(r.soc_offset_pct, 2),
            }
            for r in latest.itertuples()
        ],
        "weekly_trend": [
            {
                "week": r.week.strftime("%Y-%m-%d"),
                "trips": int(r.events),
                "offset_mv": _r(r.offset_mv, 1),
                "soc_offset_pct": _r(r.soc_offset_pct, 2),
                "delta_r_mohm": _r(r.delta_r_mohm, 3),
            }
            for r in weekly.itertuples()
        ],
        "reference_aged_cells_nasa": {
            "classic_24c_cells": nasa["classic_24c_cells"],
            "all_cells_with_fade_over_20pct": nasa["all_cells_with_fade_over_20pct"],
        },
        "meta": _meta(
            ["telemetry", "events", "calibration"],
            {
                "resistance": "mOhm at 25 degC",
                "offset": "mV vs module median",
                "soc_offset": "% of capacity",
                "rms_current_a": _r(i_rms, 0),
            },
            [
                "Resistance uses valid current steps no longer than 15 s and includes fast polarization; null means insufficient measurements.",
                "LG 3 Ah calibration is scaled to the 60 Ah BMW i3 cell by capacity ratio.",
                "Cell temperatures are interpolated between two sensors per module.",
            ],
            interval=[_iso(trips["start"].min()), _iso(trips["end"].max())],
        ),
    }


# ----------------------------------------------------------------- tool 3


@cases.locked
def correlate_external_factors(
    module: int | None = None, split_date: str | None = None
) -> dict:
    """Relate module heating in charging sessions to how the car was used before them."""
    _check_module(module)
    split = pd.Timestamp(split_date) if split_date else None
    s = load_scenario()
    rows_by_event = _event_rows(s)
    ev = s.ev.sort_values("start").reset_index(drop=True)
    current = s.tel["pack_current_a"].to_numpy(dtype=float)
    etype = s.tel["event_type"].to_numpy()
    sessions = []
    for k, e in ev.iterrows():
        if e["type"] not in ("dcfc", "ac"):
            continue
        preceding = ev.iloc[:k][ev.iloc[:k]["type"] == "trip"]
        if preceding.empty:
            continue
        prev = preceding.iloc[-1]
        rows = rows_by_event[e["event_id"]]
        prow = rows_by_event[prev["event_id"]]
        charge_rows = rows[etype[rows] == e["type"]]
        with np.errstate(all="ignore"):
            t0 = np.nanmean(s.mod_temp[rows[:6]], axis=0)
            peak = np.nanmax(s.mod_temp[rows], axis=0)
        codes = s.dtc[s.dtc["event_id"] == e["event_id"]]
        sessions.append(
            {
                "event_id": e["event_id"],
                "type": e["type"],
                "start": _iso(e["start"]),
                "prev_trip": prev["event_id"],
                "prev_trip_elevation_gain_m": _r(prev["elevation_gain_m"], 0),
                "prev_trip_discharge_ah": _r(
                    np.nansum(
                        np.clip(-current[prow], 0, None)
                        * sample_durations(s.tel["ts"].iloc[prow])
                    )
                    / 3600,
                    1,
                ),
                "gap_min": _r(e["gap_after_trip_min"], 0),
                "soc_start_pct": _r(e["soc_start_pct"], 0),
                "ambient_c": _r(e["ambient_c"], 1),
                "mean_charge_current_a": _r(current[charge_rows].mean(), 0),
                "module_temp_start_c": [_r(x, 1) for x in t0],
                "module_temp_rise_k": [_r(x, 1) for x in peak - t0],
                "derated": bool((codes["code"] == "CHARGE_CURRENT_DERATED").any()),
                "module_temp_high": [
                    int(x) for x in codes[codes["code"] == "MODULE_TEMP_HIGH"]["module"]
                ],
            }
        )
    df = pd.DataFrame(sessions)
    if df.empty:
        raise ValueError(
            "External-factor analysis needs charging sessions preceded by a trip"
        )
    dc = df[df["type"] == "dcfc"].copy()
    rises = np.array(dc["module_temp_rise_k"].tolist(), dtype=float).reshape(-1, N_MOD)
    factors = {
        "prev_trip_elevation_gain_m": dc["prev_trip_elevation_gain_m"].astype(float),
        "prev_trip_discharge_ah": dc["prev_trip_discharge_ah"].astype(float),
        "gap_min": dc["gap_min"].astype(float),
        "soc_start_pct": dc["soc_start_pct"].astype(float),
        "ambient_c": dc["ambient_c"].astype(float),
    }
    mods = [module] if module else list(range(1, N_MOD + 1))
    corr = {}
    for mm in mods:
        y = pd.Series(rises[:, mm - 1])
        corr[f"module_{mm}"] = {
            k: _r(_spearman(v.to_numpy(), y), 2) for k, v in factors.items()
        }
    hill_quick = (dc["prev_trip_elevation_gain_m"].astype(float) >= HILL_GAIN_M) & (
        dc["gap_min"].astype(float) <= QUICK_GAP_MIN
    )

    # Excess heating of each module over the median of the others, by usage context.
    ml, ml_card = _ml()
    contexts = []
    for _, e in ev.iterrows():
        rows = rows_by_event[e["event_id"]]
        rise = np.nanmax(s.mod_temp[rows], axis=0) - np.nanmean(
            s.mod_temp[rows[:6]], axis=0
        )
        if e["type"] == "trip":
            ctx = "trip_hill" if e["elevation_gain_m"] >= HILL_GAIN_M else "trip_flat"
        else:
            ctx = e["type"]
        period = (
            "all" if split is None else ("before" if e["start"] < split else "after")
        )
        excess = {
            f"m{m + 1}": rise[m] - np.median(np.delete(rise, m)) for m in range(N_MOD)
        }
        resid = {}
        if ml is not None and e["event_id"] in ml.index.get_level_values(0):
            g = ml.loc[e["event_id"], "heating_residual_k"]
            resid = {f"r{mm}": g.get(mm, np.nan) for mm in range(1, N_MOD + 1)}
        contexts.append({"context": ctx, "period": period, **excess, **resid})
    cdf = pd.DataFrame(contexts)
    by_context = [
        {
            "context": ctx,
            "period": period,
            "n": len(g),
            "excess_rise_over_other_modules_k": {
                f"module_{mm}": _r(g[f"m{mm}"].mean(), 1) for mm in mods
            },
            "ml_heating_residual_k": (
                {f"module_{mm}": _r(g[f"r{mm}"].mean(), 1) for mm in mods}
                if f"r{mods[0]}" in g
                else None
            ),
        }
        for (ctx, period), g in cdf.groupby(["context", "period"])
    ]

    # Trips: module heating vs elevation gain.
    trip_rows = []
    for _, e in ev[ev["type"] == "trip"].iterrows():
        rows = rows_by_event[e["event_id"]]
        with np.errstate(all="ignore"):
            rise = np.nanmax(s.mod_temp[rows], axis=0) - np.nanmean(
                s.mod_temp[rows[:6]], axis=0
            )
        trip_rows.append([float(e["elevation_gain_m"]), *rise])
    tr = pd.DataFrame(
        trip_rows, columns=["gain", *[f"m{i}" for i in range(1, N_MOD + 1)]]
    )
    trip_corr = {
        f"module_{mm}": _r(_spearman(tr["gain"], tr[f"m{mm}"]), 2) for mm in mods
    }

    ac = [x for x in sessions if x["type"] == "ac"]
    ac_rise = np.array([x["module_temp_rise_k"] for x in ac], dtype=float)
    return {
        "dcfc_sessions": [x for x in sessions if x["type"] == "dcfc"],
        "ac_sessions_summary": {
            "n": len(ac),
            "mean_module_temp_rise_k": [_r(v, 1) for v in ac_rise.mean(axis=0)]
            if len(ac)
            else None,
            "derated": sum(x["derated"] for x in ac),
            "module_temp_high": sorted({m for x in ac for m in x["module_temp_high"]}),
        },
        "dcfc_spearman_temp_rise_vs_factor": corr,
        "dcfc_after_hill_and_quick": {
            "definition": f"previous trip gain >= {HILL_GAIN_M:.0f} m and charging started "
            f"<= {QUICK_GAP_MIN:.0f} min after it",
            "n": int(hill_quick.sum()),
            "of_dcfc_total": len(dc),
        },
        "excess_heating_by_context": {
            "definition": "temperature rise of a module minus the median rise of the other "
            "modules, and the ML residual (measured minus healthy-baseline prediction), "
            "averaged per usage context"
            + ("" if split is None else f"; split at {split.date()}"),
            "contexts": by_context,
        },
        "trips_spearman_temp_rise_vs_elevation_gain": trip_corr,
        "meta": _meta(
            ["events", "telemetry", "dtc"],
            {"temperature": "degC", "rise": "K", "current": "A", "gain": "m"},
            [
                f"Only {len(dc)} DC sessions; correlations are indicative, not significant tests.",
                (
                    "Correlation does not separate trigger from cause; compare periods with "
                    "compare_with_history."
                ),
            ],
            interval=[_iso(ev["start"].min()), _iso(ev["end"].max())],
            ml=ml_card,
        ),
    }


# ----------------------------------------------------------------- tool 4


def _session_cooling(s: Scenario, rows_by_event: dict) -> pd.DataFrame:
    """Per charging session and module: heating sensitivity and coolant pickup."""
    current = s.tel["pack_current_a"].to_numpy(dtype=float)
    etype = s.tel["event_type"].to_numpy()
    t_in = s.tel["coolant_in_c"].to_numpy(dtype=float)
    out = []
    for _, e in s.ev[s.ev["type"].isin(["dcfc", "ac"])].iterrows():
        rows = rows_by_event[e["event_id"]]
        ch = rows[etype[rows] == e["type"]]
        if len(ch) < 10:
            continue
        dt = sample_durations(s.tel["ts"].iloc[rows])
        charging = etype[rows] == e["type"]
        i2t = float(np.nansum(current[rows][charging] ** 2 * dt[charging]) / 1e6)
        for m in range(N_MOD):
            # Sensor 1 sits at cell 2, away from the busbar hot spot, so it tracks the
            # bulk temperature that the coolant actually sees.
            tm = s.tel[f"mod{m + 1}_t1_c"].to_numpy(dtype=float)[ch]
            tout = s.tel[f"mod{m + 1}_coolant_out_c"].to_numpy(dtype=float)[ch]
            with np.errstate(all="ignore"):
                rise = np.nanmax(s.mod_temp[ch, m]) - np.nanmean(s.mod_temp[ch[:6], m])
                # Only where cooling is requested (valve commanded >= 50 %): with the valve
                # almost closed even a healthy module leaves coolant at module temperature.
                cmd = s.tel[f"mod{m + 1}_valve_cmd_pct"].to_numpy(dtype=float)[ch]
                ok = ((tm - t_in[ch]) > 3.0) & (cmd >= 50.0)
                pickup = np.nanmedian(
                    (tout[ok] - t_in[ch][ok]) / (tm[ok] - t_in[ch][ok])
                )
            out.append(
                {
                    "event_id": e["event_id"],
                    "type": e["type"],
                    "start": e["start"],
                    "module": m + 1,
                    "i2t": i2t,
                    "rise_k": rise,
                    "heating_k_per_ka2s": rise / i2t if i2t > 0 else np.nan,
                    "coolant_pickup": pickup if ok.sum() >= 5 else np.nan,
                    "valve_cmd_pct": float(
                        np.nanmean(s.tel[f"mod{m + 1}_valve_cmd_pct"].to_numpy()[ch])
                    ),
                }
            )
    return pd.DataFrame(
        out,
        columns=[
            "event_id",
            "type",
            "start",
            "module",
            "i2t",
            "rise_k",
            "heating_k_per_ka2s",
            "coolant_pickup",
            "valve_cmd_pct",
        ],
    )


def _change_point(
    dates: pd.Series, values: np.ndarray
) -> tuple[pd.Timestamp | None, float]:
    best, best_t = None, 0.0
    for k in range(2, len(values) - 1):
        a, b = values[:k], values[k:]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-9
        t = abs(b.mean() - a.mean()) / pooled
        if t > best_t:
            best, best_t = dates.iloc[k], t
    return best, best_t


@cases.locked
def compare_with_history(
    module: int | None = None, split_date: str | None = None
) -> dict:
    """Before/after comparison of cooling, balancing, cell deviation, and range."""
    _check_module(module)
    s = load_scenario()
    rows_by_event = _event_rows(s)
    cool = _session_cooling(s, rows_by_event)
    dc = cool[cool["type"] == "dcfc"].copy()
    if dc.empty:
        raise ValueError("Cooling history needs DC fast-charge sessions")
    # Heating relative to the median of the other modules removes ambient and current.
    med = dc.groupby("event_id")["heating_k_per_ka2s"].transform("median")
    dc["heating_vs_pack"] = dc["heating_k_per_ka2s"] / med

    candidates = [module] if module else list(range(1, N_MOD + 1))
    cps = {}
    for mm in candidates:
        sub = dc[dc["module"] == mm].sort_values("start")
        cps[mm] = _change_point(
            sub["start"], sub["heating_vs_pack"].to_numpy(dtype=float)
        )
    target = module or max(cps, key=lambda k: cps[k][1])
    tgt = dc[dc["module"] == target].sort_values("start")
    abnormal = tgt[tgt["heating_vs_pack"] > 1.5]
    first_abnormal = (
        {
            "event_id": abnormal["event_id"].iloc[0],
            "start": _iso(abnormal["start"].iloc[0]),
            "heating_vs_other_modules": _r(abnormal["heating_vs_pack"].iloc[0], 2),
        }
        if len(abnormal)
        else None
    )
    ml_onset = _ml_onset(target)
    split_source = "given"
    split = _period_split(s, split_date)
    if split is None and ml_onset is not None:
        split, split_source = ml_onset, "ML: start of a run of anomalous events"
    if split is None:
        split, split_source = cps[target][0], "change point of heating_vs_other_modules"
    if split is None:
        raise ValueError(
            "not enough sessions to locate a change point; pass split_date"
        )

    def period(ts):
        return np.where(ts < split, "before", "after")

    dc["period"] = period(dc["start"])
    cooling = []
    for mm in range(1, N_MOD + 1):
        entry = {"module": mm}
        for p in ("before", "after"):
            sub = dc[(dc["module"] == mm) & (dc["period"] == p)]
            entry[p] = {
                "dcfc_sessions": len(sub),
                "heating_vs_other_modules": _r(sub["heating_vs_pack"].median(), 2),
                "coolant_pickup_ratio": _r(sub["coolant_pickup"].median(), 2),
                "valve_cmd_mean_pct": _r(sub["valve_cmd_pct"].mean(), 0),
                "peak_rise_k_median": _r(sub["rise_k"].median(), 1),
            }
        cooling.append(entry)

    # Healthy-baseline ML residual per module, before vs after the split.
    ml, ml_card = _ml()
    ml_residual = None
    if ml is not None:
        mf = ml.reset_index()
        mf["period"] = period(mf["start"])
        ml_residual = []
        for mm in range(1, N_MOD + 1):
            entry = {"module": mm}
            for p in ("before", "after"):
                sub = mf[(mf["module"] == mm) & (mf["period"] == p)]
                dcs = sub[sub["type"] == "dcfc"]
                entry[p] = {
                    "dcfc_mean_residual_k": _r(dcs["heating_residual_k"].mean(), 1),
                    "trip_mean_residual_k": _r(
                        sub[sub["type"] == "trip"]["heating_residual_k"].mean(), 1
                    ),
                    "anomalous_events": int(sub["anomalous"].sum()),
                    "events": len(sub),
                }
            ml_residual.append(entry)

    # Balancing activity while it is permitted (post-charge rest windows).
    tel = s.tel
    rest = tel["event_type"].str.endswith("_rest").to_numpy()
    per = period(tel["ts"])
    weights = event_durations(tel)
    balancing = []
    for mm in range(1, N_MOD + 1):
        b = tel[f"mod{mm}_balancing"].to_numpy()
        balancing.append(
            {
                "module": mm,
                "active_share_of_rest_before": _r(
                    weighted_mean(
                        b[rest & (per == "before")], weights[rest & (per == "before")]
                    ),
                    2,
                ),
                "active_share_of_rest_after": _r(
                    weighted_mean(
                        b[rest & (per == "after")], weights[rest & (per == "after")]
                    ),
                    2,
                ),
                "module_temp_high_dtcs": int(
                    ((s.dtc["code"] == "MODULE_TEMP_HIGH") & (s.dtc["module"] == mm))
                    .mul(s.dtc["occurrences"])
                    .sum()
                ),
            }
        )

    # Like-for-like routes driven before and after the split.
    trips = s.ev[s.ev["type"] == "trip"].copy()
    trips["period"] = period(trips["start"])
    routes = []
    m = target - 1
    for route, g in trips.groupby("route"):
        if set(g["period"]) != {"before", "after"}:
            continue
        rec = {"route": route, "elevation_gain_m": _r(g["elevation_gain_m"].iloc[0], 0)}
        for p in ("before", "after"):
            rows = np.concatenate(
                [rows_by_event[x] for x in g[g["period"] == p]["event_id"]]
            )
            with np.errstate(all="ignore"):
                peak = np.nanmax(s.mod_temp[rows], axis=0)
            rec[p] = {
                "date": _iso(g[g["period"] == p]["start"].iloc[0]),
                f"module_{target}_minus_others_k": _r(
                    peak[m] - np.nanmedian(np.delete(peak, m)), 1
                ),
                f"module_{target}_worst_cell_dev_p95_mv": _r(
                    np.nanmax(
                        np.nanpercentile(np.abs(s.dev_mv[rows, m, :]), 95, axis=0)
                    ),
                    0,
                ),
            }
        routes.append(rec)
    routes = sorted(routes, key=lambda r: -(r["elevation_gain_m"] or 0))[:10]

    drive = tel[tel["event_type"] == "trip"]
    full = (drive["bms_range_km"] / drive["pack_soc_pct"].clip(lower=5) * 100).rename(
        "full"
    )
    weekly = full.groupby(drive["ts"].dt.to_period("W").dt.start_time).median()

    return {
        "target_module": target,
        "split": {
            "date": _iso(split),
            "source": split_source,
            "ml_onset": _iso(ml_onset) if ml_onset is not None else None,
            "change_point_date": _iso(cps[target][0])
            if cps[target][0] is not None
            else None,
            "change_point_strength_by_module": {
                f"module_{k}": _r(v[1], 1) for k, v in cps.items()
            },
            "first_dcfc_session_with_heating_over_1_5x_others": first_abnormal,
            "heating_vs_other_modules_by_session": [
                {
                    "event_id": r.event_id,
                    "start": _iso(r.start),
                    "ratio": _r(r.heating_vs_pack, 2),
                }
                for r in tgt.itertuples()
            ],
        },
        "cooling_by_module": cooling,
        "ml_heating_residual_by_module": ml_residual,
        "balancing_by_module": balancing,
        "same_routes_before_after": routes,
        "range_at_100pct_km_weekly": [
            {"week": w.strftime("%Y-%m-%d"), "km": _r(v, 0)} for w, v in weekly.items()
        ],
        "meta": _meta(
            ["events", "telemetry", "dtc"],
            {
                "heating_vs_other_modules": "ratio of module K/(kA^2*s) to the median module",
                "coolant_pickup_ratio": "(T_out - T_in)/(T_sensor1 - T_in) while the valve is "
                "commanded >= 50 %; near 1 = coolant leaves at module temperature (little "
                "flow), lower = flowing coolant",
                "range": "km extrapolated to 100% SOC",
            },
            [
                "Coolant flow per module is not measured; pickup ratio is an indirect proxy.",
                "Change point uses DC sessions only; few sessions limit its precision.",
            ],
            interval=[_iso(s.ev["start"].min()), _iso(s.ev["end"].max())],
            ml=ml_card,
        ),
    }


# ----------------------------------------------------------------- registry

TOOL_FUNCTIONS = {
    "get_trip_anomalies": get_trip_anomalies,
    "check_cell_health": check_cell_health,
    "correlate_external_factors": correlate_external_factors,
    "compare_with_history": compare_with_history,
}

_NULLABLE_INT = {"type": ["integer", "null"]}

TOOL_SPECS = [
    {
        "name": "get_trip_anomalies",
        "description": (
            "Rank all trips and charging sessions by thermal and electrical anomalies "
            "(module temperature spread, cell voltage deviation, BMS DTCs, power limiting). "
            "Pass event_id to get one event in detail: per-module peaks, valve command, "
            "coolant outlet, balancing minutes, DTC timeline and a 12-point series. "
            "Includes ML evidence: each module's heating residual vs a healthy-baseline "
            "model (scikit-learn, trained on the vehicle's own healthy history) and an "
            "Isolation Forest anomaly flag. The ranking also contains a module check: "
            "measured symptoms per module and cell compared with the vehicle's healthy "
            "history and with the other modules (symptoms only, no causes)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "event_id": {
                    "type": ["string", "null"],
                    "description": "e.g. E012; null = ranking",
                },
                "top_n": {
                    "type": ["integer", "null"],
                    "description": "events in ranking (default 8)",
                },
            },
            "required": ["event_id", "top_n"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_cell_health",
        "description": (
            "Physical health check of one cell against its module peers, the LG healthy-cell "
            "calibration and the NASA aged-cell reference: internal resistance at 25 degC, "
            "implied capacity deviation, and decomposition of its voltage deviation into a "
            "current-independent offset (SOC imbalance) and a current-dependent term "
            "(resistance), with a weekly trend."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "module": {"type": "integer", "description": f"1-{N_MOD}"},
                "cell": {"type": "integer", "description": f"1-{N_CPM}"},
            },
            "required": ["module", "cell"],
            "additionalProperties": False,
        },
    },
    {
        "name": "correlate_external_factors",
        "description": (
            "For every charging session: previous trip elevation gain and discharge, gap "
            "before charging, start SOC, ambient, charge current, and per-module temperature "
            "rise. Returns Spearman correlations for DC sessions, how many DC sessions "
            "followed a hill climb, and each module's excess heating over the other modules "
            "per usage context (flat trip, hill trip, AC, DC), optionally split at a date."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "module": {
                    **_NULLABLE_INT,
                    "description": f"1-{N_MOD} or null for all",
                },
                "split_date": {
                    "type": ["string", "null"],
                    "description": "YYYY-MM-DD to compare contexts before/after, or null",
                },
            },
            "required": ["module", "split_date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_with_history",
        "description": (
            "Before/after comparison around a change point (found automatically or given): "
            "per-module heating relative to other modules, coolant pickup ratio, valve "
            "command, balancing activity, the same routes driven before and after, and "
            "weekly range extrapolated to 100% SOC, plus the ML healthy-baseline heating "
            "residual per module before/after. Without split_date the split is the "
            "ML-detected onset (start of a run of anomalous events)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "module": {
                    **_NULLABLE_INT,
                    "description": f"1-{N_MOD} or null to pick automatically",
                },
                "split_date": {
                    "type": ["string", "null"],
                    "description": "YYYY-MM-DD, or null to detect the change point",
                },
            },
            "required": ["module", "split_date"],
            "additionalProperties": False,
        },
    },
]


def run_tool(name: str, arguments: dict) -> dict:
    """Execute a tool by name; None arguments fall back to defaults."""
    if name not in TOOL_FUNCTIONS:
        raise ValueError(f"unknown tool {name}")
    args = {k: v for k, v in arguments.items() if v is not None}
    return TOOL_FUNCTIONS[name](**args)


def main() -> None:
    """CLI: ``python -m backend.analytics.tools <tool> [key=value ...]``."""
    import argparse
    import json

    p = argparse.ArgumentParser(
        description="Run one agent tool and print its JSON digest"
    )
    p.add_argument("tool", choices=sorted(TOOL_FUNCTIONS))
    p.add_argument("args", nargs="*", help="key=value, e.g. module=3 cell=11")
    ns = p.parse_args()
    args = {}
    for item in ns.args:
        key, _, value = item.partition("=")
        args[key] = int(value) if value.lstrip("-").isdigit() else value
    print(json.dumps(run_tool(ns.tool, args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
