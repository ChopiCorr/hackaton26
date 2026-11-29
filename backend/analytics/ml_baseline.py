"""ML core: a healthy-baseline heating model and an event anomaly detector.

1. **Healthy-baseline heating model** (scikit-learn gradient boosting). For every
   (event, module) it predicts how much the module *should* heat up from the causes
   of heating only: current (I^2*t, RMS), duration, ambient and coolant-inlet
   temperature, start temperature, start SOC, elevation gain and event type. It is
   trained on the vehicle's own healthy history: events that ended more than
   ``BASELINE_GAP_DAYS`` before the workshop visit. The model never sees module ids,
   the fault date, or the answer key.

   Valve command and coolant-outlet temperature are deliberately *not* features:
   both react to module temperature, so using them would let the model "explain
   away" an overheating module.

   The residual (measured rise minus predicted rise, in K) says how far a module
   deviates from the healthy fleet of modules under the same load.

2. **Anomaly detector** (scikit-learn Isolation Forest) on per (event, module)
   evidence: heating residual, excess over the other modules, coolant pickup and
   the module's worst cell deviation. Trained on the same healthy window, it flags
   events whose combination of signals has not been seen before, without labels.

Run ``python -m backend.analytics.ml_baseline`` to train, save the models to
``<case dir>/models`` and print the hold-out metrics.
"""

import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from backend.analytics import cases, config
from backend.analytics.numerics import sample_durations, weighted_rms
from backend.storage import write_json

BASELINE_GAP_DAYS = 30
SEED = 26
MODEL_VERSION = 2


def model_file():
    return config.MODEL_DIR / "healthy_baseline.joblib"


def metrics_file():
    return config.MODEL_DIR / "healthy_baseline_metrics.json"


HEAT_FEATURES = [
    "is_trip",
    "is_dcfc",
    "is_ac",
    "duration_min",
    "i2t_ka2s",
    "i_rms_a",
    "ambient_c",
    "coolant_in_c",
    "start_temp_c",
    "start_minus_coolant_k",
    "soc_start_pct",
    "elevation_gain_m",
]
ANOMALY_FEATURES = [
    "heating_residual_k",
    "excess_over_other_modules_k",
    "coolant_pickup",
    "worst_cell_dev_p95_mv",
]


# ----------------------------------------------------------------- features


def build_features(s) -> pd.DataFrame:
    """One row per (event, module) with causes of heating, the measured rise, and
    evidence columns for the anomaly detector."""
    tel = s.tel
    ts = tel["ts"].to_numpy()
    current = tel["pack_current_a"].to_numpy(dtype=float)
    ambient = tel["ambient_c"].to_numpy(dtype=float)
    t_in = tel["coolant_in_c"].to_numpy(dtype=float)
    soc = tel["pack_soc_pct"].to_numpy(dtype=float)
    groups = tel.groupby("event_id", sort=False).indices
    ev = s.ev.set_index("event_id")
    rows = []
    for eid, idx in groups.items():
        idx = np.asarray(idx)
        if len(idx) < 6:
            continue
        e = ev.loc[eid]
        dt = sample_durations(ts[idx])
        i2t = float(np.sum(current[idx] ** 2 * dt) / 1e6)
        dur = float(dt.sum() / 60.0)
        temps = s.mod_temp[idx]  # rows x modules (max of two sensors)
        start = np.nanmean(temps[:6], axis=0)
        rise = np.nanmax(temps, axis=0) - start
        tin = float(np.nanmean(t_in[idx]))
        p95 = np.nanmax(np.nanpercentile(np.abs(s.dev_mv[idx]), 95, axis=0), axis=1)
        for m in range(config.N_MODULES):
            t1 = tel[f"mod{m + 1}_t1_c"].to_numpy(dtype=float)[idx]
            tout = tel[f"mod{m + 1}_coolant_out_c"].to_numpy(dtype=float)[idx]
            cmd = tel[f"mod{m + 1}_valve_cmd_pct"].to_numpy(dtype=float)[idx]
            ok = ((t1 - t_in[idx]) > 3.0) & (cmd >= 50.0)  # cooling requested
            pickup = (
                float(
                    np.nanmedian((tout[ok] - t_in[idx][ok]) / (t1[ok] - t_in[idx][ok]))
                )
                if ok.sum() >= 5
                else np.nan
            )
            rows.append(
                {
                    "event_id": eid,
                    "module": m + 1,
                    "type": e["type"],
                    "start": e["start"],
                    "end": e["end"],
                    "is_trip": float(e["type"] == "trip"),
                    "is_dcfc": float(e["type"] == "dcfc"),
                    "is_ac": float(e["type"] == "ac"),
                    "duration_min": dur,
                    "i2t_ka2s": i2t,
                    "i_rms_a": weighted_rms(current[idx], dt),
                    "ambient_c": float(np.nanmean(ambient[idx])),
                    "coolant_in_c": tin,
                    "start_temp_c": float(start[m]),
                    "start_minus_coolant_k": float(start[m] - tin),
                    "soc_start_pct": float(soc[idx][0]),
                    "elevation_gain_m": float(np.nan_to_num(e["elevation_gain_m"])),
                    "rise_k": float(rise[m]),
                    "excess_over_other_modules_k": float(
                        rise[m] - np.nanmedian(np.delete(rise, m))
                    ),
                    "coolant_pickup": pickup,
                    "worst_cell_dev_p95_mv": float(p95[m]),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No events have enough samples to calculate heating features")
    return df[np.isfinite(df[[*HEAT_FEATURES, "rise_k"]]).all(axis=1)].reset_index(
        drop=True
    )


def baseline_cutoff(s) -> pd.Timestamp:
    """End of the healthy reference window: BASELINE_GAP_DAYS before the workshop visit."""
    case = json.loads(config.CASE_JSON.read_text(encoding="utf-8"))
    return pd.Timestamp(case["reported_on"]) - pd.Timedelta(days=BASELINE_GAP_DAYS)


# ----------------------------------------------------------------- models


def anomaly_matrix(feats: pd.DataFrame, center: dict) -> pd.DataFrame:
    """One-sided deviations from the healthy medians: only the fault direction counts.

    A module that heats *less* than expected or whose coolant carries heat away *better*
    than usual is not a fault, so those directions are clipped to zero.
    """
    x = feats[ANOMALY_FEATURES].fillna(center)
    return pd.DataFrame(
        {k: np.clip(x[k] - center[k], 0.0, None) for k in ANOMALY_FEATURES},
        index=feats.index,
    )


@dataclass
class Baseline:
    heat_model: GradientBoostingRegressor
    anomaly_model: IsolationForest
    anomaly_fill: dict  # healthy medians: fill for missing values and deviation centre
    anomaly_threshold: float
    residual_std_k: float
    metrics: dict

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = feats.copy()
        out["predicted_rise_k"] = self.heat_model.predict(out[HEAT_FEATURES])
        out["heating_residual_k"] = out["rise_k"] - out["predicted_rise_k"]
        out["heating_residual_z"] = out["heating_residual_k"] / self.residual_std_k
        x = anomaly_matrix(out, self.anomaly_fill)
        out["anomaly_score"] = -self.anomaly_model.score_samples(x)
        out["anomalous"] = out["anomaly_score"] > self.anomaly_threshold
        return out


def train(s) -> Baseline:
    feats = build_features(s)
    cutoff = baseline_cutoff(s)
    base = feats[feats["end"] < cutoff].reset_index(drop=True)
    if base["event_id"].nunique() < 20:
        raise ValueError("not enough healthy history to train the baseline model")

    def model():
        return GradientBoostingRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=SEED,
        )

    # Hold-out evaluation on whole events (no event in both train and test).
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr, te = next(split.split(base, groups=base["event_id"]))
    m_eval = model().fit(base.loc[tr, HEAT_FEATURES], base.loc[tr, "rise_k"])
    pred = m_eval.predict(base.loc[te, HEAT_FEATURES])
    y_te = base.loc[te, "rise_k"]
    naive = np.full(len(te), base.loc[tr, "rise_k"].mean())

    heat = model().fit(base[HEAT_FEATURES], base["rise_k"])
    base["heating_residual_k"] = base["rise_k"] - heat.predict(base[HEAT_FEATURES])
    # Residual spread on held-out events is the honest noise level.
    residual_std = float(np.std(y_te - pred)) or 1.0

    fill = base[ANOMALY_FEATURES].median().fillna(0.0).to_dict()
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED)
    x_base = anomaly_matrix(base, fill)
    iso.fit(x_base)
    threshold = float(np.quantile(-iso.score_samples(x_base), 0.99))

    importances = sorted(
        zip(HEAT_FEATURES, heat.feature_importances_, strict=True),
        key=lambda kv: -kv[1],
    )
    metrics = {
        "heat_model": "sklearn GradientBoostingRegressor (target: module temperature rise per event, K)",
        "anomaly_model": "sklearn IsolationForest on one-sided deviations from the healthy "
        "medians: heating residual, excess over other modules, coolant pickup, worst cell "
        "deviation",
        "training_window": f"events ending before {cutoff.date()} "
        f"({BASELINE_GAP_DAYS} days before the workshop visit)",
        "training_rows": len(base),
        "training_events": int(base["event_id"].nunique()),
        "holdout_events": int(base.loc[te, "event_id"].nunique()),
        "holdout_r2": round(float(r2_score(y_te, pred)), 3),
        "holdout_mae_k": round(float(mean_absolute_error(y_te, pred)), 2),
        "holdout_mae_naive_mean_k": round(float(mean_absolute_error(y_te, naive)), 2),
        "residual_std_k": round(residual_std, 2),
        "anomaly_threshold": round(threshold, 3),
        "features": HEAT_FEATURES,
        "excluded_features": "valve command and coolant outlet temperature (they react to "
        "module temperature)",
        "top_feature_importance": [[k, round(float(v), 3)] for k, v in importances[:5]],
    }
    return Baseline(heat, iso, fill, threshold, residual_std, metrics)


def _scenario_stamp() -> dict:
    return {
        str(path): (path.stat().st_mtime_ns, path.stat().st_size)
        for path in (
            config.TELEMETRY_PARQUET,
            config.EVENTS_CSV,
            config.CASE_JSON,
            config.CALIBRATION_JSON,
        )
        if path.exists()
    }


@cases.locked
@lru_cache(maxsize=1)
def get_baseline() -> Baseline:
    """Load the saved models if they match the current scenario, else train and save."""
    from backend.analytics.tools import load_scenario

    scenario = load_scenario()
    stamp = _scenario_stamp()
    if model_file().exists():
        try:
            saved = joblib.load(model_file())
            if (
                saved.get("version") == MODEL_VERSION
                and saved.get("scenario_mtime") == stamp
            ):
                return Baseline(**saved["baseline"])
        except (
            OSError,
            EOFError,
            ValueError,
            KeyError,
            TypeError,
            pickle.UnpicklingError,
        ):
            pass  # An incomplete or incompatible derived model can be rebuilt.
    baseline = train(scenario)
    save(baseline, stamp)
    return baseline


def save(baseline: Baseline, stamp: dict) -> None:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Store plain components (not the dataclass) so the file loads from any entry point.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=config.MODEL_DIR, delete=False) as file:
            temporary = Path(file.name)
        joblib.dump(
            {
                "baseline": vars(baseline),
                "scenario_mtime": stamp,
                "version": MODEL_VERSION,
            },
            temporary,
        )
        os.replace(temporary, model_file())
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    write_json(metrics_file(), baseline.metrics, indent=2)


@cases.locked
@lru_cache(maxsize=1)
def scored_events() -> pd.DataFrame:
    """Every (event, module) with predicted rise, residual and anomaly score."""
    from backend.analytics.tools import load_scenario

    return get_baseline().score(build_features(load_scenario()))


def main() -> None:
    from backend.analytics.tools import load_scenario

    baseline = train(load_scenario())
    save(baseline, _scenario_stamp())
    print(json.dumps(baseline.metrics, indent=2))
    print(f"saved: {model_file()}")


if __name__ == "__main__":
    main()
