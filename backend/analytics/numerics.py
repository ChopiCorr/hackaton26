"""Shared numerical operations for irregular, incomplete battery measurements."""

import numpy as np
import pandas as pd


def sample_durations(timestamps) -> np.ndarray:
    """Seconds preceding each sample; the first sample has no measured interval.

    Integrals use a right-endpoint approximation independently within each event.
    No interval is invented after the final timestamp or across event boundaries.
    """
    times = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).as_unit("ns")
    if times.hasnans:
        raise ValueError("Measurement timestamps must not be missing")
    delta = np.diff(times.asi8).astype(float) / 1e9
    if np.any(delta <= 0):
        raise ValueError("Measurement timestamps must increase within each event")
    return np.r_[0.0, delta] if len(times) else np.array([], dtype=float)


def cumulative_ah(current, timestamps) -> np.ndarray:
    """Net discharged Ah (positive on discharge, negative on regeneration)."""
    current = np.asarray(current, dtype=float)
    if not np.isfinite(current).all():
        raise ValueError("Current samples are required for Ah integration")
    return np.cumsum(-current * sample_durations(timestamps)) / 3600.0


def weighted_rms(current, durations) -> float:
    current, durations = np.asarray(current), np.asarray(durations)
    ok = np.isfinite(current) & (durations > 0)
    return (
        float(np.sqrt(np.average(current[ok] ** 2, weights=durations[ok])))
        if ok.any()
        else np.nan
    )


def event_durations(telemetry: pd.DataFrame) -> np.ndarray:
    weights = np.zeros(len(telemetry))
    for rows in telemetry.groupby("event_id", sort=False).indices.values():
        weights[rows] = sample_durations(telemetry["ts"].iloc[rows])
    return weights


def weighted_mean(values, weights) -> float:
    values, weights = np.asarray(values), np.asarray(weights)
    ok = np.isfinite(values) & (weights > 0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() else np.nan


def fit_current_offset(current, deviations) -> np.ndarray:
    """Fit offset + dR * current per cell using only that cell's valid samples."""
    current = np.asarray(current, dtype=float)
    deviations = np.asarray(deviations, dtype=float)
    coefficients = np.full((2, deviations.shape[1]), np.nan)
    for cell in range(deviations.shape[1]):
        ok = np.isfinite(current) & np.isfinite(deviations[:, cell])
        if ok.sum() < 20 or np.ptp(current[ok]) < 1.0:
            continue
        x = np.column_stack([np.ones(ok.sum()), current[ok]])
        coefficients[:, cell] = np.linalg.lstsq(x, deviations[ok, cell], rcond=None)[0]
    return coefficients


def capacity_deviation(ah, soc_offset, reference_ah: float) -> np.ndarray:
    """Capacity difference from reference, negative for a weaker cell.

    d(SOC_cell - SOC_reference)/dQ = 1/C_reference - 1/C_cell.
    """
    ah, soc_offset = np.asarray(ah), np.asarray(soc_offset)
    result = np.full(soc_offset.shape[1], np.nan)
    for cell in range(soc_offset.shape[1]):
        ok = np.isfinite(ah) & np.isfinite(soc_offset[:, cell])
        if ok.sum() < 20 or np.ptp(ah[ok]) <= 8.0:
            continue
        slope = np.polyfit(ah[ok], soc_offset[ok, cell], 1)[0]
        denominator = 1.0 - reference_ah * slope
        if denominator > 0:
            result[cell] = (1.0 / denominator - 1.0) * 100.0
    return result
