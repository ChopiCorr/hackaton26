"""Healthy-cell digital twin calibrated on the LG 18650HG2 laboratory data.

* Internal resistance R(T): measured from HPPC current steps at six chamber
  temperatures and fitted with an Arrhenius law ``R = R25 * exp(B * (1/T - 1/T25))``.
* Open-circuit voltage OCV(SOC): taken from the C/20 discharge at 25 °C, where the
  current is small enough that the terminal voltage approximates OCV.

The LG cell is a 3 Ah cylindrical NMC cell. Values are scaled to the 60 Ah BMW i3 cell by the
capacity ratio, which assumes the same chemistry and current density. This is an
explicit assumption, reported by the tools as a limitation.

The NASA PCoE summary provides a reference signature of genuinely aged cells
(resistance growth together with capacity fade).
"""

import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from backend.analytics import cases, config

T25_K = 298.15


@dataclass(frozen=True)
class Calibration:
    r25_lg_ohm: float
    arrhenius_b_k: float
    r_points: list[dict]  # measured R per temperature
    ocv_soc: list[float]
    ocv_v: list[float]
    nasa_aged_reference: dict

    def r_cell_ohm(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        """Healthy resistance of a 60 Ah cell at the given temperature."""
        t_k = np.asarray(temp_c, dtype=float) + 273.15
        r_lg = self.r25_lg_ohm * np.exp(self.arrhenius_b_k * (1.0 / t_k - 1.0 / T25_K))
        return r_lg * config.LG_CAPACITY_AH / config.CELL_CAPACITY_AH

    def r_ratio_to_25c(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        """Factor that converts a resistance measured at temp_c to its 25 °C equivalent."""
        t_k = np.asarray(temp_c, dtype=float) + 273.15
        return np.exp(-self.arrhenius_b_k * (1.0 / t_k - 1.0 / T25_K))

    def ocv(self, soc: np.ndarray | float) -> np.ndarray | float:
        return np.interp(np.clip(soc, 0.0, 1.0), self.ocv_soc, self.ocv_v)

    def docv_dsoc(self, soc: float) -> float:
        """OCV slope in V per unit SOC (used to convert voltage offsets to SOC offsets)."""
        s = float(np.clip(soc, 0.02, 0.98))
        return float((self.ocv(s + 0.02) - self.ocv(s - 0.02)) / 0.04)

    def soc_from_ocv(self, v: np.ndarray | float) -> np.ndarray | float:
        return np.interp(v, self.ocv_v, self.ocv_soc)


def _hppc_resistance(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    rows = []
    labels = con.sql(
        f"select distinct ambient_temp_label from '{config.LG_PARQUET}' where cycle_kind = 'HPPC'"
    ).fetchall()
    for (label,) in labels:
        d = con.sql(
            f"""select time_s, voltage_v, current_a, cell_temp_c from '{config.LG_PARQUET}'
                where cycle_kind = 'HPPC' and ambient_temp_label = '{label}' order by time_s"""
        ).df()
        dt = np.diff(d["time_s"].to_numpy())
        di = np.diff(d["current_a"].to_numpy())
        dv = np.diff(d["voltage_v"].to_numpy())
        step = (np.abs(di) > 1.0) & (
            dt < 1.5
        )  # instantaneous ohmic response to a pulse
        r = np.abs(dv[step] / di[step])
        r = r[(r > 0.005) & (r < 0.3)]
        if len(r) < 10:
            continue
        rows.append(
            {
                "temp_c": float(d["cell_temp_c"].median()),
                "r_ohm": float(np.median(r)),
                "n_pulses": len(r),
                "label": label,
            }
        )
    return pd.DataFrame(rows).sort_values("temp_c").reset_index(drop=True)


def _ocv_curve(con: duckdb.DuckDBPyConnection) -> tuple[np.ndarray, np.ndarray]:
    d = con.sql(
        f"""select time_s, voltage_v, current_a, ah from '{config.LG_PARQUET}'
            where cycle_name like '%C20DisCh_25degC%' and current_a < -0.05 order by time_s"""
    ).df()
    q = d["ah"].to_numpy() - d["ah"].iloc[0]
    soc = 1.0 + q / np.abs(q).max()  # 1 at the start of discharge, 0 at cut-off
    v = d["voltage_v"].to_numpy()
    grid = np.linspace(0.0, 1.0, 101)
    order = np.argsort(soc)
    v_grid = np.interp(grid, soc[order], v[order])
    # Enforce monotonicity so that the curve is invertible.
    v_grid = np.maximum.accumulate(v_grid)
    v_grid = v_grid + np.linspace(0, 1e-4, len(v_grid))
    return grid, v_grid


NASA_CLASSIC_CELLS = [
    "B0005",
    "B0006",
    "B0007",
    "B0018",
]  # 24 degC, cleanest aging runs


def _nasa_reference() -> dict:
    s = pd.read_csv(config.NASA_SUMMARY_CSV)
    ok = s[s["quality"] == "ok"]
    classic = ok[ok["battery"].isin(NASA_CLASSIC_CELLS)]
    faded = ok[ok["capacity_fade_pct"] >= 20]
    return {
        "source": "NASA PCoE Battery Data Set",
        "classic_24c_cells": {
            "cells": NASA_CLASSIC_CELLS,
            "capacity_fade_pct_median": round(
                float(classic["capacity_fade_pct"].median()), 1
            ),
            "re_growth_pct_median": round(float(classic["re_growth_pct"].median()), 1),
            "per_cell": [
                {
                    "cell": r.battery,
                    "capacity_fade_pct": round(float(r.capacity_fade_pct), 1),
                    "re_growth_pct": round(float(r.re_growth_pct), 1),
                }
                for r in classic.itertuples()
            ],
        },
        "all_cells_with_fade_over_20pct": {
            "n_cells": len(faded),
            "capacity_fade_pct_median": round(
                float(faded["capacity_fade_pct"].median()), 1
            ),
            "re_growth_pct_median": round(float(faded["re_growth_pct"].median()), 1),
        },
        "note": "Aged cells lose capacity; most also gain ohmic resistance.",
    }


def calibrate() -> Calibration:
    con = duckdb.connect()
    r = _hppc_resistance(con)
    inv_t = 1.0 / (r["temp_c"].to_numpy() + 273.15) - 1.0 / T25_K
    b, ln_r25 = np.polyfit(inv_t, np.log(r["r_ohm"].to_numpy()), 1)
    soc, v = _ocv_curve(con)
    return Calibration(
        r25_lg_ohm=float(np.exp(ln_r25)),
        arrhenius_b_k=float(b),
        r_points=r.round(5).to_dict(orient="records"),
        ocv_soc=soc.round(4).tolist(),
        ocv_v=v.round(5).tolist(),
        nasa_aged_reference=_nasa_reference(),
    )


def save_calibration(cal: Calibration) -> None:
    config.SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    config.CALIBRATION_JSON.write_text(
        json.dumps(asdict(cal), indent=2), encoding="utf-8"
    )


@cases.locked
@lru_cache(maxsize=1)
def load_calibration() -> Calibration:
    if config.CALIBRATION_JSON.exists():
        return Calibration(
            **json.loads(config.CALIBRATION_JSON.read_text(encoding="utf-8"))
        )
    cal = calibrate()
    save_calibration(cal)
    return cal
