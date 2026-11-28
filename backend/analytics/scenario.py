"""Synthetic multi-module battery scenario built on real BMW i3 driving cycles.

The BMW i3 dataset is pack-level: one current, one voltage, one battery temperature.
To investigate a cell-level complaint we need module and cell channels, so this module
replays the real trips (current, speed, elevation, ambient temperature) through a
96-cell digital twin calibrated on LG 18650HG2 laboratory data, and adds synthetic
charging sessions, BMS behaviour, sensor noise, and one injected fault.

Everything the agent may see is written to ``artifacts/scenario``:

* ``telemetry.parquet`` - time series per event (synthetic module/cell channels)
* ``events.csv``        - trip and charging-session log
* ``dtc_log.csv``       - BMS diagnostic trouble codes
* ``case.json``         - the customer complaint and the workshop's first diagnosis

The answer key is written to ``ground_truth.json`` and is never read by agent tools.

Run from the repository root::

    uv run python -m backend.analytics.scenario
"""

import json
import re
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from backend.analytics import config
from backend.analytics.cell_model import Calibration, calibrate, save_calibration

SEED = 26
DRIVE_DT_S = 5
CHARGE_DT_S = 5
SLOW_DT_S = 60

# --- Injected fault (hidden from the agent) ---
FAULT_MODULE = 3  # 1-based
FAULT_START_TRIP = "TripA06"  # in the 2020 replay
STUCK_VALVE_FRACTION = 0.04

# --- Modelling assumptions ---
HOTSPOT_CELL = 14  # 1-based position of the cell next to the module terminal busbar
HOTSPOT_GAIN = 0.45
HEAT_R_FACTOR = (
    2.5  # HPPC ohmic R underestimates total heat; polarization roughly doubles it
)
DCFC_CURRENT_A = 180.0  # ~70 kW charger
AC_CURRENT_A = 32.0  # ~11 kW wallbox
LIMP_DISCHARGE_A = -150.0  # reduced-power mode caps discharge at ~55 kW
# Parasitic (self-discharge / side-reaction) loss of every cell at 25 °C, doubling per
# 10 K. Accelerated so that the imbalance develops within the replayed window; the
# value is identical for all cells, so no cell is intrinsically defective.
PARASITIC_PER_H_25C = 0.008
BALANCING_PER_H = 0.004
WH_PER_KM = 150.0
PACK_KWH = 42.6

# --- Driver habits ---
DCFC_ELEVATION_GAIN_M = 45.0
DCFC_IF_SOC_BELOW = 0.65
DCFC_TARGET_SOC = 0.90
EMERGENCY_DCFC_SOC = 0.20
AC_IF_SOC_BELOW = 0.35
AC_TARGET_SOC = 0.95

N_MOD = config.N_MODULES
N_CPM = config.CELLS_PER_MODULE
CELL_COLS = [
    f"m{m}c{c:02d}_v" for m in range(1, N_MOD + 1) for c in range(1, N_CPM + 1)
]


def _parse_date(s: str) -> pd.Timestamp:
    m = re.match(r"(\d{4})[-_](\d{2})[-_](\d{2})_(\d{2})-(\d{2})-(\d{2})", s)
    return pd.Timestamp(*map(int, m.groups()))


@dataclass
class PackState:
    temp_c: np.ndarray  # module bulk temperature, shape (6,)
    soc_offset: np.ndarray  # per-cell SOC offset vs pack mean, shape (96,)
    soc: float = 0.9  # pack mean SOC (coulomb counting)
    latch_until: list = field(default_factory=lambda: [pd.Timestamp.min] * N_MOD)
    t: pd.Timestamp | None = None
    cell_tmax: float = 20.0


class Simulator:
    def __init__(self, cal: Calibration, rng: np.random.Generator):
        self.cal = cal
        self.rng = rng
        self.r_spread = 1.0 + rng.normal(
            0.0, 0.03, config.N_CELLS
        )  # manufacturing spread
        self.r_spread[(FAULT_MODULE - 1) * N_CPM + HOTSPOT_CELL - 1] = (
            1.01  # a typical cell
        )
        self.dtcs: list[dict] = []
        self.fault_start: pd.Timestamp | None = None
        j = np.arange(N_CPM)
        self.hotspot_shape = np.exp(-(((j - (HOTSPOT_CELL - 1)) / 1.2) ** 2))

    # ----------------------------------------------------------------- physics

    def _valve_fraction(self, cmd: np.ndarray, t: pd.Timestamp) -> np.ndarray:
        frac = cmd.copy()
        if self.fault_start is not None and t >= self.fault_start:
            frac[FAULT_MODULE - 1] = min(frac[FAULT_MODULE - 1], STUCK_VALVE_FRACTION)
        return frac

    def _cell_temps(
        self, temp_c: np.ndarray, t_in: float, flow_ratio: np.ndarray
    ) -> np.ndarray:
        """Module bulk temperature plus a busbar hot spot centred on cell 14.

        When coolant stagnates (flow ratio << 1) it no longer spreads the terminal heat
        along the module, so the hot spot grows with the module's excess over the inlet.
        """
        excess = np.maximum(temp_c - t_in, 0.0)
        amp = (0.04 + HOTSPOT_GAIN * (1.0 - np.minimum(flow_ratio, 1.0))) * excess
        return (temp_c[:, None] + amp[:, None] * self.hotspot_shape[None, :]).ravel()

    def step(
        self, st: PackState, t, dt, current_a, ambient_c, pump_on, balancing_allowed
    ) -> dict:
        t_in = float(np.clip(ambient_c - 3.0, 18.0, 26.0)) if pump_on else ambient_c
        cmd = (
            np.clip((st.temp_c - 22.0) / 6.0, 0.15, 1.0) if pump_on else np.zeros(N_MOD)
        )
        frac = self._valve_fraction(cmd, t)
        mdot = frac * config.COOLANT_MDOT_CP_MAX_W_PER_K
        eff = np.where(
            mdot > 0,
            1.0 - np.exp(-config.COOLANT_UA_W_PER_K / np.maximum(mdot, 1e-6)),
            0.0,
        )
        cell_t = self._cell_temps(st.temp_c, t_in, frac / 0.15)
        st.cell_tmax = float(cell_t.max())
        r_cell = self.cal.r_cell_ohm(cell_t) * self.r_spread
        r_heat = HEAT_R_FACTOR * r_cell + config.INTERCONNECT_OHM
        q_gen = (current_a**2 * r_heat).reshape(N_MOD, N_CPM).sum(axis=1)
        d_temp = (
            q_gen
            - mdot * eff * (st.temp_c - t_in)
            - config.AMBIENT_G_W_PER_K * (st.temp_c - ambient_c)
        ) / config.MODULE_HEAT_CAPACITY_J_PER_K
        st.temp_c = st.temp_c + d_temp * dt
        coolant_out = np.where(mdot > 0, t_in + eff * (st.temp_c - t_in), st.temp_c)

        # Coulomb counting (BMW sign convention: current < 0 = discharge).
        st.soc = float(
            np.clip(
                st.soc + current_a * dt / 3600.0 / config.CELL_CAPACITY_AH, 0.0, 1.0
            )
        )
        # Parasitic loss: identical kinetics for every cell, Arrhenius in cell temperature.
        k = PARASITIC_PER_H_25C * 2.0 ** ((cell_t - 25.0) / 10.0) / 3600.0
        st.soc_offset = st.soc_offset - k * dt

        # BMS thermal latch and passive balancing within each module.
        mod_cell_max = cell_t.reshape(N_MOD, N_CPM).max(axis=1)
        balancing = np.zeros(N_MOD, dtype=int)
        for m in range(N_MOD):
            if mod_cell_max[m] >= config.THERMAL_LATCH_TEMP_C:
                if st.latch_until[m] < t:
                    self._dtc(
                        t,
                        "MODULE_TEMP_HIGH",
                        m + 1,
                        None,
                        f"max cell {mod_cell_max[m]:.1f} degC",
                    )
                st.latch_until[m] = t + pd.Timedelta(hours=config.THERMAL_LATCH_HOURS)
            if (
                balancing_allowed
                and mod_cell_max[m] < config.BALANCING_MAX_TEMP_C
                and t > st.latch_until[m]
            ):
                sl = slice(m * N_CPM, (m + 1) * N_CPM)
                block = st.soc_offset[sl]
                floor = block.min()
                bleed = np.minimum(block - floor, BALANCING_PER_H * dt / 3600.0)
                st.soc_offset[sl] = block - np.where(block - floor > 0.0005, bleed, 0.0)
                balancing[m] = 1
        st.soc_offset = st.soc_offset - st.soc_offset.mean()

        soc_cells = np.clip(st.soc + st.soc_offset, 0.0, 1.0)
        v = self.cal.ocv(soc_cells) + current_a * r_cell
        v_meas = np.round(v + self.rng.normal(0.0, 0.0015, v.shape), 3)

        row = {
            "ts": t,
            "pack_current_a": round(float(current_a), 2),
            "pack_voltage_v": round(float(v_meas.sum()), 2),
            "pack_soc_pct": round(st.soc * 100, 2),
            # Usable energy is limited by the lowest cell, so the BMS range follows it.
            "bms_range_km": round(
                float(max(soc_cells.min(), 0.0) * PACK_KWH * 1000 / WH_PER_KM), 1
            ),
            "coolant_in_c": self._sensor(t_in),
            "ambient_c": round(float(ambient_c), 1),
        }
        for m in range(N_MOD):
            base = m * N_CPM
            row[f"mod{m + 1}_t1_c"] = self._sensor(cell_t[base + 1])
            row[f"mod{m + 1}_t2_c"] = self._sensor(cell_t[base + HOTSPOT_CELL - 1])
            row[f"mod{m + 1}_valve_cmd_pct"] = round(float(cmd[m] * 100), 1)
            row[f"mod{m + 1}_coolant_out_c"] = (
                self._sensor(coolant_out[m]) if pump_on else np.nan
            )
            row[f"mod{m + 1}_balancing"] = int(balancing[m])
        row.update(zip(CELL_COLS, v_meas.tolist(), strict=True))
        st.t = t
        return row

    def _sensor(self, value: float) -> float:
        if self.rng.random() < 0.002:
            return float("nan")  # occasional dropped CAN frame
        return (
            round((value + self.rng.normal(0.0, 0.3)) * 2.0) / 2.0
        )  # 0.5 degC resolution

    def _dtc(self, t, code, module, cell, detail):
        self.dtcs.append(
            {"ts": t, "code": code, "module": module, "cell": cell, "detail": detail}
        )

    def _park(self, st: PackState, t: pd.Timestamp, ambient_c: float) -> None:
        """Unlogged parking: passive cooling and parasitic loss in 10-minute steps.

        Heat leaves through the module housing; where coolant stagnates, the terminal
        region (cell 14) stays the warmest part of the module while it cools down.
        """
        if st.t is None:
            return
        gap = (t - st.t).total_seconds()
        tau = config.MODULE_HEAT_CAPACITY_J_PER_K / config.AMBIENT_G_W_PER_K
        step = 600.0
        while gap > 0:
            dt = min(step, gap)
            # A healthy cold plate still spreads heat at rest; only the module with the
            # stuck valve keeps stagnant coolant, so only there the hot spot persists.
            flow_ratio = (
                self._valve_fraction(
                    np.full(N_MOD, 0.15), st.t + pd.Timedelta(seconds=1)
                )
                / 0.15
            )
            cell_t = self._cell_temps(st.temp_c, ambient_c, flow_ratio)
            k = PARASITIC_PER_H_25C * 2.0 ** ((cell_t - 25.0) / 10.0) / 3600.0
            st.soc_offset = st.soc_offset - k * dt
            st.soc_offset = st.soc_offset - st.soc_offset.mean()
            st.temp_c = ambient_c + (st.temp_c - ambient_c) * np.exp(-dt / tau)
            gap -= dt
            if np.abs(st.temp_c - ambient_c).max() < 0.5:
                break  # uniform temperature: no further relative drift

    # ----------------------------------------------------------------- events

    def _deviation_dtc(self, window: list[dict]) -> bool:
        """CELL_VOLTAGE_DEVIATION: a cell > 40 mV from its module median for 30 s."""
        v = np.array([[r[c] for c in CELL_COLS] for r in window]).reshape(
            len(window), N_MOD, N_CPM
        )
        dev = (v - np.median(v, axis=2, keepdims=True)) * 1000
        persistent = (np.abs(dev) > config.DEVIATION_DTC_MV).all(axis=0)
        if not persistent.any():
            return False
        m, c = np.argwhere(persistent)[0]
        self._dtc(
            window[-1]["ts"],
            "CELL_VOLTAGE_DEVIATION",
            int(m) + 1,
            int(c) + 1,
            f"{dev[-1, m, c]:.0f} mV vs module median",
        )
        return True

    def run_trip(
        self, st: PackState, trip_df: pd.DataFrame, start, event_id
    ) -> list[dict]:
        ambient = float(trip_df["ambient_temperature_c"].mean())
        self._park(st, start, ambient)
        if st.t is None or (start - st.t).total_seconds() > 3 * 3600:
            st.temp_c = float(
                trip_df["battery_temperature_c"].iloc[0]
            ) + self.rng.normal(0, 0.3, N_MOD)
        rows, limp = [], False
        win = 30 // DRIVE_DT_S
        for r in trip_df.itertuples():
            t = start + pd.Timedelta(seconds=float(r.t_rel))
            i = (
                max(r.battery_current_a, LIMP_DISCHARGE_A)
                if limp
                else r.battery_current_a
            )
            row = self.step(st, t, DRIVE_DT_S, i, r.ambient_temperature_c, True, False)
            row.update(
                event_id=event_id,
                event_type="trip",
                speed_kmh=round(r.velocity_km_per_h, 1),
                elevation_m=round(r.elevation_m, 1),
                power_limit_kw=55.0 if limp else 120.0,
                charge_limit_a=np.nan,
            )
            rows.append(row)
            if (
                not limp
                and len(rows) >= win
                and len(rows) % 2 == 0
                and self._deviation_dtc(rows[-win:])
            ):
                limp = True
                self._dtc(
                    t, "POWER_LIMIT_ACTIVE", None, None, "reduced power mode, 55 kW"
                )
        return rows

    def run_charge(
        self, st: PackState, kind: str, start, target, ambient, event_id
    ) -> list[dict]:
        self._park(st, start, ambient)
        rows, t = [], start
        dt = CHARGE_DT_S if kind == "dcfc" else SLOW_DT_S
        derated_logged = False
        while st.soc < target:
            if kind == "dcfc":
                taper = np.clip((st.soc - 0.8) / (target - 0.8), 0.0, 1.0)
                i = DCFC_CURRENT_A * (1.0 - 0.75 * taper)
                if st.cell_tmax >= config.THERMAL_LATCH_TEMP_C:
                    i = min(i, 40.0)
                elif st.cell_tmax >= config.CHARGE_DERATE_TEMP_C:
                    i = min(i, 90.0)
                if st.cell_tmax >= config.CHARGE_DERATE_TEMP_C and not derated_logged:
                    self._dtc(
                        t,
                        "CHARGE_CURRENT_DERATED",
                        None,
                        None,
                        f"{i:.0f} A at max cell {st.cell_tmax:.1f} degC",
                    )
                    derated_logged = True
            else:
                i = AC_CURRENT_A
            row = self.step(st, t, dt, i, ambient, True, kind == "ac" and st.soc > 0.85)
            row.update(
                event_id=event_id,
                event_type=kind,
                speed_kmh=0.0,
                elevation_m=np.nan,
                power_limit_kw=np.nan,
                charge_limit_a=round(float(i), 1),
            )
            rows.append(row)
            t += pd.Timedelta(seconds=dt)
        # Post-charge rest: pump runs 15 min, balancing allowed where temperatures permit.
        for k in range(60):
            row = self.step(st, t, SLOW_DT_S, 0.0, ambient, k < 15, True)
            row.update(
                event_id=event_id,
                event_type=f"{kind}_rest",
                speed_kmh=0.0,
                elevation_m=np.nan,
                power_limit_kw=np.nan,
                charge_limit_a=0.0,
            )
            rows.append(row)
            t += pd.Timedelta(seconds=SLOW_DT_S)
        return rows


def _load_trips() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    summary = con.sql(f"select * from '{config.BMW_TRIPS_CSV}'").df()
    data = con.sql(
        f"""select trip, floor(time_s / {DRIVE_DT_S}) as bucket,
                   avg(time_s) as time_s, avg(battery_current_a) as battery_current_a,
                   avg(velocity_km_per_h) as velocity_km_per_h, avg(elevation_m) as elevation_m,
                   avg(ambient_temperature_c) as ambient_temperature_c,
                   avg(battery_temperature_c) as battery_temperature_c
            from '{config.BMW_PARQUET}' group by all order by trip, bucket"""
    ).df()
    data = data.dropna(subset=["battery_current_a"]).ffill()
    data["t_rel"] = data.groupby("trip")["time_s"].transform(lambda s: s - s.iloc[0])
    summary["start"] = summary["date"].map(_parse_date)
    # Synthetic calendar: summer 2019 (A trips, real dates), winter 2019/20 (B trips,
    # real dates), then summer 2020 in which the commuter repeats the 2019 summer routes
    # (A trips replayed 366 days later). The repeat gives like-for-like comparisons.
    replay = summary[summary["season"] == "summer"].copy()
    replay["start"] = replay["start"] + pd.Timedelta(days=366)
    replay["replay"] = True
    summary["replay"] = False
    summary = pd.concat([summary, replay], ignore_index=True)
    summary = summary.sort_values(["start", "trip"]).reset_index(drop=True)
    return summary, data


def build(seed: int = SEED) -> dict:
    cal = calibrate()
    save_calibration(cal)
    rng = np.random.default_rng(seed)
    sim = Simulator(cal, rng)
    summary, data = _load_trips()
    st = PackState(
        temp_c=np.full(N_MOD, 15.0), soc_offset=rng.normal(0.0, 0.002, config.N_CELLS)
    )

    events, rows = [], []
    prev_end = None
    for k, trip in summary.iterrows():
        start = trip["start"]
        if prev_end is not None and start < prev_end + pd.Timedelta(minutes=5):
            start = prev_end + pd.Timedelta(minutes=10)
        if trip["replay"] and trip["trip"] == FAULT_START_TRIP:
            sim.fault_start = start - pd.Timedelta(hours=12)
        tdf = data[data["trip"] == trip["trip"]]
        eid = f"E{len(events) + 1:03d}"
        soc0 = st.soc
        trip_rows = sim.run_trip(st, tdf, start, eid)
        rows += trip_rows
        end = trip_rows[-1]["ts"]
        ambient = round(float(tdf["ambient_temperature_c"].mean()), 1)
        events.append(
            {
                "event_id": eid,
                "type": "trip",
                "source": trip["trip"],
                "route": trip["trip"].replace("Trip", "R-"),
                "start": start,
                "end": end,
                "elevation_gain_m": round(float(trip["elevation_gain_m"]), 1),
                "ambient_c": ambient,
                "soc_start_pct": round(soc0 * 100, 1),
                "soc_end_pct": round(st.soc * 100, 1),
                "gap_after_trip_min": np.nan,
            }
        )
        prev_end = end

        nxt = (
            summary["start"].iloc[k + 1]
            if k + 1 < len(summary)
            else end + pd.Timedelta(days=1)
        )
        last_of_day = nxt.normalize() != end.normalize()
        kind = None
        hill = trip["elevation_gain_m"] >= DCFC_ELEVATION_GAIN_M
        if (hill and st.soc < DCFC_IF_SOC_BELOW) or st.soc < EMERGENCY_DCFC_SOC:
            kind, gap, target = "dcfc", float(rng.uniform(4, 10)), DCFC_TARGET_SOC
        elif last_of_day and st.soc < AC_IF_SOC_BELOW:
            kind, gap, target = "ac", float(rng.uniform(60, 120)), AC_TARGET_SOC
        if kind:
            cstart = end + pd.Timedelta(minutes=gap)
            ceid = f"E{len(events) + 1:03d}"
            soc_c0 = st.soc
            crows = sim.run_charge(st, kind, cstart, target, ambient, ceid)
            rows += crows
            events.append(
                {
                    "event_id": ceid,
                    "type": kind,
                    "source": "synthetic",
                    "start": cstart,
                    "end": crows[-1]["ts"],
                    "elevation_gain_m": np.nan,
                    "ambient_c": ambient,
                    "soc_start_pct": round(soc_c0 * 100, 1),
                    "soc_end_pct": round(st.soc * 100, 1),
                    "gap_after_trip_min": round(gap, 1),
                }
            )
            prev_end = crows[-1]["ts"]

    tel = pd.DataFrame(rows)
    ev = pd.DataFrame(events)
    dtc = pd.DataFrame(sim.dtcs, columns=["ts", "code", "module", "cell", "detail"])
    dtc = dtc.merge(tel[["ts", "event_id"]].drop_duplicates("ts"), on="ts", how="left")
    dtc = dtc.sort_values("ts").reset_index(drop=True)

    config.SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    float_cols = tel.select_dtypes("float64").columns
    tel[float_cols] = tel[float_cols].astype("float32")
    tel.to_parquet(config.TELEMETRY_PARQUET, index=False)
    ev.to_csv(config.EVENTS_CSV, index=False)
    dtc.to_csv(config.DTC_CSV, index=False)
    case = _case_file(tel, ev, dtc)
    config.CASE_JSON.write_text(
        json.dumps(case, indent=2, default=str), encoding="utf-8"
    )
    config.GROUND_TRUTH_JSON.write_text(
        json.dumps(_ground_truth(sim, ev), indent=2, default=str), encoding="utf-8"
    )
    return {
        "telemetry_rows": len(tel),
        "events": len(ev),
        "dtcs": len(dtc),
        "case": case,
    }


def _case_file(tel: pd.DataFrame, ev: pd.DataFrame, dtc: pd.DataFrame) -> dict:
    """What the workshop knows when the car arrives: symptoms only, no root cause."""
    trips = ev[ev["type"] == "trip"]
    drive = tel[tel["event_type"] == "trip"]

    def full_range(ids) -> int:
        d = drive[drive["event_id"].isin(ids)]
        return round(
            float((d["bms_range_km"] / d["pack_soc_pct"].clip(lower=5)).median() * 100)
        )

    dev = dtc[dtc["code"] == "CELL_VOLTAGE_DEVIATION"]
    flagged = dev.iloc[-1] if len(dev) else None
    m = int(flagged["module"]) if flagged is not None else None
    c = int(flagged["cell"]) if flagged is not None else None
    return {
        "vehicle": "BEV, 96s NMC pack, 6 liquid-cooled modules x 16 cells (synthetic topology)",
        "reported_on": str(trips["end"].iloc[-1].date()),
        "customer_complaint": [
            "Displayed range has dropped noticeably over the last weeks.",
            "Car went into reduced power ('turtle') mode during recent drives.",
        ],
        "symptoms_observed_by_workshop": {
            "range_at_100pct_km_first_10_trips_vs_last_5": [
                full_range(trips["event_id"].iloc[:10]),
                full_range(trips["event_id"].iloc[-5:]),
            ],
            "dtc_counts": dtc["code"].value_counts().to_dict(),
            "flagged_cell": {"module": m, "cell": c} if flagged is not None else None,
            "last_cell_deviation_dtc": str(flagged["ts"])
            if flagged is not None
            else None,
        },
        "workshop_preliminary_diagnosis": (
            f"BMS reports a voltage deviation on module {m} cell {c}; cell degradation is "
            f"suspected. Quoted repair: replace module {m}."
        ),
        "data_available": {
            "events": "trip and charging-session log",
            "telemetry": "module temperatures (2 sensors per module), coolant inlet and "
            "per-module outlet temperature, valve command, balancing flag, 96 cell voltages",
            "dtc_log": "BMS diagnostic trouble codes with timestamps",
            "calibration": "healthy-cell R(T) and OCV(SOC) from LG 18650HG2; NASA aging reference",
        },
    }


def _ground_truth(sim: Simulator, ev: pd.DataFrame) -> dict:
    after = ev[(ev["type"] == "dcfc") & (ev["start"] >= sim.fault_start)]
    return {
        "root_cause": "Coolant valve of module 3 stuck nearly closed",
        "fault_module": FAULT_MODULE,
        "fault_start": sim.fault_start,
        "stuck_valve_fraction": STUCK_VALVE_FRACTION,
        "trigger": "DC fast charging right after trips with large elevation gain",
        "mechanism": [
            "Low coolant flow through module 3 -> poor heat removal under high current",
            "Hot spot at cell 14 (terminal busbar) when coolant stagnates",
            "BMS thermal latch disables balancing of module 3 for 72 h after >47 degC",
            "Faster temperature-driven parasitic loss at the hot spot -> SOC offset of cell 14",
            "SOC offset -> voltage deviation DTC -> reduced power mode and lower range estimate",
        ],
        "cell_14_health": "Healthy: same parasitic kinetics, R within manufacturing spread",
        "false_hypothesis": "Cell 14 degradation (would need higher R and lower capacity)",
        "scenario_constants": {
            "parasitic_per_h_25c": PARASITIC_PER_H_25C,
            "balancing_per_h": BALANCING_PER_H,
            "hotspot_gain": HOTSPOT_GAIN,
            "note": "Parasitic kinetics accelerated to develop within the replayed window.",
        },
        "dcfc_events_after_fault": after["event_id"].tolist(),
    }


def main() -> None:
    result = build()
    print(json.dumps({k: v for k, v in result.items() if k != "case"}, indent=2))
    print(json.dumps(result["case"], indent=2, default=str))


if __name__ == "__main__":
    main()
