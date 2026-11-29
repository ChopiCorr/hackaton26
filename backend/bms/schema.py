"""Schema of the ``ev-bms-log`` JSON format (version 1.0).

One file holds what a workshop diagnostic export of a battery management system
(BMS) contains: the vehicle, the pack topology, the operating events (trips and
charging sessions), the diagnostic trouble codes with status and freeze frames,
and the sensor signals as time-aligned channels.

Every channel is addressed by ``name`` plus optional ``module``, ``cell`` and
``sensor``, so the format does not depend on how many modules or cells a pack has.
The full description with an example is in ``docs/BMS_FORMAT.md``.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FORMAT = "ev-bms-log"
VERSION = "1.0"

# Channel vocabulary: name -> (level, unit). Level says which address fields are used.
CHANNELS: dict[str, tuple[str, str]] = {
    "pack_current": ("pack", "A"),  # negative = discharge
    "pack_voltage": ("pack", "V"),
    "pack_soc": ("pack", "%"),
    "bms_range": ("pack", "km"),
    "coolant_inlet_temp": ("pack", "degC"),
    "ambient_temp": ("pack", "degC"),
    "vehicle_speed": ("pack", "km/h"),
    "elevation": ("pack", "m"),
    "power_limit": ("pack", "kW"),
    "charge_current_limit": ("pack", "A"),
    "module_temp": ("sensor", "degC"),
    "coolant_outlet_temp": ("module", "degC"),
    "valve_command": ("module", "%"),
    "balancing_active": ("module", "0/1"),
    "cell_voltage": ("cell", "V"),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TempSensor(_Strict):
    id: str = Field(description="sensor id within the module, e.g. t1")
    near_cell: int = Field(
        ge=1, description="cell position the sensor is mounted next to"
    )


class Module(_Strict):
    id: int = Field(ge=1)
    cells: int = Field(ge=1, description="cells in series in this module")
    temp_sensors: list[TempSensor]
    coolant_valve: bool = Field(description="module has its own coolant valve")
    coolant_outlet_sensor: bool = Field(
        description="coolant outlet temperature is measured"
    )
    layout_row: int | None = Field(
        None, ge=0, description="position in the pack drawing"
    )
    layout_col: int | None = Field(None, ge=0)
    coolant_order: int | None = Field(
        None, ge=1, description="order along the coolant loop"
    )


class Pack(_Strict):
    chemistry: str = Field(description="e.g. NMC")
    cell_capacity_ah: float = Field(gt=0)
    cells_in_series: int = Field(ge=1)
    nominal_energy_kwh: float | None = Field(None, gt=0)
    cooling: Literal["liquid", "refrigerant", "air"]
    modules: list[Module]

    @model_validator(mode="after")
    def _cells_add_up(self):
        ids = [m.id for m in self.modules]
        if len(set(ids)) != len(ids):
            raise ValueError("module ids must be unique")
        if sum(m.cells for m in self.modules) != self.cells_in_series:
            raise ValueError("cells of all modules must add up to cells_in_series")
        for m in self.modules:
            for s in m.temp_sensors:
                if s.near_cell > m.cells:
                    raise ValueError(f"module {m.id}: sensor {s.id} near missing cell")
        return self

    def module(self, module_id: int) -> Module:
        return next(m for m in self.modules if m.id == module_id)


class Vehicle(_Strict):
    id: str = Field(description="anonymised vehicle id (never a real VIN)")
    model: str
    model_year: int | None = None


class Source(_Strict):
    kind: Literal["synthetic", "vehicle", "bench"]
    description: str


class Event(_Strict):
    event_id: str
    type: Literal["trip", "dcfc", "ac"]
    start: datetime
    end: datetime
    route: str | None = None
    elevation_gain_m: float | None = None
    ambient_c: float | None = None
    soc_start_pct: float | None = None
    soc_end_pct: float | None = None
    gap_after_trip_min: float | None = None


class Occurrence(_Strict):
    t: datetime
    event_id: str | None = None
    detail: str | None = None


class Dtc(_Strict):
    code: str
    status: Literal["pending", "confirmed", "active", "history"]
    first_seen: datetime
    last_seen: datetime
    occurrences: int = Field(ge=1)
    module: int | None = None
    cell: int | None = None
    detail: str | None = None
    event_id: str | None = None
    freeze_frame: dict[str, float | None] | None = Field(
        None, description="pack-level values at first_seen, keyed by channel name"
    )
    occurrence_log: list[Occurrence] | None = Field(
        None, description="optional history of every occurrence (extended fault data)"
    )


class Channel(_Strict):
    name: str
    unit: str
    module: int | None = None
    cell: int | None = None
    sensor: str | None = None
    values: list[float | None]

    @model_validator(mode="after")
    def _known_and_addressed(self):
        if self.name not in CHANNELS:
            raise ValueError(f"unknown channel {self.name}")
        level, unit = CHANNELS[self.name]
        if self.unit != unit:
            raise ValueError(f"{self.name}: unit must be {unit}")
        need = {
            "pack": (False, False, False),
            "module": (True, False, False),
            "sensor": (True, False, True),
            "cell": (True, True, False),
        }[level]
        got = (self.module is not None, self.cell is not None, self.sensor is not None)
        if got != need:
            raise ValueError(
                f"{self.name}: wrong address fields for a {level}-level channel"
            )
        return self

    @property
    def key(self) -> tuple:
        return (self.name, self.module, self.cell, self.sensor)


class Signals(_Strict):
    sample_period_s: float | None = Field(
        None, gt=0, description="nominal; samples may vary"
    )
    t: list[datetime]
    event_id: list[str]
    channels: list[Channel]

    @model_validator(mode="after")
    def _aligned(self):
        n = len(self.t)
        if len(self.event_id) != n:
            raise ValueError("event_id must align with t")
        for c in self.channels:
            if len(c.values) != n:
                raise ValueError(
                    f"channel {c.key} has {len(c.values)} values, t has {n}"
                )
        keys = [c.key for c in self.channels]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate channel address")
        return self


class BmsLog(_Strict):
    format: Literal["ev-bms-log"]
    version: Literal["1.0"]
    created: datetime
    vehicle: Vehicle
    source: Source
    pack: Pack
    reported_on: datetime | None = Field(None, description="workshop visit date")
    customer_complaint: list[str] = []
    workshop_preliminary_diagnosis: str | None = None
    events: list[Event]
    dtcs: list[Dtc]
    signals: Signals

    @model_validator(mode="after")
    def _references(self):
        modules = {m.id: m for m in self.pack.modules}
        event_ids = {e.event_id for e in self.events}

        def check(where: str, module: int | None, cell: int | None, sensor=None):
            if module is None:
                return
            if module not in modules:
                raise ValueError(f"{where}: unknown module {module}")
            if cell is not None and not 1 <= cell <= modules[module].cells:
                raise ValueError(f"{where}: module {module} has no cell {cell}")
            if sensor is not None and sensor not in {
                s.id for s in modules[module].temp_sensors
            }:
                raise ValueError(f"{where}: module {module} has no sensor {sensor}")

        for d in self.dtcs:
            check(f"dtc {d.code}", d.module, d.cell)
            if d.event_id is not None and d.event_id not in event_ids:
                raise ValueError(f"dtc {d.code}: unknown event {d.event_id}")
            for o in d.occurrence_log or []:
                if o.event_id is not None and o.event_id not in event_ids:
                    raise ValueError(
                        f"dtc {d.code}: occurrence in unknown event {o.event_id}"
                    )
        for c in self.signals.channels:
            check(f"channel {c.name}", c.module, c.cell, c.sensor)
        unknown = set(self.signals.event_id) - event_ids
        if unknown:
            raise ValueError(f"signals reference unknown events: {sorted(unknown)[:5]}")
        return self
