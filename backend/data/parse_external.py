"""
Parse external datasets into analysis-ready tables.

BMW i3 (TUM, 70 trips)  data/raw/bmw_i3/Trip*.csv + Overview.xlsx
  -> data/processed/bmw_i3.parquet        all trips, resampled to --hz (default 1 Hz)
  -> data/processed/bmw_i3_trips.csv      per-trip summary + thermal features

NASA PCoE Battery Aging  data/raw/nasa_battery/*.zip (with .mat inside)
  -> data/processed/nasa_capacity.csv     capacity per discharge cycle
  -> data/processed/nasa_impedance.csv    Re, Rct per impedance measurement
  -> data/processed/nasa_aging_summary.csv  resistance growth and capacity fade per cell

Run from the repository root (DATA_DIR defaults to ./data):
  python -m backend.data.parse_external
  python -m backend.data.parse_external --only bmw
  python -m backend.data.parse_external --only nasa
  python -m backend.data.parse_external --hz 10      # no BMW resampling
"""

import argparse
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

# errors that mean a broken or unexpected file, not a bug in this script
READ_ERRORS = (
    OSError,
    KeyError,
    ValueError,
    TypeError,
    IndexError,
    NotImplementedError,
    StopIteration,
    sio.matlab.MatReadError,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"


def snake(name: str) -> str:
    # "Battery Temperature [°C]" -> "battery_temperature_c"
    name = name.strip().replace("°", "").replace("+500", "plus500")
    name = re.sub(r"[\[\]\(\)]", " ", name)
    name = name.replace("/", "_per_").replace("^2", "2").replace("%", "pct")
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return name


# ---------------------------------------------------------------- BMW i3


def read_bmw_trip(path: Path, hz: float) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", encoding="latin1")
    df.columns = [snake(c) for c in df.columns]
    # duplicate column names (winter files have "Temperature Vent right" twice)
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    if hz < 10:
        bucket = (df["time_s"] * hz).round().astype(int)
        df = df.groupby(bucket).mean(numeric_only=True).reset_index(drop=True)
    df.insert(0, "trip", path.stem)
    df.insert(1, "season", "summer" if path.stem.startswith("TripA") else "winter")
    return df


def bmw_trip_features(df: pd.DataFrame) -> pd.Series:
    t = df["time_s"].to_numpy()
    dt = np.diff(t, prepend=t[0])
    i = df["battery_current_a"].to_numpy()
    p_kw = df["battery_voltage_v"].to_numpy() * i / 1000
    elev = df["elevation_m"].to_numpy()
    d_elev = np.diff(elev, prepend=elev[0])
    temp = df["battery_temperature_c"]
    return pd.Series(
        {
            "duration_min": (t[-1] - t[0]) / 60,
            "ambient_mean_c": df["ambient_temperature_c"].mean(),
            "batt_temp_start_c": temp.iloc[0],
            "batt_temp_end_c": temp.iloc[-1],
            "batt_temp_max_c": df["max_battery_temperature_c"].max(),
            "batt_temp_rise_c": temp.iloc[-1] - temp.iloc[0],
            # current < 0 = discharge (same as VED)
            "discharge_ah": float(np.sum(np.clip(-i, 0, None) * dt) / 3600),
            "regen_ah": float(np.sum(np.clip(i, 0, None) * dt) / 3600),
            "current_rms_a": float(np.sqrt(np.sum(i**2 * dt) / max(t[-1] - t[0], 1))),
            # Joule heating proxy: integral of I^2 dt, kA^2*s
            "i2t_ka2s": float(np.sum(i**2 * dt) / 1e6),
            "power_max_discharge_kw": float(-np.min(p_kw)),
            "elevation_gain_m": float(np.sum(np.clip(d_elev, 0, None))),
            "elevation_loss_m": float(-np.sum(np.clip(d_elev, None, 0))),
            "speed_mean_kmh": df["velocity_km_per_h"].mean(),
            "soc_start_pct": df["soc_pct"].iloc[0],
            "soc_end_pct": df["soc_pct"].iloc[-1],
        }
    )


def parse_bmw(hz: float) -> None:
    src = RAW / "bmw_i3"
    files = sorted(src.glob("Trip*.csv"))
    if not files:
        print("BMW i3: no Trip*.csv in data/raw/bmw_i3, skipping")
        return
    print(f"BMW i3: {len(files)} trips")
    trips, feats = [], []
    for f in files:
        df = read_bmw_trip(f, hz)
        trips.append(df)
        feats.append(bmw_trip_features(df).rename(f.stem))
        print(f"  {f.stem}: {len(df)} rows")

    data = pd.concat(trips, ignore_index=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    data.to_parquet(PROCESSED / "bmw_i3.parquet", index=False)

    summary = pd.DataFrame(feats).rename_axis("trip").reset_index()
    overview = RAW / "bmw_i3" / "Overview.xlsx"
    if overview.exists():
        ov = pd.read_excel(overview).dropna(subset=["Trip"])
        ov = ov.loc[:, ~ov.columns.astype(str).str.startswith("Unnamed")]
        ov.columns = [snake(str(c)) for c in ov.columns]
        keep = [
            "trip",
            "date",
            "route_per_area",
            "weather",
            "target_cabin_temperature",
            "distance_km",
            "fan",
            "note",
        ]
        summary = summary.merge(ov[[c for c in keep if c in ov]], on="trip", how="left")
    summary.insert(
        1,
        "season",
        np.where(summary["trip"].str.startswith("TripA"), "summer", "winter"),
    )
    summary.to_csv(PROCESSED / "bmw_i3_trips.csv", index=False)

    # rough heating calibration on summer trips (in winter the battery heater distorts it)
    ok = (summary["i2t_ka2s"] > 0) & (summary["season"] == "summer")
    if ok.sum() < 2:
        print(
            f"  -> bmw_i3.parquet: {len(data)} rows ({hz:g} Hz), bmw_i3_trips.csv: {len(summary)} trips"
        )
        return
    k = np.polyfit(summary.loc[ok, "i2t_ka2s"], summary.loc[ok, "batt_temp_rise_c"], 1)
    print(
        f"  -> bmw_i3.parquet: {len(data)} rows ({hz:g} Hz), bmw_i3_trips.csv: {len(summary)} trips"
    )
    print(
        f"  battery heating (summer) ≈ {k[0]:.3f} °C per kA²·s (+{k[1]:.2f} °C); 1 °C sensor resolution, rough estimate"
    )


# ---------------------------------------------------------------- NASA


def extract_nasa_mats() -> list:
    src = RAW / "nasa_battery"
    if not src.is_dir():
        return []
    out = src / "_mat"
    out.mkdir(parents=True, exist_ok=True)
    for z in sorted(src.glob("*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    base = Path(name).name
                    if (
                        base.lower().endswith((".mat", ".txt"))
                        and not (out / base).exists()
                    ):
                        (out / base).write_bytes(zf.read(name))
        except zipfile.BadZipFile:
            print(f"  {z.name}: not a valid zip archive, skipping")
    return sorted(out.glob("B*.mat"))


def scalar(v) -> float:
    v = np.asarray(v).ravel()
    if v.size == 0:
        return np.nan
    x = v[0]
    return float(np.abs(x)) if np.iscomplexobj(x) else float(x)


CAP_COLS = [
    "battery",
    "cycle_index",
    "discharge_n",
    "ambient_c",
    "capacity_ah",
    "temp_max_c",
    "duration_s",
]
IMP_COLS = ["battery", "cycle_index", "impedance_n", "ambient_c", "re_ohm", "rct_ohm"]


def parse_nasa_cell(path: Path):
    m = sio.loadmat(path, simplify_cells=True)
    key = next(k for k in m if not k.startswith("__"))
    cycles = m[key]["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]
    cap, imp = [], []
    n_dis = n_imp = 0
    for idx, c in enumerate(cycles):
        d = c.get("data", {}) or {}
        if c["type"] == "discharge" and "Capacity" in d:
            n_dis += 1
            temp = np.asarray(d.get("Temperature_measured", np.nan), dtype=float)
            cap.append(
                {
                    "battery": key,
                    "cycle_index": idx,
                    "discharge_n": n_dis,
                    "ambient_c": c.get("ambient_temperature"),
                    "capacity_ah": scalar(d["Capacity"]),
                    "temp_max_c": np.nanmax(temp) if temp.size else np.nan,
                    "duration_s": scalar(np.asarray(d.get("Time", [np.nan]))[-1:]),
                }
            )
        elif c["type"] == "impedance" and "Re" in d:
            n_imp += 1
            imp.append(
                {
                    "battery": key,
                    "cycle_index": idx,
                    "impedance_n": n_imp,
                    "ambient_c": c.get("ambient_temperature"),
                    "re_ohm": scalar(d["Re"]),
                    "rct_ohm": scalar(d["Rct"]),
                }
            )
    return pd.DataFrame(cap), pd.DataFrame(imp)


def parse_nasa() -> None:
    mats = extract_nasa_mats()
    if not mats:
        print("NASA: no .mat/.zip in data/raw/nasa_battery, skipping")
        return
    print(f"NASA: {len(mats)} cells")
    caps, imps = [], []
    for f in mats:
        try:
            c, i = parse_nasa_cell(f)
        except READ_ERRORS as e:
            print(f"  {f.stem}: failed to parse ({type(e).__name__}: {e})")
            continue
        caps.append(c)
        imps.append(i)
        print(f"  {f.stem}: {len(c)} discharges, {len(i)} impedance measurements")
    caps = [c for c in caps if not c.empty]
    imps = [i for i in imps if not i.empty]
    if not caps and not imps:
        print("NASA: no cell could be parsed, skipping")
        return
    cap = pd.concat(caps, ignore_index=True) if caps else pd.DataFrame(columns=CAP_COLS)
    imp = pd.concat(imps, ignore_index=True) if imps else pd.DataFrame(columns=IMP_COLS)

    # outliers: zero/negative/absurd resistances
    imp = imp[
        (imp["re_ohm"] > 0)
        & (imp["re_ohm"] < 1)
        & (imp["rct_ohm"] > 0)
        & (imp["rct_ohm"] < 1)
    ]
    cap = cap[(cap["capacity_ah"] > 0.1) & (cap["capacity_ah"] < 3)]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    cap.to_csv(PROCESSED / "nasa_capacity.csv", index=False)
    imp.to_csv(PROCESSED / "nasa_impedance.csv", index=False)

    def first_last(df, col, n=3):
        return pd.Series(
            {
                f"{col}_start": df[col].head(n).median(),
                f"{col}_end": df[col].tail(n).median(),
            }
        )

    rows = []
    for b in sorted(set(cap["battery"]) | set(imp["battery"])):
        r = {"battery": b}
        cb, ib = cap[cap["battery"] == b], imp[imp["battery"] == b]
        if len(cb):
            r["ambient_c"] = cb["ambient_c"].median()
            r["discharges"] = len(cb)
            r.update(first_last(cb, "capacity_ah"))
        if len(ib):
            r.update(first_last(ib, "re_ohm"))
            r.update(first_last(ib, "rct_ohm"))
        rows.append(r)
    s = pd.DataFrame(rows)
    if "capacity_ah_start" in s:
        s["capacity_fade_pct"] = 100 * (
            1 - s["capacity_ah_end"] / s["capacity_ah_start"]
        )
    if "re_ohm_start" in s:
        s["re_growth_pct"] = 100 * (s["re_ohm_end"] / s["re_ohm_start"] - 1)
        s["r_total_growth_pct"] = 100 * (
            (s["re_ohm_end"] + s["rct_ohm_end"])
            / (s["re_ohm_start"] + s["rct_ohm_start"])
            - 1
        )
    # some NASA cells are noisy (gaps, temperature changes mid-test): flag them
    s["quality"] = "noisy"
    if "capacity_fade_pct" in s and "re_growth_pct" in s:
        ok = (
            s["capacity_fade_pct"].between(5, 60)
            & (s["re_growth_pct"] > -5)
            & (s["discharges"] >= 20)
        )
        s.loc[ok, "quality"] = "ok"
    s.to_csv(PROCESSED / "nasa_aging_summary.csv", index=False)
    print(
        f"  -> nasa_capacity.csv: {len(cap)}, nasa_impedance.csv: {len(imp)}, nasa_aging_summary.csv: {len(s)} cells"
    )
    cols = [
        c
        for c in [
            "battery",
            "ambient_c",
            "discharges",
            "capacity_fade_pct",
            "re_growth_pct",
            "r_total_growth_pct",
            "quality",
        ]
        if c in s
    ]
    print(s[cols].round(1).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["bmw", "nasa"])
    p.add_argument(
        "--hz", type=float, default=1.0, help="BMW i3 sample rate (native 10 Hz)"
    )
    args = p.parse_args()
    if args.only in (None, "bmw"):
        parse_bmw(args.hz)
    if args.only in (None, "nasa"):
        parse_nasa()
    print("Done.")


if __name__ == "__main__":
    main()
