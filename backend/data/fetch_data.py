"""
Download and prepare real-world data for EV Battery Forensics.

What it does:
  1. Downloads VED (Vehicle Energy Dataset) from GitHub into data/raw/ved/
  2. Keeps only EVs and plug-in hybrids (EV/PHEV)
     with high-voltage battery data -> data/processed/ved_ev.parquet
  3. Builds a per-trip summary -> data/processed/ved_ev_trips.csv
  4. Picks a sample of the best trips -> data/sample/ev_trip_sample.csv
  5. Adds elevation and weather from Open-Meteo for the sample
     -> data/raw/weather/*.csv and an elevation_m column in the sample

Run from the repository root (DATA_DIR defaults to ./data):
  python -m backend.data.fetch_data
  python -m backend.data.fetch_data --skip-weather
  python -m backend.data.fetch_data --sample-trips 5
  python -m backend.data.fetch_data --only-weather   # only elevation and weather for an existing sample
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import py7zr
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
RAW_VED = DATA_DIR / "raw" / "ved"
RAW_WEATHER = DATA_DIR / "raw" / "weather"
PROCESSED = DATA_DIR / "processed"
SAMPLE = DATA_DIR / "sample"

VED_BASE = "https://raw.githubusercontent.com/gsoh/VED/master/Data/"
VED_FILES = [
    "VED_DynamicData_Part1.7z",
    "VED_DynamicData_Part2.7z",
    "VED_Static_Data_PHEV&EV.xlsx",
]

# DayNum 1 = 1 Nov 2017, 00:00 (per the dataset README)
VED_EPOCH = pd.Timestamp("2017-11-01")

COLUMNS = {
    "DayNum": "day_num",
    "VehId": "veh_id",
    "Trip": "trip",
    "Timestamp(ms)": "t_ms",
    "Latitude[deg]": "lat",
    "Longitude[deg]": "lon",
    "Vehicle Speed[km/h]": "speed_kmh",
    "OAT[DegC]": "outside_temp_c",
    "Air Conditioning Power[Watts]": "ac_power_w",
    "Heater Power[Watts]": "heater_power_w",
    "HV Battery Current[A]": "hv_current_a",
    "HV Battery SOC[%]": "hv_soc_pct",
    "HV Battery Voltage[V]": "hv_voltage_v",
}


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  already present: {dst.name}")
        return
    print(f"  downloading: {dst.name}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            f.writelines(r.iter_content(chunk_size=1 << 20))
    tmp.rename(dst)


def fetch_ved() -> None:
    print("[1/5] VED: download")
    RAW_VED.mkdir(parents=True, exist_ok=True)
    for name in VED_FILES:
        download(VED_BASE + requests.utils.quote(name), RAW_VED / name)


def ev_vehicle_ids() -> pd.DataFrame:
    static = pd.read_excel(RAW_VED / "VED_Static_Data_PHEV&EV.xlsx")
    static = static.rename(columns={"VehId": "veh_id", "EngineType": "engine_type"})
    return static[["veh_id", "engine_type"]]


def extract_ev(static: pd.DataFrame) -> pd.DataFrame:
    print("[2/5] VED: EV/PHEV filter")
    ids = set(static["veh_id"])
    parts = []
    tmp_dir = RAW_VED / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    for archive in sorted(RAW_VED.glob("VED_DynamicData_Part*.7z")):
        with py7zr.SevenZipFile(archive) as z:
            names = sorted(z.getnames())
        for name in names:
            with py7zr.SevenZipFile(archive) as z:
                z.extract(path=tmp_dir, targets=[name])
            csv_path = tmp_dir / name
            df = pd.read_csv(csv_path, usecols=list(COLUMNS), low_memory=False)
            csv_path.unlink()
            df = df.rename(columns=COLUMNS)
            df = df[df["veh_id"].isin(ids) & df["hv_current_a"].notna()]
            if not df.empty:
                parts.append(df)
            print(f"  {name}: {len(df)} EV/PHEV rows")
    tmp_dir.rmdir()

    data = pd.concat(parts, ignore_index=True)
    data = data.merge(static, on="veh_id", how="left")

    # row time: trip start from DayNum of the first row + milliseconds since trip start
    start = data.groupby(["veh_id", "trip"])["day_num"].transform("min")
    data["time"] = (
        VED_EPOCH
        + pd.to_timedelta(start - 1, unit="D")
        + pd.to_timedelta(data["t_ms"], unit="ms")
    )
    data = data.sort_values(["veh_id", "trip", "t_ms"]).reset_index(drop=True)
    # battery power, kW; in VED current < 0 = discharge (driving), > 0 = regen/charging
    data["hv_power_kw"] = data["hv_current_a"] * data["hv_voltage_v"] / 1000

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "ved_ev.parquet"
    data.to_parquet(out, index=False)
    print(
        f"  -> {out.relative_to(DATA_DIR)}: {len(data)} rows, {data['veh_id'].nunique()} vehicles"
    )
    return data


def trip_summary(data: pd.DataFrame) -> pd.DataFrame:
    print("[3/5] Trip summary")
    g = data.groupby(["veh_id", "trip"])
    trips = g.agg(
        engine_type=("engine_type", "first"),
        start=("time", "min"),
        end=("time", "max"),
        rows=("t_ms", "size"),
        lat_start=("lat", "first"),
        lon_start=("lon", "first"),
        outside_temp_mean_c=("outside_temp_c", "mean"),
        soc_start=("hv_soc_pct", "first"),
        soc_end=("hv_soc_pct", "last"),
        current_max_a=("hv_current_a", "max"),
        current_min_a=("hv_current_a", "min"),
        power_max_kw=("hv_power_kw", "max"),
        speed_max_kmh=("speed_kmh", "max"),
    ).reset_index()
    trips["duration_min"] = (trips["end"] - trips["start"]).dt.total_seconds() / 60
    trips["soc_drop_pct"] = trips["soc_start"] - trips["soc_end"]
    out = PROCESSED / "ved_ev_trips.csv"
    trips.to_csv(out, index=False)
    print(f"  -> {out.relative_to(DATA_DIR)}: {len(trips)} trips")
    return trips


def make_sample(data: pd.DataFrame, trips: pd.DataFrame, n: int) -> pd.DataFrame:
    print("[4/5] Sample")
    # best trips: pure EVs first, long, with noticeable SOC drop
    cand = trips[(trips["duration_min"] > 10) & (trips["soc_drop_pct"] > 3)]
    cand = cand.sort_values(["engine_type", "soc_drop_pct"], ascending=[True, False])
    pick = pd.concat(
        [
            cand[cand["engine_type"] == "EV"].head(n),
            cand[cand["engine_type"] != "EV"].head(n),
        ]
    )
    pick = pick.head(n)
    keys = set(zip(pick["veh_id"], pick["trip"]))
    sample = data[[k in keys for k in zip(data["veh_id"], data["trip"])]].copy()
    SAMPLE.mkdir(parents=True, exist_ok=True)
    out = SAMPLE / "ev_trip_sample.csv"
    sample.to_csv(out, index=False)
    print(
        f"  -> {out.relative_to(DATA_DIR)}: {len(sample)} rows, trips: {sorted(keys)}"
    )
    return sample


def om_get(url: str, params: dict) -> dict:
    # Open-Meteo request with retry on rate limit (429)
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429:
            wait = 65 * (attempt + 1)
            print(f"  Open-Meteo rate limit (429), waiting {wait} s...")
            time.sleep(wait)
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError("Open-Meteo: rate limit did not clear")


def fetch_elevation(lat: list, lon: list) -> list:
    # Elevation API: up to 100 points per request
    result = []
    for i in range(0, len(lat), 100):
        js = om_get(
            "https://api.open-meteo.com/v1/elevation",
            {
                "latitude": ",".join(f"{v:.4f}" for v in lat[i : i + 100]),
                "longitude": ",".join(f"{v:.4f}" for v in lon[i : i + 100]),
            },
        )
        result.extend(js["elevation"])
        time.sleep(1)
    return result


def fetch_weather(lat: float, lon: float, day: pd.Timestamp) -> pd.DataFrame:
    js = om_get(
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "start_date": day.strftime("%Y-%m-%d"),
            "end_date": day.strftime("%Y-%m-%d"),
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "timezone": "America/Detroit",
        },
    )
    return pd.DataFrame(js["hourly"]).rename(columns={"time": "hour"})


def add_elevation(sample: pd.DataFrame, max_points: int) -> pd.DataFrame:
    # use at most max_points anchor points across all trips,
    # interpolate elevation for the other rows by row order within each trip
    sample = sample.reset_index(drop=True)
    n_trips = sample.groupby(["veh_id", "trip"]).ngroups
    per_trip = max(20, max_points // max(n_trips, 1))
    anchors = []
    for _, t in sample.groupby(["veh_id", "trip"]):
        t = t.dropna(subset=["lat", "lon"])
        step = max(1, len(t) // per_trip)
        a = t.iloc[::step]
        anchors.append(pd.concat([a, t.iloc[[-1]]]).drop_duplicates())
    anchors = pd.concat(anchors)
    print(f"  elevation: {len(anchors)} anchor points")
    elev = fetch_elevation(anchors["lat"].tolist(), anchors["lon"].tolist())
    sample["elevation_m"] = pd.Series(elev, index=anchors.index)
    sample["elevation_m"] = sample.groupby(["veh_id", "trip"])["elevation_m"].transform(
        lambda x: x.interpolate(limit_direction="both")
    )
    return sample


def enrich_sample(sample: pd.DataFrame, max_points: int) -> None:
    print("[5/5] Open-Meteo: elevation and weather for the sample")
    RAW_WEATHER.mkdir(parents=True, exist_ok=True)
    sample = sample.copy()
    sample["time"] = pd.to_datetime(sample["time"])

    try:
        sample = add_elevation(
            sample.drop(columns=["elevation_m"], errors="ignore"), max_points
        )
        sample.to_csv(SAMPLE / "ev_trip_sample.csv", index=False)
        print("  elevation added to the sample")
    except (requests.RequestException, RuntimeError) as e:
        print(f"  elevation not fetched: {e}")

    for (veh, trip), t in sample.groupby(["veh_id", "trip"]):
        try:
            t = t.dropna(subset=["lat", "lon"])
            w = fetch_weather(t["lat"].iloc[0], t["lon"].iloc[0], t["time"].min())
            out = RAW_WEATHER / f"weather_veh{veh}_trip{trip}.csv"
            w.to_csv(out, index=False)
            print(f"  -> {out.relative_to(DATA_DIR)}")
        except (requests.RequestException, RuntimeError) as e:
            print(f"  weather veh{veh} trip{trip} not fetched: {e}")
        time.sleep(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-weather", action="store_true", help="skip Open-Meteo")
    p.add_argument(
        "--only-weather",
        action="store_true",
        help="run only step 5 on an existing sample",
    )
    p.add_argument(
        "--sample-trips", type=int, default=3, help="number of trips in the sample"
    )
    p.add_argument(
        "--max-points", type=int, default=300, help="anchor points for elevation"
    )
    args = p.parse_args()

    if args.only_weather:
        enrich_sample(pd.read_csv(SAMPLE / "ev_trip_sample.csv"), args.max_points)
        print("Done.")
        return

    fetch_ved()
    static = ev_vehicle_ids()
    data = extract_ev(static)
    if data.empty:
        sys.exit("No EV/PHEV rows found, check the VED download")
    trips = trip_summary(data)
    sample = make_sample(data, trips, args.sample_trips)
    if not args.skip_weather:
        enrich_sample(sample, args.max_points)
    print("Done.")


if __name__ == "__main__":
    main()
