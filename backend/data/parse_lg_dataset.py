"""
Parser for the LG 18650HG2 dataset (McMaster University, Kollmeyer et al.) .mat -> .csv / .parquet

Walks --input_dir recursively, reads every .mat (`meas` struct)
and writes:
  <output_dir>/csv_by_temp/lg_<temp>.csv   one file per temperature
  <output_dir>/lg_full.parquet             everything combined

Usage (from the repository root):
  python -m backend.data.parse_lg_dataset --input_dir data/raw/lg_hg2 --output_dir data/processed/lg_hg2
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.io as sio

# errors that mean a broken or unexpected file, not a bug in this script
READ_ERRORS = (
    OSError,
    KeyError,
    ValueError,
    TypeError,
    IndexError,
    NotImplementedError,
    sio.matlab.MatReadError,
)

# .mat field -> column
FIELDS = {
    "Time": "time_s",
    "Voltage": "voltage_v",
    "Current": "current_a",
    "Battery_Temp_degC": "cell_temp_c",
    "Chamber_Temp_degC": "chamber_temp_c",
    "Ah": "ah",
    "Wh": "wh",
}
NUM_COLS = list(FIELDS.values())
META_COLS = [
    "ambient_temp_label",
    "cycle_name",
    "cycle_type",
    "cycle_kind",
    "test_start",
]

TEMP_RE = re.compile(r"^(n|-)?(\d+(?:\.\d+)?)degC$", re.IGNORECASE)
KINDS = [
    "Charge",
    "UDDS",
    "HWFET",
    "LA92",
    "US06",
    "Mixed",
    "HPPC",
    "Pause",
    "Dis",
    "Cap",
    "NN",
]


def temp_from_path(path: Path, root: Path):
    # nearest folder named like 25degC / -10degC / n10degC
    for part in reversed(path.relative_to(root).parts[:-1]):
        m = TEMP_RE.match(part)
        if m:
            value = float(m.group(2)) * (-1 if m.group(1) else 1)
            label = f"{'-' if value < 0 else ''}{abs(value):g}degC"
            return label, value
    return "unknown", np.nan


NAME_RE = re.compile(r"^(\d{2}-\d{2}-\d{2})_?(\d{2}\.\d{2})\s+(.+)$")


def split_name(stem: str):
    # "10-28-18_11.04 551_Charge1" -> ("551_Charge1", "2018-10-28 11:04")
    m = NAME_RE.match(stem)
    if not m:
        return stem, ""
    mm, dd, yy = m.group(1).split("-")
    hh, mi = m.group(2).split(".")
    return m.group(3), f"20{yy}-{mm}-{dd} {hh}:{mi}"


def cycle_kind(name: str) -> str:
    for k in KINDS:
        if k.lower() in name.lower():
            return k
    return "other"


def read_mat(path: Path) -> dict:
    m = sio.loadmat(path, simplify_cells=True)
    if "meas" not in m:
        keys = [k for k in m if not k.startswith("__")]
        raise KeyError(f"no meas struct (found: {keys})")
    return m["meas"]


def to_frame(meas: dict, path: Path, root: Path) -> pd.DataFrame:
    label, temp_value = temp_from_path(path, root)
    n = None
    cols = {}
    for field, col in FIELDS.items():
        if field not in meas:
            continue
        arr = np.asarray(meas[field], dtype="float64").ravel()
        if n is None:
            n = arr.size
        if arr.size != n:
            raise ValueError(f"{field}: length {arr.size} != {n}")
        cols[col] = arr
    missing = {"time_s", "voltage_v", "current_a"} - set(cols)
    if missing:
        raise KeyError(f"missing required fields: {sorted(missing)}")
    if "chamber_temp_c" not in cols:
        cols["chamber_temp_c"] = np.full(n, temp_value)
    for col in NUM_COLS:
        cols.setdefault(col, np.full(n, np.nan))

    df = pd.DataFrame(cols)[NUM_COLS]
    df["ambient_temp_label"] = label
    name, start = split_name(path.stem)
    df["cycle_name"] = name
    df["cycle_type"] = "charge" if "charge" in name.lower() else "discharge"
    df["cycle_kind"] = cycle_kind(name)
    df["test_start"] = start
    return df


def clean(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    n0 = len(df)
    # check NaN/inf only in columns actually present in this file
    present = [c for c in NUM_COLS if df[c].notna().any()]
    vals = df[present].to_numpy()
    df = df[np.isfinite(vals).all(axis=1)]
    stats["dropped_nan_inf"] += n0 - len(df)

    # time must be strictly increasing: drop duplicates and backward jumps
    t = df["time_s"].to_numpy()
    keep = np.ones(len(t), dtype=bool)
    last = -np.inf
    for i, v in enumerate(t):
        if v > last:
            last = v
        else:
            keep[i] = False
    bad = int((~keep).sum())
    if bad:
        stats["non_monotonic_files"] += 1
        stats["dropped_non_monotonic"] += bad
    df = df[keep]

    df[NUM_COLS] = df[NUM_COLS].astype("float32")
    return df.reset_index(drop=True)


SCHEMA = pa.schema(
    [(c, pa.float32()) for c in NUM_COLS] + [(c, pa.string()) for c in META_COLS]
)


def main() -> None:
    p = argparse.ArgumentParser(description="LG 18650HG2 .mat -> csv/parquet")
    p.add_argument("--input_dir", required=True, type=Path)
    p.add_argument("--output_dir", required=True, type=Path)
    args = p.parse_args()

    root = args.input_dir.resolve()
    files = sorted(root.rglob("*.mat"))
    if not files:
        raise SystemExit(f"No .mat files in {root}")

    csv_dir = args.output_dir / "csv_by_temp"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for old in csv_dir.glob("lg_*.csv"):
        old.unlink()
    parquet_path = args.output_dir / "lg_full.parquet"

    stats = defaultdict(int)
    broken = []
    rows_by_temp = defaultdict(int)
    files_by_temp = defaultdict(int)
    writer = pq.ParquetWriter(parquet_path, SCHEMA, compression="snappy")
    try:
        for i, f in enumerate(files, 1):
            rel = f.relative_to(root)
            try:
                df = clean(to_frame(read_mat(f), f, root), stats)
            except READ_ERRORS as e:
                broken.append((rel, f"{type(e).__name__}: {e}"))
                print(f"[{i}/{len(files)}] ✗ {rel}: {type(e).__name__}: {e}")
                continue
            if df.empty:
                broken.append((rel, "0 rows after cleaning"))
                continue

            label = df["ambient_temp_label"].iat[0]
            out_csv = csv_dir / f"lg_{label}.csv"
            df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            writer.write_table(
                pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False)
            )

            rows_by_temp[label] += len(df)
            files_by_temp[label] += 1
            stats["files_ok"] += 1
            stats["rows"] += len(df)
            print(f"[{i}/{len(files)}] ✓ {rel}: {len(df)} rows")
    finally:
        writer.close()

    print("\n=== Summary ===")
    print(
        f"Files found: {len(files)}, processed: {stats['files_ok']}, broken: {len(broken)}"
    )
    print(f"Total rows: {stats['rows']:,}".replace(",", " "))
    print(f"Rows dropped (NaN/inf): {stats['dropped_nan_inf']}")
    print(
        f"Files with non-monotonic time: {stats['non_monotonic_files']} "
        f"(rows dropped: {stats['dropped_non_monotonic']})"
    )
    print("\nBy temperature:")
    for label in sorted(
        rows_by_temp,
        key=lambda s: float(s.replace("degC", "")) if s != "unknown" else 1e9,
    ):
        print(
            f"  {label:>8}: {files_by_temp[label]:3d} files, {rows_by_temp[label]:>10,} rows".replace(
                ",", " "
            )
        )
    if broken:
        print("\nBroken files:")
        for rel, why in broken:
            print(f"  {rel}: {why}")
    print(f"\n-> {csv_dir}")
    print(f"-> {parquet_path}")


if __name__ == "__main__":
    main()
