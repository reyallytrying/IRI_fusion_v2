"""
step01_inspect_class3.py  -  Stage 1a: describe the raw Class 3 (smartphone) export
===================================================================================
Nothing is cleaned or removed here. The script only reads and describes the data,
so later cleaning decisions (Stage 1b onwards) are based on measured facts.

Input : data/Combined Raw Class 3/**/vibration_samples_*.csv
Output: output/class3_profile.csv   one row per session
        printed summary              batches, readings, sessions, duplicates, units

Run from VS Code or a terminal:  python step01_inspect_class3.py
Needs: numpy, pandas
"""

import ast
import glob
import json
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
CLASS3_GLOB = os.path.join("data", "Combined Raw Class 3", "**", "vibration_samples_*.csv")
OUT_DIR = "output"
OUT_FILE = os.path.join(OUT_DIR, "class3_profile.csv")

EARTH_R = 6_371_000.0          # metres
MOVING_GPS_MS = 2.0            # GPS steps slower than this are ignored in the speed-unit check
MIN_STEP_S = 0.5               # GPS steps shorter than this are too noisy for the speed check

# Rough bounding boxes (lat_min, lat_max, lon_min, lon_max), checked in order
REGIONS = [
    ("Klang Valley (MY)", 2.6, 3.6, 101.0, 102.0),
    ("Bandung (ID)", -7.3, -6.6, 107.3, 108.0),
    ("Malaysia, other", 0.8, 7.5, 99.5, 119.5),
    ("Indonesia, other", -11.0, 6.0, 95.0, 141.0),
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def parse_list(text):
    """The 'data' cell is a text list of readings. Try JSON first, then Python syntax."""
    if isinstance(text, list):
        return text
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return ast.literal_eval(text)


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two sets of points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def region_of(lat, lon):
    if np.isnan(lat) or np.isnan(lon):
        return "no GPS"
    for name, la0, la1, lo0, lo1 in REGIONS:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return f"other ({lat:.2f}, {lon:.2f})"


def guess_accel_unit(median_mag):
    if 0.7 <= median_mag <= 1.3:
        return "g"
    if 7.0 <= median_mag <= 12.5:
        return "m/s^2"
    return "unclear"


def guess_speed_unit(ratio):
    """ratio = reported speed / GPS speed in m/s."""
    if np.isnan(ratio):
        return "unclear (no moving GPS steps)"
    for name, factor in (("m/s", 1.0), ("mph", 2.237), ("km/h", 3.6)):
        if abs(ratio / factor - 1) <= 0.15:
            return name
    return "unclear"


# ----------------------------------------------------------------------------
# 1. Load and flatten
# ----------------------------------------------------------------------------
def load_and_flatten(files):
    batches, readings = [], []
    for path in files:
        raw = pd.read_csv(path)
        batch_cols = [c for c in raw.columns if c != "data"]
        for i, row in raw.iterrows():
            batch_id = f"{os.path.basename(path)}#{i}"
            meta = {c: row[c] for c in batch_cols}
            for r in parse_list(row["data"]):
                rec = dict(r)
                for c, v in meta.items():          # batch-level fields (session_id, doc_id, ...)
                    rec.setdefault(c, v)
                rec["batch_id"] = batch_id
                rec["source_file"] = os.path.basename(path)
                readings.append(rec)
        batches.append({"file": os.path.basename(path), "batches": len(raw),
                        "batch_columns": ", ".join(batch_cols)})
    df = pd.DataFrame(readings)
    for c in ("x", "y", "z", "speed", "latitude", "longitude", "timestamp"):
        if c not in df.columns:
            raise KeyError(f"reading field '{c}' not found; fields are: {list(df.columns)}")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "session_id" not in df.columns:
        raise KeyError("no 'session_id' column at batch or reading level")
    return pd.DataFrame(batches), df


def timestamp_seconds(ts):
    """Return (seconds, unit). Epoch milliseconds are ~1.7e12, seconds ~1.7e9."""
    med = np.nanmedian(ts)
    if med > 1e14:
        return ts / 1e6, "microseconds"
    if med > 1e11:
        return ts / 1e3, "milliseconds"
    return ts.astype(float), "seconds"


# ----------------------------------------------------------------------------
# 2. Per-session profile
# ----------------------------------------------------------------------------
def profile_session(sid, d):
    d = d.sort_values("t", kind="stable")
    t = d["t"].to_numpy()
    dt = np.diff(t)
    duration = t[-1] - t[0] if len(t) > 1 else 0.0

    mag = np.sqrt(d.x ** 2 + d.y ** 2 + d.z ** 2)

    # GPS: a "fix" is a reading where the position changes; (0, 0) and blanks are not fixes
    gps = d[["t", "latitude", "longitude", "speed"]].dropna(subset=["latitude", "longitude"])
    gps = gps[(gps.latitude != 0) | (gps.longitude != 0)]
    changed = gps[["latitude", "longitude"]].diff().abs().sum(axis=1) > 0
    changed.iloc[:1] = True
    fixes = gps[changed.to_numpy()]

    dist_m, ratios, max_step = 0.0, [], np.nan
    if len(fixes) >= 2:
        step = haversine(fixes.latitude.values[:-1], fixes.longitude.values[:-1],
                         fixes.latitude.values[1:], fixes.longitude.values[1:])
        dist_m = float(step.sum())
        max_step = float(step.max())
        step_t = np.diff(fixes.t.values)
        ok = step_t >= MIN_STEP_S
        gps_speed = np.where(ok, step / np.where(ok, step_t, 1), np.nan)
        # reported speed: median of the readings that fall inside each GPS step
        tt, sp = d.t.to_numpy(), d.speed.to_numpy()
        for k in np.where(ok & (gps_speed >= MOVING_GPS_MS))[0]:
            m = (tt >= fixes.t.values[k]) & (tt < fixes.t.values[k + 1])
            rep = np.nanmedian(sp[m]) if m.any() else np.nan
            if not np.isnan(rep):
                ratios.append(rep / gps_speed[k])

    ratio = float(np.median(ratios)) if ratios else np.nan
    dup = d.duplicated(["timestamp", "x", "y", "z"]).sum()

    row = {
        "session_id": sid,
        "files": d.source_file.nunique(),
        "batches": d.batch_id.nunique(),
        "readings": len(d),
        "duplicate_readings": int(dup),
        "start_utc": pd.to_datetime(t[0], unit="s").round("ms"),
        "end_utc": pd.to_datetime(t[-1], unit="s").round("ms"),
        "duration_s": round(duration, 1),
        "eff_rate_hz": round(len(d) / duration, 2) if duration > 0 else np.nan,
        "zero_dt_share": round(float((dt == 0).mean()), 3) if len(dt) else np.nan,
        "median_nonzero_dt_ms": round(float(np.median(dt[dt > 0]) * 1000), 1) if (dt > 0).any() else np.nan,
        "max_gap_s": round(float(dt.max()), 1) if len(dt) else np.nan,
        "gps_missing_or_zero": int(len(d) - len(gps)),
        "gps_fixes": len(fixes),
        "distance_km": round(dist_m / 1000, 3),
        "max_gps_step_m": round(max_step, 1) if not np.isnan(max_step) else np.nan,
        "median_speed_reported": round(float(d.speed.median()), 2),
        "speed_ratio_reported_to_gps_ms": round(ratio, 2) if not np.isnan(ratio) else np.nan,
        "speed_unit_guess": guess_speed_unit(ratio),
        "mag_median": round(float(mag.median()), 3),
        "accel_unit_guess": guess_accel_unit(float(mag.median())),
        "lat_median": float(gps.latitude.median()) if len(gps) else np.nan,
        "lon_median": float(gps.longitude.median()) if len(gps) else np.nan,
    }
    row["region"] = region_of(row["lat_median"], row["lon_median"])
    if "vehicletype" in d.columns:
        row["vehicletype"] = d["vehicletype"].iloc[0]
    return row, ratios


# ----------------------------------------------------------------------------
# 3. Main
# ----------------------------------------------------------------------------
def main():
    files = sorted(glob.glob(CLASS3_GLOB, recursive=True))
    if not files:
        raise FileNotFoundError(f"No files match {CLASS3_GLOB}")
    os.makedirs(OUT_DIR, exist_ok=True)

    file_info, df = load_and_flatten(files)
    df["t"], ts_unit = timestamp_seconds(df["timestamp"])

    # duplicates: same session, timestamp, x, y, z  (counted, NOT removed)
    key = ["session_id", "timestamp", "x", "y", "z"]
    dup_mask = df.duplicated(key)
    dup_within_file = df.duplicated(key + ["source_file"]).sum()

    rows, all_ratios = [], []
    for sid, d in df.groupby("session_id", sort=False):
        r, ratios = profile_session(sid, d)
        rows.append(r)
        all_ratios += ratios
    prof = pd.DataFrame(rows).sort_values("start_utc").reset_index(drop=True)
    prof.to_csv(OUT_FILE, index=False)

    mag_all = np.sqrt(df.x ** 2 + df.y ** 2 + df.z ** 2)
    ratio_all = float(np.median(all_ratios)) if all_ratios else np.nan

    # ---------------- printed summary ----------------
    line = "-" * 70
    print(line)
    print("STAGE 1a - Class 3 raw export profile (nothing cleaned)")
    print(line)
    print(f"Files read          : {len(files)}")
    print(file_info.to_string(index=False))
    print(f"Batches (CSV rows)  : {int(file_info.batches.sum()):,}")
    print(f"Readings            : {len(df):,}")
    print(f"Sessions            : {df.session_id.nunique():,}")
    print(f"Reading fields      : {', '.join(c for c in df.columns if c not in ('t', 'batch_id', 'source_file'))}")
    print(f"Timestamp unit      : {ts_unit}  "
          f"({pd.to_datetime(df.t.min(), unit='s'):%Y-%m-%d} to {pd.to_datetime(df.t.max(), unit='s'):%Y-%m-%d} UTC)")
    print(line)
    print(f"Duplicate readings  : {int(dup_mask.sum()):,} ({100 * dup_mask.mean():.1f}% of readings)")
    print(f"  of which in the same file : {int(dup_within_file):,}")
    print(f"  across different files    : {int(dup_mask.sum() - dup_within_file):,}")
    print(line)
    print("Per session (median [min - max]):")
    for col, label in [("duration_s", "duration, s"), ("eff_rate_hz", "effective rate, Hz"),
                       ("zero_dt_share", "share of zero time steps"), ("gps_fixes", "distinct GPS fixes"),
                       ("distance_km", "distance, km"), ("median_speed_reported", "median reported speed")]:
        s = prof[col]
        print(f"  {label:28s} {s.median():10.2f}  [{s.min():.2f} - {s.max():.2f}]")
    print(f"  total distance             {prof.distance_km.sum():10.1f} km")
    print("Sessions by region:")
    for reg, g in prof.groupby("region"):
        print(f"  {reg:28s} {len(g):4d} sessions, {g.distance_km.sum():8.1f} km, {g.readings.sum():,} readings")
    print(line)
    print("UNITS")
    print(f"  |a| = sqrt(x^2+y^2+z^2): median {mag_all.median():.3f}, "
          f"5th-95th pct {mag_all.quantile(.05):.3f}-{mag_all.quantile(.95):.3f}"
          f"  -> {guess_accel_unit(float(mag_all.median()))}  (1 = g, ~9.81 = m/s^2)")
    print(f"  reported speed / GPS speed (m/s): median {ratio_all:.2f} over {len(all_ratios):,} moving GPS steps"
          f"  -> {guess_speed_unit(ratio_all)}  (3.6 = km/h, 1 = m/s, 2.24 = mph)")
    print(line)
    print(f"Saved {OUT_FILE}  ({len(prof)} sessions x {prof.shape[1]} columns)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths relative to this file
    main()
