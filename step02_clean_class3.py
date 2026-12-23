"""
step02_clean_class3.py  -  Stage 1b: clean the raw Class 3 (smartphone) export
===============================================================================
Uses what Stage 1a (step01_inspect_class3.py) found:
  - the same reading can appear more than once (same session, timestamp, x, y, z)
  - several readings often share one timestamp (bursty logging)
  - x, y, z are in g and speed is in km/h
  - the effective sampling rate is low (~15-25 Hz) and irregular

Input : data/Combined Raw Class 3/**/vibration_samples_*.csv   (raw export)
Output: output/class3_clean.parquet     one row per clean reading
        output/class3_session_log.csv   one row per session: kept/rejected and why

Run:   python step02_clean_class3.py
Needs: numpy, pandas, pyarrow
"""

import ast
import glob
import json
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings (all cleaning thresholds in one place)
# ----------------------------------------------------------------------------
CLASS3_GLOB = os.path.join("data", "Combined Raw Class 3", "**", "vibration_samples_*.csv")
OUT_DIR = "output"
OUT_CLEAN = os.path.join(OUT_DIR, "class3_clean.parquet")
OUT_LOG = os.path.join(OUT_DIR, "class3_session_log.csv")

ACCEL_UNIT = "g"            # found in Stage 1a
SPEED_UNIT = "km/h"         # found in Stage 1a
G = 9.80665                 # 1 g in m/s^2

BURST_CAP_MS = 100.0        # max span used to spread readings that share a timestamp
RUN_GAP_S = 30.0            # recording pause that starts a new run
MIN_RUN_KM = 0.2            # shorter runs are dropped
MIN_RUN_READINGS = 500      # runs with fewer readings are dropped
MIN_SPEED_KMH = 3.0         # slower readings (vehicle stopped) are dropped
LOW_RATE_HZ = 10.0          # sessions below this are flagged, not rejected
GRAVITY_WINDOW_S = 2.0      # centred rolling-median window for gravity/drift removal
EARTH_R = 6_371_000.0       # metres

REGIONS = [
    ("Klang Valley (MY)", 2.6, 3.6, 101.0, 102.0),
    ("Bandung (ID)", -7.3, -6.6, 107.3, 108.0),
    ("Malaysia, other", 0.8, 7.5, 99.5, 119.5),
    ("Indonesia, other", -11.0, 6.0, 95.0, 141.0),
]


# ----------------------------------------------------------------------------
# Loading (same flattening as Stage 1a)
# ----------------------------------------------------------------------------
def parse_list(text):
    if isinstance(text, list):
        return text
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return ast.literal_eval(text)


def load_raw(files):
    recs, n_batches = [], 0
    for path in files:
        raw = pd.read_csv(path)
        n_batches += len(raw)
        meta_cols = [c for c in raw.columns if c != "data"]
        for _, row in raw.iterrows():
            meta = {c: row[c] for c in meta_cols}
            for r in parse_list(row["data"]):
                rec = dict(r)
                for c, v in meta.items():
                    rec.setdefault(c, v)
                recs.append(rec)
    df = pd.DataFrame(recs)
    for c in ("x", "y", "z", "speed", "latitude", "longitude", "timestamp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["session_id"] = df["session_id"].astype(str)
    return df, n_batches


def haversine(lat1, lon1, lat2, lon2):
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


# ----------------------------------------------------------------------------
# Step 2: spread readings that share a timestamp
# ----------------------------------------------------------------------------
def deburst(ts_ms):
    """ts_ms: sorted raw timestamps (ms) of ONE session.
    Readings that share a timestamp are spread evenly between that timestamp and
    the next distinct one, using at most BURST_CAP_MS. Order is kept and no two
    readings end up with the same time. Returns seconds."""
    t = ts_ms.astype(float)
    out = t.copy()
    uniq, start, counts = np.unique(t, return_index=True, return_counts=True)
    gaps = np.diff(uniq)
    typical = float(np.median(gaps)) if len(gaps) else BURST_CAP_MS
    nxt = np.append(uniq[1:], uniq[-1] + typical)       # last group: assume a typical gap
    for u, s0, c, n in zip(uniq, start, counts, nxt):
        if c > 1:
            span = min(n - u, BURST_CAP_MS)
            out[s0:s0 + c] = u + np.arange(c) * span / c
    return out / 1000.0


# ----------------------------------------------------------------------------
# Step 3: run distance from GPS
# ----------------------------------------------------------------------------
def run_distance_km(r):
    g = r[["latitude", "longitude"]].dropna()
    g = g[(g.latitude != 0) | (g.longitude != 0)]
    moved = g.diff().abs().sum(axis=1) > 0                 # keep only real position changes
    g = g[moved | (np.arange(len(g)) == 0)]
    if len(g) < 2:
        return 0.0
    return float(haversine(g.latitude.values[:-1], g.longitude.values[:-1],
                           g.latitude.values[1:], g.longitude.values[1:]).sum() / 1000)


# ----------------------------------------------------------------------------
# Step 5: gravity / drift removal
# ----------------------------------------------------------------------------
def remove_gravity(r):
    """Subtract a centred 2 s rolling median (time-based window) from each signal."""
    idx = pd.to_datetime(r["t"].to_numpy(), unit="s")
    win = f"{int(GRAVITY_WINDOW_S * 1000)}ms"
    for c in ("amag", "x", "y", "z"):
        s = pd.Series(r[c].to_numpy(), index=idx)
        base = s.rolling(win, center=True, min_periods=3).median().to_numpy()
        r[f"{c}_dyn"] = r[c].to_numpy() - base
    return r


# ----------------------------------------------------------------------------
# One session
# ----------------------------------------------------------------------------
def clean_session(sid, d, n_raw, n_dup):
    d = d.sort_values("timestamp", kind="stable").reset_index(drop=True)
    d["t"] = deburst(d["timestamp"].to_numpy())
    dur = d.t.iloc[-1] - d.t.iloc[0]
    rate = len(d) / dur if dur > 0 else np.nan
    lat_c = d.latitude[(d.latitude != 0)].median()
    lon_c = d.longitude[(d.longitude != 0)].median()

    log = {
        "session_id": sid,
        "region": region_of(lat_c, lon_c),
        "vehicletype": d["vehicletype"].iloc[0] if "vehicletype" in d.columns else np.nan,
        "start_utc": pd.to_datetime(d.t.iloc[0], unit="s").round("s"),
        "readings_raw": n_raw,
        "duplicates_removed": n_dup,
        "readings_after_dedup": len(d),
        "shared_timestamp_readings": int(d.duplicated("timestamp", keep=False).sum()),
        "duration_s": round(dur, 1),
        "eff_rate_hz": round(rate, 2) if not np.isnan(rate) else np.nan,
        "low_rate_flag": bool(rate < LOW_RATE_HZ) if not np.isnan(rate) else True,
    }

    # step 3a: split into runs at long pauses
    d["run"] = np.cumsum(np.diff(d.t.to_numpy(), prepend=d.t.iloc[0]) > RUN_GAP_S)

    # step 4: units -> m/s^2 and km/h, magnitude
    acc = G if ACCEL_UNIT == "g" else 1.0
    for c in ("x", "y", "z"):
        d[c] = d[c] * acc
    d["amag"] = np.sqrt(d.x ** 2 + d.y ** 2 + d.z ** 2)
    d["speed_kmh"] = d["speed"] * (3.6 if SPEED_UNIT == "m/s" else 1.0)
    d["speed_ms"] = d["speed_kmh"] / 3.6

    kept, reasons, km_kept, slow_dropped = [], [], 0.0, 0
    for r_id, r in d.groupby("run"):
        km = run_distance_km(r)
        if km < MIN_RUN_KM:
            reasons.append("too_short_km")
            continue
        if len(r) < MIN_RUN_READINGS:
            reasons.append("too_few_readings")
            continue
        r = remove_gravity(r.copy())                     # step 5, on the full run
        slow = r.speed_kmh < MIN_SPEED_KMH               # step 3c, after gravity removal
        slow_dropped += int(slow.sum())
        r = r[~slow].copy()
        r["run_id"] = f"{sid}_r{r_id}"
        r["run_km"] = round(km, 3)
        kept.append(r)
        km_kept += km

    log.update({
        "runs_total": int(d.run.nunique()),
        "runs_kept": len(kept),
        "runs_too_short_km": reasons.count("too_short_km"),
        "runs_too_few_readings": reasons.count("too_few_readings"),
        "slow_readings_dropped": slow_dropped,
        "readings_kept": int(sum(len(k) for k in kept)),
        "km_kept": round(km_kept, 2),
    })
    if kept:
        log["status"], log["reason"] = "kept", ("low sampling rate (flagged)" if log["low_rate_flag"] else "")
    else:
        why = []
        if log["runs_too_short_km"]:
            why.append(f"{log['runs_too_short_km']} run(s) < {MIN_RUN_KM} km")
        if log["runs_too_few_readings"]:
            why.append(f"{log['runs_too_few_readings']} run(s) < {MIN_RUN_READINGS} readings")
        log["status"], log["reason"] = "rejected", "; ".join(why) or "no usable runs"
    return (pd.concat(kept, ignore_index=True) if kept else None), log


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    files = sorted(glob.glob(CLASS3_GLOB, recursive=True))
    if not files:
        raise FileNotFoundError(f"No files match {CLASS3_GLOB}")
    os.makedirs(OUT_DIR, exist_ok=True)

    df, n_batches = load_raw(files)
    n0 = len(df)

    # sanity check that the units are still what Stage 1a found
    mag_med = float(np.sqrt(df.x ** 2 + df.y ** 2 + df.z ** 2).median())
    if ACCEL_UNIT == "g" and not 0.7 <= mag_med <= 1.3:
        raise ValueError(f"median |a| is {mag_med:.2f}, not ~1 g; check ACCEL_UNIT")

    # step 1: remove duplicate readings
    key = ["session_id", "timestamp", "x", "y", "z"]
    dup = df.duplicated(key)
    raw_per_session = df.groupby("session_id").size()
    dup_per_session = dup.groupby(df.session_id).sum()
    df = df[~dup].reset_index(drop=True)

    logs, parts = [], []
    for sid, d in df.groupby("session_id", sort=False):
        clean, log = clean_session(sid, d, int(raw_per_session[sid]), int(dup_per_session[sid]))
        logs.append(log)
        if clean is not None:
            parts.append(clean)

    log = pd.DataFrame(logs).sort_values("start_utc").reset_index(drop=True)
    log.to_csv(OUT_LOG, index=False)

    cols = ["session_id", "run_id", "run_km", "vehicletype", "timestamp", "t",
            "latitude", "longitude", "speed_kmh", "speed_ms",
            "x", "y", "z", "amag", "x_dyn", "y_dyn", "z_dyn", "amag_dyn"]
    clean = pd.concat(parts, ignore_index=True)
    clean = clean[[c for c in cols if c in clean.columns]]
    clean.to_parquet(OUT_CLEAN, index=False)

    # ---------------- printed summary ----------------
    kept = log[log.status == "kept"]
    line = "-" * 70
    print(line)
    print("STAGE 1b - Class 3 cleaning")
    print(line)
    print(f"Files / batches / raw readings : {len(files)} / {n_batches:,} / {n0:,}")
    print(f"1. duplicates removed          : {int(dup.sum()):,} ({100 * dup.mean():.1f}%)")
    print(f"2. readings sharing a timestamp: {int(log.shared_timestamp_readings.sum()):,} "
          f"spread over <= {BURST_CAP_MS:.0f} ms")
    print(f"3. runs found (gap > {RUN_GAP_S:.0f} s)     : {int(log.runs_total.sum())}")
    print(f"   dropped < {MIN_RUN_KM} km            : {int(log.runs_too_short_km.sum())}")
    print(f"   dropped < {MIN_RUN_READINGS} readings      : {int(log.runs_too_few_readings.sum())}")
    print(f"   runs kept                   : {int(log.runs_kept.sum())}")
    print(f"   readings < {MIN_SPEED_KMH:.0f} km/h dropped   : {int(log.slow_readings_dropped.sum()):,}")
    print(f"4. units                       : x, y, z {ACCEL_UNIT} -> m/s^2 (x {G}); "
          f"median |a| = {clean.amag.median():.2f} m/s^2")
    print(f"5. gravity removed             : median |a|_dyn = {clean.amag_dyn.median():+.3f} m/s^2, "
          f"SD = {clean.amag_dyn.std():.3f} m/s^2")
    print(f"6. sessions < {LOW_RATE_HZ:.0f} Hz flagged     : {int(kept.low_rate_flag.sum())} of {len(kept)} kept")
    print(line)
    print(f"Sessions kept / rejected       : {len(kept)} / {int((log.status == 'rejected').sum())}")
    print(f"Clean readings                 : {len(clean):,} ({100 * len(clean) / n0:.1f}% of raw)")
    print(f"Distance kept                  : {kept.km_kept.sum():.1f} km")
    for reg, g in kept.groupby("region"):
        print(f"   {reg:27s} {len(g):3d} sessions, {g.km_kept.sum():7.1f} km")
    rej = log[log.status == "rejected"]
    if len(rej):
        print("Rejected sessions:")
        for _, r in rej.iterrows():
            print(f"   {r.session_id}: {r.reason}")
    print(line)
    print(f"Saved {OUT_CLEAN}  ({len(clean):,} rows x {clean.shape[1]} columns)")
    print(f"Saved {OUT_LOG}  ({len(log)} sessions)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
