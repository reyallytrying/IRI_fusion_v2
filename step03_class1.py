"""
step03_class1.py  -  Stage 2a: inspect and clean the Class 1 (professional survey) tables
=========================================================================================
Part A inspects the raw survey tables and prints what it finds.
Part B keeps the DAYTIME (SIANG) runs only, marks invalid rows, flags low-quality
rows, records each lane's direction of travel and checks which image files exist.

Input : data/Combined Raw Class 1/Numeric/{1m,10m,100m}/*.csv
        data/Combined Raw Class 1/<any image subfolder>/*.jpg
Output: output/class1_10m.parquet           10 m segments, daytime runs
        output/class1_100m.parquet          100 m segments, daytime runs
        output/class1_track.parquet         5 m position/time track with direction of travel
        output/class1_survey_summary.csv    one row per daytime survey run

Run:   python step03_class1.py
Needs: numpy, pandas, pyarrow
"""

import glob
import os
import re

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
CLASS1_ROOT = os.path.join("data", "Combined Raw Class 1")
NUMERIC = os.path.join(CLASS1_ROOT, "Numeric")
FOLDERS = {"10m": "10m", "100m": "100m", "track": "1m"}   # the "1m" folder is really 5 m spacing
OUT_DIR = "output"

IRI_CAP = 30.0            # LANE_IRI at or above this is a cap value -> invalid
LOW_QUALITY = 75          # min(LWP_QUALITY, RWP_QUALITY) below this -> flagged, kept
LOW_SPEED_KMH = 20.0      # used only to describe the capped rows
IMAGE_EXT = (".jpg", ".jpeg")
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

LINE = "-" * 78


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def parse_survey_name(name):
    """'LOCATION3_SIANG_L1' -> (3, 'L1', 'day'). Lane = last L/R + digit in the name."""
    s = str(name).upper()
    loc = re.search(r"LOCATION\s*_?\s*(\d+)", s)
    lanes = re.findall(r"(?<![A-Z])([LR]\d)(?!\d)", s)
    run = "day" if "SIANG" in s else "night"
    return (int(loc.group(1)) if loc else np.nan), (lanes[-1] if lanes else None), run


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing (0 = north, 90 = east) from point 1 to point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def compass(b):
    return COMPASS[int(((b + 22.5) % 360) // 45)] if pd.notna(b) else None


def hms_to_seconds(col):
    """'03:00:10', '03:00:10.81' or '3:00:10.909090909' -> seconds of the day.
    Parsed explicitly: pd.to_timedelta guesses one format from the first value
    and silently misreads values written differently."""
    p = col.astype("string").str.strip().str.extract(r"^(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
    return p[0].astype(float) * 3600 + p[1].astype(float) * 60 + p[2].astype(float)


def is_marked(col):
    """True where a marker column (JEMBATAN, RIGID, ASPAL) holds a real value."""
    s = col.astype("string").str.strip()
    return s.notna() & ~s.isin(["", "0", "0.0", "nan", "NaN", "None"])


def load_folder(sub):
    files = sorted(glob.glob(os.path.join(NUMERIC, sub, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in {os.path.join(NUMERIC, sub)}")
    parts = []
    for p in files:
        d = pd.read_csv(p, low_memory=False)
        d.columns = [c.strip().upper() for c in d.columns]
        d["SOURCE_FILE"] = os.path.basename(p)
        parts.append(d)
    return pd.concat(parts, ignore_index=True), files


def list_images():
    """All image files under Class 1 (any subfolder except Numeric), by file name."""
    found = {}
    for p in glob.glob(os.path.join(CLASS1_ROOT, "**", "*"), recursive=True):
        if p.lower().endswith(IMAGE_EXT) and os.sep + "Numeric" + os.sep not in p:
            found.setdefault(os.path.basename(p).lower(), p)
    return found


# ----------------------------------------------------------------------------
# Part A - inspection
# ----------------------------------------------------------------------------
def inspect(raw, files, images):
    print(LINE)
    print("PART A - INSPECTION OF THE RAW CLASS 1 TABLES")
    print(LINE)
    for key, d in raw.items():
        sub = FOLDERS[key]
        names = d["SURVEY_NAME"].dropna().unique()
        spacing = (d.sort_values(["SURVEY_NAME", "CHAINAGE"])
                     .groupby("SURVEY_NAME")["CHAINAGE"].diff().dropna())
        print(f"Numeric/{sub}: {len(files[key])} files, {len(d):,} rows, {len(names)} surveys, "
              f"chainage step median {spacing.median():.1f} m")
    d = raw["10m"]
    print(f"\nColumns ({d.shape[1] - 1}): {', '.join(c for c in d.columns if c != 'SOURCE_FILE')}")

    print("\nSurveys (from the 10 m table):")
    s = d.groupby("SURVEY_NAME").agg(rows=("CHAINAGE", "size"), date=("SURVEY_DATE", "first"),
                                     t0=("GPS_TIME", "first"), km=("CHAINAGE", "max"))
    for name, r in s.iterrows():
        loc, lane, run = parse_survey_name(name)
        print(f"  {name:32s} loc {loc!s:>3} lane {lane!s:3} {run:5s} {r.date!s:>10} "
              f"start {r.t0!s:>12} UTC  {r.km / 1000:5.2f} km  {r.rows:4d} rows")
    bad = [n for n in s.index if parse_survey_name(n)[1] is None or pd.isna(parse_survey_name(n)[0])]
    if bad:
        print(f"  WARNING: could not read location/lane from: {bad}")

    print("\nMissing values in key columns (10 m table):")
    for c in ["LANE_IRI", "LWP_IRI", "RWP_IRI", "LWP_QUALITY", "RWP_QUALITY", "LATITUDE",
              "LONGITUDE", "GPS_TIME", "SPEED", "FRAME_FILENAME", "JEMBATAN"]:
        if c in d.columns:
            print(f"  {c:16s} {int(d[c].isna().sum()):6,} missing of {len(d):,}")

    iri = pd.to_numeric(d["LANE_IRI"], errors="coerce")
    q = d[["LWP_QUALITY", "RWP_QUALITY"]].apply(pd.to_numeric, errors="coerce").min(axis=1)
    sp = pd.to_numeric(d["SPEED"], errors="coerce")
    cap = iri >= IRI_CAP
    print(f"\nLANE_IRI (10 m): median {iri.median():.2f}, 95th pct {iri.quantile(.95):.2f}, "
          f"max {iri.max():.2f} m/km")
    print(f"LANE_IRI >= {IRI_CAP:.0f}: {int(cap.sum())} rows "
          f"(distinct values: {sorted(iri[cap].round(2).unique())[:5]})")
    if cap.any():
        print(f"  of these, quality = 0      : {int((q[cap] == 0).sum())} / {int(cap.sum())}")
        print(f"  survey speed, capped rows  : median {sp[cap].median():.1f} km/h, "
              f"{int((sp[cap] < LOW_SPEED_KMH).sum())} below {LOW_SPEED_KMH:.0f} km/h")
        print(f"  survey speed, other rows   : median {sp[~cap].median():.1f} km/h")
    print(f"Quality = 0 (any IRI): {int((q == 0).sum())} rows;  quality < {LOW_QUALITY}: "
          f"{int((q < LOW_QUALITY).sum())} rows")
    print(f"Bridge rows (JEMBATAN marked): {int(is_marked(d['JEMBATAN']).sum()) if 'JEMBATAN' in d else 'column missing'}")
    print(f"Duplicate (survey, chainage) rows: {int(d.duplicated(['SURVEY_NAME', 'CHAINAGE']).sum())}")
    print(f"GPS_TIME examples: {list(d['GPS_TIME'].dropna().astype(str).head(3))}; "
          f"unreadable: {int(hms_to_seconds(d['GPS_TIME']).isna().sum() - d['GPS_TIME'].isna().sum())}")
    print(f"\nImage files found: {len(images):,} (in "
          f"{len({os.path.dirname(p) for p in images.values()})} folders)")


# ----------------------------------------------------------------------------
# Part B - cleaning
# ----------------------------------------------------------------------------
def tidy(d):
    """Rename to lower-case working columns and add survey identity, UTC time, quality."""
    ids = d["SURVEY_NAME"].map(parse_survey_name)
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    out = pd.DataFrame({
        "survey": d["SURVEY_NAME"].astype(str),
        "location": pd.array(ids.str[0], dtype="Int64"), "lane": ids.str[1], "run": ids.str[2],
        "chainage": num("CHAINAGE"),
        "lat": num("LATITUDE"), "lon": num("LONGITUDE"),
        "iri": num("LANE_IRI"), "iri_lwp": num("LWP_IRI"), "iri_rwp": num("RWP_IRI"),
        "lwp_quality": num("LWP_QUALITY"), "rwp_quality": num("RWP_QUALITY"),
        "survey_speed_kmh": num("SPEED"),
        "grade": num("GRADE"), "curvature": num("HORIZONTAL_CURVATURE"),
        "cross_slope": num("CROSS_SLOPE"),
        "frame": d["FRAME_FILENAME"].astype("string").str.strip() if "FRAME_FILENAME" in d else pd.NA,
        "bridge": is_marked(d["JEMBATAN"]) if "JEMBATAN" in d else False,
        "surface": np.where(is_marked(d["RIGID"]) if "RIGID" in d else False, "rigid",
                            np.where(is_marked(d["ASPAL"]) if "ASPAL" in d else False, "asphalt", "unknown")),
    })
    out["quality"] = out[["lwp_quality", "rwp_quality"]].min(axis=1)
    date = pd.to_datetime(d["SURVEY_DATE"], format="%d/%m/%Y", errors="coerce")
    tod_s = hms_to_seconds(d["GPS_TIME"])
    out["survey_date"] = date
    out["tod_s"] = tod_s                                       # UTC seconds of the day
    out["utc_time"] = date + pd.to_timedelta(tod_s, unit="s")
    return out


def mark_rows(df):
    capped = df.iri >= IRI_CAP
    q0 = df.quality <= 0
    missing = df.iri.isna()
    df["invalid"] = capped | q0 | df.bridge | missing
    reason = np.select([missing, capped, q0, df.bridge],
                       ["iri_missing", "iri_cap", "quality_0", "bridge"], default="")
    df["invalid_reason"] = reason
    df["low_quality_flag"] = (df.quality < LOW_QUALITY) & ~df.invalid
    return df


def attach_images(df, images):
    name = df.frame.astype("string").str.replace("\\", "/", regex=False).str.split("/").str[-1]
    key = name.str.lower()
    no_ext = ~key.fillna("").str.endswith(IMAGE_EXT)
    key = key.where(~no_ext, key + ".jpg")                     # FRAME_FILENAME without extension
    df["image_path"] = key.map(images)
    df["image_exists"] = df.image_path.notna()
    return df


def add_track_bearing(track):
    """Bearing at each 5 m point (towards the next point) and one direction per survey."""
    track = track.sort_values(["survey", "chainage"]).reset_index(drop=True)
    nxt = track.groupby("survey")[["lat", "lon"]].shift(-1)
    track["bearing_deg"] = bearing_deg(track.lat, track.lon, nxt.lat, nxt.lon)
    track["bearing_deg"] = track.groupby("survey")["bearing_deg"].ffill()   # last point
    lane_dir = {}
    for s, g in track.dropna(subset=["lat", "lon"]).groupby("survey"):
        b = bearing_deg(g.lat.iloc[0], g.lon.iloc[0], g.lat.iloc[-1], g.lon.iloc[-1])  # start -> end
        lane_dir[s] = float(b)
    track["direction_deg"] = track.survey.map(lane_dir)
    track["direction"] = track.direction_deg.map(compass)
    return track, lane_dir


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, files = {}, {}
    for key, sub in FOLDERS.items():
        raw[key], files[key] = load_folder(sub)
    images = list_images()

    inspect(raw, files, images)

    print("\n" + LINE)
    print("PART B - CLEANING (daytime runs only)")
    print(LINE)
    tables = {}
    for key, d in raw.items():
        t = tidy(d)
        night = t.run == "night"
        print(f"{FOLDERS[key]:>4s} folder: kept {int((~night).sum()):,} daytime rows "
              f"({t.loc[~night, 'survey'].nunique()} runs); excluded {int(night.sum()):,} night rows "
              f"({t.loc[night, 'survey'].nunique()} runs)")
        tables[key] = t[~night].reset_index(drop=True)

    # direction of travel from the 5 m track
    track, lane_dir = add_track_bearing(tables["track"])
    track = attach_images(track, images)

    out = {}
    for key in ("10m", "100m"):
        t = mark_rows(tables[key])
        t = attach_images(t, images)
        t["direction_deg"] = t.survey.map(lane_dir)
        t["direction"] = t.direction_deg.map(compass)
        out[key] = t.sort_values(["survey", "chainage"]).reset_index(drop=True)

    c10 = out["10m"]
    print(f"\n10 m rows: {len(c10):,}  invalid {int(c10.invalid.sum()):,} "
          f"(cap {int((c10.invalid_reason == 'iri_cap').sum())}, "
          f"quality 0 {int((c10.invalid_reason == 'quality_0').sum())}, "
          f"bridge {int((c10.invalid_reason == 'bridge').sum())}, "
          f"missing {int((c10.invalid_reason == 'iri_missing').sum())})  "
          f"flagged quality < {LOW_QUALITY}: {int(c10.low_quality_flag.sum()):,}")
    print(f"           with an existing image: {int(c10.image_exists.sum()):,} "
          f"({100 * c10.image_exists.mean():.1f}%)")
    miss = c10.loc[c10.frame.notna() & ~c10.image_exists, "frame"]
    if len(miss):
        print(f"           frames named but not found: {len(miss):,}, e.g. {list(miss.head(3))}")
    c100 = out["100m"]
    print(f"100 m rows: {len(c100):,}  invalid {int(c100.invalid.sum()):,}  "
          f"flagged {int(c100.low_quality_flag.sum()):,}")
    print(f"5 m track points: {len(track):,} over {track.survey.nunique()} runs")

    # summary: one row per daytime run
    g = c10.groupby("survey")
    summ = pd.DataFrame({
        "location": g.location.first(), "lane": g.lane.first(),
        "survey_date": g.survey_date.first().dt.date,
        "start_utc": g.utc_time.min(), "end_utc": g.utc_time.max(),
        "direction_deg": g.direction_deg.first().round(0), "direction": g.direction.first(),
        "km": (g.chainage.max() / 1000).round(2),
        "rows": g.size(), "invalid": g.invalid.sum(),
        "invalid_cap": g.invalid_reason.apply(lambda s: (s == "iri_cap").sum()),
        "invalid_quality0": g.invalid_reason.apply(lambda s: (s == "quality_0").sum()),
        "invalid_bridge": g.invalid_reason.apply(lambda s: (s == "bridge").sum()),
        "flagged_low_quality": g.low_quality_flag.sum(),
        "median_iri": g.apply(lambda x: x.loc[~x.invalid, "iri"].median(), include_groups=False).round(2),
        "rows_with_image": g.image_exists.sum(),
        "track_points_5m": track.groupby("survey").size().reindex(g.size().index).fillna(0).astype(int),
    }).reset_index().sort_values(["location", "lane"])

    c10.to_parquet(os.path.join(OUT_DIR, "class1_10m.parquet"), index=False)
    c100.to_parquet(os.path.join(OUT_DIR, "class1_100m.parquet"), index=False)
    track.to_parquet(os.path.join(OUT_DIR, "class1_track.parquet"), index=False)
    summ.to_csv(os.path.join(OUT_DIR, "class1_survey_summary.csv"), index=False)

    print("\nDaytime runs:")
    show = ["survey", "location", "lane", "direction", "direction_deg", "km", "rows", "invalid",
            "flagged_low_quality", "median_iri", "rows_with_image"]
    print(summ[show].to_string(index=False))
    print(LINE)
    for f in ("class1_10m.parquet", "class1_100m.parquet", "class1_track.parquet", "class1_survey_summary.csv"):
        print(f"Saved {os.path.join(OUT_DIR, f)}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
