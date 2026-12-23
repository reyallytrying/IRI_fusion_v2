"""
step05_match_sessions.py  -  Stage 3a: which daytime survey lane did each phone run drive?
==========================================================================================
Matching uses LOCATION and DRIVING DIRECTION only. Time is NOT used, because the
phone was not recording during the daytime survey runs. Readings are NOT aligned
here; this step only decides run -> lane.

For every clean phone run and every daytime lane in the same area:
  1. coverage   share of the run's GPS fixes within 10 m of the lane's track
  2. distance   median distance from those fixes to the lane's track
  3. direction  share of the covered fixes whose direction of travel agrees with
                the lane's direction (within 45 degrees)
A lane is accepted only if coverage >= 50 % and direction agreement >= 80 %.
Among the lanes that pass, the closest one (smallest median distance) is chosen.
If two same-direction lanes pass and their median distances differ by < 1.5 m,
the run is AMBIGUOUS (no lane is chosen). No match is ever forced: runs on roads
with no daytime survey, unmatched/ambiguous runs and daytime lanes without a
phone run are all listed in session_unmatched.csv.

Input : output/class3_clean.parquet   (step02_clean_class3.py)
        output/class1_track.parquet   (step03_class1.py, daytime 5 m tracks with bearing)
Output: output/session_matches.csv    one row per phone run x candidate lane
        output/session_unmatched.csv  every phone run and every daytime lane without a match

Run:   python step05_match_sessions.py
Needs: numpy, pandas, pyarrow, scipy
"""

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
IN_PHONE = os.path.join(OUT_DIR, "class3_clean.parquet")
IN_TRACK = os.path.join(OUT_DIR, "class1_track.parquet")
OUT_MATCH = os.path.join(OUT_DIR, "session_matches.csv")
OUT_UNMATCH = os.path.join(OUT_DIR, "session_unmatched.csv")

AREA_M = 200.0            # a lane is a candidate if any phone fix is within this distance
COVER_M = 10.0            # "on the lane" if within this distance of the track
MIN_COVERAGE = 0.50       # accept only if at least this share of fixes is on the lane
DIR_TOL_DEG = 45.0        # direction agrees if within this angle
MIN_DIR_AGREE = 0.80      # accept only if at least this share of covered fixes agrees
AMBIG_M = 1.5             # same-direction lanes closer than this in median distance -> AMBIGUOUS
MIN_STEP_M = 3.0          # phone heading is only computed over GPS steps at least this long
TRACK_GAP_M = 20.0        # track points further apart than this are not joined into a line


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def to_xy(lat, lon, lat0, lon0):
    """Local flat x/y in metres around (lat0, lon0). Accurate to <0.1 % over a few km."""
    x = (np.asarray(lon) - lon0) * 111_320.0 * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * 110_540.0
    return np.c_[x, y]


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angle_diff(a, b):
    """Smallest absolute difference between two compass bearings (0-180)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


class LaneLine:
    """A lane's 5 m track as a polyline, for point-to-line distance and local bearing."""

    def __init__(self, g):
        g = g.dropna(subset=["lat", "lon"]).sort_values("chainage").reset_index(drop=True)
        self.lat0, self.lon0 = g.lat.mean(), g.lon.mean()
        self.xy = to_xy(g.lat, g.lon, self.lat0, self.lon0)
        self.bearing = g.bearing_deg.to_numpy()
        self.tree = cKDTree(self.xy)
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.joined = seg <= TRACK_GAP_M            # segment i joins point i and i+1

    def distance(self, lat, lon):
        """Distance (m) from each point to the polyline, and the nearest track index."""
        p = to_xy(lat, lon, self.lat0, self.lon0)
        d_vertex, j = self.tree.query(p)
        best = d_vertex.copy()
        n = len(self.xy)
        for k in (j - 1, j):                         # the two segments touching vertex j
            ok = (k >= 0) & (k < n - 1)
            kk = np.where(ok, k, 0)
            ok &= self.joined[kk] if n > 1 else False
            a, b = self.xy[kk], self.xy[np.minimum(kk + 1, n - 1)]
            ab = b - a
            t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9), 0, 1)
            d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
            best = np.where(ok, np.minimum(best, d), best)
        return best, j


# ----------------------------------------------------------------------------
# Phone runs -> GPS fixes with heading
# ----------------------------------------------------------------------------
def phone_fixes(phone):
    """One row per real GPS fix (position changed) per run, with the heading of travel."""
    p = phone[["session_id", "run_id", "t", "latitude", "longitude"]].dropna()
    p = p[(p.latitude != 0) | (p.longitude != 0)].sort_values(["run_id", "t"])
    moved = (p.groupby("run_id")[["latitude", "longitude"]].diff().abs().sum(axis=1) > 0)
    first = ~p.run_id.duplicated()
    f = p[moved | first].reset_index(drop=True)

    nxt = f.groupby("run_id")[["latitude", "longitude"]].shift(-1)
    xy_step = to_xy(nxt.latitude.fillna(f.latitude), nxt.longitude.fillna(f.longitude),
                    f.latitude.to_numpy(), f.longitude.to_numpy())   # metres to next fix
    step = np.hypot(xy_step[:, 0], xy_step[:, 1])
    head = bearing_deg(f.latitude, f.longitude, nxt.latitude, nxt.longitude)
    f["heading_deg"] = np.where(step >= MIN_STEP_M, head, np.nan)     # too-short steps: heading unknown
    return f


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def score(run_fixes, lane):
    d, j = lane.distance(run_fixes.latitude.to_numpy(), run_fixes.longitude.to_numpy())
    on = d <= COVER_M
    head = run_fixes.heading_deg.to_numpy()
    use = on & ~np.isnan(head)
    agree = angle_diff(head[use], lane.bearing[j[use]]) <= DIR_TOL_DEG
    return {
        "fixes_in_area": int((d <= AREA_M).sum()),
        "fixes_within_10m": int(on.sum()),
        "coverage_pct": 100 * on.mean(),
        "median_dist_m": float(np.median(d[on])) if on.any() else np.nan,
        "median_dist_all_m": float(np.median(d)),
        "direction_points": int(use.sum()),
        "direction_agree_pct": 100 * agree.mean() if use.any() else np.nan,
        "min_dist_m": float(d.min()),
    }


def decide(cands):
    """cands: score rows for ONE run. Returns the rows with a 'decision' column and the run outcome."""
    c = cands.copy()
    c["passes_coverage"] = c.coverage_pct >= 100 * MIN_COVERAGE
    c["passes_direction"] = c.direction_agree_pct.fillna(0) >= 100 * MIN_DIR_AGREE
    c["passes"] = c.passes_coverage & c.passes_direction
    # best = the CLOSEST lane (smallest median distance) among the lanes that pass; coverage and
    # direction only break ties. Parallel lanes both have ~100 % coverage, so ranking by coverage
    # first let a 1 % difference override a lane that was metres closer.
    c = c.sort_values(["passes", "median_dist_m", "coverage_pct", "direction_agree_pct"],
                      ascending=[False, True, False, False]).reset_index(drop=True)
    c["rank"] = np.arange(1, len(c) + 1)

    reasons = np.where(~c.passes_coverage & ~c.passes_direction, "rejected: coverage and direction",
              np.where(~c.passes_coverage, "rejected: coverage < 50%",
              np.where(~c.passes_direction, "rejected: direction < 80%", "passed")))
    c["decision"] = reasons
    passed = c[c.passes]
    if passed.empty:
        return c, "UNMATCHED", None, None

    best = passed.iloc[0]
    same_dir = passed[angle_diff(passed.lane_direction_deg, best.lane_direction_deg) <= DIR_TOL_DEG]
    close = same_dir[(same_dir.index != best.name)
                     & ((same_dir.median_dist_m - best.median_dist_m).abs() < AMBIG_M)]
    if len(close):
        lanes = [best.survey] + list(close.survey)
        c.loc[[best.name] + list(close.index), "decision"] = "AMBIGUOUS"
        return c, "AMBIGUOUS", None, lanes
    c.loc[best.name, "decision"] = "MATCHED"
    c.loc[passed.index.difference([best.name]), "decision"] = "passed, not best"
    return c, "MATCHED", best, None


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    for p in (IN_PHONE, IN_TRACK):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run steps 2 and 3 first")
    phone = pd.read_parquet(IN_PHONE)
    track = pd.read_parquet(IN_TRACK)

    lanes = {}
    for s, g in track.groupby("survey"):
        lanes[s] = {"line": LaneLine(g), "location": g.location.iloc[0], "lane": g.lane.iloc[0],
                    "direction": g.direction.iloc[0], "direction_deg": g.direction_deg.iloc[0],
                    "km": round(g.chainage.max() / 1000, 2)}

    fixes = phone_fixes(phone)
    run_info = phone.groupby("run_id").agg(session_id=("session_id", "first"), run_km=("run_km", "first"),
                                           readings=("t", "size"))

    rows, outcome, unmatched = [], {}, []
    for run_id, f in fixes.groupby("run_id"):
        info = run_info.loc[run_id]
        cand = []
        for s, L in lanes.items():
            sc = score(f, L["line"])
            if sc["min_dist_m"] > AREA_M:                    # not in the same area: not a candidate
                continue
            cand.append({"session_id": info.session_id, "run_id": run_id, "run_km": info.run_km,
                         "phone_fixes": len(f), "survey": s, "location": L["location"], "lane": L["lane"],
                         "lane_direction": L["direction"], "lane_direction_deg": L["direction_deg"], **sc})
        if not cand:
            outcome[run_id] = "NO_LANE_IN_AREA"
            unmatched.append({"kind": "phone_run", "session_id": info.session_id, "run_id": run_id,
                              "run_km": info.run_km, "reason": f"road not covered by a daytime survey (no lane within {AREA_M:.0f} m)"})
            continue
        c, status, best, amb = decide(pd.DataFrame(cand))
        c["run_outcome"] = status
        rows.append(c)
        outcome[run_id] = status
        if status == "UNMATCHED":
            b = c.sort_values("coverage_pct", ascending=False).iloc[0]
            unmatched.append({"kind": "phone_run", "session_id": info.session_id, "run_id": run_id,
                              "run_km": info.run_km,
                              "reason": f"no lane passed; closest {b.survey}: coverage {b.coverage_pct:.0f}%, "
                                        f"direction {b.direction_agree_pct:.0f}%"})
        elif status == "AMBIGUOUS":
            unmatched.append({"kind": "phone_run", "session_id": info.session_id, "run_id": run_id,
                              "run_km": info.run_km,
                              "reason": f"AMBIGUOUS between {' and '.join(amb)} "
                                        f"(median distances within {AMBIG_M} m)"})

    matches = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    num = ["coverage_pct", "median_dist_m", "median_dist_all_m", "direction_agree_pct", "min_dist_m",
           "lane_direction_deg"]
    if not matches.empty:
        matches[num] = matches[num].round(2)
    matches.to_csv(OUT_MATCH, index=False)

    # daytime lanes that no phone run was matched to
    matched_surveys = set(matches.loc[matches.decision == "MATCHED", "survey"]) if not matches.empty else set()
    for s, L in lanes.items():
        if s in matched_surveys:
            continue
        near = matches[matches.survey == s] if not matches.empty else pd.DataFrame()
        if near.empty:
            reason = f"no phone run within {AREA_M:.0f} m"
        elif (near.decision == "AMBIGUOUS").any():
            reason = "only AMBIGUOUS phone runs"
        else:
            b = near.sort_values("coverage_pct", ascending=False).iloc[0]
            reason = (f"no phone run passed; best {b.run_id}: coverage {b.coverage_pct:.0f}%, "
                      f"direction {b.direction_agree_pct:.0f}%")
        unmatched.append({"kind": "daytime_lane", "survey": s, "location": L["location"], "lane": L["lane"],
                          "lane_direction": L["direction"], "lane_km": L["km"], "reason": reason})
    um = pd.DataFrame(unmatched)
    um.to_csv(OUT_UNMATCH, index=False)

    # ---------------- printed summary ----------------
    oc = pd.Series(outcome)
    line = "-" * 84
    print(line)
    print("STAGE 3a - phone run -> daytime lane (location + direction only, no time)")
    print(line)
    print(f"Phone runs: {len(oc)} from {run_info.session_id.nunique()} sessions; "
          f"daytime lanes: {len(lanes)}")
    print(f"Thresholds: on-lane <= {COVER_M:.0f} m, coverage >= {100 * MIN_COVERAGE:.0f}%, "
          f"direction within {DIR_TOL_DEG:.0f} deg for >= {100 * MIN_DIR_AGREE:.0f}%, "
          f"ambiguous if same-direction lanes differ < {AMBIG_M} m")
    for k in ("MATCHED", "AMBIGUOUS", "UNMATCHED", "NO_LANE_IN_AREA"):
        print(f"  {k:16s} {int((oc == k).sum()):4d} runs")
    if not matches.empty:
        print("\nEVERY DECISION (one line per phone run x candidate lane; '-' = no heading data)")
        t = matches.sort_values(["run_id", "rank"])
        show = pd.DataFrame({
            "run": t.run_id, "lane": t.survey, "dir": t.lane_direction,
            "fixes": t.phone_fixes, "on_lane": t.fixes_within_10m,
            "cover%": t.coverage_pct.map("{:.0f}".format),
            "med_m": t.median_dist_m.map(lambda v: "-" if pd.isna(v) else f"{v:.1f}"),
            "dir%": t.direction_agree_pct.map(lambda v: "-" if pd.isna(v) else f"{v:.0f}"),
            "rank": t["rank"], "decision": t.decision, "run_outcome": t.run_outcome})
        print(show.to_string(index=False))
        m = matches[matches.decision == "MATCHED"]
        if len(m):
            print("\nMatched runs per daytime lane:")
            print(m.groupby("survey").agg(runs=("run_id", "size"), km=("run_km", "sum")).to_string())
        opp = matches[(matches.decision.str.startswith("rejected: direction")) & matches.passes_coverage]
        print(f"\nRun x lane pairs rejected ONLY by direction (on the road, wrong way): {len(opp)}")
    no_area = [r for r, o in outcome.items() if o == "NO_LANE_IN_AREA"]
    if no_area:
        print(f"\nRuns on roads with no daytime survey (no lane within {AREA_M:.0f} m): {len(no_area)}")
        print("  " + ", ".join(no_area))
    if len(um):
        print(f"\nNot matched: {int((um.kind == 'phone_run').sum())} phone runs, "
              f"{int((um.kind == 'daytime_lane').sum())} daytime lanes (details in {OUT_UNMATCH})")
        for _, r in um[um.kind == "daytime_lane"].iterrows():
            print(f"  lane {r.survey}: {r.reason}")
    print(line)
    print(f"Saved {OUT_MATCH}  ({len(matches)} run x lane rows)")
    print(f"Saved {OUT_UNMATCH}  ({len(um)} rows)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
