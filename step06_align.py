"""
step06_align.py  -  Stage 3b: align phone readings BY LOCATION to the daytime survey lane
==========================================================================================
Each phone run that step 5 MATCHED (not ambiguous) to a daytime lane is placed
on that lane's daytime track by position. The daytime run supplies the IRI labels
and images later, so every reading gets a daytime chainage and a 10 m / 100 m segment.

Steps
  1. location check   every reading's phone GPS position is projected onto the matched
                      lane's track; readings beyond either end of the survey, > 15 m away,
                      with no usable heading, or travelling against the lane are removed
  2. placement        kept readings get the daytime chainage of their nearest track point
  3. segments         seg_end = ceil(chainage / 10) * 10  and  ceil(chainage / 100) * 100
                      (survey CHAINAGE marks the END of a segment); alignment_error_m is
                      the distance from the phone position to the daytime track
  4. method check     for every 10 m phone segment, the nearest daytime segment of ANY lane
                      by GPS distance alone is compared with the lane chosen in step 5

Input : output/class3_clean.parquet      (step 2)
        output/session_matches.csv       (step 5)
        output/class1_track.parquet, output/class1_10m.parquet, output/class1_100m.parquet (step 3)
Output: output/class3_aligned.parquet    one row per kept reading
        output/alignment_summary.csv     readings kept / removed per session and run
        output/alignment_check.csv       per-segment GPS-only lane vs step-5 lane

Run:   python step06_align.py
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
IN_MATCH = os.path.join(OUT_DIR, "session_matches.csv")
IN_TRACK = os.path.join(OUT_DIR, "class1_track.parquet")
IN_10 = os.path.join(OUT_DIR, "class1_10m.parquet")
IN_100 = os.path.join(OUT_DIR, "class1_100m.parquet")
OUT_ALIGNED = os.path.join(OUT_DIR, "class3_aligned.parquet")
OUT_SUMMARY = os.path.join(OUT_DIR, "alignment_summary.csv")
OUT_CHECK = os.path.join(OUT_DIR, "alignment_check.csv")

MAX_DIST_M = 15.0         # readings further than this from the matched track are removed
DIR_TOL_DEG = 45.0        # heading must agree with the lane's local bearing within this
MIN_STEP_M = 3.0          # heading is only computed over GPS steps at least this long
HEADING_FILL_S = 5.0      # a missing heading may borrow the nearest known one within this time
TRACK_GAP_M = 20.0        # track points further apart than this are not joined into a line
SEG_SIZES = (10, 100)


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def to_xy(lat, lon, lat0, lon0):
    x = (np.asarray(lon, float) - lon0) * 111_320.0 * np.cos(np.radians(lat0))
    y = (np.asarray(lat, float) - lat0) * 110_540.0
    return np.c_[x, y]


def bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angle_diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


class LaneLine:
    """A lane's daytime 5 m track as a polyline. project() returns, for each point,
    the distance to the line, the chainage of the nearest point ON the line, the
    lane's local bearing there, and whether the point lies beyond either end."""

    def __init__(self, g):
        g = g.dropna(subset=["lat", "lon"]).sort_values("chainage").reset_index(drop=True)
        self.lat0, self.lon0 = g.lat.mean(), g.lon.mean()
        self.xy = to_xy(g.lat, g.lon, self.lat0, self.lon0)
        self.ch = g.chainage.to_numpy(float)
        self.bearing = g.bearing_deg.to_numpy(float)
        self.tree = cKDTree(self.xy)
        self.joined = np.linalg.norm(np.diff(self.xy, axis=0), axis=1) <= TRACK_GAP_M
        self.n = len(self.xy)

    def project(self, lat, lon):
        p = to_xy(lat, lon, self.lat0, self.lon0)
        d, j = self.tree.query(p)
        ch = self.ch[j].copy()
        brg = self.bearing[j].copy()
        beyond = np.zeros(len(p), bool)
        for k in (j - 1, j):                                   # the two segments at vertex j
            ok = (k >= 0) & (k < self.n - 1)
            kk = np.where(ok, k, 0)
            ok &= self.joined[kk]
            a, b = self.xy[kk], self.xy[kk + 1]
            ab = b - a
            t_raw = np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9)
            t = np.clip(t_raw, 0, 1)
            dk = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
            better = ok & (dk < d)
            d = np.where(better, dk, d)
            ch = np.where(better, self.ch[kk] + t * (self.ch[kk + 1] - self.ch[kk]), ch)
            brg = np.where(better, self.bearing[kk], brg)
        # beyond the ends: nearest vertex is the first/last one and the point lies past it
        for end, nb, sign in ((0, 1, -1), (self.n - 1, self.n - 2, 1)):
            at_end = j == end
            if at_end.any() and self.n > 1:
                v = self.xy[end] - self.xy[nb]
                beyond |= at_end & (np.einsum("ij,j->i", p - self.xy[end], v) > 0)
        return d, ch, brg, beyond


# ----------------------------------------------------------------------------
# Phone positions and headings per reading
# ----------------------------------------------------------------------------
def reading_positions(r):
    """r: readings of ONE run sorted by t. GPS updates ~1 Hz while readings arrive ~20 Hz,
    so each reading's position is interpolated in time between GPS fixes, and its
    heading is the bearing of the GPS step it falls in."""
    lat, lon, t = r.latitude.to_numpy(float), r.longitude.to_numpy(float), r.t.to_numpy(float)
    valid = ~np.isnan(lat) & ~np.isnan(lon) & ((lat != 0) | (lon != 0))
    idx = np.where(valid)[0]
    if len(idx) < 2:
        return np.full(len(r), np.nan), np.full(len(r), np.nan), np.full(len(r), np.nan)
    moved = np.r_[True, (np.diff(lat[idx]) != 0) | (np.diff(lon[idx]) != 0)]
    f = idx[moved]                                             # readings where a new fix arrived
    ft, flat, flon = t[f], lat[f], lon[f]
    plat, plon = np.interp(t, ft, flat), np.interp(t, ft, flon)

    # heading of each fix -> next fix, only for steps >= MIN_STEP_M
    nlat, nlon = np.r_[flat[1:], np.nan], np.r_[flon[1:], np.nan]
    xy = to_xy(nlat, nlon, flat.mean(), flon.mean()) - to_xy(flat, flon, flat.mean(), flon.mean())
    step = np.hypot(xy[:, 0], xy[:, 1])
    fh = np.where(step >= MIN_STEP_M, bearing_deg(flat, flon, nlat, nlon), np.nan)
    known = ~np.isnan(fh)
    if known.any() and (~known).any():                         # borrow the nearest known heading
        kt, kh = ft[known], fh[known]
        pos = np.clip(np.searchsorted(kt, ft[~known]), 0, len(kt) - 1)
        prev = np.clip(pos - 1, 0, len(kt) - 1)
        use = np.where(np.abs(kt[prev] - ft[~known]) < np.abs(kt[pos] - ft[~known]), prev, pos)
        fill = np.where(np.abs(kt[use] - ft[~known]) <= HEADING_FILL_S, kh[use], np.nan)
        fh[~known] = fill
    seg = np.clip(np.searchsorted(ft, t, side="right") - 1, 0, len(f) - 1)
    return plat, plon, fh[seg]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    for p in (IN_PHONE, IN_MATCH, IN_TRACK, IN_10, IN_100):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run steps 2, 3 and 5 first")
    phone = pd.read_parquet(IN_PHONE)
    matches = pd.read_csv(IN_MATCH)
    track = pd.read_parquet(IN_TRACK)
    c10, c100 = pd.read_parquet(IN_10), pd.read_parquet(IN_100)

    # run -> accepted lane;  ambiguous / unmatched runs are not aligned
    acc = matches[matches.decision == "MATCHED"].set_index("run_id")["survey"].to_dict()
    outcome = matches.groupby("run_id").run_outcome.first() if len(matches) else pd.Series(dtype=str)
    run_sizes = phone.groupby("run_id").agg(session_id=("session_id", "first"), readings=("t", "size"))
    run_sizes["status"] = run_sizes.index.map(lambda r: "MATCHED" if r in acc else
                                              outcome.get(r, "NO_LANE_IN_AREA"))

    lanes = {s: LaneLine(g) for s, g in track.groupby("survey")}
    meta = track.groupby("survey").agg(location=("location", "first"), lane=("lane", "first"),
                                       lane_direction=("direction", "first"))
    valid10 = set(map(tuple, c10.loc[~c10.invalid, ["survey", "chainage"]].itertuples(index=False)))
    valid100 = set(map(tuple, c100.loc[~c100.invalid, ["survey", "chainage"]].itertuples(index=False)))

    kept_parts, summ = [], []
    for run_id, survey in acc.items():
        r = phone[phone.run_id == run_id].sort_values("t").reset_index(drop=True)
        L = lanes[survey]
        plat, plon, head = reading_positions(r)
        d, ch, brg, beyond = L.project(plat, plon)
        d = np.where(np.isnan(plat), np.inf, d)

        # each removed reading is counted under the FIRST reason that applies
        off_end = beyond & ~np.isnan(plat)
        far = ~off_end & (d > MAX_DIST_M)
        no_head = ~off_end & ~far & np.isnan(head)
        wrong = ~off_end & ~far & ~no_head & (angle_diff(head, brg) > DIR_TOL_DEG)
        keep = ~(off_end | far | no_head | wrong)

        k = r[keep].copy()
        k["survey"] = survey
        k["location"], k["lane"] = meta.loc[survey, "location"], meta.loc[survey, "lane"]
        k["lane_direction"] = meta.loc[survey, "lane_direction"]
        k["phone_lat"], k["phone_lon"] = plat[keep], plon[keep]
        k["phone_heading_deg"] = head[keep]
        k["lane_bearing_deg"] = brg[keep]
        k["heading_diff_deg"] = angle_diff(head[keep], brg[keep])
        k["chainage"] = ch[keep]
        k["alignment_error_m"] = d[keep]
        for s in SEG_SIZES:
            se = np.ceil(k["chainage"] / s) * s
            k[f"seg_end_{s}m"] = np.where(se == 0, s, se).astype(int)
        k["seg10_valid"] = [(survey, c) in valid10 for c in k.seg_end_10m]
        k["seg100_valid"] = [(survey, c) in valid100 for c in k.seg_end_100m]
        kept_parts.append(k)

        summ.append({
            "session_id": r.session_id.iloc[0], "run_id": run_id, "status": "MATCHED", "survey": survey,
            "readings": len(r), "removed_far_gt15m": int(far.sum()), "removed_wrong_direction": int(wrong.sum()),
            "removed_no_heading": int(no_head.sum()), "removed_beyond_survey_ends": int(off_end.sum()),
            "kept": int(keep.sum()), "kept_pct": round(100 * keep.mean(), 1),
            "align_err_median_m": round(float(np.median(d[keep])), 2) if keep.any() else np.nan,
            "align_err_p90_m": round(float(np.percentile(d[keep], 90)), 2) if keep.any() else np.nan,
            "chainage_from": round(float(ch[keep].min()), 1) if keep.any() else np.nan,
            "chainage_to": round(float(ch[keep].max()), 1) if keep.any() else np.nan,
            "segments_10m": int(k.seg_end_10m.nunique()), "segments_10m_valid": int(k.loc[k.seg10_valid, "seg_end_10m"].nunique()),
        })

    # runs that are not aligned (ambiguous, unmatched, no lane in area)
    for run_id, rs in run_sizes[run_sizes.status != "MATCHED"].iterrows():
        summ.append({"session_id": rs.session_id, "run_id": run_id, "status": rs.status, "survey": "",
                     "readings": int(rs.readings), "kept": 0, "kept_pct": 0.0})
    summary = pd.DataFrame(summ).sort_values(["session_id", "run_id"]).reset_index(drop=True)
    counts = ["readings", "removed_far_gt15m", "removed_wrong_direction", "removed_no_heading",
              "removed_beyond_survey_ends", "kept", "segments_10m", "segments_10m_valid"]
    summary[counts] = summary[counts].astype("Int64")
    summary.to_csv(OUT_SUMMARY, index=False)

    if not kept_parts:
        print("No MATCHED runs in session_matches.csv - nothing to align.")
        return
    aligned = pd.concat(kept_parts, ignore_index=True)
    aligned.to_parquet(OUT_ALIGNED, index=False)

    # ------------------------------------------------------------------
    # 4. check: per 10 m phone segment, nearest daytime point of ANY lane by GPS alone
    # ------------------------------------------------------------------
    lat0, lon0 = track.lat.mean(), track.lon.mean()
    tr = track.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    tree = cKDTree(to_xy(tr.lat, tr.lon, lat0, lon0))
    seg = aligned.groupby(["run_id", "survey", "seg_end_10m"]).agg(
        session_id=("session_id", "first"), lat=("phone_lat", "mean"), lon=("phone_lon", "mean"),
        readings=("t", "size")).reset_index()
    dist, j = tree.query(to_xy(seg.lat, seg.lon, lat0, lon0))
    near = tr.loc[j]
    seg["gps_nearest_survey"] = near.survey.to_numpy()
    seg["gps_nearest_seg_end_10m"] = (np.ceil(near.chainage.to_numpy() / 10) * 10).astype(int)
    seg["gps_nearest_dist_m"] = dist.round(2)
    same_loc = near.location.to_numpy() == seg.survey.map(meta.location).to_numpy()
    opposite = angle_diff(near.direction_deg.to_numpy(),
                          seg.survey.map(track.groupby("survey").direction_deg.first()).to_numpy()) > 90
    seg["gps_lane_result"] = np.select(
        [seg.gps_nearest_survey == seg.survey, same_loc & opposite, same_loc],
        ["same lane", "opposite-direction lane", "other same-direction lane"], default="other road")
    seg["same_segment"] = (seg.gps_lane_result == "same lane") & (seg.gps_nearest_seg_end_10m == seg.seg_end_10m)
    seg.to_csv(OUT_CHECK, index=False)

    # ---------------- printed summary ----------------
    line = "-" * 92
    n_amb = run_sizes[run_sizes.status == "AMBIGUOUS"]
    n_un = run_sizes[~run_sizes.status.isin(["MATCHED", "AMBIGUOUS"])]
    m = summary[summary.status == "MATCHED"]
    print(line)
    print("STAGE 3b - location-based alignment of phone readings to the daytime lane")
    print(line)
    print(f"Clean readings: {len(phone):,} in {len(run_sizes)} runs")
    print(f"  MATCHED runs aligned       : {len(m)} runs, {int(m.readings.sum()):,} readings")
    print(f"  AMBIGUOUS runs (not used)  : {len(n_amb)} runs, {int(n_amb.readings.sum()):,} readings")
    print(f"  unmatched / no lane (not used): {len(n_un)} runs, {int(n_un.readings.sum()):,} readings")
    print(line)
    print("1. Location check on every reading of the matched runs (removed):")
    for c, lab in [("removed_beyond_survey_ends", "beyond the start/end of the survey"),
                   ("removed_far_gt15m", f"> {MAX_DIST_M:.0f} m from the lane's track"),
                   ("removed_no_heading", "no usable heading"),
                   ("removed_wrong_direction", f"against the lane's direction (> {DIR_TOL_DEG:.0f} deg)")]:
        print(f"   {lab:42s} {int(m[c].sum()):9,}")
    print(f"   kept                                       {int(m.kept.sum()):9,} "
          f"({100 * m.kept.sum() / max(m.readings.sum(), 1):.1f}%)")
    print("\nPer session:")
    ps = m.groupby("session_id").agg(runs=("run_id", "size"), lanes=("survey", lambda s: ", ".join(sorted(set(s)))),
                                     readings=("readings", "sum"), far=("removed_far_gt15m", "sum"),
                                     wrong_dir=("removed_wrong_direction", "sum"),
                                     no_head=("removed_no_heading", "sum"),
                                     off_end=("removed_beyond_survey_ends", "sum"), kept=("kept", "sum"))
    ps["kept%"] = (100 * ps.kept / ps.readings).round(1)
    print(ps.to_string())
    print(line)
    e = aligned.alignment_error_m
    print(f"2-3. Placement: alignment_error_m median {e.median():.2f} m, 90th pct {e.quantile(.9):.2f} m, "
          f"max {e.max():.2f} m")
    print(f"     10 m segments reached: {aligned.groupby('survey').seg_end_10m.nunique().sum():,} "
          f"({aligned[aligned.seg10_valid].groupby('survey').seg_end_10m.nunique().sum():,} with a valid IRI label); "
          f"100 m segments: {aligned.groupby('survey').seg_end_100m.nunique().sum():,}")
    print(f"     readings on a valid 10 m label: {100 * aligned.seg10_valid.mean():.1f}%")
    print(line)
    print(f"4. Method check - {len(seg):,} phone 10 m segments; nearest daytime point of ANY lane by GPS alone:")
    for res in ["same lane", "other same-direction lane", "opposite-direction lane", "other road"]:
        n = int((seg.gps_lane_result == res).sum())
        print(f"   {res:28s} {n:7,}  ({100 * n / len(seg):5.1f}%)")
    print(f"   same lane AND same 10 m segment: {100 * seg.same_segment.mean():.1f}%")
    print(f"   -> GPS alone disagrees with the session-level lane for "
          f"{100 * (seg.gps_lane_result != 'same lane').mean():.1f}% of segments")
    print(line)
    print(f"Saved {OUT_ALIGNED}  ({len(aligned):,} readings x {aligned.shape[1]} columns)")
    print(f"Saved {OUT_SUMMARY}  ({len(summary)} runs)")
    print(f"Saved {OUT_CHECK}  ({len(seg):,} phone 10 m segments)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
