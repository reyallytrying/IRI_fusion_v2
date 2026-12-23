"""
step09_assemble.py  -  Stage 4c: line up both modalities and the label per road segment
========================================================================================
This step does NOT fuse features into one model input. It builds, for every road
segment, ONE row that holds:
    the IRI label           (Class 1 daytime survey)          -> what the models predict
    the vibration features  (Class 3 phone, step 7)           -> modality 1
    the image embedding     (Class 1 daytime images, step 8)  -> modality 2
all joined on the same key (location, lane, seg_end). Feature-level fusion
(concatenation, PCA, attention) happens later, in steps 10, 14 and 15.

Joins, in order (10 m; then 100 m the same way):
  1. start      vibration features               one row per (location, lane, seg_end) with phone data
  2. INNER JOIN Class 1 daytime labels           on (location, lane, seg_end)  -> rows without a label drop
  3. FILTER     invalid IRI (cap / quality 0 / bridge / missing) removed
  4. LEFT JOIN  image embeddings                 on (location, lane, seg_end)  -> has_image True/False
                (100 m: mean of the embeddings of its ten 10 m sub-segments)
  5. ADD        section_id = location + 200 m x 200 m spatial block (for grouped cross-validation)
  6. CHECK      one row per key, one IRI label per row, every column from the right source

Input : output/vib_features_10m.parquet, output/vib_features_100m.parquet   (step 7, Class 3)
        output/class1_10m.parquet, output/class1_100m.parquet               (step 3, Class 1 daytime)
        output/image_links.csv, output/img_embeddings.parquet               (step 8, Class 1 images)
Output: output/fused_10m.parquet, output/fused_100m.parquet
        output/fused_10m_no_images.csv   (same rows without the 1,280 image columns, for Excel)
        output/fusion_report.md

Run:   python step09_assemble.py
Needs: numpy, pandas, pyarrow
"""

import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings and sources
# ----------------------------------------------------------------------------
OUT_DIR = "output"
SRC = {
    "vib10": os.path.join(OUT_DIR, "vib_features_10m.parquet"),
    "vib100": os.path.join(OUT_DIR, "vib_features_100m.parquet"),
    "c1_10": os.path.join(OUT_DIR, "class1_10m.parquet"),
    "c1_100": os.path.join(OUT_DIR, "class1_100m.parquet"),
    "links": os.path.join(OUT_DIR, "image_links.csv"),
    "emb": os.path.join(OUT_DIR, "img_embeddings.parquet"),
}
OUT_REPORT = os.path.join(OUT_DIR, "fusion_report.md")
KEY = ["location", "lane", "seg_end"]
BLOCK_M = 200.0

# Class 1 columns taken in step 2 (source name -> fused name)
C1_LABEL = {"iri": "iri", "iri_lwp": "iri_lwp", "iri_rwp": "iri_rwp"}
C1_QUALITY = {"quality": "quality", "lwp_quality": "lwp_quality", "rwp_quality": "rwp_quality",
              "low_quality_flag": "low_quality_flag"}
C1_ROAD = {"surface": "surface", "survey_speed_kmh": "survey_speed_kmh", "grade": "grade",
           "curvature": "curvature", "cross_slope": "cross_slope"}
C1_META = {"survey": "survey", "direction": "direction", "lat": "seg_lat", "lon": "seg_lon"}
C1_FILTER = ["invalid", "invalid_reason"]          # used in step 3, then dropped

# Class 3 context columns (everything else from step 7 starting with mag_/x_/y_/z_ is a feature)
VIB_CONTEXT = ["speed_mean_ms", "speed_quality_ratio", "n_readings", "low_sample_flag",
               "alignment_error_m", "n_runs", "n_sessions", "vehicles", "fft_frames"]
VIB_PREFIX = ("mag_", "x_", "y_", "z_")
VIB_DROP = ["survey", "seg_valid", "segment_m"]   # Class 1-derived copies in step 7's file: not used

LINE = "-" * 84


def say(log, res, step, n, note=""):
    log.append({"resolution": f"{res} m", "step": step, "rows": n, "note": note})
    print(f"  [{res:>3} m] {step:44s} {n:8,} rows   {note}")


# ----------------------------------------------------------------------------
# Image table per key
# ----------------------------------------------------------------------------
def image_table_10m(links, emb):
    """(location, lane, seg_end) -> img_0..img_1279, for linked images with an embedding."""
    img_cols = [c for c in emb.columns if c.startswith("img_")]
    ok = links[links.status == "linked"][KEY + ["image_frame", "image_path"]]
    t = ok.merge(emb[["image_path"] + img_cols], on="image_path", how="inner")
    return t, img_cols


def image_table_100m(img10, img_cols):
    """Mean embedding of the linked 10 m sub-segments inside each 100 m segment."""
    t = img10.copy()
    t["seg_end"] = (np.ceil(t.seg_end / 100) * 100).astype(int)
    g = t.groupby(KEY)
    out = g[img_cols].mean()
    out.insert(0, "img_subsegments", g.size())
    return out.reset_index()


# ----------------------------------------------------------------------------
# One resolution
# ----------------------------------------------------------------------------
def assemble(res, vib, c1, links, emb, log, why_no_label, why_no_image):
    # ---- 1. start from the vibration features ------------------------------
    v = vib.drop(columns=[c for c in VIB_DROP if c in vib.columns]).copy()
    v["seg_end"] = v.seg_end.round().astype(int)
    vib_feat = [c for c in v.columns if c.startswith(VIB_PREFIX)]
    say(log, res, "1. vibration features (Class 3)", len(v),
        f"{len(vib_feat)} features, {v.groupby(['location', 'lane']).ngroups} lanes")

    # ---- 2. inner join the Class 1 daytime labels ---------------------------
    keep = {**C1_LABEL, **C1_QUALITY, **C1_ROAD, **C1_META}
    lab = c1[["location", "lane", "chainage"] + list(keep) + C1_FILTER].rename(columns=keep)
    lab = lab.rename(columns={"chainage": "seg_end"})
    lab["seg_end"] = lab.seg_end.round().astype(int)
    dup = lab.duplicated(KEY).sum()
    if dup:
        raise ValueError(f"Class 1 {res} m table has {dup} duplicate keys - one daytime run per lane expected")

    probe = v[KEY].merge(lab[KEY], on=KEY, how="left", indicator=True)
    miss = probe[probe._merge == "left_only"]
    if len(miss):
        rng = lab.groupby(["location", "lane"]).seg_end.agg(["min", "max"])
        m = miss.join(rng, on=["location", "lane"])
        reason = np.where(m["min"].isna(), "lane not in Class 1 daytime table",
                 np.where((m.seg_end < m["min"]) | (m.seg_end > m["max"]),
                          "seg_end outside the lane's surveyed chainage", "gap in the Class 1 table"))
        for r, k in pd.Series(reason).value_counts().items():
            why_no_label.append({"resolution": f"{res} m", "reason": r, "rows": int(k)})
    df = v.merge(lab, on=KEY, how="inner", validate="one_to_one")
    say(log, res, "2. INNER JOIN Class 1 labels", len(df), f"{len(miss)} vibration rows had no label")

    # ---- 3. remove invalid IRI ---------------------------------------------
    inv = df[df.invalid]
    for r, k in inv.invalid_reason.value_counts().items():
        why_no_label.append({"resolution": f"{res} m", "reason": f"invalid IRI: {r}", "rows": int(k)})
    df = df[~df.invalid].drop(columns=C1_FILTER).reset_index(drop=True)
    say(log, res, "3. remove invalid IRI", len(df),
        f"removed {len(inv)} ({', '.join(f'{r} {k}' for r, k in inv.invalid_reason.value_counts().items()) or 'none'})")

    # ---- 4. left join the image embeddings ---------------------------------
    img10, img_cols = image_table_10m(links, emb)
    if res == 10:
        img = img10
        st = df[KEY].merge(links[KEY + ["status"]], on=KEY, how="left")
        st["status"] = st.status.fillna("segment not in image_links")
        st.loc[st.status == "linked", "status"] = np.where(
            st.loc[st.status == "linked"].set_index(KEY).index.isin(img.set_index(KEY).index),
            "linked", "linked but no embedding")
        for r, k in st.loc[st.status != "linked", "status"].value_counts().items():
            why_no_image.append({"resolution": "10 m", "reason": r, "rows": int(k)})
    else:
        img = image_table_100m(img10, img_cols)
    df = df.merge(img, on=KEY, how="left", validate="one_to_one")
    df["has_image"] = df[img_cols[0]].notna()
    if res == 100:
        df["img_subsegments"] = df.img_subsegments.fillna(0).astype(int)
        n0 = int((~df.has_image).sum())
        if n0:
            why_no_image.append({"resolution": "100 m", "reason": "none of its ten 10 m sub-segments has an image",
                                 "rows": n0})
    say(log, res, "4. LEFT JOIN image embeddings", len(df),
        f"{int(df.has_image.sum())} with image, {int((~df.has_image).sum())} without")

    # ---- 5. section_id (200 m x 200 m block, prefixed by location) ---------
    lat0 = df.groupby("location").seg_lat.transform("mean")     # one grid per location
    x = df.seg_lon * 111_320.0 * np.cos(np.radians(lat0))
    y = df.seg_lat * 110_540.0
    df["section_id"] = ("loc" + df.location.astype(str) + "_" + (x // BLOCK_M).astype("Int64").astype(str)
                        + "_" + (y // BLOCK_M).astype("Int64").astype(str))
    df.insert(3, "segment_m", res)
    say(log, res, "5. add section_id", len(df), f"{df.section_id.nunique()} spatial blocks")

    # ---- 6. checks ----------------------------------------------------------
    groups = column_groups(df, img_cols, vib_feat)
    checks = run_checks(df, res, groups, vib, c1, img_cols)
    say(log, res, "6. checks passed", len(df), "; ".join(checks))
    order = [c for g in groups.values() for c in g["cols"]]
    return df[order], groups


def column_groups(df, img_cols, vib_feat):
    g = {
        "Key": {"cols": KEY, "source": "both", "file": "join key", "how": "-"},
        "Segment info": {"cols": ["survey", "direction", "seg_lat", "seg_lon"],
                         "source": "Class 1 (daytime survey)", "file": "class1_{r}m.parquet", "how": "inner join"},
        "Label (target)": {"cols": list(C1_LABEL.values()), "source": "Class 1 (daytime survey)",
                           "file": "class1_{r}m.parquet", "how": "inner join"},
        "Label quality": {"cols": list(C1_QUALITY.values()), "source": "Class 1 (daytime survey)",
                          "file": "class1_{r}m.parquet", "how": "inner join"},
        "Road attributes": {"cols": list(C1_ROAD.values()), "source": "Class 1 (daytime survey)",
                            "file": "class1_{r}m.parquet", "how": "inner join"},
        "Vibration features": {"cols": vib_feat, "source": "Class 3 (phone)",
                               "file": "vib_features_{r}m.parquet", "how": "start table"},
        "Vibration context": {"cols": [c for c in VIB_CONTEXT if c in df.columns], "source": "Class 3 (phone)",
                              "file": "vib_features_{r}m.parquet", "how": "start table"},
        "Image link": {"cols": [c for c in ("image_frame", "image_path", "img_subsegments") if c in df.columns],
                       "source": "Class 1 (daytime images)", "file": "image_links.csv",
                       "how": "left join (100 m: count of 10 m images averaged)"},
        "Image features": {"cols": img_cols + ["has_image"], "source": "Class 1 (daytime images)",
                           "file": "img_embeddings.parquet", "how": "left join (100 m: mean of its ten 10 m embeddings)"},
        "Derived here": {"cols": ["segment_m", "section_id"], "source": "derived in step 9", "file": "-",
                         "how": "computed"},
    }
    return g


def run_checks(df, res, groups, vib, c1, img_cols):
    out = []
    # one row per key
    assert not df.duplicated(KEY).any(), "duplicate keys in fused table"
    out.append("1 row per key")
    # exactly one IRI label per row, and it equals the Class 1 value at that key
    assert df.iri.notna().all(), "rows without IRI"
    ref = c1.assign(seg_end=c1.chainage.round().astype(int)).set_index(KEY).iri
    assert np.allclose(df.set_index(KEY).iri, ref.loc[df.set_index(KEY).index]), "IRI differs from Class 1"
    out.append("1 IRI per row = Class 1 value")
    # every column in exactly one group, and from the right file
    allc = [c for g in groups.values() for c in g["cols"]]
    assert sorted(allc) == sorted(df.columns), f"ungrouped/duplicated columns: {set(df.columns) ^ set(allc)}"
    vib_cols = groups["Vibration features"]["cols"] + groups["Vibration context"]["cols"]
    assert all(c in vib.columns for c in vib_cols), "a vibration column is not in the Class 3 feature file"
    assert not any(c in c1.columns for c in vib_cols), "a vibration column also exists in Class 1"
    assert not any(c.startswith("img_") for c in vib.columns), "image column inside the vibration file"
    assert not any(c.startswith(VIB_PREFIX) for c in groups["Label (target)"]["cols"]
                   + groups["Road attributes"]["cols"]), "vibration-like column in the Class 1 groups"
    assert len(img_cols) and all(c.startswith("img_") for c in img_cols)
    out.append("every column from its own source")
    return out


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def write_report(groups10, log, why_no_label, why_no_image, f10, f100):
    def short(cols):
        if len(cols) > 6:
            return f"{', '.join(cols[:3])} ... {cols[-1]} ({len(cols)} columns)"
        return ", ".join(cols)

    a = pd.DataFrame([{"Column group": k, "Columns": short(g["cols"]), "Source": g["source"],
                       "Source file (10 m / 100 m)": g["file"].replace("{r}", "10") + " / " + g["file"].replace("{r}", "100"),
                       "Joined how": g["how"], "Join key": "location, lane, seg_end" if k != "Image features"
                       else "location, lane, seg_end (via image_path)"} for k, g in groups10.items()])

    ex_cols = [("location", "Key"), ("lane", "Key"), ("seg_end", "Key"), ("survey", "Segment info"),
               ("iri", "Label (target)"), ("iri_lwp", "Label (target)"), ("quality", "Label quality"),
               ("surface", "Road attributes"), ("mag_rms", "Vibration features"),
               ("mag_band_3_6_share", "Vibration features"), ("z_rms", "Vibration features"),
               ("speed_mean_ms", "Vibration context"), ("n_readings", "Vibration context"),
               ("alignment_error_m", "Vibration context"), ("image_frame", "Image link"),
               ("img_0", "Image features"), ("img_1279", "Image features"), ("has_image", "Image features"),
               ("section_id", "Derived here")]
    pool = f10[f10.has_image] if f10.has_image.sum() >= 3 else f10
    ex = pool.iloc[np.linspace(0, len(pool) - 1, min(3, len(pool))).astype(int)]
    ex_md = []
    for i, (_, r) in enumerate(ex.iterrows(), 1):
        rows = []
        for c, grp in ex_cols:
            if c not in r.index:
                continue
            v = r[c]
            v = f"{v:.4f}" if isinstance(v, (float, np.floating)) else v
            g = groups10[grp]
            rows.append({"Column": c, "Value": v, "Source": g["source"],
                         "From file": g["file"].replace("{r}", "10")})
        ex_md.append(f"**Example {i}: location {r.location}, lane {r.lane}, segment ending at {r.seg_end} m**\n\n"
                     + md_table(pd.DataFrame(rows)))

    diagram = """```
 Class 3 phone (steps 2,5,6,7)          Class 1 daytime survey (step 3)        Class 1 daytime images (step 8)
 vib_features_{r}m.parquet              class1_{r}m.parquet                    image_links.csv + img_embeddings.parquet
 one row per (location,lane,seg_end)    one row per (location,lane,seg_end)    (location,lane,seg_end) -> image_path -> img_0..1279
            |                                      |                                      |
            | 1. start table                       |                                      |
            v                                      |                                      |
   [ vibration features ] --- 2. INNER JOIN ------+  on (location, lane, seg_end)         |
            |                  (no label -> row dropped)                                  |
            v                                                                             |
   [ + IRI label, quality, road attributes ]                                              |
            |                                                                             |
            | 3. FILTER invalid IRI (cap 30 / quality 0 / bridge)                         |
            v                                                                             |
   [ valid labelled rows ] ------------ 4. LEFT JOIN on (location, lane, seg_end) -------+
            |                             (no image -> kept, has_image = False;
            |                              100 m = mean of its ten 10 m embeddings)
            v
   [ + image embedding, has_image ] -- 5. section_id (200 m block) -- 6. checks
            v
   fused_{r}m.parquet : one row = one road segment = label + vibration + image
```"""

    text = [
        "# Fusion report (step 9)",
        "",
        "This step **lines up** both modalities and the label for each road segment: one row per "
        "(location, lane, seg_end) holding the Class 1 IRI label, the Class 3 vibration features and the "
        "Class 1 image embedding. It does **not** combine the features into one model input; feature-level "
        "fusion happens in step 10 (concatenation and PCA) and steps 14-15 (attention).",
        "",
        "## (a) Column groups and their sources",
        "",
        md_table(a),
        "",
        "## (b) Row counts after each step",
        "",
        md_table(pd.DataFrame(log)),
        "",
        "Rows without a label (dropped in steps 2-3):",
        "",
        md_table(pd.DataFrame(why_no_label)) if why_no_label else "none",
        "",
        "Rows without an image (kept, has_image = False):",
        "",
        md_table(pd.DataFrame(why_no_image)) if why_no_image else "none",
        "",
        f"Final: 10 m = {len(f10):,} rows ({int(f10.has_image.sum()):,} with image); "
        f"100 m = {len(f100):,} rows ({int(f100.has_image.sum()):,} with image).",
        "",
        "## (c) Three example rows (10 m) and where each value came from",
        "",
        "\n\n".join(ex_md),
        "",
        "## (d) Join diagram",
        "",
        diagram,
        "",
    ]
    with open(OUT_REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(text))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    for k, p in SRC.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run steps 3, 7 and 8 first")
    links = pd.read_csv(SRC["links"])
    links["seg_end"] = links.seg_end.round().astype(int)
    emb = pd.read_parquet(SRC["emb"])

    print(LINE)
    print("STAGE 4c - line up label + vibration + image per road segment (no feature fusion yet)")
    print(LINE)
    log, why_no_label, why_no_image, out = [], [], [], {}
    for res in (10, 100):
        vib = pd.read_parquet(SRC[f"vib{res}"])
        c1 = pd.read_parquet(SRC[f"c1_{res}"])
        df, groups = assemble(res, vib, c1, links, emb, log, why_no_label, why_no_image)
        if res == 10:
            groups10 = groups
        path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
        df.to_parquet(path, index=False)
        out[res] = df
        print(f"  saved {path}  ({len(df):,} rows x {df.shape[1]:,} columns)\n")

    f10 = out[10]
    no_img = f10[[c for c in f10.columns if not c.startswith("img_")]]
    no_img.to_csv(os.path.join(OUT_DIR, "fused_10m_no_images.csv"), index=False)
    write_report(groups10, log, why_no_label, why_no_image, out[10], out[100])

    print("Why rows have no label:")
    for r in why_no_label:
        print(f"  {r['resolution']:>6}  {r['reason']:45s} {r['rows']:6,}")
    print("Why rows have no image:")
    for r in why_no_image:
        print(f"  {r['resolution']:>6}  {r['reason']:45s} {r['rows']:6,}")
    print(LINE)
    print(f"Saved {os.path.join(OUT_DIR, 'fused_10m_no_images.csv')}  ({no_img.shape[1]} columns)")
    print(f"Saved {OUT_REPORT}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
