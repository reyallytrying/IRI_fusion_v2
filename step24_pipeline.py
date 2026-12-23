"""
step24_pipeline.py  -  Stage 9: integrated end-to-end pipeline
================================================================
1. TRAIN   the final fused model (step 19's best FEATURE-BASED fused configuration at 10 m) and the
           best vibration-only model (fallback) on ALL labelled 10 m segments, each as one
           scikit-learn pipeline (imputation -> scaling -> block weighting -> (PCA) -> model), and save
           them with a model card. Settings: the tuned settings of the outer fold with the lowest
           inner-CV RMSE (step 16); Ridge tunes itself.
2. PREDICT predict(class3_csv, class1_folder) runs steps 2, 3, 5, 6, 7, 8 and 9 on new data in a fresh
           run folder, then predicts one IRI per 10 m segment that has phone data, with coordinates,
           IRI class and a modality flag: "fused" (image linked) or "vibration-only" (no image).
3. RUN     on the current data: output/final/predictions_map.csv, predictions_map.geojson and a map image.
4. TIME    every stage; a summary is printed and saved.

!! The predictions on the current data are made by models trained on these same segments.
!! They ILLUSTRATE the pipeline; they are NOT an evaluation (see steps 11-23 for that).

Input : data/Combined Raw Class 3/ (or any vibration_samples_*.csv), data/Combined Raw Class 1/
        output/fused_10m.parquet (training data, step 9), output/final/fusion_test.csv +
        final_comparison.csv (step 19), output/models/tuned_best_params.csv (step 16)
Output: output/final/pipeline/model_fused.joblib, model_vibration.joblib, model_card.json, README.txt
        output/final/predictions_map.csv, predictions_map.geojson, predictions_map.png
        output/final/pipeline/timing_summary.csv
        output/pipeline_runs/<name>/   the intermediate files of each predict() run

Run:   python step24_pipeline.py                                  train + predict on the current data
       python step24_pipeline.py --class3 new.csv --class1 folder  predict on new data with saved models
Needs: everything steps 2-9 need, plus joblib (installed with scikit-learn)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import glob
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step10_baseline_setup as setup                                    # noqa: E402

OUT_DIR = "output"
FINAL_DIR = os.path.join(OUT_DIR, "final")
PIPE_DIR = os.path.join(FINAL_DIR, "pipeline")
RUNS_DIR = os.path.join(OUT_DIR, "pipeline_runs")
RES, SPLIT = 10, "blocks"
KEY = ["location", "lane", "seg_end"]
FEATURE_MODELS = ["Ridge", "Random Forest", "XGBoost", "SVR"]
FUSED_FEATURE_INPUTS = ["Fused (concat)", "Fused (PCA)"]
STEPS = [("2 clean Class 3", "step02_clean_class3.py"), ("3 Class 1 daytime", "step03_class1.py"),
         ("5 match sessions", "step05_match_sessions.py"), ("6 align", "step06_align.py"),
         ("7 vibration features", "step07_vibration_features.py"), ("8 images", "step08_images.py"),
         ("9 assemble", "step09_assemble.py")]
BANDS = [("good", 0, 4), ("fair", 4, 6), ("poor", 6, 10), ("bad", 10, np.inf)]   # as step 23
CLASS_COLOUR = {"good": "#1baf7a", "fair": "#f2a600", "poor": "#f47230", "bad": "#d63c3c"}
NOTE = ("Predictions on the TRAINING data: the models were trained on these same segments. "
        "They illustrate the pipeline and are NOT an evaluation (see steps 11-23).")

TIMES = []


class Timer:
    def __init__(self, stage):
        self.stage = stage

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n>>> {self.stage}")
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        TIMES.append({"stage": self.stage, "seconds": round(dt, 1)})
        print(f"<<< {self.stage}: {dt:.1f} s")


def iri_class(v):
    """good < 4, fair 4-<6, poor 6-10 (10 included), bad > 10 - as in steps 4 and 23."""
    v = np.asarray(v, float)
    return np.select([v < 4, v < 6, v <= 10, v > 10], ["good", "fair", "poor", "bad"], default=None).astype(object)


# ----------------------------------------------------------------------------
# 1. Train and save
# ----------------------------------------------------------------------------
def choose_configs():
    ft = pd.read_csv(os.path.join(FINAL_DIR, "fusion_test.csv"))
    fc = pd.read_csv(os.path.join(FINAL_DIR, "final_comparison.csv"))
    ft = ft[(ft.resolution_m == RES) & (ft.split == SPLIT)].iloc[0]
    fc = fc[(fc.resolution_m == RES) & (fc.split == SPLIT)]
    notes = []
    if ft.fused_model in FEATURE_MODELS and ft.fused_input in FUSED_FEATURE_INPUTS:
        fused = (ft.fused_input, ft.fused_model)
    else:
        c = fc[fc.input.isin(FUSED_FEATURE_INPUTS) & fc.model.isin(FEATURE_MODELS)].sort_values("rmse_mean")
        fused = (c.input.iloc[0], c.model.iloc[0])
        notes.append(f"step 19's best fused model ({ft.fused_input} / {ft.fused_model}) cannot be saved as a "
                     f"feature pipeline; using {fused[0]} / {fused[1]} instead")
    tuned = os.path.join(OUT_DIR, "models", "tuned_results_folds.csv")
    cand = pd.read_csv(tuned) if os.path.exists(tuned) else pd.DataFrame(columns=["resolution_m"])
    cand = cand[(cand.resolution_m == RES) & (cand.split == SPLIT) & (cand.input == "Vibration")
                & cand.model.isin(FEATURE_MODELS)]
    v = fc[(fc.input == "Vibration") & fc.model.isin(FEATURE_MODELS)]
    if len(v):
        vib = ("Vibration", v.sort_values("rmse_mean").model.iloc[0])
    else:
        vib = ("Vibration", cand.groupby("model").rmse.mean().sort_values().index[0])
        notes.append(f"best vibration-only model is not feature-based; using {vib[1]}")
    rmse = lambda inp, mod: float(fc[(fc.input == inp) & (fc.model == mod)].rmse_mean.iloc[0]) \
        if ((fc.input == inp) & (fc.model == mod)).any() else np.nan
    return {"fused": (*fused, rmse(*fused)), "vibration": (*vib, rmse(*vib))}, notes


def final_params(inp, model):
    if model == "Ridge":
        return {}, "RidgeCV chooses its penalty on all training rows"
    p = pd.read_csv(os.path.join(OUT_DIR, "models", "tuned_best_params.csv"))
    p = p[(p.resolution_m == RES) & (p.split == SPLIT) & (p.input == inp) & (p.model == model)]
    best = p.sort_values("inner_cv_rmse").iloc[0]
    return json.loads(best.best_params), f"settings of outer fold {int(best.fold)} (lowest inner-CV RMSE {best.inner_cv_rmse:.3f})"


def train_and_save():
    os.makedirs(PIPE_DIR, exist_ok=True)
    train = setup.model_rows(pd.read_parquet(os.path.join(OUT_DIR, f"fused_{RES}m.parquet")))
    groups = setup.feature_groups(train)
    y = train[setup.TARGET].to_numpy(float)
    configs, notes = choose_configs()
    card = {"created": datetime.now().isoformat(timespec="seconds"), "resolution_m": RES,
            "training_rows": int(len(train)), "target": "LANE_IRI (m/km), Class 1 daytime survey",
            "note": NOTE, "choices": notes, "models": {}}
    models_def = setup.make_models()
    for role, (inp, model, cv_rmse) in configs.items():
        params, why = final_params(inp, model)
        names, pca = setup.INPUTS[inp]
        cols = [c for g in names for c in groups[g]]
        est = setup.make_estimator(inp, model, groups, models_def)
        if params:
            est.set_params(**{f"model__{k}": v for k, v in params.items()})
        t0 = time.time()
        est = clone(est).fit(train[cols].to_numpy(float), y)
        path = os.path.join(PIPE_DIR, f"model_{role}.joblib")
        joblib.dump({"pipeline": est, "columns": cols, "input": inp, "model": model}, path)
        card["models"][role] = {"input": inp, "model": model, "settings": params, "settings_from": why,
                                "n_features": len(cols), "cross_validated_rmse_m_per_km": cv_rmse,
                                "file": os.path.basename(path), "fit_seconds": round(time.time() - t0, 1)}
        print(f"    {role:9s}: {inp} / {model} ({len(cols)} features), {why}; "
              f"cross-validated RMSE {cv_rmse:.3f} m/km; saved {path}")
    with open(os.path.join(PIPE_DIR, "model_card.json"), "w") as fh:
        json.dump(card, fh, indent=2, default=str)
    with open(os.path.join(PIPE_DIR, "README.txt"), "w") as fh:
        fh.write(NOTE + "\n\nLoad a model:\n  import joblib, step10_baseline_setup\n"
                 "  m = joblib.load('model_fused.joblib')\n  iri = m['pipeline'].predict(df[m['columns']].to_numpy(float))\n"
                 "(step10_baseline_setup.py must be importable, because the pipeline uses its BlockWeight / ElbowPCA.)\n")
    for n in notes:
        print(f"    note: {n}")


# ----------------------------------------------------------------------------
# 2. predict(class3_csv, class1_folder)
# ----------------------------------------------------------------------------
def _link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def prepare_run(class3_csv, class1_folder, name):
    """A fresh run folder that looks like the project: data/ (links to the inputs), the step scripts
    (links) and an empty output/ - so steps 2-9 run unchanged and never touch the project's output/."""
    run = os.path.abspath(os.path.join(RUNS_DIR, name))
    if os.path.exists(run):
        shutil.rmtree(run)
    os.makedirs(os.path.join(run, "output"))
    c3 = os.path.join(run, "data", "Combined Raw Class 3")
    os.makedirs(c3)
    files = sorted(glob.glob(os.path.join(class3_csv, "**", "*.csv"), recursive=True)) \
        if os.path.isdir(class3_csv) else sorted(glob.glob(class3_csv))
    if not files:
        raise FileNotFoundError(f"no Class 3 CSV found at {class3_csv}")
    for i, f in enumerate(files):
        _link(f, os.path.join(c3, f"vibration_samples_{i:03d}_{os.path.basename(f)}"))
    _link(class1_folder, os.path.join(run, "data", "Combined Raw Class 1"))
    for _, script in STEPS:
        _link(os.path.join(HERE, script), os.path.join(run, script))
    cache = os.path.join(OUT_DIR, "img_embeddings.parquet")              # reuse embeddings of identical images
    if os.path.exists(cache):
        shutil.copy(cache, os.path.join(run, "output", "img_embeddings.parquet"))
    return run, len(files)


def run_steps(run):
    for stage, script in STEPS:
        with Timer(f"step {stage}"):
            log = os.path.join(run, "output", f"log_{script.replace('.py', '')}.txt")
            with open(log, "w") as fh:
                r = subprocess.run([sys.executable, os.path.join(run, script)], cwd=run, stdout=fh,
                                   stderr=subprocess.STDOUT)
            tail = open(log).read().strip().splitlines()[-3:]
            if r.returncode != 0:
                raise RuntimeError(f"{script} failed - see {log}:\n" + "\n".join(tail))
            print("    " + "\n    ".join(tail))


def build_segments(run):
    """One row per 10 m segment WITH phone data (all of them - also where the Class 1 IRI is invalid),
    with vibration/quality features, image embedding if linked, coordinates and measured IRI if valid."""
    o = os.path.join(run, "output")
    vf = pd.read_parquet(os.path.join(o, f"vib_features_{RES}m.parquet"))
    c1 = pd.read_parquet(os.path.join(o, f"class1_{RES}m.parquet"))
    c1 = c1.rename(columns={"chainage": "seg_end", "lat": "seg_lat", "lon": "seg_lon", "iri": "measured_iri"})
    c1["seg_end"] = c1.seg_end.round().astype(int)
    vf["seg_end"] = vf.seg_end.round().astype(int)
    keep = ["survey", "seg_end", "seg_lat", "seg_lon", "surface", "direction", "measured_iri", "invalid", "invalid_reason"]
    seg = vf.drop(columns=[c for c in ("seg_valid",) if c in vf]).merge(c1[[c for c in keep if c in c1]],
                                                                        on=["survey", "seg_end"], how="left")
    links = pd.read_csv(os.path.join(o, "image_links.csv"))
    links = links[links.status == "linked"]
    links["seg_end"] = links.seg_end.round().astype(int)
    emb = pd.read_parquet(os.path.join(o, "img_embeddings.parquet"))
    img_cols = [c for c in emb.columns if c.startswith("img_") and c[4:].isdigit()]
    im = links[KEY + ["image_path"]].merge(emb[["image_path"] + img_cols], on="image_path", how="inner")
    seg = seg.merge(im, on=KEY, how="left")
    seg["has_image"] = seg[img_cols[0]].notna() if img_cols else False
    seg.loc[seg.invalid.fillna(True).astype(bool), "measured_iri"] = np.nan
    return seg


def predict(class3_csv, class1_folder, name=None):
    """Runs steps 2, 3, 5, 6, 7, 8, 9 on new data and returns one IRI prediction per 10 m segment:
    coordinates, predicted IRI, IRI class and modality ('fused' / 'vibration-only')."""
    name = name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    with Timer("prepare run folder"):
        run, n = prepare_run(class3_csv, class1_folder, name)
        print(f"    {run}  ({n} Class 3 file(s); Class 1 = {class1_folder})")
    run_steps(run)
    with Timer("build segment features"):
        seg = build_segments(run)
        print(f"    {len(seg):,} segments with phone data, {int(seg.has_image.sum()):,} with a linked image")
    with Timer("predict"):
        mf = joblib.load(os.path.join(PIPE_DIR, "model_fused.joblib"))
        mv = joblib.load(os.path.join(PIPE_DIR, "model_vibration.joblib"))
        pred = np.full(len(seg), np.nan)
        img = seg.has_image.to_numpy(bool)
        X = lambda m, rows: seg.loc[rows].reindex(columns=m["columns"]).to_numpy(float)
        if img.any():
            pred[img] = mf["pipeline"].predict(X(mf, img))
        if (~img).any():
            pred[~img] = mv["pipeline"].predict(X(mv, ~img))
        seg["predicted_iri"] = np.clip(pred, 0, None)
        seg["iri_class"] = iri_class(seg.predicted_iri.to_numpy())
        seg["modality"] = np.where(img, "fused", "vibration-only")
        seg["model"] = np.where(img, f"{mf['input']} / {mf['model']}", f"{mv['input']} / {mv['model']}")
        seg["measured_class"] = np.where(seg.measured_iri.notna(), iri_class(seg.measured_iri.fillna(-1).to_numpy()), None)
    cols = ["location", "lane", "survey", "direction", "seg_end", "seg_lat", "seg_lon", "surface", "predicted_iri",
            "iri_class", "modality", "model", "measured_iri", "measured_class", "invalid_reason", "n_readings",
            "n_runs", "speed_mean_ms", "alignment_error_m", "image_path"]
    out = seg[[c for c in cols if c in seg.columns]].sort_values(["location", "lane", "seg_end"]).reset_index(drop=True)
    out.attrs["run_dir"] = run
    return out


# ----------------------------------------------------------------------------
# 3. GeoJSON and map
# ----------------------------------------------------------------------------
def segment_lines(pred, run):
    """Line from segment start to end along the daytime 5 m track; a point if no track is available."""
    tr = pd.read_parquet(os.path.join(run, "output", "class1_track.parquet"))
    tracks = {s: g.sort_values("chainage") for s, g in tr.groupby("survey")}
    geoms = []
    for r in pred.itertuples():
        g = tracks.get(r.survey)
        if g is not None:
            m = (g.chainage >= r.seg_end - RES - 2.5) & (g.chainage <= r.seg_end + 0.1)
            pts = g.loc[m, ["lon", "lat"]].dropna().to_numpy()
            if len(pts) >= 2:
                geoms.append({"type": "LineString", "coordinates": np.round(pts, 7).tolist()})
                continue
        geoms.append({"type": "Point", "coordinates": [round(float(r.seg_lon), 7), round(float(r.seg_lat), 7)]})
    return geoms


def write_geojson(pred, geoms, path):
    props = ["location", "lane", "survey", "seg_end", "predicted_iri", "iri_class", "modality", "measured_iri",
             "measured_class", "n_readings"]
    feats = []
    for r, g in zip(pred[props].to_dict("records"), geoms):
        r = {k: (None if (isinstance(v, float) and np.isnan(v)) else (round(v, 3) if isinstance(v, float) else
                                                                      (int(v) if isinstance(v, (np.integer,)) else v)))
             for k, v in r.items()}
        feats.append({"type": "Feature", "geometry": g, "properties": r})
    gj = {"type": "FeatureCollection", "name": "predicted_IRI_10m", "note": NOTE,
          "iri_classes_m_per_km": {n: [lo, None if np.isinf(hi) else hi] for n, lo, hi in BANDS}, "features": feats}
    with open(path, "w") as fh:
        json.dump(gj, fh, default=str)


def map_image(pred, geoms, path):
    """Per location: a small geographic overview (true shape, north up) and a strip diagram of every
    lane along chainage, coloured by predicted IRI class (tall bars = fused, thin bars = vibration-only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    locs = sorted(pred.location.unique())
    pred = pred.assign(geom=geoms)
    fig = plt.figure(figsize=(13, 1.3 + 2.4 * len(locs)), facecolor=SURF)
    gs = fig.add_gridspec(len(locs), 2, width_ratios=[1, 3.2], hspace=0.55, wspace=0.12)
    for i, loc in enumerate(locs):
        p = pred[pred.location == loc]
        lanes = sorted(p.lane.unique())
        # --- overview map
        ax = fig.add_subplot(gs[i, 0])
        lat0, lon0 = p.seg_lat.mean(), p.seg_lon.mean()
        k = np.cos(np.radians(lat0))
        xs, ys = [], []
        for r in p.itertuples():
            c = np.array(r.geom["coordinates"], float).reshape(-1, 2)
            x, y = (c[:, 0] - lon0) * 111_320 * k, (c[:, 1] - lat0) * 110_540
            ax.plot(x, y, color=CLASS_COLOUR.get(r.iri_class, "#bbbbbb"), lw=3, solid_capstyle="butt")
            xs += list(x); ys += list(y)
        half = max(np.ptp(xs), np.ptp(ys), 50) * 0.55
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color(GRID)
        ax.set_title(f"Location {loc}: map (north up)", loc="left", color=INK, fontsize=9.5)
        ax.plot([cx - half * 0.9, cx - half * 0.9 + 200], [cy - half * 0.88] * 2, color=INK, lw=2)
        ax.text(cx - half * 0.9, cy - half * 0.8, "200 m", fontsize=7.5, color=INK)
        # --- strip diagram
        st = fig.add_subplot(gs[i, 1])
        for j, ln in enumerate(lanes):
            q = p[p.lane == ln]
            fused = q.modality == "fused"
            for sel, h in ((fused, 0.7), (~fused, 0.3)):
                qq = q[sel]
                st.barh(np.full(len(qq), j), RES, left=qq.seg_end - RES, height=h,
                        color=[CLASS_COLOUR.get(c, "#bbbbbb") for c in qq.iri_class], linewidth=0)
        dirs = p.groupby("lane").direction.first() if "direction" in p else {}
        st.set_yticks(range(len(lanes)), [f"{ln} ({dirs.get(ln, '')})" for ln in lanes])
        st.tick_params(axis="y", colors=INK, labelsize=9, length=0)
        st.tick_params(axis="x", colors=INK2, labelsize=8)
        st.invert_yaxis()
        st.set_xlim(0, p.seg_end.max() + RES)
        st.grid(axis="x", color=GRID, lw=0.8)
        st.set_axisbelow(True)
        for s_ in ("top", "right", "left"):
            st.spines[s_].set_visible(False)
        n_f = int((p.modality == "fused").sum())
        st.set_title(f"Location {loc}: predicted IRI class along each lane ({len(p):,} segments, {n_f:,} fused, "
                     f"{len(p) - n_f:,} vibration-only)", loc="left", color=INK, fontsize=9.5)
        st.set_xlabel("daytime chainage, m", color=INK2, fontsize=8.5)
    handles = [Patch(color=CLASS_COLOUR[n], label=f"{n} ({lo:g}-{hi:g} m/km)" if np.isfinite(hi) else f"{n} (> {lo:g} m/km)")
               for n, lo, hi in BANDS]
    handles += [Patch(color="#bbbbbb", label="tall bar = fused, thin bar = vibration-only")]
    fig.legend(handles=handles, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.25 / fig.get_figheight()),
               fontsize=8.5, labelcolor=INK)
    fig.text(0.01, 1 - 0.62 / fig.get_figheight(), NOTE, fontsize=8.5, color="#b03a2e")
    fig.subplots_adjust(left=0.04, right=0.98, top=1 - 1.0 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    fig.savefig(path, dpi=200, facecolor=SURF)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Integrated IRI pipeline: train final models and predict")
    ap.add_argument("--class3", default=os.path.join("data", "Combined Raw Class 3"),
                    help="a Class 3 CSV, a glob, or a folder of CSVs")
    ap.add_argument("--class1", default=os.path.join("data", "Combined Raw Class 1"),
                    help="Class 1 folder with Numeric/{1m,10m,100m} and the image folders")
    ap.add_argument("--skip-training", action="store_true", help="use the saved models")
    ap.add_argument("--name", default=None, help="name of the run folder")
    args = ap.parse_args()
    current = args.class3 == ap.get_default("class3") and args.class1 == ap.get_default("class1")
    t_all = time.time()
    line = "=" * 100
    print(line)
    print("STAGE 9 - integrated pipeline")
    print(line)
    if not args.skip_training:
        with Timer("train and save final models (all labelled segments)"):
            train_and_save()
    pred = predict(args.class3, args.class1, args.name or ("current_data" if current else None))
    with Timer("write CSV, GeoJSON and map"):
        os.makedirs(FINAL_DIR, exist_ok=True)
        geoms = segment_lines(pred, pred.attrs["run_dir"])
        p = pred.copy()
        p.insert(0, "note", NOTE if current else "predictions on new data")
        p.to_csv(os.path.join(FINAL_DIR, "predictions_map.csv"), index=False)
        write_geojson(pred, geoms, os.path.join(FINAL_DIR, "predictions_map.geojson"))
        map_image(pred, geoms, os.path.join(FINAL_DIR, "predictions_map.png"))
    TIMES.append({"stage": "TOTAL", "seconds": round(time.time() - t_all, 1)})
    tm = pd.DataFrame(TIMES)
    os.makedirs(PIPE_DIR, exist_ok=True)
    tm.to_csv(os.path.join(PIPE_DIR, "timing_summary.csv"), index=False)

    print("\n" + line)
    print("SUMMARY")
    print(line)
    print(f"{len(pred):,} segments predicted: " + ", ".join(f"{k} {v:,}" for k, v in pred.modality.value_counts().items()))
    print("predicted IRI class: " + ", ".join(f"{k} {v:,}" for k, v in pred.iri_class.value_counts().items()))
    if pred.measured_iri.notna().any():
        m = pred.measured_iri.notna()
        agree = (pred.loc[m, "iri_class"] == pred.loc[m, "measured_class"]).mean()
        rmse = np.sqrt(np.mean((pred.loc[m, "predicted_iri"] - pred.loc[m, "measured_iri"]) ** 2))
        print(f"vs measured IRI on {int(m.sum()):,} segments: RMSE {rmse:.2f} m/km, same class {100 * agree:.0f}%"
              + ("   <- TRAINING data: optimistic, not an evaluation" if current else ""))
    print("\nTiming:")
    for r in TIMES:
        print(f"   {r['stage']:52s} {r['seconds']:8.1f} s")
    print("\n" + ("NOTE: " + NOTE if current else ""))
    print(f"Saved {FINAL_DIR}/predictions_map.csv, predictions_map.geojson, predictions_map.png; "
          f"models and timing in {PIPE_DIR}/")


if __name__ == "__main__":
    os.chdir(HERE)
    main()
