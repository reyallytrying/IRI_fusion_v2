"""
step11_run_baselines.py  -  Stage 5b: run the baseline comparison
==================================================================
Imports every definition from step10_baseline_setup.py and compares, at 10 m and
100 m, the five inputs (Mean only, Vibration, Image, Fused concat, Fused PCA) with
Ridge, Random Forest, XGBoost and SVR.

Leakage rules
  - only rows with has_image == True, so every input sees the SAME rows
  - folds are created ONCE per resolution and reused for every input and model:
      blocks   : GroupKFold(5) on section_id (200 m blocks; all lanes of a block stay together)
      location : LeaveOneGroupOut on location (test on a location never seen in training)
  - every fold gets a FRESH copy of the pipeline, fitted on the training rows only;
    imputation, scaling, block weights, PCA and RidgeCV's alpha are learned from
    the training fold and only applied to the test fold

Input : output/fused_10m.parquet, output/fused_100m.parquet   (step 9)
Output: output/models/results_folds.csv     one row per resolution x split x input x model x fold
        output/models/results_summary.csv   mean and SD over folds (+ mean PCA components)
        output/models/predictions_10m.csv, predictions_100m.csv   out-of-fold predictions (block split)
        output/models/folds_10m.csv, folds_100m.csv               the fold of every row (for later steps)

Run:   python step11_run_baselines.py      (roughly 10-40 minutes on a laptop CPU)
Needs: numpy, pandas, pyarrow, scikit-learn, xgboost (optional), scipy
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                              # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
RESOLUTIONS = [10, 100]
N_FOLDS = 5
ID_COLS = ["location", "lane", "seg_end", "survey", "section_id"]


# ----------------------------------------------------------------------------
# Folds (created once per resolution)
# ----------------------------------------------------------------------------
def make_folds(df):
    folds = {}
    k = min(N_FOLDS, df.section_id.nunique())
    folds["blocks"] = list(GroupKFold(n_splits=k).split(df, groups=df.section_id))
    if df.location.nunique() >= 2:
        folds["location"] = list(LeaveOneGroupOut().split(df, groups=df.location))
    return folds


def check_folds(df, folds):
    """Every row is tested exactly once, and no group is in both train and test."""
    for scheme, splits in folds.items():
        col = "section_id" if scheme == "blocks" else "location"
        seen = np.zeros(len(df), int)
        for tr, te in splits:
            assert not set(df[col].iloc[tr]) & set(df[col].iloc[te]), f"{scheme}: group in train AND test"
            seen[te] += 1
        assert (seen == 1).all(), f"{scheme}: a row is not tested exactly once"


def save_folds(df, folds, res):
    f = df[ID_COLS].copy()
    for scheme, splits in folds.items():
        f[f"fold_{scheme}"] = -1
        for i, (_, te) in enumerate(splits, 1):
            f.loc[te, f"fold_{scheme}"] = i
    f.to_csv(os.path.join(MODEL_DIR, f"folds_{res}m.csv"), index=False)


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def scores(y, p):
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 1e-12 and np.std(y) > 1e-12 else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)) if len(y) > 1 else np.nan, "pearson_r": float(r)}


# ----------------------------------------------------------------------------
# One resolution
# ----------------------------------------------------------------------------
def run_resolution(res, models):
    path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run step09_assemble.py first")
    raw = pd.read_parquet(path)
    groups = setup.feature_groups(raw)
    df = setup.model_rows(raw)                                   # has_image == True, valid IRI
    y = df[setup.TARGET].to_numpy(float)

    folds = make_folds(df)
    check_folds(df, folds)
    save_folds(df, folds, res)

    print(f"\n=== {res} m: {len(df):,} rows with image (of {len(raw):,}); "
          f"{len(groups['vibration'])} vibration + {len(groups['quality'])} quality + "
          f"{len(groups['image'])} image features; IRI mean {y.mean():.2f}, SD {y.std():.2f} m/km")
    for scheme, splits in folds.items():
        sizes = [len(te) for _, te in splits]
        print(f"    split '{scheme}': {len(splits)} folds, test sizes {sizes}")
    if "location" not in folds:
        print("    split 'location': skipped (only one location)")

    rows, oof = [], {}
    for scheme, splits in folds.items():
        for inp in setup.INPUTS:
            X, _ = setup.input_matrix(df, inp, groups)
            model_names = ["-"] if inp == "Mean only" else list(models)
            for mname in model_names:
                t0 = time.time()
                pred = np.full(len(df), np.nan)
                for f, (tr, te) in enumerate(splits, 1):
                    est = setup.make_estimator(inp, mname, groups, models)   # unfitted template
                    est = clone(est)                                       # fresh copy for this fold
                    est.fit(X[tr], y[tr])                                  # training rows only
                    pred[te] = est.predict(X[te])                          # test rows only
                    k = est.named_steps["pca"].k_ if hasattr(est, "named_steps") and "pca" in est.named_steps else np.nan
                    rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": mname, "fold": f,
                                 "n_train": len(tr), "n_test": len(te), "pca_components": k,
                                 **scores(y[te], pred[te])})
                if scheme == "blocks":
                    oof[f"pred | {inp} | {mname}"] = pred
                fr = pd.DataFrame([r for r in rows if r["resolution_m"] == res and r["split"] == scheme
                                   and r["input"] == inp and r["model"] == mname])
                print(f"    [{scheme:8s}] {inp:15s} {mname:13s} RMSE {fr.rmse.mean():.3f} +- {fr.rmse.std():.3f}  "
                      f"R2 {fr.r2.mean():+.3f}  r {fr.pearson_r.mean():.3f}   ({time.time() - t0:.0f} s)")

    pr = df[ID_COLS + [setup.TARGET]].copy()
    pr = pd.concat([pr, pd.DataFrame(oof, index=pr.index)], axis=1)
    pr.to_csv(os.path.join(MODEL_DIR, f"predictions_{res}m.csv"), index=False)
    return rows


def summarize(folds_df):
    keys = ["resolution_m", "split", "input", "model"]
    g = folds_df.groupby(keys, sort=False)
    s = g[["rmse", "mae", "r2", "pearson_r"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["pca_components_mean"] = g.pca_components.mean()
    s["n_folds"] = g.size()
    s["n_segments"] = g.n_test.sum()
    return s.reset_index().round(4)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    t0 = time.time()
    print("-" * 96)
    print("STAGE 5b - baseline comparison (fixed settings, no tuning)")
    print("-" * 96)
    models = setup.make_models()
    setup.describe()

    all_rows = []
    for res in RESOLUTIONS:
        all_rows += run_resolution(res, models)
    folds_df = pd.DataFrame(all_rows)
    folds_df.to_csv(os.path.join(MODEL_DIR, "results_folds.csv"), index=False)
    summary = summarize(folds_df)
    summary.to_csv(os.path.join(MODEL_DIR, "results_summary.csv"), index=False)

    print("\n" + "=" * 96)
    print("SUMMARY - mean (SD) over folds")
    print("=" * 96)
    for (res, scheme), s in summary.groupby(["resolution_m", "split"], sort=False):
        print(f"\n{res} m, split = {scheme} ({int(s.n_folds.iloc[0])} folds)")
        t = pd.DataFrame({
            "input": s.input, "model": s.model,
            "RMSE": [f"{m:.3f} ({d:.3f})" for m, d in zip(s.rmse_mean, s.rmse_std)],
            "MAE": [f"{m:.3f} ({d:.3f})" for m, d in zip(s.mae_mean, s.mae_std)],
            "R2": [f"{m:+.3f} ({d:.3f})" for m, d in zip(s.r2_mean, s.r2_std)],
            "r": [f"{m:.3f}" if pd.notna(m) else "-" for m in s.pearson_r_mean],
            "PCA k": [f"{k:.0f}" if pd.notna(k) else "" for k in s.pca_components_mean],
        })
        print(t.to_string(index=False))
        best = s[s.input != "Mean only"].sort_values("rmse_mean").iloc[0]
        base = s[s.input == "Mean only"].rmse_mean.iloc[0]
        print(f"  best: {best.input} + {best.model}, RMSE {best.rmse_mean:.3f} vs mean-only {base:.3f} "
              f"({100 * (1 - best.rmse_mean / base):+.1f}% better)")
    print("\n" + "-" * 96)
    print(f"Saved {MODEL_DIR}/results_folds.csv ({len(folds_df)} rows), results_summary.csv ({len(summary)} rows), "
          f"predictions_*m.csv, folds_*m.csv")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
