"""
step16_tune_classical.py  -  Stage 7a: equal-effort tuning with nested cross-validation
========================================================================================
Tunes Random Forest, XGBoost and SVR for every input (Vibration, Image, Fused concat,
Fused PCA) at 10 m and 100 m. Ridge is not re-run: RidgeCV already tunes its penalty
inside each training fold (step 11).

EQUAL EFFORT : every model x input gets the same budget - 30 random parameter combinations,
               3 inner folds, the same random seed for the search.
NESTED CV    : outer folds = the SAME folds as step 11 (GroupKFold(5) on section_id, and
               optionally LeaveOneGroupOut on location)
               inside each outer TRAINING fold: RandomizedSearchCV(30 candidates,
               inner GroupKFold(3) on section_id, scored by RMSE)
               -> best settings refitted on the whole outer training fold
               -> scored ONCE on the outer test fold, which tuning never saw
The step 10 pipeline (median imputation, StandardScaler, block weighting, elbow PCA)
is part of the searched estimator, so it is refitted inside every inner fold too.

Input : output/fused_10m.parquet, output/fused_100m.parquet   (step 9)
        output/models/folds_10m.csv, folds_100m.csv            (step 11, the same outer folds)
        output/models/results_summary.csv                      (step 11, untuned scores for comparison)
Output: output/models/tuned_results_folds.csv     one row per resolution x split x input x model x outer fold
        output/models/tuned_results_summary.csv   mean / SD over outer folds + untuned RMSE + change
        output/models/tuned_best_params.csv       the winning settings of every outer fold

Run:   python step16_tune_classical.py                  estimate, ask, then run both splits
       python step16_tune_classical.py --blocks-only    only the spatial-block split (about half the time)
       python step16_tune_classical.py --estimate-only  print the estimate and stop
       python step16_tune_classical.py --yes            do not ask before starting
Needs: numpy, pandas, pyarrow, scipy, scikit-learn, xgboost (optional)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                              # noqa: E402

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
RESOLUTIONS = [10, 100]
INPUTS = ["Vibration", "Image", "Fused (concat)", "Fused (PCA)"]
MODELS = ["Random Forest", "XGBoost", "SVR"]
N_ITER = 30                     # equal budget for every model x input
INNER_FOLDS = 3
SEARCH_SEED = 42
N_JOBS = -1                     # candidates x inner folds run in parallel; models themselves use 1 core
ID_COLS = ["location", "lane", "seg_end", "survey", "section_id"]


def search_space(model_name, est_model):
    """Parameter distributions, prefixed for the pipeline step 'model'."""
    p = "model__"
    if model_name == "Random Forest":
        return {p + "n_estimators": randint(200, 801), p + "max_depth": [None, 10, 20, 30],
                p + "min_samples_leaf": randint(1, 11), p + "max_features": ["sqrt", 0.1, 0.3, 0.5]}
    if model_name == "XGBoost":
        if isinstance(est_model, HistGradientBoostingRegressor):   # fallback when XGBoost will not load
            return {p + "max_iter": randint(200, 1001), p + "max_depth": randint(3, 9),
                    p + "learning_rate": loguniform(0.01, 0.2), p + "min_samples_leaf": randint(1, 11),
                    p + "l2_regularization": loguniform(0.1, 10)}
        return {p + "n_estimators": randint(200, 1001), p + "max_depth": randint(3, 9),
                p + "learning_rate": loguniform(0.01, 0.2), p + "subsample": uniform(0.6, 0.4),
                p + "colsample_bytree": uniform(0.3, 0.7), p + "min_child_weight": randint(1, 11),
                p + "reg_lambda": loguniform(0.1, 10)}
    if model_name == "SVR":
        base = {p + "C": loguniform(0.1, 100), p + "epsilon": uniform(0.01, 0.49)}
        return [{**base, p + "gamma": ["scale"]},                 # half the draws use gamma='scale'
                {**base, p + "gamma": loguniform(1e-4, 0.1)}]
    raise ValueError(model_name)


def single_core(est):
    """Let the search parallelise over candidates; keep each model on one core."""
    m = est.named_steps["model"]
    if "n_jobs" in m.get_params():
        est.set_params(model__n_jobs=1)
    return est


# ----------------------------------------------------------------------------
# Data and folds
# ----------------------------------------------------------------------------
def load(res):
    path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run step09_assemble.py first")
    raw = pd.read_parquet(path)
    groups = setup.feature_groups(raw)
    return setup.model_rows(raw), groups


def load_folds(df, res, splits):
    path = os.path.join(MODEL_DIR, f"folds_{res}m.csv")
    folds = {}
    if os.path.exists(path):
        f = pd.read_csv(path)
        same = (len(f) == len(df) and (f.location.values == df.location.values).all()
                and (f.lane.astype(str).values == df.lane.astype(str).values).all()
                and (f.seg_end.values == df.seg_end.values).all())
        if not same:
            raise ValueError(f"{path} does not match fused_{res}m.parquet - re-run step 11")
        for s in splits:
            if f"fold_{s}" in f.columns:
                k = f[f"fold_{s}"].to_numpy()
                folds[s] = [(np.where(k != i)[0], np.where(k == i)[0]) for i in sorted(set(k))]
    else:
        if "blocks" in splits:
            folds["blocks"] = list(GroupKFold(n_splits=min(5, df.section_id.nunique())).split(df, groups=df.section_id))
        if "location" in splits and df.location.nunique() >= 2:
            folds["location"] = list(LeaveOneGroupOut().split(df, groups=df.location))
    return folds


def scores(y, p):
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 1e-12 and np.std(y) > 1e-12 else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)) if len(y) > 1 else np.nan, "pearson_r": float(r)}


# ----------------------------------------------------------------------------
# Run-time estimate: time one representative fit per model x input, then scale
# ----------------------------------------------------------------------------
MEAN_SIZE_FACTOR = {"Random Forest": 500 / 300, "XGBoost": 600 / 400, "SVR": 1.0}   # mean sampled trees / default


def estimate(splits, models_def):
    total, rows = 0.0, []
    n_jobs = os.cpu_count() if N_JOBS == -1 else max(1, N_JOBS)
    workers = max(1, min(n_jobs, N_ITER * INNER_FOLDS))
    for res in RESOLUTIONS:
        df, groups = load(res)
        y = df[setup.TARGET].to_numpy(float)
        folds = load_folds(df, res, splits)
        n_outer = sum(len(v) for v in folds.values())
        rng = np.random.default_rng(0)
        sub = rng.choice(len(df), size=max(10, int(len(df) * 0.8 * (INNER_FOLDS - 1) / INNER_FOLDS)), replace=False)
        for inp in INPUTS:
            X, _ = setup.input_matrix(df, inp, groups)
            for m in MODELS:
                est = single_core(setup.make_estimator(inp, m, groups, models_def))
                t0 = time.time()
                est.fit(X[sub], y[sub])
                t = (time.time() - t0) * MEAN_SIZE_FACTOR[m]
                fits = n_outer * (N_ITER * INNER_FOLDS)            # inner fits (parallel)
                refits = n_outer                                    # one refit per outer fold (serial)
                sec = fits * t / workers + refits * t * 1.25
                total += sec
                rows.append((res, inp, m, t, sec))
    print(f"Estimated run time (one fit timed per model x input, {workers} parallel workers):")
    for res in RESOLUTIONS:
        r = [x for x in rows if x[0] == res]
        print(f"  {res:>3} m: {sum(x[4] for x in r) / 60:6.1f} min   "
              f"(slowest: {max(r, key=lambda x: x[4])[1]} + {max(r, key=lambda x: x[4])[2]}, "
              f"{max(x[4] for x in r) / 60:.1f} min)")
    print(f"  total : {total / 60:6.1f} min  (~{total / 3600:.1f} h; splits: {', '.join(splits)}). "
          f"Treat as +-50%.")
    return total


# ----------------------------------------------------------------------------
# Nested CV
# ----------------------------------------------------------------------------
def run(splits, models_def):
    fold_rows, param_rows = [], []
    t_start = time.time()
    for res in RESOLUTIONS:
        df, groups = load(res)
        y = df[setup.TARGET].to_numpy(float)
        sections = df.section_id.to_numpy()
        folds = load_folds(df, res, splits)
        print(f"\n=== {res} m: {len(df):,} rows; outer splits: "
              + ", ".join(f"{k} ({len(v)} folds)" for k, v in folds.items()))
        for scheme, outer in folds.items():
            for inp in INPUTS:
                X, _ = setup.input_matrix(df, inp, groups)
                for m in MODELS:
                    t0 = time.time()
                    for f, (tr, te) in enumerate(outer, 1):
                        est = single_core(setup.make_estimator(inp, m, groups, models_def))
                        search = RandomizedSearchCV(
                            est, search_space(m, est.named_steps["model"]), n_iter=N_ITER,
                            scoring="neg_root_mean_squared_error", cv=GroupKFold(n_splits=INNER_FOLDS),
                            refit=True, random_state=SEARCH_SEED, n_jobs=N_JOBS, error_score=np.nan)
                        search.fit(X[tr], y[tr], groups=sections[tr])        # outer TRAINING rows only
                        pred = search.predict(X[te])                          # outer test rows, used once
                        best = search.best_estimator_
                        k = best.named_steps["pca"].k_ if "pca" in best.named_steps else np.nan
                        fold_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": m,
                                          "fold": f, "n_train": len(tr), "n_test": len(te), "pca_components": k,
                                          "inner_cv_rmse": -search.best_score_, **scores(y[te], pred)})
                        param_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": m,
                                           "fold": f, "inner_cv_rmse": round(-search.best_score_, 4),
                                           "best_params": json.dumps({k2.replace("model__", ""): (
                                               v if not isinstance(v, (np.floating, float)) else round(float(v), 5))
                                               for k2, v in search.best_params_.items()}, default=str)})
                    fr = pd.DataFrame([r for r in fold_rows if (r["resolution_m"], r["split"], r["input"],
                                                                r["model"]) == (res, scheme, inp, m)])
                    print(f"    [{scheme:8s}] {inp:15s} {m:13s} RMSE {fr.rmse.mean():.3f} +- {fr.rmse.std():.3f}  "
                          f"(inner {fr.inner_cv_rmse.mean():.3f})  R2 {fr.r2.mean():+.3f}   "
                          f"{(time.time() - t0) / 60:.1f} min  [total {(time.time() - t_start) / 60:.0f} min]")
                    # save after every model so an interrupted run keeps its results
                    pd.DataFrame(fold_rows).to_csv(os.path.join(MODEL_DIR, "tuned_results_folds.csv"), index=False)
                    pd.DataFrame(param_rows).to_csv(os.path.join(MODEL_DIR, "tuned_best_params.csv"), index=False)
    return pd.DataFrame(fold_rows)


def summarize(folds_df):
    keys = ["resolution_m", "split", "input", "model"]
    g = folds_df.groupby(keys, sort=False)
    s = g[["rmse", "mae", "r2", "pearson_r", "inner_cv_rmse"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["pca_components_mean"] = g.pca_components.mean()
    s["n_folds"] = g.size()
    s = s.reset_index()
    base_path = os.path.join(MODEL_DIR, "results_summary.csv")
    if os.path.exists(base_path):
        b = pd.read_csv(base_path)[keys + ["rmse_mean"]].rename(columns={"rmse_mean": "untuned_rmse_mean"})
        s = s.merge(b, on=keys, how="left")
        s["rmse_change_pct"] = 100 * (s.rmse_mean / s.untuned_rmse_mean - 1)
    return s.round(4)


def main():
    ap = argparse.ArgumentParser(description="Equal-effort nested-CV tuning of RF, XGBoost and SVR")
    ap.add_argument("--blocks-only", action="store_true", help="run only the spatial-block split")
    ap.add_argument("--estimate-only", action="store_true", help="print the run-time estimate and stop")
    ap.add_argument("--yes", action="store_true", help="start without asking")
    args = ap.parse_args()
    splits = ["blocks"] if args.blocks_only else ["blocks", "location"]
    os.makedirs(MODEL_DIR, exist_ok=True)

    models_def = setup.make_models()
    print("-" * 100)
    print(f"STAGE 7a - equal-effort tuning: {N_ITER} candidates x {INNER_FOLDS} inner GroupKFold folds "
          f"per model x input x outer fold")
    print(f"Models: {', '.join(MODELS)} (Ridge already tunes its penalty)   Inputs: {', '.join(INPUTS)}")
    print("-" * 100)
    estimate(splits, models_def)
    if args.estimate_only:
        return
    if not args.yes:
        ans = input("\nStart tuning now? [y = yes / b = blocks split only / n = no]: ").strip().lower()
        if ans.startswith("b"):
            splits = ["blocks"]
        elif not ans.startswith("y"):
            print("Stopped. Run with --blocks-only to halve the time, or --yes to skip this question.")
            return

    folds_df = run(splits, models_def)
    summary = summarize(folds_df)
    summary.to_csv(os.path.join(MODEL_DIR, "tuned_results_summary.csv"), index=False)

    print("\n" + "=" * 100)
    print("TUNED (nested CV) vs UNTUNED (step 11): mean RMSE over outer folds")
    print("=" * 100)
    for (res, scheme), s in summary.groupby(["resolution_m", "split"], sort=False):
        print(f"\n{res} m, split = {scheme}")
        t = pd.DataFrame({"input": s.input, "model": s.model,
                          "tuned RMSE": [f"{a:.3f} ({b:.3f})" for a, b in zip(s.rmse_mean, s.rmse_std)],
                          "inner RMSE": s.inner_cv_rmse_mean.map("{:.3f}".format),
                          "untuned": s.get("untuned_rmse_mean", pd.Series(np.nan, index=s.index)).map(
                              lambda v: "-" if pd.isna(v) else f"{v:.3f}"),
                          "change": s.get("rmse_change_pct", pd.Series(np.nan, index=s.index)).map(
                              lambda v: "-" if pd.isna(v) else f"{v:+.1f}%"),
                          "R2": s.r2_mean.map("{:+.3f}".format)})
        print(t.to_string(index=False))
    print("\nSaved output/models/tuned_results_folds.csv, tuned_results_summary.csv, tuned_best_params.csv")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
