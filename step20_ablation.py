"""
step20_ablation.py  -  Stage 8b: which feature groups does the best fused model need?
======================================================================================
Retrains the best FEATURE-BASED fused model (from step 19) on the same outer folds,
removing one feature group at a time, and reports the RMSE change versus the full model.

Removals
  (1) image                 img_0 ... img_1279
  (2) time-domain vibration mag_mean/std/rms/max/min/median/absmean/absmax/absmedian/p2p/skew/kurt
                            + x/y/z std and rms
  (3) frequency + wavelet   mag_band_*, mag_spec_centroid, mag_dom_freq, mag_dwt_*
  (4) quality indicators    alignment_error_m, speed_quality_ratio, n_readings
  (5) speed                 speed_mean_ms

Rules
  - the model and its per-fold best settings are kept FIXED (from steps 16/17; Ridge picks its own
    penalty), so a change in RMSE comes from the removed features, not from re-tuning
  - the step 10 pipeline is unchanged; block weights are recomputed for the groups that remain
  - the full model is retrained by the same code, so every comparison is like for like
  - the model is the best fused model of step 19 if it uses step 9's features; if step 19's best
    fused model is attention or a sequence model (raw signal, no feature groups), the best
    feature-based fused model is used instead and this is printed
  - spatial-block split by default (--both-splits adds leave-one-location-out)

Input : output/fused_10m.parquet, output/fused_100m.parquet (step 9), output/final/fusion_test.csv (step 19),
        output/models/results_folds.csv, tuned_results_folds.csv, tuned_best_params.csv (steps 11, 16, 17)
Output: output/final/ablation.csv
        output/final/ablation_rmse_change.png

Run:   python step20_ablation.py              (spatial-block split)
       python step20_ablation.py --both-splits
Needs: numpy, pandas, pyarrow, scikit-learn, xgboost (if used), torch (if the MLP is used), matplotlib
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                    # noqa: E402
from step19_compare import all_fold_scores, block_bootstrap, data        # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
FINAL_DIR = os.path.join(OUT_DIR, "final")
RESOLUTIONS = [10, 100]
FEATURE_MODELS = ["Ridge", "Random Forest", "XGBoost", "SVR", "MLP"]
FUSED_FEATURE_INPUTS = ["Fused (concat)", "Fused (PCA)"]
FREQ_KEYS = ("mag_band_", "mag_spec_", "mag_dom_", "mag_dwt_")
REMOVALS = ["image", "time-domain vibration", "frequency + wavelet", "quality indicators", "speed"]


# ----------------------------------------------------------------------------
# Feature groups for the ablation
# ----------------------------------------------------------------------------
def ablation_groups(groups):
    vib = groups["vibration"]
    speed = [c for c in vib if c == "speed_mean_ms"]
    freq = [c for c in vib if c.startswith(FREQ_KEYS)]
    time_d = [c for c in vib if c not in speed and c not in freq]
    return {"time-domain vibration": time_d, "frequency + wavelet": freq, "speed": speed,
            "quality indicators": groups["quality"], "image": groups["image"]}


def build_blocks(ab, removed):
    """Column list and step 10 block sizes (vibration / quality / image) without one group."""
    vib = [c for k in ("time-domain vibration", "frequency + wavelet", "speed") if k != removed for c in ab[k]]
    blocks = [vib, [] if removed == "quality indicators" else ab["quality indicators"],
              [] if removed == "image" else ab["image"]]
    blocks = [b for b in blocks if b]
    return [c for b in blocks for c in b], [len(b) for b in blocks]


# ----------------------------------------------------------------------------
# Which model to ablate
# ----------------------------------------------------------------------------
def choose_model(res, split, folds_all):
    ft = os.path.join(FINAL_DIR, "fusion_test.csv")
    if os.path.exists(ft):
        t = pd.read_csv(ft)
        t = t[(t.resolution_m == res) & (t.split == split)]
        if len(t) and t.fused_model.iloc[0] in FEATURE_MODELS and t.fused_input.iloc[0] in FUSED_FEATURE_INPUTS:
            return t.fused_input.iloc[0], t.fused_model.iloc[0], "step 19 best fused model"
    f = folds_all[(folds_all.resolution_m == res) & (folds_all.split == split)
                  & folds_all.input.isin(FUSED_FEATURE_INPUTS) & folds_all.model.isin(FEATURE_MODELS)]
    if f.empty:
        raise ValueError(f"no feature-based fused results at {res} m / {split}")
    best = f.groupby(["input", "model"]).rmse.mean().sort_values().index[0]
    note = "best feature-based fused model (step 19's best fused model has no feature groups)"
    return best[0], best[1], note


def fold_params(res, split, inp, model):
    if model == "Ridge":
        return None
    p = pd.read_csv(os.path.join(MODEL_DIR, "tuned_best_params.csv"))
    p = p[(p.resolution_m == res) & (p.split == split) & (p.input == inp) & (p.model == model)]
    return {int(r.fold): json.loads(r.best_params) for r in p.itertuples()}


# ----------------------------------------------------------------------------
# Out-of-fold predictions for one column set
# ----------------------------------------------------------------------------
def oof(df, cols, sizes, inp, model, params, splits, res):
    y = df[setup.TARGET].to_numpy(float)
    X = df[cols].to_numpy(float)
    pca = inp == "Fused (PCA)"
    pred = np.full(len(df), np.nan)
    if model == "MLP":
        import step17_mlp as m17
        sections = df.section_id.to_numpy()
        for f, (tr, te) in enumerate(splits, 1):
            cfg = {k: v for k, v in params[f].items() if k != "best_epochs"}
            xs, ys, fi, vi, mu, sd = m17.fold_data(X, y, sections, tr, te, res, f, sizes)
            pred[te] = np.mean([m17.predict(m17.train(cfg, s, xs[fi], ys[fi], xs[vi], ys[vi])[0], xs[te]) * sd + mu
                                for s in m17.SEEDS], axis=0)
        return pred
    models_def = setup.make_models()
    for f, (tr, te) in enumerate(splits, 1):
        est = setup.build_pipeline(clone(models_def[model]) if model != "Ridge" else clone(setup.make_models()["Ridge"]),
                                   sizes, pca)
        if params:
            est.set_params(**{f"model__{k}": v for k, v in params[f].items()})
        pred[te] = est.fit(X[tr], y[tr]).predict(X[te])
    return pred


def fold_rmse(y, p, splits):
    return np.array([np.sqrt(np.mean((y[te] - p[te]) ** 2)) for _, te in splits])


# ----------------------------------------------------------------------------
# Chart
# ----------------------------------------------------------------------------
def chart(ab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF, BLUE = "#191919", "#666666", "#e7e7e7", "#ffffff", "#257de0"
    a = ab[ab.removed != "none (full model)"]
    panels = list(a.groupby(["resolution_m", "split"], sort=False))
    fig, axs = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 3.9), facecolor=SURF, squeeze=False)
    for ax, ((res, split), s) in zip(axs[0], panels):
        s = s.set_index("removed").reindex(REMOVALS).dropna(subset=["delta_rmse_mean"])
        yv = np.arange(len(s))
        ax.set_facecolor(SURF)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.barh(yv, s.boot_delta, color=BLUE, height=0.55, edgecolor=SURF)
        ax.errorbar(s.boot_delta, yv, xerr=[s.boot_delta - s.ci_low, s.ci_high - s.boot_delta], fmt="none",
                    ecolor=INK, elinewidth=1.2, capsize=3)
        ax.axvline(0, color=INK, lw=1)
        lo = min(0, s.ci_low.min()) * 1.2
        hi = max(0, s.ci_high.max())
        pad = 0.03 * (hi - lo + 1e-9)
        for i, r in enumerate(s.itertuples()):
            ax.text(max(r.ci_high, 0) + pad, i, f"{r.boot_delta:+.3f}  ({r.folds_worse}/{r.n_folds} folds worse)",
                    va="center", fontsize=8, color=INK2)
        ax.set_yticks(yv, [f"no {k}" for k in s.index])
        ax.tick_params(axis="y", colors=INK, labelsize=9.5, length=0)
        ax.tick_params(axis="x", colors=INK2, labelsize=9)
        ax.invert_yaxis()
        ax.set_xlim(lo - 0.01, hi + (hi - lo) * 0.75 + 0.02)
        full = ab[(ab.resolution_m == res) & (ab.split == split) & (ab.removed == "none (full model)")].iloc[0]
        ax.set_title(f"{res} m, {split}: {full.input} / {full.model}\nfull model RMSE {full.rmse_oof:.3f} m/km",
                     loc="left", color=INK, fontsize=10)
        ax.set_xlabel("RMSE change when the group is removed, m/km\n(positive = the group helps; bar = 95% block-bootstrap CI)",
                      color=INK2, fontsize=8.5)
    fig.tight_layout()
    out = os.path.join(FINAL_DIR, "ablation_rmse_change.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Feature-group ablation of the best fused model")
    ap.add_argument("--both-splits", action="store_true", help="also run leave-one-location-out")
    args = ap.parse_args()
    splits_run = ["blocks", "location"] if args.both_splits else ["blocks"]
    os.makedirs(FINAL_DIR, exist_ok=True)
    folds_all = all_fold_scores()
    t_start = time.time()
    rows = []
    line = "-" * 100
    print(line)
    print("STAGE 8b - ablation: remove one feature group at a time, same model, settings and folds")
    print(line)
    for res in RESOLUTIONS:
        df, groups, folds = data(res)
        y, blocks = df[setup.TARGET].to_numpy(float), df.section_id.to_numpy()
        ab = ablation_groups(groups)
        for split in splits_run:
            if split not in folds:
                continue
            splits = folds[split]
            inp, model, why = choose_model(res, split, folds_all)
            params = fold_params(res, split, inp, model)
            print(f"\n=== {res} m, {split}: {inp} / {model}  ({why})")
            print("    groups: " + ", ".join(f"{k} {len(v)}" for k, v in ab.items()))
            cols, sizes = build_blocks(ab, None)
            t0 = time.time()
            p_full = oof(df, cols, sizes, inp, model, params, splits, res)
            r_full = fold_rmse(y, p_full, splits)
            rm_full = float(np.sqrt(np.mean((y - p_full) ** 2)))
            print(f"    full model            RMSE {r_full.mean():.3f} +- {r_full.std(ddof=1):.3f}  "
                  f"({len(cols)} features, {time.time() - t0:.0f} s)")
            rows.append({"resolution_m": res, "split": split, "input": inp, "model": model, "removed": "none (full model)",
                         "n_removed": 0, "n_features": len(cols), "rmse_mean": r_full.mean(), "rmse_sd": r_full.std(ddof=1),
                         "rmse_oof": rm_full, "delta_rmse_mean": 0.0, "delta_rmse_sd": 0.0, "folds_worse": 0,
                         "n_folds": len(splits), "boot_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0})
            for rem in REMOVALS:
                if not ab[rem]:
                    print(f"    no {rem:20s} skipped (group is empty)")
                    continue
                cols, sizes = build_blocks(ab, rem)
                t0 = time.time()
                p = oof(df, cols, sizes, inp, model, params, splits, res)
                r = fold_rmse(y, p, splits)
                d = r - r_full
                bd, lo, hi, _ = block_bootstrap(y, p, p_full, blocks)
                verdict = "helps" if lo > 0 else "hurts (model better without it)" if hi < 0 else "no clear effect"
                print(f"    no {rem:20s} RMSE {r.mean():.3f}  change {d.mean():+.3f} (SD {d.std(ddof=1):.3f}), "
                      f"worse in {int((d > 0).sum())}/{len(d)} folds, 95% CI [{lo:+.3f}, {hi:+.3f}] -> group {verdict}  "
                      f"({time.time() - t0:.0f} s)")
                rows.append({"resolution_m": res, "split": split, "input": inp, "model": model, "removed": rem,
                             "n_removed": len(ab[rem]), "n_features": len(cols), "rmse_mean": r.mean(),
                             "rmse_sd": r.std(ddof=1), "rmse_oof": float(np.sqrt(np.mean((y - p) ** 2))),
                             "delta_rmse_mean": d.mean(), "delta_rmse_sd": d.std(ddof=1),
                             "folds_worse": int((d > 0).sum()), "n_folds": len(d),
                             "boot_delta": bd, "ci_low": lo, "ci_high": hi, "group_effect": verdict})
                pd.DataFrame(rows).round(4).to_csv(os.path.join(FINAL_DIR, "ablation.csv"), index=False)
    ab_df = pd.DataFrame(rows).round(4)
    ab_df.to_csv(os.path.join(FINAL_DIR, "ablation.csv"), index=False)
    out = chart(ab_df)
    print("\n" + line)
    print(f"Saved {FINAL_DIR}/ablation.csv and {os.path.basename(out)}   ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
