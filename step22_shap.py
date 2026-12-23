"""
step22_shap.py  -  Stage 8d: SHAP explanation of the best tree-based fused model
=================================================================================
Which features, and which MODALITY, does the fused model rely on?

Model    the best fused model of step 19 if it is a tree model (Random Forest or XGBoost) on
         Fused (concat); otherwise (e.g. SVR, Ridge, attention, PCA input) the best tree-based
         Fused (concat) model from step 16 is used and this is printed.
SHAP     for each outer fold (spatial-block split), the model is refitted on the training rows
         with that fold's tuned settings, and shap.TreeExplainer explains its predictions for the
         TEST rows only. Together the folds give one SHAP value per feature for every segment,
         each computed by a model that never saw that segment (out-of-fold).
         The pipeline's imputation, scaling and block weighting change each column on its own
         (one value in, one value out), so every SHAP value belongs to exactly one original feature.

Reports
  (1) importance share per feature group, in two ways:
        sum |SHAP|   : mean |SHAP| of each feature, summed over the group (as requested)
        |sum SHAP|   : per segment, add the group's SHAP values first, then take the mean
                       absolute value - the group's NET contribution (opposite pushes cancel)
      for the modality level (vibration / quality / image) and the detailed level
      (time-domain, frequency + wavelet, speed, quality, image)
  (2) the 15 most important individual features
  (3) a SHAP summary (beeswarm) plot of the non-image features

Input : output/fused_<res>m.parquet (step 9), output/final/fusion_test.csv (step 19),
        output/models/tuned_results_folds.csv + tuned_best_params.csv (step 16)
Output: output/final/shap_groups.csv, shap_top15.csv, shap_values_<res>m.parquet
        output/final/shap_groups.png, shap_summary_<res>m.png, shap_top15.png

Run:   python step22_shap.py
Needs: numpy, pandas, pyarrow, scikit-learn, xgboost, shap, matplotlib
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                    # noqa: E402
from step19_compare import data                                          # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
FINAL_DIR = os.path.join(OUT_DIR, "final")
RESOLUTIONS = [10, 100]
SPLIT = "blocks"
INPUT = "Fused (concat)"
TREE_MODELS = ["Random Forest", "XGBoost"]
FREQ_KEYS = ("mag_band_", "mag_spec_", "mag_dom_", "mag_dwt_")
TOP_N = 15
MODALITY_COLOURS = {"vibration": "#257de0", "quality": "#8a8a8a", "image": "#f47230", "image count": "#c9c9c9"}


# ----------------------------------------------------------------------------
# Groups
# ----------------------------------------------------------------------------
def feature_info(cols, groups):
    """modality (vibration / quality / image) and detailed group for every column."""
    rows = []
    for c in cols:
        if c in groups["quality"]:
            mod, det = "quality", "quality indicators"
        elif c == "img_subsegments":
            mod, det = "image count", "images averaged (100 m)"
        elif c in groups["image"]:
            mod, det = "image", "image embedding"
        elif c == "speed_mean_ms":
            mod, det = "vibration", "speed"
        elif c.startswith(FREQ_KEYS):
            mod, det = "vibration", "frequency + wavelet"
        else:
            mod, det = "vibration", "time-domain vibration"
        rows.append({"feature": c, "modality": mod, "group": det})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Model choice
# ----------------------------------------------------------------------------
def choose_model(res):
    ft = os.path.join(FINAL_DIR, "fusion_test.csv")
    if os.path.exists(ft):
        t = pd.read_csv(ft)
        t = t[(t.resolution_m == res) & (t.split == SPLIT)]
        if len(t) and t.fused_model.iloc[0] in TREE_MODELS and t.fused_input.iloc[0] == INPUT:
            return t.fused_model.iloc[0], "step 19's best fused model"
    f = pd.read_csv(os.path.join(MODEL_DIR, "tuned_results_folds.csv"))
    f = f[(f.resolution_m == res) & (f.split == SPLIT) & (f.input == INPUT) & f.model.isin(TREE_MODELS)]
    if f.empty:
        raise ValueError(f"no tuned tree-based {INPUT} results at {res} m")
    best = f.groupby("model").rmse.mean().sort_values()
    return best.index[0], (f"best tree-based {INPUT} model (step 19's best fused model is not a tree model); "
                           f"RMSE {best.iloc[0]:.3f}")


def fold_params(res, model):
    p = pd.read_csv(os.path.join(MODEL_DIR, "tuned_best_params.csv"))
    p = p[(p.resolution_m == res) & (p.split == SPLIT) & (p.input == INPUT) & (p.model == model)]
    return {int(r.fold): json.loads(r.best_params) for r in p.itertuples()}


# ----------------------------------------------------------------------------
# SHAP per fold
# ----------------------------------------------------------------------------
def tree_shap(model, Z):
    """TreeExplainer; for XGBoost falls back to XGBoost's own TreeSHAP (same algorithm) if needed."""
    import shap
    try:
        ex = shap.TreeExplainer(model)
        return np.asarray(ex.shap_values(Z, check_additivity=False)), float(np.ravel(ex.expected_value)[0])
    except Exception as err:
        if model.__class__.__name__ != "XGBRegressor":
            raise
        import xgboost as xgb
        print(f"      [note] shap.TreeExplainer failed ({err.__class__.__name__}); using XGBoost's built-in TreeSHAP")
        c = model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
        return c[:, :-1], float(c[0, -1])


def oof_shap(res, model_name):
    df, groups, folds = data(res)
    X, sizes = setup.input_matrix(df, INPUT, groups)
    cols = [c for g in setup.INPUTS[INPUT][0] for c in groups[g]]
    y = df[setup.TARGET].to_numpy(float)
    params = fold_params(res, model_name)
    models_def = setup.make_models()
    S = np.full(X.shape, np.nan, dtype=np.float32)
    pred = np.full(len(df), np.nan)
    base = []
    for f, (tr, te) in enumerate(folds[SPLIT], 1):
        t0 = time.time()
        est = setup.make_estimator(INPUT, model_name, groups, models_def)
        est.set_params(**{f"model__{k}": v for k, v in params[f].items()})
        est.fit(X[tr], y[tr])
        Z = est[:-1].transform(X[te])                         # same preprocessing the model saw
        sv, b = tree_shap(est.named_steps["model"], Z)
        S[te] = sv
        pred[te] = est.predict(X[te])
        base.append(b)
        gap = np.abs(sv.sum(1) + b - pred[te]).max()
        print(f"    fold {f}: {len(te):,} test segments, SHAP check |sum + base - prediction| <= {gap:.4f}  "
              f"({time.time() - t0:.0f} s)")
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return df, groups, cols, X, S, rmse, float(np.mean(base))


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def group_table(S, info, res, model):
    mean_abs = np.nanmean(np.abs(S), axis=0)
    rows = []
    for level, key in (("modality", "modality"), ("detailed", "group")):
        total_sum_abs = mean_abs.sum()
        net = {}
        for g, idx in info.groupby(key).groups.items():
            net[g] = float(np.nanmean(np.abs(S[:, list(idx)].sum(axis=1))))
        total_net = sum(net.values())
        for g, idx in info.groupby(key).groups.items():
            idx = list(idx)
            rows.append({"resolution_m": res, "split": SPLIT, "model": model, "level": level, "group": g,
                         "n_features": len(idx),
                         "share_sum_abs_pct": 100 * mean_abs[idx].sum() / total_sum_abs,
                         "share_net_pct": 100 * net[g] / total_net,
                         "sum_mean_abs_shap": mean_abs[idx].sum(), "net_mean_abs_shap": net[g],
                         "mean_abs_shap_per_feature": mean_abs[idx].mean()})
    return pd.DataFrame(rows)


def top_table(S, info, res, model):
    mean_abs = np.nanmean(np.abs(S), axis=0)
    t = info.assign(mean_abs_shap=mean_abs, share_pct=100 * mean_abs / mean_abs.sum())
    t = t.sort_values("mean_abs_shap", ascending=False).head(TOP_N).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    t.insert(0, "model", model)
    t.insert(0, "split", SPLIT)
    t.insert(0, "resolution_m", res)
    return t


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)


def plot_groups(g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = g[g.level == "modality"]
    panels = list(m.groupby("resolution_m"))
    fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels), 2.9), facecolor=SURF, squeeze=False)
    for ax, (res, p) in zip(axs[0], panels):
        style(ax)
        order = [k for k in MODALITY_COLOURS if k in set(p.group)]
        p = p.set_index("group").loc[order]
        for row, measure, lab in ((0, "share_sum_abs_pct", "sum |SHAP|"), (1, "share_net_pct", "|sum SHAP| (net)")):
            left = 0
            for k in order:
                v = p.loc[k, measure]
                ax.barh(row, v, left=left, color=MODALITY_COLOURS[k], edgecolor=SURF, height=0.6,
                        label=k if row == 0 else None)
                if v >= 6:
                    ax.text(left + v / 2, row, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white")
                left += v
        ax.set_yticks([0, 1], ["sum |SHAP|", "|sum SHAP|\n(net)"])
        ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of importance, %", color=INK2, fontsize=9)
        ax.set_title(f"{res} m - {p.model.iloc[0]} on {INPUT}", loc="left", color=INK, fontsize=10.5)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(l), loc="upper left", bbox_to_anchor=(0.01, 0.93), fontsize=9,
               labelcolor=INK)
    fig.suptitle("SHAP importance by modality (out-of-fold test segments, spatial-block folds)", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    out = os.path.join(FINAL_DIR, "shap_groups.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


def plot_top(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = list(t.groupby("resolution_m"))
    fig, axs = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.2), facecolor=SURF, squeeze=False)
    for ax, (res, p) in zip(axs[0], panels):
        style(ax)
        yv = np.arange(len(p))
        ax.barh(yv, p.mean_abs_shap, color=[MODALITY_COLOURS[m] for m in p.modality], height=0.65)
        ax.set_yticks(yv, p.feature)
        ax.tick_params(axis="y", colors=INK, labelsize=8.5, length=0)
        ax.invert_yaxis()
        ax.set_xlabel("mean |SHAP|, m/km", color=INK2, fontsize=9)
        ax.set_title(f"{res} m - top {TOP_N} features ({p.model.iloc[0]})", loc="left", color=INK, fontsize=10.5)
    from matplotlib.patches import Patch
    mods = [m for m in MODALITY_COLOURS if m in set(t.modality)]
    fig.legend(handles=[Patch(color=MODALITY_COLOURS[m], label=m) for m in mods], frameon=False, ncol=len(mods),
               loc="upper left", bbox_to_anchor=(0.01, 0.97), fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(FINAL_DIR, "shap_top15.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


def plot_summary(S, X, cols, info, res, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    keep = np.where(~info.modality.isin(["image", "image count"]).to_numpy())[0]
    plt.figure(facecolor=SURF)
    shap.summary_plot(S[:, keep], X[:, keep], feature_names=[cols[i] for i in keep], max_display=20, show=False,
                      plot_size=(8.5, 7))
    plt.title(f"{res} m - SHAP values of the non-image features ({model} on {INPUT}, out-of-fold)\n"
              f"colour = feature value (raw units); right of 0 = pushes predicted IRI up", loc="left", fontsize=10)
    out = os.path.join(FINAL_DIR, f"shap_summary_{res}m.png")
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close("all")
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    os.makedirs(FINAL_DIR, exist_ok=True)
    t_start = time.time()
    line = "-" * 96
    print(line)
    print("STAGE 8d - SHAP (TreeExplainer) on out-of-fold test segments, spatial-block folds")
    print(line)
    g_all, t_all, outs = [], [], []
    for res in RESOLUTIONS:
        model, why = choose_model(res)
        print(f"\n=== {res} m: {model} on {INPUT}  ({why})")
        df, groups, cols, X, S, rmse, base = oof_shap(res, model)
        info = feature_info(cols, groups)
        print(f"    out-of-fold RMSE {rmse:.3f} m/km; mean base value {base:.2f} m/km; "
              f"{len(cols)} features x {len(df):,} segments")
        sv = pd.DataFrame(S, columns=cols)
        for k in ("location", "lane", "seg_end"):
            sv.insert(0, k, df[k].values)
        sv.to_parquet(os.path.join(FINAL_DIR, f"shap_values_{res}m.parquet"), index=False)

        g = group_table(S, info, res, model)
        t = top_table(S, info, res, model)
        g_all.append(g)
        t_all.append(t)
        print("    importance share by modality and group:")
        for r in g.itertuples():
            print(f"      {r.level:9s} {r.group:26s} {r.n_features:5d} features   sum|SHAP| {r.share_sum_abs_pct:5.1f}%   "
                  f"net {r.share_net_pct:5.1f}%   per feature {r.mean_abs_shap_per_feature:.4f}")
        print(f"    top {TOP_N} features:")
        for r in t.itertuples():
            print(f"      {r.rank:2d}. {r.feature:26s} {r.modality:9s} mean|SHAP| {r.mean_abs_shap:.4f} ({r.share_pct:.1f}%)")
        outs.append(plot_summary(S, X, cols, info, res, model))

    G = pd.concat(g_all, ignore_index=True).round(4)
    T = pd.concat(t_all, ignore_index=True).round(5)
    G.to_csv(os.path.join(FINAL_DIR, "shap_groups.csv"), index=False)
    T.to_csv(os.path.join(FINAL_DIR, "shap_top15.csv"), index=False)
    outs += [plot_groups(G), plot_top(T)]
    print("\n" + line)
    print(f"Saved {FINAL_DIR}/shap_groups.csv, shap_top15.csv, shap_values_*m.parquet, "
          + ", ".join(os.path.basename(o) for o in outs))
    print(f"Done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
