"""
step12_charts.py  -  Stage 5c: baseline charts
===============================================
Input : output/models/results_summary.csv               (step 11)
        output/models/predictions_10m.csv, predictions_100m.csv   (out-of-fold, block split)
Output: output/models/rmse_10m.png, rmse_100m.png
        output/models/pred_vs_actual_10m.png, pred_vs_actual_100m.png      (200 dpi)

  rmse_<res>m.png            RMSE mean +/- SD over the spatial-block folds, by input;
                             one colour AND marker shape per model, Mean only in grey
  pred_vs_actual_<res>m.png  out-of-fold predicted vs measured IRI for Vibration, Image and
                             Fused (concat), all with the model that has the lowest fused RMSE

Run:   python step12_charts.py
Needs: numpy, pandas, matplotlib
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402

MODEL_DIR = os.path.join("output", "models")
SUMMARY = os.path.join(MODEL_DIR, "results_summary.csv")
RESOLUTIONS = [10, 100]
SPLIT = "blocks"
DPI = 200

INPUT_ORDER = ["Mean only", "Vibration", "Image", "Fused (concat)", "Fused (PCA)"]
# fixed colour + shape per model (colour-blind-safe order; shape carries identity too)
MODEL_STYLE = {
    "Ridge":         ("#257de0", "o"),
    "Random Forest": ("#f47230", "s"),
    "XGBoost":       ("#00b894", "D"),
    "SVR":           ("#f2a600", "^"),
}
GREY = "#8a8a8a"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c9c9c9", "#ffffff"
POINT = "#257de0"


def style_axes(ax, grid_axis="both"):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def metrics(y, p):
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan
    return rmse, r2, r, len(y)


# ----------------------------------------------------------------------------
# 1. RMSE by input
# ----------------------------------------------------------------------------
def plot_rmse(summary, res):
    s = summary[(summary.resolution_m == res) & (summary.split == SPLIT)]
    if s.empty:
        print(f"[skip] no {SPLIT} results at {res} m")
        return None
    n_folds = int(s.n_folds.iloc[0])
    inputs = [i for i in INPUT_ORDER if i in set(s.input)]
    models = [m for m in MODEL_STYLE if m in set(s.model)]
    offsets = np.linspace(-0.27, 0.27, len(models)) if len(models) > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURF)
    style_axes(ax, grid_axis="x")
    base = s[s.input == "Mean only"]
    if len(base):
        b = base.iloc[0]
        ax.axvline(b.rmse_mean, color=GREY, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.errorbar(b.rmse_mean, inputs.index("Mean only"), xerr=b.rmse_std, fmt="o", color=GREY, ms=9,
                    mec=SURF, mew=1.2, elinewidth=1.6, capsize=0, zorder=3, label="Mean only (baseline)")
    for k, m in enumerate(models):
        col, mk = MODEL_STYLE[m]
        sub = s[s.model == m].set_index("input")
        ys, xs, es = [], [], []
        for i, inp in enumerate(inputs):
            if inp in sub.index:
                ys.append(i + offsets[k]); xs.append(sub.loc[inp, "rmse_mean"]); es.append(sub.loc[inp, "rmse_std"])
        ax.errorbar(xs, ys, xerr=es, fmt=mk, color=col, ms=8, mec=SURF, mew=1.2, elinewidth=1.6,
                    capsize=0, zorder=3, label=m)
    ax.set_yticks(range(len(inputs)), inputs)
    ax.tick_params(axis="y", colors=INK, labelsize=10, length=0)
    ax.invert_yaxis()
    lo = max(0, (s.rmse_mean - s.rmse_std).min() * 0.9)
    ax.set_xlim(lo, (s.rmse_mean + s.rmse_std).max() * 1.05)
    ax.set_xlabel(f"RMSE, m/km  (mean ± SD over {n_folds} spatial-block folds)  ← lower is better",
                  color=INK2, fontsize=9)
    ax.set_title(f"Baseline IRI prediction error at {res} m", color=INK, fontsize=12, loc="left", pad=28)
    from matplotlib.lines import Line2D
    handles = ([Line2D([], [], ls="", marker="o", color=GREY, ms=8, label="Mean only (baseline)")] if len(base) else [])
    handles += [Line2D([], [], ls="", marker=MODEL_STYLE[m][1], color=MODEL_STYLE[m][0], ms=8, label=m)
                for m in models]
    ax.legend(handles=handles, frameon=False, fontsize=9, ncol=len(handles), loc="lower left",
              bbox_to_anchor=(0, 1.0), handletextpad=0.3, columnspacing=1.2, labelcolor=INK)
    fig.tight_layout()
    out = os.path.join(MODEL_DIR, f"rmse_{res}m.png")
    fig.savefig(out, dpi=DPI, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# 2. Predicted vs measured
# ----------------------------------------------------------------------------
def plot_pred(summary, res):
    path = os.path.join(MODEL_DIR, f"predictions_{res}m.csv")
    s = summary[(summary.resolution_m == res) & (summary.split == SPLIT) & (summary.input == "Fused (concat)")]
    if s.empty or not os.path.exists(path):
        print(f"[skip] predicted-vs-measured at {res} m: missing results or {path}")
        return None
    best = s.sort_values("rmse_mean").model.iloc[0]
    pr = pd.read_csv(path)
    y = pr["iri"].to_numpy(float)
    panels = ["Vibration", "Image", "Fused (concat)"]
    hi = float(np.nanpercentile(np.r_[y, *(pr[f"pred | {p} | {best}"] for p in panels)], 99.5)) * 1.05
    small = len(y) > 1500

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.6), facecolor=SURF, sharex=True, sharey=True,
                            layout="constrained")
    for ax, inp in zip(axs, panels):
        style_axes(ax)
        p = pr[f"pred | {inp} | {best}"].to_numpy(float)
        rmse, r2, r, n = metrics(y, p)
        ax.plot([0, hi], [0, hi], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.scatter(np.minimum(y, hi), np.minimum(p, hi), s=6 if small else 16, color=POINT,
                   alpha=0.35 if small else 0.7, lw=0, zorder=2)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(inp, color=INK, fontsize=10.5, loc="left")
        ax.text(0.04, 0.96, f"RMSE {rmse:.2f} m/km\nR² {r2:.2f}\nr {r:.2f}\nn = {n:,}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc=SURF, ec=GRID, lw=0.8))
        ax.set_xlabel("Measured IRI (m/km)", color=INK2, fontsize=9)
    axs[0].set_ylabel("Predicted IRI (m/km)", color=INK2, fontsize=9)
    fig.suptitle(f"{best}: out-of-fold predicted vs measured IRI at {res} m\n"
                 f"dashed line = perfect prediction; scores over all out-of-fold predictions; "
                 f"values above {hi:.0f} m/km drawn at the edge",
                 color=INK, fontsize=10.5, x=0.01, ha="left")
    out = os.path.join(MODEL_DIR, f"pred_vs_actual_{res}m.png")
    fig.savefig(out, dpi=DPI, facecolor=SURF, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out, best


def main():
    if not os.path.exists(SUMMARY):
        raise FileNotFoundError(f"{SUMMARY} not found - run step11_run_baselines.py first")
    summary = pd.read_csv(SUMMARY)
    print("-" * 70)
    print("STAGE 5c - baseline charts")
    print("-" * 70)
    for res in RESOLUTIONS:
        out = plot_rmse(summary, res)
        if out:
            print(f"Saved {out}")
        r = plot_pred(summary, res)
        if r:
            print(f"Saved {r[0]}   (model with lowest fused RMSE: {r[1]})")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
