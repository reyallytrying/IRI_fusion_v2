"""
step23_error_analysis.py  -  Stage 8e: where and how large are the errors of the best fused model?
==================================================================================================
Uses the out-of-fold predictions of step 19's best fused model at 10 m (spatial-block split):
every segment is predicted by a model that never saw it.

  1. RMSE, MAE and mean signed error (prediction - measured; positive = over-predicts) by
       IRI range   good < 4, fair 4-6, poor 6-10, bad > 10 m/km   (to be confirmed with the supervisor;
                   change BANDS below)
       surface     asphalt / rigid
       location
       lane        (location + lane)
     next to Mean only, so each group's difficulty is visible.
  2. Measured and predicted IRI along chainage for one lane per location (the lane with the most
     predicted segments).
  3. The 20 largest absolute errors with segment, measured IRI, prediction, readings, speed,
     alignment error, occlusion flag and image path, plus a contact sheet of their images.

Input : output/final/oof_10m.csv + fusion_test.csv (step 19), output/fused_10m.parquet (step 9)
        optional: output/final/occlusion.csv (step 21)
Output: output/final/error_analysis/error_by_group.csv, error_by_group.png,
        chainage_profiles.png, largest_errors.csv, largest_errors_contact_sheet.jpg

Run:   python step23_error_analysis.py
Needs: numpy, pandas, pyarrow, opencv-python, matplotlib
"""

import os

import cv2
import numpy as np
import pandas as pd

OUT_DIR = "output"
FINAL_DIR = os.path.join(OUT_DIR, "final")
EA_DIR = os.path.join(FINAL_DIR, "error_analysis")
RES, SPLIT = 10, "blocks"
KEY = ["location", "lane", "seg_end"]
# IRI bands in m/km (lower bound inclusive): confirm with the supervisor
BANDS = [("good", 0, 4), ("fair", 4, 6), ("poor", 6, 10), ("bad", 10, np.inf)]
N_LARGEST = 20
THUMB_W = 480

INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"


def band_of(iri):
    labels = [f"{n} ({lo:g}-{hi:g})" if np.isfinite(hi) else f"{n} (> {lo:g})" for n, lo, hi in BANDS]
    out = np.full(len(iri), None, dtype=object)
    for lab, (_, lo, hi) in zip(labels, BANDS):
        out[(iri >= lo) & (iri < hi) if np.isfinite(hi) else (iri >= lo)] = lab
    # "poor 6-10" includes 10 itself; "bad" is strictly above 10
    if np.isfinite(BANDS[-2][2]):
        out[iri == BANDS[-2][2]] = labels[-2]
    return out, labels


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load():
    oof_path = os.path.join(FINAL_DIR, f"oof_{RES}m.csv")
    ft_path = os.path.join(FINAL_DIR, "fusion_test.csv")
    for p in (oof_path, ft_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run step19_compare.py first")
    ft = pd.read_csv(ft_path)
    ft = ft[(ft.resolution_m == RES) & (ft.split == SPLIT)].iloc[0]
    model = f"{ft.fused_input} / {ft.fused_model}"
    oof = pd.read_csv(oof_path)
    fused = pd.read_parquet(os.path.join(OUT_DIR, f"fused_{RES}m.parquet"),
                            columns=None)
    keep = [c for c in ["location", "lane", "seg_end", "survey", "direction", "surface", "section_id",
                        "n_readings", "speed_mean_ms", "alignment_error_m", "image_path", "seg_lat", "seg_lon"]
            if c in fused.columns]
    df = oof[KEY + [setup_target(oof), f"{SPLIT}_fused", f"{SPLIT}_mean_only"]].merge(
        fused[keep], on=KEY, how="left")
    df = df.rename(columns={setup_target(oof): "measured", f"{SPLIT}_fused": "predicted",
                            f"{SPLIT}_mean_only": "mean_only"})
    df = df.dropna(subset=["predicted"]).reset_index(drop=True)
    df["error"] = df.predicted - df.measured
    occ_path = os.path.join(FINAL_DIR, "occlusion.csv")
    if os.path.exists(occ_path) and "image_path" in df.columns:
        occ = pd.read_csv(occ_path)[["image_path", "occluded", "coverage"]]
        df = df.merge(occ, on="image_path", how="left")
    return df, model


def setup_target(oof):
    return "iri" if "iri" in oof.columns else [c for c in oof.columns if c.lower() == "iri"][0]


# ----------------------------------------------------------------------------
# 1. Errors by group
# ----------------------------------------------------------------------------
def by_group(df):
    band, band_order = band_of(df.measured.to_numpy())
    df = df.assign(iri_range=band, lane_id="loc" + df.location.astype(str) + " " + df.lane.astype(str))
    specs = [("IRI range", "iri_range", band_order),
             ("surface", "surface", sorted(df.surface.dropna().unique()) if "surface" in df else []),
             ("location", "location", sorted(df.location.unique())),
             ("lane", "lane_id", sorted(df.lane_id.unique()))]
    rows = []
    for name, col, order in specs:
        for g in order:
            s = df[df[col] == g]
            if s.empty:
                continue
            e = s.error.to_numpy()
            rows.append({"grouping": name, "group": str(g), "n": len(s), "share_pct": 100 * len(s) / len(df),
                         "mean_measured_iri": s.measured.mean(), "mean_predicted_iri": s.predicted.mean(),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
                         "mean_signed_error": float(e.mean()),
                         "rmse_mean_only": float(np.sqrt(np.mean((s.mean_only - s.measured) ** 2)))})
    return pd.DataFrame(rows), df


def plot_groups(g, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    groupings = list(dict.fromkeys(g.grouping))
    heights = [max(2.0, 0.42 * (g.grouping == k).sum() + 1.0) for k in groupings]
    fig, axs = plt.subplots(len(groupings), 2, figsize=(12, sum(heights)), facecolor=SURF,
                            gridspec_kw={"height_ratios": heights, "width_ratios": [1.3, 1]})
    for row, k in enumerate(groupings):
        s = g[g.grouping == k].reset_index(drop=True)
        yv = np.arange(len(s))
        for ax in axs[row]:
            ax.set_facecolor(SURF)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.set_yticks(yv, [f"{a}  (n={n:,})" for a, n in zip(s.group, s.n)])
            ax.tick_params(axis="y", colors=INK, length=0)
            ax.invert_yaxis()
        a = axs[row][0]
        a.plot(s.rmse_mean_only, yv, "o", color=GREY, ms=8, mec=SURF)
        a.plot(s.rmse, yv, "D", color=BLUE, ms=8, mec=SURF)
        a.set_title(f"by {k}: RMSE", loc="left", color=INK, fontsize=10)
        b = axs[row][1]
        b.barh(yv, s.mean_signed_error, color=np.where(s.mean_signed_error > 0, ORANGE, BLUE), height=0.55)
        b.axvline(0, color=INK, lw=1)
        b.set_title("mean signed error (+ over-predicts, - under-predicts)", loc="left", color=INK, fontsize=10)
        b.set_yticklabels([])
        lim = max(0.5, np.abs(s.mean_signed_error).max() * 1.15)
        b.set_xlim(-lim, lim)
    axs[-1][0].set_xlabel("RMSE, m/km", color=INK2, fontsize=9)
    axs[-1][1].set_xlabel("prediction - measured, m/km", color=INK2, fontsize=9)
    fig.legend(handles=[Line2D([], [], ls="", marker="D", color=BLUE, ms=8, label=f"best fused ({model})"),
                        Line2D([], [], ls="", marker="o", color=GREY, ms=8, label="Mean only")],
               frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.985), fontsize=9, labelcolor=INK)
    fig.suptitle(f"Errors of the best fused model at {RES} m (out-of-fold, spatial-block split)", x=0.01, ha="left",
                 color=INK, fontsize=11.5, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = os.path.join(EA_DIR, "error_by_group.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# 2. Chainage profiles
# ----------------------------------------------------------------------------
def plot_profiles(df, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picks = df.groupby(["location", "lane"]).size().reset_index(name="n")
    picks = picks.sort_values(["location", "n"], ascending=[True, False]).groupby("location").head(1)
    fig, axs = plt.subplots(len(picks), 1, figsize=(12, 2.6 * len(picks)), facecolor=SURF, squeeze=False)
    for ax, p in zip(axs[:, 0], picks.itertuples()):
        s = df[(df.location == p.location) & (df.lane == p.lane)].sort_values("seg_end")
        x = s.seg_end.to_numpy(float)
        gap = np.r_[False, np.diff(x) > RES]                       # break the line at missing segments
        def broken(v):
            v = v.astype(float).copy()
            xs, vs = [], []
            for xi, vi, gi in zip(x, v, gap):
                if gi:
                    xs.append(np.nan); vs.append(np.nan)
                xs.append(xi); vs.append(vi)
            return np.array(xs), np.array(vs)
        ax.set_facecolor(SURF)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8.5)
        for _, lo, _ in BANDS[1:]:
            ax.axhline(lo, color=GREY, lw=0.8, ls=(0, (3, 3)))
        xm, ym = broken(s.measured.to_numpy())
        xp, yp = broken(s.predicted.to_numpy())
        ax.plot(xm, ym, color=INK2, lw=1.2, label="measured (Class 1)")
        ax.plot(xp, yp, color=BLUE, lw=1.6, label="predicted (out-of-fold)")
        e = s.error.to_numpy()
        ax.set_title(f"Location {p.location}, lane {p.lane}: {len(s):,} segments, RMSE {np.sqrt(np.mean(e ** 2)):.2f}, "
                     f"mean signed error {e.mean():+.2f} m/km", loc="left", color=INK, fontsize=10)
        ax.set_ylabel("IRI, m/km", color=INK2, fontsize=9)
        top = np.nanpercentile(np.r_[s.measured, s.predicted], 99.5) * 1.1
        ax.set_ylim(0, max(top, BANDS[-1][1] * 1.05))
    axs[-1, 0].set_xlabel("daytime chainage, m (segment end)", color=INK2, fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.995), fontsize=9,
               labelcolor=INK)
    fig.suptitle(f"Measured vs predicted IRI along the road - {model}; dashed lines = IRI band limits; "
                 f"gaps = segments without a prediction", x=0.99, ha="right", color=INK2, fontsize=9, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = os.path.join(EA_DIR, "chainage_profiles.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# 3. Largest errors and contact sheet
# ----------------------------------------------------------------------------
def largest(df):
    t = df.reindex(df.error.abs().sort_values(ascending=False).index).head(N_LARGEST).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    cols = ["rank", "location", "lane", "survey", "seg_end", "measured", "predicted", "error", "n_readings",
            "speed_mean_ms", "alignment_error_m", "surface", "occluded", "coverage", "image_path"]
    return t[[c for c in cols if c in t.columns]]


def contact_sheet(t):
    tiles = []
    for r in t.itertuples():
        img = cv2.imread(str(r.image_path)) if isinstance(r.image_path, str) else None
        if img is None:
            img = np.full((270, THUMB_W, 3), 235, np.uint8)
            cv2.putText(img, "no image", (THUMB_W // 2 - 50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 120), 2)
        img = cv2.resize(img, (THUMB_W, int(img.shape[0] * THUMB_W / img.shape[1])), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (THUMB_W, 270), interpolation=cv2.INTER_AREA)
        band = np.full((44, THUMB_W, 3), 255, np.uint8)
        occ = " occluded" if getattr(r, "occluded", False) is True else ""
        cv2.putText(band, f"#{r.rank}  loc {r.location} {r.lane}  seg_end {int(r.seg_end)} m{occ}", (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(band, f"measured {r.measured:.1f}  predicted {r.predicted:.1f}  error {r.error:+.1f} m/km  "
                          f"({int(r.n_readings) if pd.notna(r.n_readings) else '-'} readings)",
                    (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (60, 60, 200) if r.error > 0 else (200, 90, 40), 1,
                    cv2.LINE_AA)
        tiles.append(np.vstack([band, img]))
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    pad = lambda a: cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    rows = [np.hstack([pad(x) for x in tiles[i:i + cols]]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    out = os.path.join(EA_DIR, "largest_errors_contact_sheet.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    os.makedirs(EA_DIR, exist_ok=True)
    df, model = load()
    line = "-" * 100
    e = df.error.to_numpy()
    print(line)
    print(f"STAGE 8e - error analysis of {model} at {RES} m ({SPLIT} split, out-of-fold)")
    print(line)
    print(f"{len(df):,} segments: RMSE {np.sqrt(np.mean(e ** 2)):.3f}, MAE {np.mean(np.abs(e)):.3f}, "
          f"mean signed error {e.mean():+.3f} m/km; Mean only RMSE {np.sqrt(np.mean((df.mean_only - df.measured) ** 2)):.3f}")
    print("IRI bands used (confirm with the supervisor): " +
          ", ".join(f"{n} {lo:g}-{hi:g}" if np.isfinite(hi) else f"{n} > {lo:g}" for n, lo, hi in BANDS))

    g, df = by_group(df)
    g.round(4).to_csv(os.path.join(EA_DIR, "error_by_group.csv"), index=False)
    for k, s in g.groupby("grouping", sort=False):
        print(f"\nby {k}:")
        for r in s.itertuples():
            print(f"   {r.group:22s} n={r.n:6,} ({r.share_pct:4.1f}%)  mean IRI {r.mean_measured_iri:5.2f}  "
                  f"RMSE {r.rmse:5.2f}  MAE {r.mae:5.2f}  signed {r.mean_signed_error:+5.2f}   "
                  f"(Mean only RMSE {r.rmse_mean_only:5.2f})")

    t = largest(df)
    t.round(3).to_csv(os.path.join(EA_DIR, "largest_errors.csv"), index=False)
    print(f"\n{N_LARGEST} largest errors:")
    for r in t.itertuples():
        occ = " occluded" if getattr(r, "occluded", False) is True else ""
        print(f"   {r.rank:2d}. loc {r.location} {r.lane:3s} seg_end {int(r.seg_end):6d}  measured {r.measured:6.2f}  "
              f"predicted {r.predicted:5.2f}  error {r.error:+6.2f}  readings {r.n_readings}{occ}")
    outs = [plot_groups(g, model), plot_profiles(df, model), contact_sheet(t)]
    print("\n" + line)
    print(f"Saved in {EA_DIR}/: error_by_group.csv, largest_errors.csv, " + ", ".join(os.path.basename(o) for o in outs))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
