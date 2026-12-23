"""
step04_daytime_summary.py  -  Stage 2b: describe the daytime Class 1 IRI labels
================================================================================
Class 1 daytime data only (no phone data). Describes the IRI labels the models
will learn from, per location and lane, at 10 m and 100 m.

Input : output/class1_10m.parquet, output/class1_100m.parquet   (step03_class1.py)
Output: output/class1_daytime_summary.csv     one row per location + lane, plus an ALL row
        output/class1_iri_histogram.png       LANE_IRI histograms at 10 m and 100 m

Run:   python step04_daytime_summary.py
Needs: numpy, pandas, pyarrow, matplotlib
"""

import os

import numpy as np
import pandas as pd

OUT_DIR = "output"
IN_10 = os.path.join(OUT_DIR, "class1_10m.parquet")
IN_100 = os.path.join(OUT_DIR, "class1_100m.parquet")
OUT_CSV = os.path.join(OUT_DIR, "class1_daytime_summary.csv")
OUT_PNG = os.path.join(OUT_DIR, "class1_iri_histogram.png")

# IRI bands in m/km: good < 4, fair 4-6, poor 6-10, bad > 10
BANDS = ["good", "fair", "poor", "bad"]
BAND_EDGES = [4.0, 6.0, 10.0]
BAND_LABELS = {"good": "good  < 4", "fair": "fair  4-6", "poor": "poor  6-10", "bad": "bad  > 10"}


def iri_band(iri):
    return pd.Series(np.select([iri < 4, iri < 6, iri <= 10], ["good", "fair", "poor"], default="bad"),
                     index=iri.index)


def stats(v, prefix):
    """IRI statistics and band shares for the VALID rows v of one group."""
    iri = v["iri"]
    out = {f"{prefix}_valid_segments": len(v)}
    if len(v) == 0:
        return out
    out.update({f"{prefix}_iri_mean": iri.mean(), f"{prefix}_iri_median": iri.median(),
                f"{prefix}_iri_min": iri.min(), f"{prefix}_iri_max": iri.max()})
    band = iri_band(iri)
    for b in BANDS:
        out[f"{prefix}_pct_{b}"] = 100 * (band == b).mean()
    return out


def surface_label(s):
    share = s.value_counts(normalize=True)
    rigid, asph = share.get("rigid", 0.0), share.get("asphalt", 0.0)
    if rigid >= 0.95:
        return "rigid"
    if asph >= 0.95:
        return "asphalt"
    if rigid + asph == 0:
        return "unknown"
    return f"mixed ({100 * rigid:.0f}% rigid)"


def summarise(c10, c100, keys):
    rows = []
    groups = c10.groupby(keys) if keys else [(("ALL", "ALL"), c10)]
    for k, g10 in groups:
        k = k if isinstance(k, tuple) else (k,)
        sel = np.ones(len(c100), bool)
        for col, val in zip(keys, k):
            sel &= (c100[col] == val).to_numpy()
        g100 = c100[sel] if keys else c100
        v10, v100 = g10[~g10.invalid], g100[~g100.invalid]
        # length: each 10 m row is one 10 m segment, valid or not
        km = g10.groupby("survey").size().sum() * 10 / 1000
        r = {"location": k[0] if keys else "ALL", "lane": k[1] if keys else "ALL",
             "direction": g10["direction"].iloc[0] if keys else "",
             "length_km": round(km, 2),
             "segments_10m": len(g10), "invalid_10m": int(g10.invalid.sum())}
        r.update(stats(v10, "10m"))
        r.update(stats(v100, "100m"))
        r["surface"] = surface_label(v10["surface"])
        r["pct_rigid_10m"] = 100 * (v10["surface"] == "rigid").mean() if len(v10) else np.nan
        r["pct_with_image_10m"] = 100 * v10["image_exists"].mean() if len(v10) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def histogram(c10, c100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    BLUE, INK, INK2, GRID, SURF = "#257de0", "#191919", "#666666", "#e7e7e7", "#ffffff"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF)
    for ax, (res, df) in zip(axes, [("10 m", c10), ("100 m", c100)]):
        iri = df.loc[~df.invalid, "iri"]
        hi = max(12.0, float(np.ceil(iri.quantile(0.995))))
        bw = 0.25 if res == "10 m" else 0.5
        bins = np.arange(0, hi + bw, bw)
        clipped = iri.clip(upper=hi - 1e-9)              # values beyond the axis fall in the last bin
        ax.hist(clipped, bins=bins, color=BLUE, edgecolor=SURF, linewidth=0.8)
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c9c9c9")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ymax = ax.get_ylim()[1] * 1.12
        ax.set_ylim(0, ymax)
        lo_edges = [0.0] + BAND_EDGES
        hi_edges = BAND_EDGES + [hi]
        band = iri_band(iri)
        for b, a, z in zip(BANDS, lo_edges, hi_edges):
            if a > 0:
                ax.axvline(a, color=INK2, lw=1, ls=(0, (3, 3)))
            ax.text((a + min(z, hi)) / 2, ymax * 0.97, f"{b}\n{100 * (band == b).mean():.0f}%",
                    ha="center", va="top", fontsize=8.5, color=INK2)
        ax.set_xlim(0, hi)
        ax.set_xlabel("LANE_IRI (m/km)", color=INK2, fontsize=9)
        ax.set_ylabel("Valid segments", color=INK2, fontsize=9)
        ax.set_title(f"{res} segments  (n = {len(iri):,}, median {iri.median():.1f} m/km)",
                     color=INK, fontsize=10.5, loc="left")
        if (iri > hi).any():
            ax.text(0.99, 0.55, f"{int((iri > hi).sum())} value{'s' if (iri > hi).sum() > 1 else ''} > {hi:.0f}\nshown in last bin",
                    transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    fig.suptitle("Daytime Class 1 LANE_IRI distribution (dashed lines = IRI band limits)",
                 color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200, facecolor=SURF)
    plt.close(fig)


def interpretation(c10):
    """Two sentences generated from the actual numbers."""
    iri = c10.loc[~c10.invalid, "iri"]
    band = iri_band(iri)
    pct = {b: 100 * (band == b).mean() for b in BANDS}
    rough = pct["poor"] + pct["bad"]
    skew = iri.skew()
    s1 = (f"At 10 m, {pct['good']:.0f}% of valid segments are good and {pct['fair']:.0f}% fair, while only "
          f"{rough:.0f}% are poor or bad (median {iri.median():.1f}, 95th percentile {iri.quantile(.95):.1f} m/km, "
          f"skewness {skew:.1f}), so {'rough segments are rare and ' if rough < 15 else ''}the labels are "
          f"{'strongly right-skewed' if skew > 1 else 'only mildly skewed'}.")
    s2 = ("This means a model can score a low average error by predicting values near the median, so results "
          "must be reported by IRI band and against the mean-only baseline, and the high-IRI tail may need "
          "stratified folds, a log-transformed target or sample weights to be learned at all."
          if rough < 15 or skew > 1 else
          "Because rough segments are reasonably represented, ordinary RMSE and MAE are meaningful, but errors "
          "should still be reported by IRI band to check that the rough tail is predicted as well as the rest.")
    return s1 + " " + s2


def main():
    for p in (IN_10, IN_100):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run step03_class1.py first")
    c10, c100 = pd.read_parquet(IN_10), pd.read_parquet(IN_100)

    per_lane = summarise(c10, c100, ["location", "lane"])
    total = summarise(c10, c100, [])
    summary = pd.concat([per_lane, total], ignore_index=True).round(2)
    summary.to_csv(OUT_CSV, index=False)
    histogram(c10, c100)

    line = "-" * 96
    print(line)
    print("STAGE 2b - Daytime Class 1 IRI summary (no phone data)")
    print(line)
    show = summary[["location", "lane", "direction", "length_km", "10m_valid_segments", "100m_valid_segments",
                    "10m_iri_mean", "10m_iri_median", "10m_iri_min", "10m_iri_max",
                    "10m_pct_good", "10m_pct_fair", "10m_pct_poor", "10m_pct_bad",
                    "surface", "pct_with_image_10m"]]
    show.columns = ["loc", "lane", "dir", "km", "n10", "n100", "mean", "median", "min", "max",
                    "%good", "%fair", "%poor", "%bad", "surface", "%image"]
    print(show.to_string(index=False))
    print(line)
    t = summary.iloc[-1]
    print(f"100 m: {int(t['100m_valid_segments'])} valid segments, IRI mean {t['100m_iri_mean']:.2f}, "
          f"median {t['100m_iri_median']:.2f}; bands good/fair/poor/bad = "
          f"{t['100m_pct_good']:.0f}/{t['100m_pct_fair']:.0f}/{t['100m_pct_poor']:.0f}/{t['100m_pct_bad']:.0f}%")
    print(line)
    print("What the distribution means for the models:")
    print(interpretation(c10))
    print(line)
    print(f"Saved {OUT_CSV}  ({len(summary)} rows: {len(per_lane)} location-lanes + ALL)")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
