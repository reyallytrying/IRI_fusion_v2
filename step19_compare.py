"""
step19_compare.py  -  Stage 8a: final comparison and "does fusion really help?"
================================================================================
1. FINAL TABLE  for each resolution x split, the best tuned model of every input
                 (Vibration, Image, Fused concat, Fused PCA, Fused attention), chosen by mean
                 outer-fold RMSE, with RMSE / MAE / R2 / r as mean +- SD, next to Mean only.
                 Candidates: steps 16-18 (tuned RF, XGBoost, SVR, MLP, 1D-CNN, CNN-LSTM),
                 Ridge from step 11 (it tunes its own penalty), attention from step 15.
2. FUSION TEST  best fused input vs best single-modality input (Vibration or Image):
   (a) fold by fold: paired RMSE difference (fused - single) on the SAME outer folds,
       and in how many folds fusion wins
   (b) block bootstrap: the out-of-fold predictions of both models are resampled by
       section_id block 2,000 times -> 95 % confidence interval of the RMSE difference.
       The same is done for best model vs Mean only.
   Steps 16-18 saved fold scores, not predictions, so the out-of-fold predictions of the
   compared models are regenerated here by refitting each fold's saved best settings
   (no new search; the refit fold RMSEs are checked against the logged ones).

Input : output/fused_<res>m.parquet, output/models/folds_<res>m.csv, results_*.csv (steps 11, 15),
        tuned_results_*.csv + tuned_best_params.csv (steps 16-18), attention_oof_<res>m.csv (step 15),
        output/class3_aligned.parquet (only if a sequence model is compared)
Output: output/final/final_comparison.csv     best model per input + Mean only, per resolution x split
        output/final/fusion_test.csv          (a) and (b) per resolution x split
        output/final/oof_<res>m.csv           out-of-fold predictions used for the bootstrap
        output/final/fusion_rmse_difference.png

Run:   python step19_compare.py
Needs: numpy, pandas, pyarrow, scikit-learn, torch, matplotlib (+ xgboost if it was used)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                    # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
FINAL_DIR = os.path.join(OUT_DIR, "final")
RESOLUTIONS = [10, 100]
INPUTS = ["Vibration", "Image", "Fused (concat)", "Fused (PCA)", "Fused (attention)"]
SINGLE = ["Vibration", "Image"]
FUSED = ["Fused (concat)", "Fused (PCA)", "Fused (attention)"]
N_BOOT, BOOT_SEED = 2000, 42
METRICS = ["rmse", "mae", "r2", "pearson_r"]
KEY = ["location", "lane", "seg_end"]


# ----------------------------------------------------------------------------
# 1. Collect every fold score
# ----------------------------------------------------------------------------
def all_fold_scores():
    parts = []
    p11 = os.path.join(MODEL_DIR, "results_folds.csv")
    if not os.path.exists(p11):
        raise FileNotFoundError(f"{p11} not found - run step 11 (and 15) first")
    r = pd.read_csv(p11)
    keep = r.input.isin(["Mean only", "Fused (attention)"]) | (r.model == "Ridge")
    r = r[keep].copy()
    r["source"] = np.where(r.input == "Fused (attention)", "step 15",
                           np.where(r.input == "Mean only", "step 11", "step 11 (RidgeCV)"))
    parts.append(r)
    p16 = os.path.join(MODEL_DIR, "tuned_results_folds.csv")
    if os.path.exists(p16):
        t = pd.read_csv(p16)
        t["source"] = t.model.map(lambda m: "step 17" if m == "MLP" else
                                  "step 18" if m in ("1D-CNN", "CNN-LSTM") else "step 16")
        parts.append(t)
    else:
        print("[warn] tuned_results_folds.csv not found - only Ridge, attention and Mean only are compared")
    f = pd.concat(parts, ignore_index=True)
    return f[["resolution_m", "split", "input", "model", "fold", "source"] + METRICS]


def best_per_input(folds):
    g = folds.groupby(["resolution_m", "split", "input", "model", "source"], sort=False)
    s = g[METRICS].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_folds"] = g.size()
    s = s.reset_index()
    best = (s[s.input.isin(INPUTS)].sort_values("rmse_mean")
            .groupby(["resolution_m", "split", "input"], sort=False).head(1))
    mean_only = s[s.input == "Mean only"]
    out = pd.concat([best, mean_only], ignore_index=True)
    order = {k: i for i, k in enumerate(["Mean only"] + INPUTS)}
    out["_o"] = out.input.map(order)
    return out.sort_values(["resolution_m", "split", "_o"]).drop(columns="_o").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Out-of-fold predictions of a chosen model (refit from saved best settings)
# ----------------------------------------------------------------------------
_cache = {}


def data(res):
    if res not in _cache:
        raw = pd.read_parquet(os.path.join(OUT_DIR, f"fused_{res}m.parquet"))
        groups = setup.feature_groups(raw)
        df = setup.model_rows(raw)
        from step15_run_attention import load_folds
        _cache[res] = (df, groups, load_folds(df, res))
    return _cache[res]


def params_for(res, split, inp, model):
    p = pd.read_csv(os.path.join(MODEL_DIR, "tuned_best_params.csv"))
    p = p[(p.resolution_m == res) & (p.split == split) & (p.input == inp) & (p.model == model)]
    return {int(r.fold): json.loads(r.best_params) for r in p.itertuples()}


def oof_predictions(res, split, inp, model):
    df, groups, folds = data(res)
    y = df[setup.TARGET].to_numpy(float)
    splits = folds[split]
    pred = np.full(len(df), np.nan)

    if inp == "Mean only":
        for tr, te in splits:
            pred[te] = y[tr].mean()
        return pred

    if inp == "Fused (attention)":
        a = pd.read_csv(os.path.join(MODEL_DIR, f"attention_oof_{res}m.csv"))
        m = df[KEY].merge(a[KEY + [f"pred_{split}"]], on=KEY, how="left")
        return m[f"pred_{split}"].to_numpy(float)

    if model == "Ridge":
        X, _ = setup.input_matrix(df, inp, groups)
        for tr, te in splits:
            est = setup.make_estimator(inp, "Ridge", groups).fit(X[tr], y[tr])
            pred[te] = est.predict(X[te])
        return pred

    params = params_for(res, split, inp, model)
    if model in ("Random Forest", "XGBoost", "SVR"):
        X, _ = setup.input_matrix(df, inp, groups)
        models_def = setup.make_models()
        for f, (tr, te) in enumerate(splits, 1):
            est = setup.make_estimator(inp, model, groups, models_def)
            est.set_params(**{f"model__{k}": v for k, v in params[f].items()})
            pred[te] = est.fit(X[tr], y[tr]).predict(X[te])
        return pred

    if model == "MLP":
        import step17_mlp as m17
        X, sizes = setup.input_matrix(df, inp, groups)
        sections = df.section_id.to_numpy()
        for f, (tr, te) in enumerate(splits, 1):
            cfg = {k: v for k, v in params[f].items() if k != "best_epochs"}
            xs, ys, fi, vi, mu, sd = m17.fold_data(X, y, sections, tr, te, res, f, sizes)
            preds = [m17.predict(m17.train(cfg, s, xs[fi], ys[fi], xs[vi], ys[vi])[0], xs[te]) * sd + mu
                     for s in m17.SEEDS]
            pred[te] = np.mean(preds, axis=0)
        return pred

    if model in ("1D-CNN", "CNN-LSTM"):
        import step18_sequence_models as m18
        _, X_seq, has, _, X_img, _ = m18.prepare(res)
        sections = df.section_id.to_numpy()
        for f, (tr, te) in enumerate(splits, 1):
            cfg = {k: v for k, v in params[f].items() if k != "best_epochs"}
            s, i, yt, fi, vi, mu, sd = m18.fold_tensors(X_seq, has, X_img, y, sections, tr, res, f)
            img = None if inp == "Vibration" else i
            sub = lambda idx: None if img is None else img[idx]
            preds = [m18.predict(m18.train(model, cfg, sd_, s[fi], sub(fi), yt[fi], s[vi], sub(vi), yt[vi])[0],
                                 s[te], sub(te)) * sd + mu for sd_ in m18.SEEDS]
            pred[te] = np.mean(preds, axis=0)
        return pred
    raise ValueError(model)


def fold_rmse(y, p, splits):
    return np.array([np.sqrt(np.mean((y[te] - p[te]) ** 2)) for _, te in splits])


# ----------------------------------------------------------------------------
# 3. Block bootstrap
# ----------------------------------------------------------------------------
def block_bootstrap(y, p_a, p_b, blocks, n=N_BOOT, seed=BOOT_SEED):
    """RMSE(a) - RMSE(b) on n resamples of whole section_id blocks; returns (point, lo, hi, share < 0)."""
    ok = ~np.isnan(p_a) & ~np.isnan(p_b)
    y, p_a, p_b, blocks = y[ok], p_a[ok], p_b[ok], blocks[ok]
    codes, uniq = pd.factorize(blocks)
    idx_by_block = [np.where(codes == k)[0] for k in range(len(uniq))]
    ea, eb = (y - p_a) ** 2, (y - p_b) ** 2
    sa = np.array([ea[i].sum() for i in idx_by_block])
    sb = np.array([eb[i].sum() for i in idx_by_block])
    cnt = np.array([len(i) for i in idx_by_block])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n, len(uniq)))        # blocks drawn with replacement
    diff = np.sqrt(sa[draws].sum(1) / cnt[draws].sum(1)) - np.sqrt(sb[draws].sum(1) / cnt[draws].sum(1))
    point = np.sqrt(ea.mean()) - np.sqrt(eb.mean())
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return point, lo, hi, float((diff < 0).mean())


# ----------------------------------------------------------------------------
# 4. Chart
# ----------------------------------------------------------------------------
def chart(test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    BLUE, GREY = "#257de0", "#8a8a8a"
    labels = [f"{r.resolution_m} m, {r.split}" for r in test.itertuples()]
    fig, axs = plt.subplots(1, 2, figsize=(12, 1.6 + 0.9 * len(test)), facecolor=SURF, sharey=True)
    panels = [("fusion", "RMSE(best fused) - RMSE(best single), m/km", BLUE,
               lambda r: f"{r.fused_input} ({r.fused_model}) vs {r.single_input} ({r.single_model}); "
                         f"fusion wins {r.fusion_wins}/{r.n_folds} folds"),
              ("vs_mean", "RMSE(best model) - RMSE(Mean only), m/km", GREY,
               lambda r: f"best: {r.best_input} ({r.best_model})")]
    for ax, (key, xlabel, col, note) in zip(axs, panels):
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.axvline(0, color=INK, lw=1)
        for i, r in enumerate(test.itertuples()):
            pt, lo, hi = getattr(r, f"{key}_boot_diff"), getattr(r, f"{key}_ci_low"), getattr(r, f"{key}_ci_high")
            ax.errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, ms=8, mec=SURF, mew=1.2,
                        elinewidth=2, capsize=4)
            ax.text(0.01, i + 0.36, note(r), transform=ax.get_yaxis_transform(), fontsize=7.5, color=INK2,
                    va="center", bbox=dict(fc=SURF, ec="none", pad=1))
        ax.set_xlabel(xlabel + "\n← negative = left model is better", color=INK2, fontsize=9)
        lim = max(abs(test[f"{key}_ci_low"]).max(), abs(test[f"{key}_ci_high"]).max()) * 1.15
        ax.set_xlim(-lim, lim)
    axs[0].set_yticks(range(len(test)), labels)
    axs[0].tick_params(axis="y", colors=INK, labelsize=10, length=0)
    axs[0].set_ylim(len(test) - 0.4, -0.5)
    axs[0].set_title("Does fusion help? Best fused vs best single input", loc="left", color=INK, fontsize=10.5)
    axs[1].set_title("Does the best model beat Mean only?", loc="left", color=INK, fontsize=10.5)
    fig.suptitle(f"RMSE differences: point = out-of-fold difference, bar = 95% CI from {N_BOOT:,} "
                 f"section_id block-bootstrap resamples", x=0.01, ha="left", color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(FINAL_DIR, "fusion_rmse_difference.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    os.makedirs(FINAL_DIR, exist_ok=True)
    t0 = time.time()
    folds = all_fold_scores()
    table = best_per_input(folds)
    table.round(4).to_csv(os.path.join(FINAL_DIR, "final_comparison.csv"), index=False)

    line = "-" * 104
    print(line)
    print("STAGE 8a - final comparison: best tuned model per input, mean (SD) over outer folds")
    print(line)
    for (res, split), s in table.groupby(["resolution_m", "split"], sort=False):
        print(f"\n{res} m, split = {split}")
        show = pd.DataFrame({"input": s.input, "best model": s.model, "from": s.source,
                             "RMSE": [f"{a:.3f} ({b:.3f})" for a, b in zip(s.rmse_mean, s.rmse_std)],
                             "MAE": [f"{a:.3f} ({b:.3f})" for a, b in zip(s.mae_mean, s.mae_std)],
                             "R2": [f"{a:+.3f} ({b:.3f})" for a, b in zip(s.r2_mean, s.r2_std)],
                             "r": [("-" if pd.isna(a) else f"{a:.3f}") for a in s.pearson_r_mean]})
        print(show.to_string(index=False))

    print("\n" + line)
    print("FUSION TEST: best fused vs best single-modality input (same outer folds)")
    print(line)
    tests, oof_store = [], {}
    for (res, split), s in table.groupby(["resolution_m", "split"], sort=False):
        df, _, fl = data(res)
        if split not in fl:
            continue
        y, blocks, splits = df[setup.TARGET].to_numpy(float), df.section_id.to_numpy(), fl[split]
        cand = s[s.input != "Mean only"]
        fu = cand[cand.input.isin(FUSED)].sort_values("rmse_mean").iloc[0]
        si = cand[cand.input.isin(SINGLE)].sort_values("rmse_mean").iloc[0]
        be = cand.sort_values("rmse_mean").iloc[0]

        # (a) paired fold differences from the logged fold scores
        fa = folds[(folds.resolution_m == res) & (folds.split == split)]
        rf = fa[(fa.input == fu.input) & (fa.model == fu.model)].set_index("fold").rmse
        rs = fa[(fa.input == si.input) & (fa.model == si.model)].set_index("fold").rmse
        d = (rf - rs).dropna()

        # (b) out-of-fold predictions (refit where needed) and block bootstrap
        preds = {}
        for name, r in (("fused", fu), ("single", si), ("best", be)):
            k = (res, split, r.input, r.model)
            if k not in oof_store:
                t1 = time.time()
                print(f"  regenerating out-of-fold predictions: {res} m {split} {r.input} / {r.model} ...", end="", flush=True)
                oof_store[k] = oof_predictions(res, split, r.input, r.model)
                chk = fold_rmse(y, oof_store[k], splits)
                logged = fa[(fa.input == r.input) & (fa.model == r.model)].sort_values("fold").rmse.to_numpy()
                dev = np.nanmax(np.abs(chk - logged)) if len(logged) == len(chk) else np.nan
                print(f" done ({time.time() - t1:.0f} s; max |refit - logged| fold RMSE = {dev:.3f})")
                if not np.isnan(dev) and dev > 0.05:
                    print(f"    [warn] refit differs from the logged run by up to {dev:.3f} m/km (GPU/MPS or a changed "
                          f"setting); part (b) uses the refit predictions, part (a) the logged scores")
            preds[name] = oof_store[k]
        mk = (res, split, "Mean only", "-")
        if mk not in oof_store:
            oof_store[mk] = oof_predictions(res, split, "Mean only", "-")
        p_mean = oof_store[mk]

        f_pt, f_lo, f_hi, f_share = block_bootstrap(y, preds["fused"], preds["single"], blocks)
        m_pt, m_lo, m_hi, m_share = block_bootstrap(y, preds["best"], p_mean, blocks)
        rm = lambda p: float(np.sqrt(np.nanmean((y - p) ** 2)))
        tests.append({
            "resolution_m": res, "split": split,
            "fused_input": fu.input, "fused_model": fu.model, "fused_rmse_mean": fu.rmse_mean,
            "single_input": si.input, "single_model": si.model, "single_rmse_mean": si.rmse_mean,
            "mean_only_rmse_mean": float(s[s.input == "Mean only"].rmse_mean.iloc[0]) if (s.input == "Mean only").any() else np.nan,
            "n_folds": len(d), "fusion_wins": int((d < 0).sum()),
            "fold_diff_mean": d.mean(), "fold_diff_sd": d.std(), "fold_diffs": " ".join(f"{v:+.3f}" for v in d),
            "oof_rmse_fused": rm(preds["fused"]), "oof_rmse_single": rm(preds["single"]),
            "oof_rmse_mean_only": rm(p_mean),
            "fusion_boot_diff": f_pt, "fusion_ci_low": f_lo, "fusion_ci_high": f_hi, "fusion_boot_share_better": f_share,
            "best_input": be.input, "best_model": be.model,
            "vs_mean_boot_diff": m_pt, "vs_mean_ci_low": m_lo, "vs_mean_ci_high": m_hi,
        })
        o = df[KEY + ["section_id", setup.TARGET]].copy()
        o[f"{split}_fused"], o[f"{split}_single"], o[f"{split}_mean_only"] = preds["fused"], preds["single"], p_mean
        path = os.path.join(FINAL_DIR, f"oof_{res}m.csv")
        if os.path.exists(path):
            prev = pd.read_csv(path)
            o = prev.drop(columns=[c for c in prev.columns if c.startswith(split + "_")]).merge(
                o[KEY + [c for c in o.columns if c.startswith(split + "_")]], on=KEY, how="left")
        o.to_csv(path, index=False)

    test = pd.DataFrame(tests)
    test.round(4).to_csv(os.path.join(FINAL_DIR, "fusion_test.csv"), index=False)

    for r in test.itertuples():
        verdict = ("fusion better (CI below 0)" if r.fusion_ci_high < 0 else
                   "fusion worse (CI above 0)" if r.fusion_ci_low > 0 else "no clear difference (CI includes 0)")
        verdict_m = ("beats Mean only" if r.vs_mean_ci_high < 0 else
                     "worse than Mean only" if r.vs_mean_ci_low > 0 else "not distinguishable from Mean only")
        print(f"\n{r.resolution_m} m, {r.split}:  {r.fused_input} / {r.fused_model}  vs  {r.single_input} / {r.single_model}")
        print(f"   fold means      : fused {r.fused_rmse_mean:.3f}, single {r.single_rmse_mean:.3f}, "
              f"Mean only {r.mean_only_rmse_mean:.3f}")
        print(f"   (a) per fold    : fused - single = {r.fold_diffs}  -> mean {r.fold_diff_mean:+.3f} "
              f"(SD {r.fold_diff_sd:.3f}); fusion wins {r.fusion_wins}/{r.n_folds} folds")
        print(f"   (b) bootstrap   : out-of-fold RMSE fused {r.oof_rmse_fused:.3f}, single {r.oof_rmse_single:.3f}, "
              f"Mean only {r.oof_rmse_mean_only:.3f}")
        print(f"                     fused - single = {r.fusion_boot_diff:+.3f}, 95% CI [{r.fusion_ci_low:+.3f}, "
              f"{r.fusion_ci_high:+.3f}]  -> {verdict}")
        print(f"                     best ({r.best_input} / {r.best_model}) - Mean only = {r.vs_mean_boot_diff:+.3f}, "
              f"95% CI [{r.vs_mean_ci_low:+.3f}, {r.vs_mean_ci_high:+.3f}]  -> {verdict_m}")
    out = chart(test)
    print("\n" + line)
    print(f"Saved {FINAL_DIR}/final_comparison.csv, fusion_test.csv, oof_*m.csv, {os.path.basename(out)}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
