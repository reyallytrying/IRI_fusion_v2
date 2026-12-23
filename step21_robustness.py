"""
step21_robustness.py  -  Stage 8c: where do the models fail? (robustness analysis)
===================================================================================
1. OCCLUSION   a pretrained torchvision detector (fasterrcnn_mobilenet_v3_large_fpn, COCO)
               runs on every linked image's ROAD CROP (same crop as step 8). A segment is
               "occluded" if car / bus / truck / motorcycle boxes (score >= 0.5) cover more
               than 20 % of the crop. 10 flagged + 10 unflagged examples are saved for checking.
               100 m segments: occluded if more than 20 % of their 10 m images are occluded.
2. STRATA      out-of-fold test segments split by number of readings (thirds), speed quality
               ratio (< 0.8 / 0.8-<1 / = 1), alignment error (thirds) and occlusion (yes/no);
               RMSE of the best vibration-only, image-only and fused models (step 19), the
               attention model and Mean only in every stratum.
3. GATE        mean attention gate per stratum (1 = relies on vibration, 0 = on the image).
4. DEGRADATION optional (--degrade, last in the de-scoping order): test images are darkened,
               reduced in contrast or given noise, re-embedded with EfficientNet-B0 and passed
               to the image-only and fused models that were trained on CLEAN images, fold by fold.

The models, settings and outer folds are those of steps 11-19; spatial-block split by default
(--both-splits adds leave-one-location-out).

Input : output/fused_<res>m.parquet (step 9), output/image_links.csv + the images (step 8),
        output/final/final_comparison.csv, fusion_test.csv, oof_<res>m.csv (step 19),
        output/models/attention_oof_<res>m.csv (step 15), tuned_best_params.csv (steps 16-17)
Output: output/final/robustness.csv
        output/final/robustness_<stratification>.png        one chart per stratification
        output/final/occlusion.csv                          detector result per image (cache)
        output/final/occlusion_examples/flagged_01..10.png, clear_01..10.png
        output/final/robustness_degradation.csv / .png      only with --degrade

Run:   python step21_robustness.py                 (first run downloads the detector weights, ~75 MB)
       python step21_robustness.py --degrade       (adds part 4)
       python step21_robustness.py --both-splits
Needs: numpy, pandas, pyarrow, opencv-python, scikit-learn, torch, torchvision, matplotlib
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import warnings

import cv2
import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                       # noqa: E402
from step08_images import CROP                                              # noqa: E402
from step19_compare import best_per_input, all_fold_scores, data, oof_predictions  # noqa: E402

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
FINAL_DIR = os.path.join(OUT_DIR, "final")
EX_DIR = os.path.join(FINAL_DIR, "occlusion_examples")
RESOLUTIONS = [10, 100]
KEY = ["location", "lane", "seg_end"]

VEHICLES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}   # COCO category ids
SCORE_MIN = 0.5
OCCLUDED_FRAC = 0.20             # box union covers > 20 % of the road crop
OCCLUDED_SHARE_100M = 0.20       # 100 m: > 20 % of its 10 m images occluded
DETECT_WIDTH = 640               # crops are resized to this width before detection
N_EXAMPLES = 10
SEED = 42

SQR_BINS = [(-np.inf, 0.8, "< 0.8"), (0.8, 1.0, "0.8 - < 1.0"), (1.0, np.inf, "= 1.0")]
DEGRADATIONS = {"darker (x0.5 brightness)": ("brightness", 0.5),
                "low contrast (x0.5)": ("contrast", 0.5),
                "noise (SD 25)": ("noise", 25.0)}
ROLES = ["vibration", "image", "fused", "attention", "mean only"]
ROLE_STYLE = {"vibration": ("#257de0", "o"), "image": ("#f47230", "s"), "fused": ("#00b894", "D"),
              "attention": ("#f2a600", "^"), "mean only": ("#8a8a8a", "o")}


# ----------------------------------------------------------------------------
# 1. Occlusion detector
# ----------------------------------------------------------------------------
def road_crop(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    l, t, r, b = CROP
    c = cv2.cvtColor(img[int(t * h):int(b * h), int(l * w):int(r * w)], cv2.COLOR_BGR2RGB)
    if c.shape[1] > DETECT_WIDTH:
        c = cv2.resize(c, (DETECT_WIDTH, int(c.shape[0] * DETECT_WIDTH / c.shape[1])), interpolation=cv2.INTER_AREA)
    return c


def load_detector():
    import torch
    import torchvision
    torch.set_num_threads(4)
    try:
        w = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        net = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w)
    except Exception as ex:
        raise RuntimeError("Could not load the detector weights - the first run needs internet "
                           f"(~75 MB into ~/.cache/torch). Original error: {ex}") from ex
    return net.eval()


def detect(net, crop):
    """Returns vehicle boxes [(x1, y1, x2, y2, label, score)] on an RGB uint8 crop."""
    import torch
    x = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        out = net([x])[0]
    boxes = []
    for b, lab, s in zip(out["boxes"].numpy(), out["labels"].numpy(), out["scores"].numpy()):
        if s >= SCORE_MIN and int(lab) in VEHICLES:
            boxes.append((*b.tolist(), VEHICLES[int(lab)], float(s)))
    return boxes


def coverage(crop, boxes):
    """Share of the crop covered by the UNION of the boxes (overlaps counted once)."""
    m = np.zeros(crop.shape[:2], bool)
    for x1, y1, x2, y2, *_ in boxes:
        m[max(0, int(y1)):int(np.ceil(y2)), max(0, int(x1)):int(np.ceil(x2))] = True
    return float(m.mean())


def run_occlusion(paths):
    cache_path = os.path.join(FINAL_DIR, "occlusion.csv")
    cache = pd.read_csv(cache_path) if os.path.exists(cache_path) else pd.DataFrame(columns=["image_path"])
    todo = [p for p in paths if p not in set(cache.image_path)]
    print(f"[occlusion] {len(paths):,} linked images, {len(paths) - len(todo):,} cached, {len(todo):,} to run")
    rows = []
    if todo:
        net = load_detector()
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            c = road_crop(p)
            if c is None:
                rows.append({"image_path": p, "readable": False})
                continue
            boxes = detect(net, c)
            cov = coverage(c, boxes)
            rows.append({"image_path": p, "readable": True, "n_vehicles": len(boxes), "coverage": round(cov, 4),
                         "occluded": cov > OCCLUDED_FRAC,
                         "boxes": json.dumps([[round(v, 1) if isinstance(v, float) else v for v in b] for b in boxes])})
            if i % 250 == 0:
                rate = i / (time.time() - t0)
                print(f"   {i:,}/{len(todo):,} images  ({rate:.1f}/s, ~{(len(todo) - i) / rate / 60:.0f} min left)")
                pd.concat([cache, pd.DataFrame(rows)], ignore_index=True).to_csv(cache_path, index=False)
    occ = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
    occ.to_csv(cache_path, index=False)
    return occ


def save_examples(occ):
    os.makedirs(EX_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ok = occ[occ.readable == True]                                          # noqa: E712
    saved = 0
    for name, sel in (("flagged", ok[ok.occluded == True]), ("clear", ok[ok.occluded == False])):   # noqa: E712
        pick = sel.iloc[rng.permutation(len(sel))[:N_EXAMPLES]] if len(sel) else sel
        for i, r in enumerate(pick.itertuples(), 1):
            c = road_crop(r.image_path)
            if c is None:
                continue
            img = cv2.cvtColor(c, cv2.COLOR_RGB2BGR)
            for x1, y1, x2, y2, lab, s in json.loads(r.boxes):
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (60, 60, 255), 2)
                cv2.putText(img, f"{lab} {s:.2f}", (int(x1) + 3, max(14, int(y1) + 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 255), 1, cv2.LINE_AA)
            band = np.full((26, img.shape[1], 3), 255, np.uint8)
            cv2.putText(band, f"{name.upper()}  vehicle cover {100 * r.coverage:.0f}%  "
                              f"(threshold {100 * OCCLUDED_FRAC:.0f}%)  {os.path.basename(r.image_path)}",
                        (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(EX_DIR, f"{name}_{i:02d}.png"), np.vstack([band, img]))
            saved += 1
    return saved


def occlusion_per_segment(occ):
    links = pd.read_csv(os.path.join(OUT_DIR, "image_links.csv"))
    links = links[links.status == "linked"][KEY + ["image_path"]]
    links["seg_end"] = links.seg_end.round().astype(int)
    m = links.merge(occ[["image_path", "occluded", "coverage"]], on="image_path", how="left")
    m["occluded"] = m.occluded.astype("boolean")
    s10 = m.groupby(KEY).agg(occluded=("occluded", "max"), coverage=("coverage", "max")).reset_index()
    m["seg_end"] = (np.ceil(m.seg_end / 100) * 100).astype(int)
    s100 = m.groupby(KEY).agg(occ_share=("occluded", "mean"), coverage=("coverage", "max")).reset_index()
    s100["occluded"] = s100.occ_share > OCCLUDED_SHARE_100M
    return {10: s10, 100: s100}


# ----------------------------------------------------------------------------
# 2. Out-of-fold predictions of the compared models
# ----------------------------------------------------------------------------
def chosen_models(table, res, split):
    s = table[(table.resolution_m == res) & (table.split == split)]
    pick = {}
    for role, inputs in (("vibration", ["Vibration"]), ("image", ["Image"]),
                         ("fused", ["Fused (concat)", "Fused (PCA)", "Fused (attention)"])):
        c = s[s.input.isin(inputs)].sort_values("rmse_mean")
        if len(c):
            pick[role] = (c.input.iloc[0], c.model.iloc[0])
    return pick


def get_oof(res, split, inp, model, df):
    """Cached out-of-fold predictions (refit with step 19's code where they were not saved)."""
    path = os.path.join(FINAL_DIR, f"oof_robust_{res}m.csv")
    col = f"{split}|{inp}|{model}"
    cache = pd.read_csv(path) if os.path.exists(path) else df[KEY].copy()
    if col in cache.columns:
        return df[KEY].merge(cache[KEY + [col]], on=KEY, how="left")[col].to_numpy(float)
    t0 = time.time()
    print(f"   out-of-fold predictions: {res} m {split} {inp} / {model} ...", end="", flush=True)
    p = oof_predictions(res, split, inp, model)
    print(f" {time.time() - t0:.0f} s")
    add = df[KEY].copy()
    add[col] = p
    cache = cache.drop(columns=[col], errors="ignore").merge(add, on=KEY, how="outer")
    cache.to_csv(path, index=False)
    return p


# ----------------------------------------------------------------------------
# Strata
# ----------------------------------------------------------------------------
def thirds(x, unit, fmt):
    q = np.nanquantile(x, [1 / 3, 2 / 3])
    lab = np.where(x <= q[0], f"low (<= {q[0]:{fmt}} {unit})",
                   np.where(x <= q[1], f"middle ({q[0]:{fmt}}-{q[1]:{fmt}} {unit})", f"high (> {q[1]:{fmt}} {unit})"))
    order = [f"low (<= {q[0]:{fmt}} {unit})", f"middle ({q[0]:{fmt}}-{q[1]:{fmt}} {unit})", f"high (> {q[1]:{fmt}} {unit})"]
    return pd.Series(np.where(np.isnan(x), None, lab)), order


def make_strata(df, occ_seg):
    out = {}
    nr_col = "n_readings" if "n_readings" in df.columns else "n_samples"
    out["readings"] = thirds(df[nr_col].to_numpy(float), "readings", ".0f")
    sqr = df.speed_quality_ratio.to_numpy(float)
    lab = np.select([sqr < 0.8, sqr < 1.0], [SQR_BINS[0][2], SQR_BINS[1][2]], default=SQR_BINS[2][2])
    out["speed quality ratio"] = (pd.Series(lab), [b[2] for b in SQR_BINS])
    out["alignment error"] = thirds(df.alignment_error_m.to_numpy(float), "m", ".1f")
    o = df[KEY].merge(occ_seg[KEY + ["occluded"]], on=KEY, how="left").occluded
    out["occlusion"] = (pd.Series(np.where(o.isna(), None, np.where(o.fillna(False).astype(bool),
                                                                     "occluded", "clear"))), ["clear", "occluded"])
    return out


def rmse(y, p):
    ok = ~np.isnan(p)
    return float(np.sqrt(np.mean((y[ok] - p[ok]) ** 2))) if ok.any() else np.nan


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def charts(rob):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    outs = []
    for strat, s in rob.groupby("stratification", sort=False):
        panels = list(s.groupby(["resolution_m", "split"], sort=False))
        fig, axs = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 2.2 + 0.7 * s.stratum.nunique() / len(panels)),
                                facecolor=SURF, squeeze=False)
        for ax, ((res, split), p) in zip(axs[0], panels):
            strata = list(dict.fromkeys(p.stratum))
            roles = [r for r in ROLES if r in set(p.role)]
            off = np.linspace(-0.27, 0.27, len(roles))
            ax.set_facecolor(SURF)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for k, role in enumerate(roles):
                q = p[p.role == role].set_index("stratum").reindex(strata)
                col, mk = ROLE_STYLE[role]
                ax.plot(q.rmse, np.arange(len(strata)) + off[k], mk, color=col, ms=8, mec=SURF, mew=1.1,
                        ls="none")
            for i, st in enumerate(strata):
                q = p[p.stratum == st].iloc[0]
                g = p[(p.stratum == st) & (p.role == "attention")].gate_mean
                gate = f", gate {g.iloc[0]:.2f}" if len(g) and pd.notna(g.iloc[0]) else ""
                ax.text(1.0, i, f"n={int(q.n):,}, IRI {q.mean_iri:.1f}{gate}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=7.5, color=INK2, bbox=dict(fc=SURF, ec="none", pad=1))
            ax.set_yticks(range(len(strata)), strata)
            ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
            ax.tick_params(axis="x", colors=INK2, labelsize=9)
            ax.invert_yaxis()
            x0, x1 = np.nanmin(p.rmse), np.nanmax(p.rmse)
            ax.set_xlim(x0 - 0.05 * (x1 - x0 + 0.1), x1 + 0.55 * (x1 - x0 + 0.1))
            ax.set_xlabel("RMSE, m/km (out-of-fold; lower is better)", color=INK2, fontsize=9)
            names = {r: p[p.role == r].model_name.iloc[0] for r in roles if r not in ("mean only", "attention")}
            sub = "; ".join(f"{r}: {n.split(' / ')[-1] if r != 'fused' else n}" for r, n in names.items())
            ax.set_title(f"{res} m, {split}\n{sub}", loc="left", color=INK, fontsize=9.5)
        handles = [Line2D([], [], ls="", marker=ROLE_STYLE[r][1], color=ROLE_STYLE[r][0], ms=8, label=r)
                   for r in ROLES if r in set(s.role)]
        fig.legend(handles=handles, frameon=False, fontsize=9, ncol=len(handles), loc="upper left",
                   bbox_to_anchor=(0.01, 0.95), labelcolor=INK)
        fig.suptitle(f"RMSE by {strat}  (n = test segments, IRI = their mean measured IRI, gate: 1 = vibration, 0 = image)",
                     x=0.01, ha="left", color=INK, fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        out = os.path.join(FINAL_DIR, f"robustness_{strat.replace(' ', '_')}.png")
        fig.savefig(out, dpi=200, facecolor=SURF)
        plt.close(fig)
        outs.append(out)
    return outs


# ----------------------------------------------------------------------------
# 4. Degradation (optional)
# ----------------------------------------------------------------------------
def degrade(crop, kind, amount, rng):
    if kind == "brightness":
        return cv2.convertScaleAbs(crop, alpha=amount, beta=0)
    if kind == "contrast":
        mean = crop.reshape(-1, 3).mean(0)
        return np.clip((crop.astype(np.float32) - mean) * amount + mean, 0, 255).astype(np.uint8)
    if kind == "noise":
        return np.clip(crop.astype(np.float32) + rng.normal(0, amount, crop.shape), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def degraded_embeddings(paths):
    """{degradation: DataFrame(image_path, img_0..)} with a cache per degradation."""
    import torch
    from step08_images import load_model, read_crop, to_tensor
    out, net = {}, None
    for name, (kind, amount) in DEGRADATIONS.items():
        cache = os.path.join(FINAL_DIR, f"img_embeddings_{kind}.parquet")
        if os.path.exists(cache):
            out[name] = pd.read_parquet(cache)
            continue
        net = net or load_model()
        rng = np.random.default_rng(SEED)
        keys, embs, batch, bk = [], [], [], []
        t0 = time.time()
        for i, p in enumerate(paths, 1):
            _, c = read_crop(p)
            if c is None:
                continue
            batch.append(to_tensor(degrade(c, kind, amount, rng)))
            bk.append(p)
            if len(batch) == 32 or i == len(paths):
                with torch.no_grad():
                    embs.append(net(torch.from_numpy(np.stack(batch))).numpy())
                keys += bk
                batch, bk = [], []
            if i % 500 == 0:
                print(f"   [{name}] {i:,}/{len(paths):,} images ({time.time() - t0:.0f} s)")
        if batch:
            with torch.no_grad():
                embs.append(net(torch.from_numpy(np.stack(batch))).numpy())
            keys += bk
        E = np.vstack(embs).astype(np.float32)
        d = pd.DataFrame(E, columns=[f"img_{i}" for i in range(E.shape[1])])
        d.insert(0, "image_path", keys)
        d.to_parquet(cache, index=False)
        out[name] = d
    return out


def embedding_cols(groups, emb):
    """The embedding columns img_0 ... img_1279. At 100 m step 9 also stores img_subsegments
    (how many 10 m images were averaged); it starts with "img_" but is not an embedding value,
    so it is kept unchanged."""
    return [c for c in groups["image"] if c in emb.columns and c != "image_path"]


def image_matrix(df, groups, emb, res):
    """Embedding columns for the rows of df from a (degraded) embedding table, as in step 9."""
    cols = embedding_cols(groups, emb)
    links = pd.read_csv(os.path.join(OUT_DIR, "image_links.csv"))
    links = links[links.status == "linked"][KEY + ["image_path"]]
    links["seg_end"] = links.seg_end.round().astype(int)
    t = links.merge(emb, on="image_path", how="inner")
    if res == 100:
        t["seg_end"] = (np.ceil(t.seg_end / 100) * 100).astype(int)
    t = t.groupby(KEY)[cols].mean().reset_index()
    m = df[KEY].merge(t, on=KEY, how="left")
    return m[cols].to_numpy(float)


def run_degradation(table, splits_run):
    out_csv = os.path.join(FINAL_DIR, "robustness_degradation.csv")
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    rows = done.to_dict("records")
    links = pd.read_csv(os.path.join(OUT_DIR, "image_links.csv"))
    paths = list(dict.fromkeys(links.loc[links.status == "linked", "image_path"]))
    print(f"\n[degradation] embedding {len(paths):,} images x {len(DEGRADATIONS)} degradations (cached afterwards)")
    embs = degraded_embeddings(paths)
    models_def = setup.make_models()
    for res in RESOLUTIONS:
        df, groups, folds = data(res)
        y = df[setup.TARGET].to_numpy(float)
        for split in splits_run:
            if split not in folds:
                continue
            pick = chosen_models(table, res, split)
            for role in ("image", "fused"):
                if role not in pick:
                    continue
                inp, model = pick[role]
                if len(done) and ((done.resolution_m == res) & (done.split == split) & (done.role == role)
                                  & (done.input == inp) & (done.model == model)).sum() == len(DEGRADATIONS) + 1:
                    print(f"   {res} m {split} {role:6s} {inp} / {model}: already done (reused)")
                    continue
                if inp == "Fused (attention)" or model not in ("Ridge", "Random Forest", "XGBoost", "SVR", "MLP"):
                    print(f"   {res} m {split} {role}: {inp} / {model} skipped (degradation supports feature-based models)")
                    continue
                X, sizes = setup.input_matrix(df, inp, groups)
                names, _ = setup.INPUTS[inp]
                start = sum(len(groups[g]) for g in names[:names.index("image")])
                variants = {"clean": X}
                for dn, e in embs.items():
                    Xv = X.copy()
                    idx = [start + groups["image"].index(c) for c in embedding_cols(groups, e)]
                    Xv[:, idx] = image_matrix(df, groups, e, res)
                    variants[dn] = Xv
                params = None
                if model != "Ridge":
                    pp = pd.read_csv(os.path.join(MODEL_DIR, "tuned_best_params.csv"))
                    pp = pp[(pp.resolution_m == res) & (pp.split == split) & (pp.input == inp) & (pp.model == model)]
                    params = {int(r.fold): json.loads(r.best_params) for r in pp.itertuples()}
                preds = {k: np.full(len(df), np.nan) for k in variants}
                t0 = time.time()
                for f, (tr, te) in enumerate(folds[split], 1):
                    if model == "MLP":
                        import step17_mlp as m17
                        from step15_run_attention import fit_scalers, split_validation
                        cfg = {k: v for k, v in params[f].items() if k != "best_epochs"}
                        sc = fit_scalers(X, tr)
                        bw = setup.BlockWeight(sizes).fit(sc(X)) if len(sizes) > 1 else None
                        prep = lambda Z: m17.to_t(bw.transform(sc(Z)) if bw is not None else sc(Z))
                        mu, sd = y[tr].mean(), y[tr].std()
                        fi, vi = split_validation(df.section_id.to_numpy(), tr, seed=1000 * res + f)
                        xs, ys = prep(X), m17.to_t((y - mu) / sd)
                        nets = [m17.train(cfg, s, xs[fi], ys[fi], xs[vi], ys[vi])[0] for s in m17.SEEDS]
                        for k, Xv in variants.items():
                            xv = prep(Xv)[te]
                            preds[k][te] = np.mean([m17.predict(n, xv) for n in nets], axis=0) * sd + mu
                    else:
                        est = setup.make_estimator(inp, model, groups, models_def)
                        if params:
                            est.set_params(**{f"model__{k}": v for k, v in params[f].items()})
                        est = clone(est).fit(X[tr], y[tr])                    # trained on CLEAN images
                        for k, Xv in variants.items():
                            preds[k][te] = est.predict(Xv[te])
                base = rmse(y, preds["clean"])
                for k, p in preds.items():
                    rows.append({"resolution_m": res, "split": split, "role": role, "input": inp, "model": model,
                                 "degradation": k, "rmse": rmse(y, p), "change_vs_clean": rmse(y, p) - base})
                pd.DataFrame(rows).round(4).to_csv(out_csv, index=False)          # keep finished models
                print(f"   {res} m {split} {role:6s} {inp} / {model}: clean {base:.3f}; "
                      + ", ".join(f"{k.split(' (')[0]} {rmse(y, p):.3f}" for k, p in preds.items() if k != "clean")
                      + f"   ({time.time() - t0:.0f} s)")
    d = pd.DataFrame(rows).round(4)
    d.to_csv(out_csv, index=False)
    return d


def degradation_chart(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    panels = list(d.groupby(["resolution_m", "split"], sort=False))
    fig, axs = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 3.4), facecolor=SURF, squeeze=False)
    for ax, ((res, split), p) in zip(axs[0], panels):
        p = p[p.degradation != "clean"]
        labs = list(dict.fromkeys(p.degradation))
        for k, role in enumerate(["image", "fused"]):
            q = p[p.role == role].set_index("degradation").reindex(labs)
            col = ROLE_STYLE[role][0]
            ax.barh(np.arange(len(labs)) + (k - 0.5) * 0.36, q.change_vs_clean, height=0.34, color=col)
        ax.axvline(0, color=INK, lw=1)
        ax.set_facecolor(SURF)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(labs)), labs)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE change vs clean test images, m/km (positive = worse)", color=INK2, fontsize=9)
        mods = {r: p[p.role == r].model.dropna() for r in ("image", "fused")}
        ax.set_title(f"{res} m, {split}\n" + "; ".join(f"{r}: {m_.iloc[0]}" for r, m_ in mods.items() if len(m_)),
                     loc="left", color=INK, fontsize=9.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ROLE_STYLE[r][0], label=r) for r in ("image", "fused")], frameon=False,
               fontsize=9, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.93), labelcolor=INK)
    fig.suptitle("Models trained on clean images, tested on degraded images", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = os.path.join(FINAL_DIR, "robustness_degradation.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Robustness analysis of the best models")
    ap.add_argument("--both-splits", action="store_true")
    ap.add_argument("--degrade", action="store_true", help="part 4: degraded test images (optional)")
    args = ap.parse_args()
    splits_run = ["blocks", "location"] if args.both_splits else ["blocks"]
    os.makedirs(FINAL_DIR, exist_ok=True)
    t_start = time.time()
    line = "-" * 100
    print(line)
    print("STAGE 8c - robustness: occlusion, strata, attention gate" + (", degradation" if args.degrade else ""))
    print(line)

    # 1. occlusion
    links = pd.read_csv(os.path.join(OUT_DIR, "image_links.csv"))
    paths = list(dict.fromkeys(links.loc[links.status == "linked", "image_path"]))
    occ = run_occlusion(paths)
    n_ex = save_examples(occ)
    ok = occ[occ.readable == True]                                          # noqa: E712
    print(f"[occlusion] {int(ok.occluded.sum()):,} of {len(ok):,} images occluded "
          f"({100 * ok.occluded.mean():.1f}%; > {100 * OCCLUDED_FRAC:.0f}% of the crop covered by vehicles); "
          f"{n_ex} example images saved to {EX_DIR}/")
    occ_seg = occlusion_per_segment(occ)

    # 2-3. strata
    table = best_per_input(all_fold_scores())
    rows = []
    for res in RESOLUTIONS:
        df, groups, folds = data(res)
        y = df[setup.TARGET].to_numpy(float)
        strata = make_strata(df, occ_seg[res])
        for split in splits_run:
            if split not in folds:
                continue
            pick = chosen_models(table, res, split)
            preds = {}
            for role, (inp, model) in pick.items():
                preds[role] = (get_oof(res, split, inp, model, df), f"{inp} / {model}")
            att_path = os.path.join(MODEL_DIR, f"attention_oof_{res}m.csv")
            gate = None
            if os.path.exists(att_path):
                a = df[KEY].merge(pd.read_csv(att_path), on=KEY, how="left")
                if f"pred_{split}" in a:
                    preds["attention"] = (a[f"pred_{split}"].to_numpy(float), "Fused (attention) / Attention")
                    gate = a[f"gate_{split}"].to_numpy(float)
            preds["mean only"] = (get_oof(res, split, "Mean only", "-", df), "Mean only")
            print(f"\n=== {res} m, {split}: " + "; ".join(f"{r} = {n}" for r, (_, n) in preds.items()))
            for strat, (lab, order) in strata.items():
                lab = lab.to_numpy(object)
                for st in order:
                    m = lab == st
                    if m.sum() == 0:
                        continue
                    for role, (p, name) in preds.items():
                        rows.append({"resolution_m": res, "split": split, "stratification": strat, "stratum": st,
                                     "n": int(m.sum()), "mean_iri": float(y[m].mean()), "role": role,
                                     "model_name": name, "rmse": rmse(y[m], p[m]),
                                     "gate_mean": float(np.nanmean(gate[m])) if (role == "attention" and gate is not None)
                                     else np.nan})
                    r = {q["role"]: q for q in rows[-len(preds):]}
                    g = r.get("attention", {}).get("gate_mean", np.nan)
                    print(f"   {strat:20s} {st:32s} n={int(m.sum()):5,}  "
                          + "  ".join(f"{k} {v['rmse']:.3f}" for k, v in r.items())
                          + (f"  | gate {g:.2f}" if pd.notna(g) else ""))
    rob = pd.DataFrame(rows).round(4)
    rob.to_csv(os.path.join(FINAL_DIR, "robustness.csv"), index=False)
    outs = charts(rob)

    # 4. degradation (optional)
    if args.degrade:
        d = run_degradation(table, splits_run)
        if len(d):
            outs.append(degradation_chart(d))

    print("\n" + line)
    print(f"Saved {FINAL_DIR}/robustness.csv, occlusion.csv, occlusion_examples/ and "
          + ", ".join(os.path.basename(o) for o in outs))
    print(f"Done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
