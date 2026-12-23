"""
step15_run_attention.py  -  Stage 6b: train and evaluate the attention fusion model
====================================================================================
Imports the model from step14_attention_model.py and the feature groups / rows
from step10_baseline_setup.py, and evaluates it on EXACTLY the same rows and
folds as the baselines in step 11, so its scores sit in the same table.

Per outer fold (both splits, 10 m and 100 m):
  1. median imputer + StandardScaler fitted on the outer-fold TRAINING rows only
     (vibration+quality and image scaled separately); IRI standardised with the
     training mean/SD
  2. 15 % of the training BLOCKS (section_id) held out as a validation set
  3. AdamW (lr 1e-3, weight decay 1e-4), batch 64, MSE, up to 200 epochs;
     early stopping after 20 epochs without validation improvement; best weights kept
  4. three seeds (42, 43, 44); their test predictions and gate values are averaged
  5. scored with RMSE, MAE, R2, Pearson r on the outer test fold

Input : output/fused_10m.parquet, output/fused_100m.parquet   (step 9)
        output/models/folds_10m.csv, folds_100m.csv            (step 11, the same folds)
Output: output/models/results_folds.csv, results_summary.csv   (rows for "Fused (attention)" appended;
                                                                earlier attention rows are replaced)
        output/models/attention_oof_10m.csv, attention_oof_100m.csv   predictions + gate values
        output/models/attention_loss_curve.png                         train/val loss, one fold

Run:   python step15_run_attention.py     (CPU: roughly 20-90 minutes, depending on the number of rows)
Needs: numpy, pandas, pyarrow, scikit-learn, torch, matplotlib
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                           # noqa: E402
from step14_attention_model import AttentionFusionRegressor     # noqa: E402

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
RESOLUTIONS = [10, 100]
INPUT_NAME, MODEL_NAME = "Fused (attention)", "Attention"
SEEDS = [42, 43, 44]
VAL_BLOCK_FRAC = 0.15
LR, WEIGHT_DECAY = 1e-3, 1e-4
BATCH = 64
MAX_EPOCHS, PATIENCE = 200, 20
N_THREADS = 4                     # CPU threads for torch; set to 1 if macOS crashes
ID_COLS = ["location", "lane", "seg_end", "survey", "section_id"]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")                              # Apple-silicon GPU
else:
    DEVICE = torch.device("cpu")
torch.set_num_threads(N_THREADS)


# ----------------------------------------------------------------------------
# Folds: identical to step 11
# ----------------------------------------------------------------------------
def load_folds(df, res):
    """Read the fold numbers step 11 saved; recreate them the same way if the file is missing."""
    path = os.path.join(MODEL_DIR, f"folds_{res}m.csv")
    folds = {}
    if os.path.exists(path):
        f = pd.read_csv(path)
        same = (len(f) == len(df) and (f.location.values == df.location.values).all()
                and (f.lane.astype(str).values == df.lane.astype(str).values).all()
                and (f.seg_end.values == df.seg_end.values).all())
        if not same:
            raise ValueError(f"{path} does not match the rows of fused_{res}m.parquet - re-run step 11")
        for col in [c for c in f.columns if c.startswith("fold_")]:
            k = f[col].to_numpy()
            folds[col[5:]] = [(np.where(k != i)[0], np.where(k == i)[0]) for i in sorted(set(k))]
        print(f"    folds loaded from {path} (same as step 11)")
    else:
        folds["blocks"] = list(GroupKFold(n_splits=min(5, df.section_id.nunique())).split(df, groups=df.section_id))
        if df.location.nunique() >= 2:
            folds["location"] = list(LeaveOneGroupOut().split(df, groups=df.location))
        print("    folds recreated (GroupKFold / LeaveOneGroupOut, same definition as step 11)")
    return folds


# ----------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------
def fit_scalers(X, tr):
    imp, sc = SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    sc.fit(imp.fit_transform(X[tr]))
    return lambda Z: sc.transform(imp.transform(Z)).astype(np.float32)


def split_validation(sections, tr, seed):
    """Hold out ~15 % of the training BLOCKS (whole section_ids) for early stopping."""
    blocks = np.unique(sections[tr])
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(VAL_BLOCK_FRAC * len(blocks))))
    val_blocks = set(rng.choice(blocks, size=n_val, replace=False))
    is_val = np.array([s in val_blocks for s in sections[tr]])
    return tr[~is_val], tr[is_val]


def to_t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE)


def predict(model, xv, xi):
    model.eval()
    with torch.no_grad():
        outs = [model(xv[s:s + 1024], xi[s:s + 1024]) for s in range(0, len(xv), 1024)]
    return torch.cat([o[0] for o in outs]).cpu().numpy(), torch.cat([o[1] for o in outs]).cpu().numpy()


def train_one(seed, xv_tr, xi_tr, y_tr, xv_va, xi_va, y_va):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AttentionFusionRegressor(vib_dim=xv_tr.shape[1], img_dim=xi_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    hist = []
    n = len(y_tr)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(n, generator=gen)
        total = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH].to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xv_tr[idx], xi_tr[idx])[0], y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        p_va, _ = predict(model, xv_va, xi_va)
        val = float(np.mean((p_va - y_va.cpu().numpy()) ** 2))
        hist.append({"epoch": epoch, "train_loss": total / n, "val_loss": val})
        if val < best - 1e-6:
            best, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())     # keep the best weights
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_epoch


def scores(y, p):
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 1e-12 and np.std(y) > 1e-12 else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)) if len(y) > 1 else np.nan, "pearson_r": float(r)}


# ----------------------------------------------------------------------------
# One resolution
# ----------------------------------------------------------------------------
def run_resolution(res, curves):
    path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run step09_assemble.py first")
    raw = pd.read_parquet(path)
    groups = setup.feature_groups(raw)
    df = setup.model_rows(raw)                                  # same rows as step 11
    vib_cols = groups["vibration"] + groups["quality"]
    Xv_all, Xi_all = df[vib_cols].to_numpy(float), df[groups["image"]].to_numpy(float)
    y_all = df[setup.TARGET].to_numpy(float)
    sections = df.section_id.to_numpy()
    print(f"\n=== {res} m: {len(df):,} rows; {len(vib_cols)} vibration+quality, {len(groups['image'])} image inputs")
    folds = load_folds(df, res)

    rows = []
    oof = df[ID_COLS + [setup.TARGET]].copy()
    for scheme, splits in folds.items():
        pred_all, gate_all, fold_id = np.full(len(df), np.nan), np.full(len(df), np.nan), np.zeros(len(df), int)
        for f, (tr, te) in enumerate(splits, 1):
            t0 = time.time()
            sv, si = fit_scalers(Xv_all, tr), fit_scalers(Xi_all, tr)   # training rows only
            y_mu, y_sd = y_all[tr].mean(), y_all[tr].std()
            ys = ((y_all - y_mu) / y_sd).astype(np.float32)
            fit_idx, val_idx = split_validation(sections, tr, seed=1000 * res + f)
            xv, xi = to_t(sv(Xv_all)), to_t(si(Xi_all))
            yt = to_t(ys)
            preds, gates, epochs = [], [], []
            for seed in SEEDS:
                model, hist, best_ep = train_one(seed, xv[fit_idx], xi[fit_idx], yt[fit_idx],
                                                 xv[val_idx], xi[val_idx], yt[val_idx])
                p, g = predict(model, xv[te], xi[te])
                preds.append(p * y_sd + y_mu)                   # back to m/km
                gates.append(g)
                epochs.append(best_ep)
                if scheme == "blocks" and f == 1 and seed == SEEDS[0]:
                    curves[res] = (hist, best_ep)
            p = np.mean(preds, axis=0)                          # average of the 3 seeds
            pred_all[te], gate_all[te], fold_id[te] = p, np.mean(gates, axis=0), f
            sc = scores(y_all[te], p)
            rows.append({"resolution_m": res, "split": scheme, "input": INPUT_NAME, "model": MODEL_NAME,
                         "fold": f, "n_train": len(fit_idx), "n_test": len(te), "pca_components": np.nan,
                         "n_val": len(val_idx), "best_epochs": "/".join(map(str, epochs)), **sc,
                         "gate_mean": float(np.mean(gates))})
            print(f"    [{scheme:8s}] fold {f}: train {len(fit_idx):,} / val {len(val_idx):,} / test {len(te):,}  "
                  f"best epochs {epochs}  RMSE {sc['rmse']:.3f}  R2 {sc['r2']:+.3f}  "
                  f"gate {np.mean(gates):.2f}  ({time.time() - t0:.0f} s)")
        oof[f"pred_{scheme}"], oof[f"gate_{scheme}"], oof[f"fold_{scheme}"] = pred_all, gate_all, fold_id
        fr = pd.DataFrame([r for r in rows if r["split"] == scheme])
        print(f"    [{scheme:8s}] {INPUT_NAME} RMSE {fr.rmse.mean():.3f} +- {fr.rmse.std():.3f}  "
              f"R2 {fr.r2.mean():+.3f}  r {fr.pearson_r.mean():.3f}")
    oof.to_csv(os.path.join(MODEL_DIR, f"attention_oof_{res}m.csv"), index=False)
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


def append_results(new_rows):
    """Append to step 11's files, replacing earlier attention rows for the resolutions
    run now (safe to re-run); every other row is kept unchanged."""
    fpath, spath = os.path.join(MODEL_DIR, "results_folds.csv"), os.path.join(MODEL_DIR, "results_summary.csv")
    new = pd.DataFrame(new_rows)
    done = set(new.resolution_m)
    old = pd.read_csv(fpath) if os.path.exists(fpath) else pd.DataFrame()
    if len(old):
        old = old[~((old.input == INPUT_NAME) & old.resolution_m.isin(done))]
    allf = pd.concat([old, new], ignore_index=True)
    allf.to_csv(fpath, index=False)
    s_new = summarize(new)
    s_new["gate_mean"] = new.groupby(["resolution_m", "split"], sort=False).gate_mean.mean().values
    olds = pd.read_csv(spath) if os.path.exists(spath) else pd.DataFrame()
    if len(olds):
        olds = olds[~((olds.input == INPUT_NAME) & olds.resolution_m.isin(done))]
    alls = pd.concat([olds, s_new], ignore_index=True)
    alls.to_csv(spath, index=False)
    return alls


def plot_curves(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    TRAIN, VAL = "#257de0", "#f47230"
    fig, axs = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 3.8), facecolor=SURF, squeeze=False)
    for ax, (res, (h, best)) in zip(axs[0], sorted(curves.items())):
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.plot(h.epoch, h.train_loss, color=TRAIN, lw=2, label="training")
        ax.plot(h.epoch, h.val_loss, color=VAL, lw=2, ls=(0, (4, 2)), label="validation")
        ax.axvline(best, color=INK2, lw=1, ls=":")
        ax.set_title(f"{res} m, block fold 1, seed {SEEDS[0]}: best epoch {best}",
                     loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        ax.set_ylabel("MSE (standardised IRI)", color=INK2, fontsize=9)
    fig.suptitle(f"Attention fusion: training vs validation loss (early stopping after {PATIENCE} epochs "
                 f"without improvement;\ndotted line = best epoch, whose weights are kept)", x=0.01, ha="left", color=INK, fontsize=11)
    h0, l0 = axs[0][0].get_legend_handles_labels()
    fig.legend(h0, ["training", "validation"], frameon=False, fontsize=9, ncol=2, loc="upper right",
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(MODEL_DIR, "attention_loss_curve.png")
    fig.savefig(out, dpi=200, facecolor=SURF)
    plt.close(fig)
    return out


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    t0 = time.time()
    print("-" * 96)
    print(f"STAGE 6b - attention fusion, same rows and folds as step 11   (device: {DEVICE})")
    print(f"AdamW lr {LR} wd {WEIGHT_DECAY}, batch {BATCH}, <= {MAX_EPOCHS} epochs, patience {PATIENCE}, "
          f"seeds {SEEDS}, validation = {100 * VAL_BLOCK_FRAC:.0f}% of training blocks")
    print("-" * 96)
    rows, curves = [], {}
    for res in RESOLUTIONS:
        rows += run_resolution(res, curves)
    summary = append_results(rows)
    plot = plot_curves(curves)

    print("\n" + "=" * 96)
    print("Attention vs the best baseline (mean over folds)")
    print("=" * 96)
    for (res, scheme), s in summary.groupby(["resolution_m", "split"], sort=False):
        a = s[s.input == INPUT_NAME]
        if a.empty:
            continue
        a = a.iloc[0]
        base = s[(s.input != INPUT_NAME) & (s.input != "Mean only")].sort_values("rmse_mean")
        mean_only = s[s.input == "Mean only"]
        line = f"{res:>3} m {scheme:8s}  Attention RMSE {a.rmse_mean:.3f} ({a.rmse_std:.3f})  R2 {a.r2_mean:+.3f}"
        if len(base):
            b = base.iloc[0]
            line += f"  | best baseline {b.input} + {b.model}: {b.rmse_mean:.3f} ({b.rmse_std:.3f})"
        if len(mean_only):
            line += f"  | mean only {mean_only.rmse_mean.iloc[0]:.3f}"
        print(line + f"  | gate {a.gate_mean:.2f}")
    print("-" * 96)
    print(f"Saved results_folds.csv / results_summary.csv (attention rows appended), "
          f"attention_oof_10m.csv, attention_oof_100m.csv, {os.path.basename(plot)}  in {MODEL_DIR}/")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
