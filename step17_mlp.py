"""
step17_mlp.py  -  Stage 7b: tuned multilayer perceptron (MLP) per input
========================================================================
A PyTorch MLP on each input (Vibration, Image, Fused concat) at 10 m and 100 m,
evaluated on the SAME outer folds as steps 11, 15 and 16 and tuned with the SAME
budget as step 16: 30 parameter combinations per input x outer fold.

Per outer fold (outer test rows are never used until the final score):
  1. median imputer + StandardScaler fitted on the outer TRAINING rows (as step 15);
     for Fused (concat) also step 10's block weighting (each group / sqrt(its width));
     IRI standardised with the training mean / SD
  2. 15 % of the training BLOCKS (section_id) held out as the validation set (as step 15)
  3. TUNING: the same 30 random combinations (drawn once, seed 42) are each trained
     on the remaining training blocks with early stopping on the validation blocks;
     the combination with the lowest validation MSE wins
       hidden layers 1-3, width 32-512 (log), dropout 0-0.5,
       learning rate 1e-4 - 1e-2 (log), weight decay 1e-6 - 1e-3 (log)
  4. the winner is retrained with seeds 42, 43, 44 (same early stopping);
     their outer-test predictions are averaged and scored
  AdamW, batch 64, MSE, up to 200 epochs, patience 20, best weights kept.

Input : output/fused_10m.parquet, output/fused_100m.parquet   (step 9)
        output/models/folds_*m.csv (step 11), step 15 helpers, step 16 summary format
Output: output/models/tuned_results_folds.csv, tuned_results_summary.csv, tuned_best_params.csv
        (rows for model "MLP" appended; earlier MLP rows for the resolutions run are replaced)

Run:   python step17_mlp.py                  estimate, ask, then run both splits
       python step17_mlp.py --blocks-only    spatial-block split only
       python step17_mlp.py --estimate-only  print the estimate and stop
       python step17_mlp.py --yes            do not ask
Needs: numpy, pandas, pyarrow, scikit-learn, torch
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                       # noqa: E402
from step15_run_attention import DEVICE, fit_scalers, load_folds, scores, split_validation  # noqa: E402
from step16_tune_classical import summarize                                 # noqa: E402

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
RESOLUTIONS = [10, 100]
INPUTS = ["Vibration", "Image", "Fused (concat)"]
MODEL_NAME = "MLP"
N_ITER = 30                         # same budget as step 16
SEARCH_SEED = 42
SEEDS = [42, 43, 44]
BATCH, MAX_EPOCHS, PATIENCE = 64, 200, 20
F_FOLDS = os.path.join(MODEL_DIR, "tuned_results_folds.csv")
F_SUMMARY = os.path.join(MODEL_DIR, "tuned_results_summary.csv")
F_PARAMS = os.path.join(MODEL_DIR, "tuned_best_params.csv")


def sample_configs(n=None, seed=SEARCH_SEED):
    """The 30 candidate settings, drawn ONCE so every input and fold tries the same ones."""
    n = N_ITER if n is None else n
    rng = np.random.default_rng(seed)
    logu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return [{"layers": int(rng.integers(1, 4)), "width": int(round(logu(32, 512))),
             "dropout": round(float(rng.uniform(0, 0.5)), 3), "lr": logu(1e-4, 1e-2),
             "weight_decay": logu(1e-6, 1e-3)} for _ in range(n)]


class MLP(nn.Module):
    def __init__(self, n_in, layers, width, dropout):
        super().__init__()
        blocks, d = [], n_in
        for _ in range(layers):
            blocks += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        blocks.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x).squeeze(1)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[s:s + 2048]) for s in range(0, len(x), 2048)]).cpu().numpy()


def train(cfg, seed, x_tr, y_tr, x_va, y_va, max_epochs=MAX_EPOCHS):
    """Train with early stopping on the validation blocks; return best model, best val MSE, best epoch."""
    torch.manual_seed(seed)
    model = MLP(x_tr.shape[1], cfg["layers"], cfg["width"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    y_va_np = y_va.cpu().numpy()
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(y_tr), generator=gen)
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s + BATCH].to(DEVICE)
            opt.zero_grad()
            loss_fn(model(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
        val = float(np.mean((predict(model, x_va) - y_va_np) ** 2))
        if val < best - 1e-6:
            best, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, best_epoch


def to_t(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEVICE)


def load(res):
    path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run step09_assemble.py first")
    raw = pd.read_parquet(path)
    return setup.model_rows(raw), setup.feature_groups(raw)


def fold_data(X, y, sections, tr, te, res, f, sizes):
    """Fold-wise preprocessing as step 15 (imputer + scaler + target scaling on training rows,
    validation = 15 % of training blocks), plus step 10's block weighting when the input has
    more than one group, so 1,280 image columns do not drown ~33 vibration columns."""
    sc = fit_scalers(X, tr)
    mu, sd = y[tr].mean(), y[tr].std()
    fit_idx, val_idx = split_validation(sections, tr, seed=1000 * res + f)
    Z = sc(X)
    if len(sizes) > 1:
        Z = setup.BlockWeight(sizes).fit(Z).transform(Z).astype(np.float32)
    xs, ys = to_t(Z), to_t((y - mu) / sd)
    return xs, ys, fit_idx, val_idx, mu, sd


# ----------------------------------------------------------------------------
# Estimate
# ----------------------------------------------------------------------------
def estimate(splits, configs):
    total = 0.0
    mid = {"layers": 2, "width": 128, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4}
    assumed_epochs = 60                     # typical stop with patience 20
    print(f"Estimated run time (device {DEVICE}; one 5-epoch run timed per input, ~{assumed_epochs} epochs assumed "
          f"per training, {N_ITER} candidates + {len(SEEDS)} seeds per outer fold):")
    for res in RESOLUTIONS:
        df, groups = load(res)
        y = df[setup.TARGET].to_numpy(float)
        folds = {k: v for k, v in load_folds(df, res).items() if k in splits}
        n_outer = sum(len(v) for v in folds.values())
        tr, te = next(iter(folds.values()))[0]
        sec_res = 0.0
        for inp in INPUTS:
            X, sizes = setup.input_matrix(df, inp, groups)
            xs, ys, fi, vi, _, _ = fold_data(X, y, df.section_id.to_numpy(), tr, te, res, 1, sizes)
            t0 = time.time()
            train(mid, 0, xs[fi], ys[fi], xs[vi], ys[vi], max_epochs=5)
            per_epoch = (time.time() - t0) / 5
            sec_res += per_epoch * assumed_epochs * (N_ITER + len(SEEDS)) * n_outer
        print(f"  {res:>3} m: {sec_res / 60:6.1f} min  ({n_outer} outer folds x {len(INPUTS)} inputs)")
        total += sec_res
    print(f"  total : {total / 60:6.1f} min (~{total / 3600:.1f} h; splits: {', '.join(splits)}). Treat as +-50%.")


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
def run(splits, configs):
    fold_rows, param_rows = [], []
    t_start = time.time()
    for res in RESOLUTIONS:
        df, groups = load(res)
        y = df[setup.TARGET].to_numpy(float)
        sections = df.section_id.to_numpy()
        folds = {k: v for k, v in load_folds(df, res).items() if k in splits}
        print(f"\n=== {res} m: {len(df):,} rows; outer splits: "
              + ", ".join(f"{k} ({len(v)} folds)" for k, v in folds.items()))
        for scheme, outer in folds.items():
            for inp in INPUTS:
                X, sizes = setup.input_matrix(df, inp, groups)
                t0 = time.time()
                for f, (tr, te) in enumerate(outer, 1):
                    xs, ys, fi, vi, mu, sd = fold_data(X, y, sections, tr, te, res, f, sizes)
                    # --- tuning on the validation blocks (outer test rows untouched) ---
                    val = []
                    for cfg in configs:
                        _, v, _ = train(cfg, SEARCH_SEED, xs[fi], ys[fi], xs[vi], ys[vi])
                        val.append(v)
                    b = int(np.argmin(val))
                    cfg = configs[b]
                    # --- final: best settings x 3 seeds, averaged ---
                    preds, epochs = [], []
                    for seed in SEEDS:
                        model, _, ep = train(cfg, seed, xs[fi], ys[fi], xs[vi], ys[vi])
                        preds.append(predict(model, xs[te]) * sd + mu)
                        epochs.append(ep)
                    p = np.mean(preds, axis=0)
                    sc = scores(y[te], p)
                    fold_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": MODEL_NAME,
                                      "fold": f, "n_train": len(fi), "n_test": len(te), "pca_components": np.nan,
                                      "inner_cv_rmse": float(np.sqrt(val[b])) * sd, **sc})
                    param_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": MODEL_NAME,
                                       "fold": f, "inner_cv_rmse": round(float(np.sqrt(val[b])) * sd, 4),
                                       "best_params": json.dumps({**{k: (round(v, 6) if isinstance(v, float) else v)
                                                                     for k, v in cfg.items()},
                                                                  "best_epochs": epochs})})
                    print(f"    [{scheme:8s}] {inp:15s} fold {f}: best #{b + 1} {cfg['layers']}x{cfg['width']} "
                          f"drop {cfg['dropout']:.2f} lr {cfg['lr']:.1e} wd {cfg['weight_decay']:.1e}  "
                          f"epochs {epochs}  RMSE {sc['rmse']:.3f}   [total {(time.time() - t_start) / 60:.0f} min]")
                fr = pd.DataFrame([r for r in fold_rows if (r["resolution_m"], r["split"], r["input"]) == (res, scheme, inp)])
                print(f"    [{scheme:8s}] {inp:15s} MLP RMSE {fr.rmse.mean():.3f} +- {fr.rmse.std():.3f}  "
                      f"R2 {fr.r2.mean():+.3f}   ({(time.time() - t0) / 60:.1f} min)")
                save(fold_rows, param_rows)                     # keep results if interrupted
    return fold_rows, param_rows


def replace_rows(path, new, keys_done):
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old):
        old = old[~((old.model == MODEL_NAME) & old.resolution_m.isin(keys_done))]
    return pd.concat([old, new], ignore_index=True)


def save(fold_rows, param_rows):
    new = pd.DataFrame(fold_rows)
    done = set(new.resolution_m)
    replace_rows(F_FOLDS, new, done).to_csv(F_FOLDS, index=False)
    replace_rows(F_PARAMS, pd.DataFrame(param_rows), done).to_csv(F_PARAMS, index=False)
    replace_rows(F_SUMMARY, summarize(new), done).to_csv(F_SUMMARY, index=False)


def main():
    ap = argparse.ArgumentParser(description="Tuned MLP per input, same folds and budget as step 16")
    ap.add_argument("--blocks-only", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    splits = ["blocks"] if args.blocks_only else ["blocks", "location"]
    os.makedirs(MODEL_DIR, exist_ok=True)
    configs = sample_configs()

    print("-" * 100)
    print(f"STAGE 7b - MLP, {N_ITER} candidate settings per input x outer fold (chosen on validation blocks), "
          f"{len(SEEDS)} seeds averaged   (device: {DEVICE})")
    print("-" * 100)
    estimate(splits, configs)
    if args.estimate_only:
        return
    if not args.yes:
        ans = input("\nStart now? [y = yes / b = blocks split only / n = no]: ").strip().lower()
        if ans.startswith("b"):
            splits = ["blocks"]
        elif not ans.startswith("y"):
            print("Stopped.")
            return

    fold_rows, _ = run(splits, configs)
    summary = pd.read_csv(F_SUMMARY)
    print("\n" + "=" * 100)
    print("MLP vs the best tuned classical model per input (mean RMSE over outer folds)")
    print("=" * 100)
    for (res, scheme, inp), s in summary[summary.input.isin(INPUTS)].groupby(["resolution_m", "split", "input"], sort=False):
        mlp = s[s.model == MODEL_NAME]
        if mlp.empty:
            continue
        other = s[s.model != MODEL_NAME].sort_values("rmse_mean")
        line = (f"{res:>3} m {scheme:8s} {inp:15s} MLP {mlp.rmse_mean.iloc[0]:.3f} ({mlp.rmse_std.iloc[0]:.3f})  "
                f"R2 {mlp.r2_mean.iloc[0]:+.3f}")
        if len(other):
            line += f"  | best tuned classical: {other.model.iloc[0]} {other.rmse_mean.iloc[0]:.3f}"
        print(line)
    print(f"\nAppended MLP rows to {F_FOLDS}, {F_SUMMARY}, {F_PARAMS}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
