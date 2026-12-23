"""
step18_sequence_models.py  -  Stage 7c: 1D-CNN and CNN-LSTM on raw vibration sequences
=======================================================================================
Instead of the hand-made statistics of step 7, these models read the raw gravity-free
phone signal of each 100 m segment and learn their own features.

Sequences (built once, from step 6's aligned readings):
  for each 100 m segment (location, lane, seg_end), the readings of the run with the most
  readings in that segment are resampled to 256 evenly spaced TIME steps (set
  RESAMPLE_BY = "chainage" to resample by distance instead), 4 channels:
  amag_dyn, x_dyn, y_dyn, z_dyn. Channels are standardised with TRAINING-fold statistics.
  10 m is off by default (~19 readings per 10 m segment is too short); --include-10m
  adds it with 32 steps, only if your supervisor approves.

Models (PyTorch), each in two versions:
  1D-CNN   : 3 x [Conv1d(k) -> BatchNorm -> ReLU -> MaxPool(2)] with filters (f, 2f, 2f),
             global average pooling -> sequence vector (2f)
  CNN-LSTM : the same 3 conv blocks -> LSTM(64) -> last hidden state (64)
  head     : [sequence vector] (+ image embedding for "Fused (concat)") -> 64 -> ReLU -> dropout -> 1
             (the 1,280 image values are standardised and block-weighted by 1/sqrt(1280), as in steps 10/17)

Protocol (same as step 17): same rows (has_image) and outer folds as step 11; validation =
15 % of training blocks; AdamW (weight decay 1e-4), batch 64, <= 200 epochs, patience 20,
best weights kept; 30 combinations drawn ONCE (seed 42) and chosen on the validation blocks:
  base filters f in {16, 24, 32, 48, 64} (blocks f, 2f, 2f; the default 32 -> 32, 64, 64),
  kernel size 3-7, dropout 0-0.5, learning rate 1e-4 - 1e-2 (log);
winner retrained with seeds 42, 43, 44, predictions averaged.

Input : output/class3_aligned.parquet (step 6), output/fused_100m.parquet (step 9),
        output/models/folds_100m.csv (step 11); helpers from step10 and step15 (same folder)
Output: rows for models "1D-CNN" and "CNN-LSTM" (inputs "Vibration" = raw sequence only,
        "Fused (concat)" = sequence + image) appended to output/models/tuned_results_folds.csv,
        tuned_results_summary.csv and tuned_best_params.csv; earlier rows of these two
        models for the resolutions run are replaced.

Run:   python step18_sequence_models.py --estimate-only
       python step18_sequence_models.py                  (asks y / b (blocks only) / n)
       python step18_sequence_models.py --blocks-only
       python step18_sequence_models.py --include-10m    (only with supervisor approval)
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
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step10_baseline_setup as setup                                        # noqa: E402
from step15_run_attention import DEVICE, fit_scalers, load_folds, scores, split_validation  # noqa: E402

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
MODEL_DIR = os.path.join(OUT_DIR, "models")
IN_ALIGNED = os.path.join(OUT_DIR, "class3_aligned.parquet")
STEPS = {100: 256, 10: 32}              # sequence length per resolution
CHANNELS = ["amag_dyn", "x_dyn", "y_dyn", "z_dyn"]
RESAMPLE_BY = "time"                    # "time" (as specified) or "chainage" (by distance)
MIN_READINGS = 16                       # fewer readings -> no usable sequence (filled with zeros = training mean)
MODELS = ["1D-CNN", "CNN-LSTM"]
INPUTS = ["Vibration", "Fused (concat)"]
N_ITER, SEARCH_SEED, SEEDS = 30, 42, [42, 43, 44]
BATCH, MAX_EPOCHS, PATIENCE, WEIGHT_DECAY = 64, 200, 20, 1e-4
LSTM_UNITS, HEAD_UNITS = 64, 64
F_FOLDS = os.path.join(MODEL_DIR, "tuned_results_folds.csv")
F_SUMMARY = os.path.join(MODEL_DIR, "tuned_results_summary.csv")
F_PARAMS = os.path.join(MODEL_DIR, "tuned_best_params.csv")


# ----------------------------------------------------------------------------
# 1. Sequences
# ----------------------------------------------------------------------------
def build_sequences(df, res):
    """(n_segments, 4, n_steps) array aligned to the rows of df, plus info per segment."""
    n_steps = STEPS[res]
    seg_col = f"seg_end_{res}m"
    cols = ["location", "lane", seg_col, "run_id", "t", "chainage"] + CHANNELS
    a = pd.read_parquet(IN_ALIGNED, columns=cols)
    a = a.rename(columns={seg_col: "seg_end"})
    a["seg_end"] = a.seg_end.round().astype(int)
    keys = set(map(tuple, df[["location", "lane", "seg_end"]].astype({"seg_end": int}).itertuples(index=False)))
    a = a[[k in keys for k in a[["location", "lane", "seg_end"]].itertuples(index=False, name=None)]]

    seqs, info = {}, {}
    axis = "t" if RESAMPLE_BY == "time" else "chainage"
    for k, g in a.groupby(["location", "lane", "seg_end"], sort=False):
        counts = g.run_id.value_counts()
        r = g[g.run_id == counts.index[0]].sort_values(axis)        # the run with the most readings
        x = r[axis].to_numpy(float)
        if len(r) < MIN_READINGS or x[-1] <= x[0]:
            continue
        x, idx = np.unique(x, return_index=True)                    # strictly increasing for interp
        grid = np.linspace(x[0], x[-1], n_steps)
        vals = r[CHANNELS].to_numpy(float)[idx]
        seq = np.stack([np.interp(grid, x, np.nan_to_num(vals[:, c], nan=np.nanmedian(vals[:, c])))
                        for c in range(len(CHANNELS))])
        seqs[k] = seq.astype(np.float32)
        info[k] = (len(r), len(counts))

    X = np.zeros((len(df), len(CHANNELS), n_steps), np.float32)
    has = np.zeros(len(df), bool)
    n_read = np.zeros(len(df), int)
    for i, k in enumerate(df[["location", "lane", "seg_end"]].astype({"seg_end": int}).itertuples(index=False, name=None)):
        if k in seqs:
            X[i], has[i], n_read[i] = seqs[k], True, info[k][0]
    return X, has, n_read


def seq_scaler(X, has, tr):
    """Per-channel mean / SD over all time steps of the TRAINING sequences."""
    t = X[tr][has[tr]]
    mu = t.mean(axis=(0, 2), keepdims=True)
    sd = t.std(axis=(0, 2), keepdims=True) + 1e-6
    def apply(Z):
        out = (Z - mu) / sd
        out[~has] = 0.0                                             # missing sequence -> training mean
        return out.astype(np.float32)
    return apply


# ----------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------
def conv_blocks(f, k):
    layers, c_in = [], len(CHANNELS)
    for c_out in (f, 2 * f, 2 * f):
        layers += [nn.Conv1d(c_in, c_out, k, padding="same"), nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2)]
        c_in = c_out
    return nn.Sequential(*layers)


class SeqRegressor(nn.Module):
    def __init__(self, kind, f, k, dropout, img_dim=0):
        super().__init__()
        self.kind = kind
        self.conv = conv_blocks(f, k)
        if kind == "CNN-LSTM":
            self.lstm = nn.LSTM(2 * f, LSTM_UNITS, batch_first=True)
            rep = LSTM_UNITS
        else:
            rep = 2 * f
        self.head = nn.Sequential(nn.Linear(rep + img_dim, HEAD_UNITS), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(HEAD_UNITS, 1))

    def forward(self, seq, img=None):
        h = self.conv(seq)                                          # (batch, 2f, steps / 8)
        if self.kind == "CNN-LSTM":
            _, (hn, _) = self.lstm(h.transpose(1, 2))               # sequence over time
            rep = hn[-1]                                            # last hidden state
        else:
            rep = h.mean(dim=2)                                     # global average pooling
        if img is not None:
            rep = torch.cat([rep, img], dim=1)                      # fusion before the head
        return self.head(rep).squeeze(1)


def sample_configs():
    rng = np.random.default_rng(SEARCH_SEED)
    return [{"filters": int(rng.choice([16, 24, 32, 48, 64])), "kernel": int(rng.integers(3, 8)),
             "dropout": round(float(rng.uniform(0, 0.5)), 3),
             "lr": float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2))))} for _ in range(N_ITER)]


# ----------------------------------------------------------------------------
# 3. Training (same loop as step 17)
# ----------------------------------------------------------------------------
def predict(model, s, i):
    model.eval()
    with torch.no_grad():
        out = [model(s[a:a + 1024], None if i is None else i[a:a + 1024]) for a in range(0, len(s), 1024)]
    return torch.cat(out).cpu().numpy()


def train(kind, cfg, seed, s_tr, i_tr, y_tr, s_va, i_va, y_va, max_epochs=MAX_EPOCHS):
    torch.manual_seed(seed)
    img_dim = 0 if i_tr is None else i_tr.shape[1]
    model = SeqRegressor(kind, cfg["filters"], cfg["kernel"], cfg["dropout"], img_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    yv = y_va.cpu().numpy()
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    n = len(y_tr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen)
        for a in range(0, n, BATCH):
            idx = order[a:a + BATCH]
            if len(idx) < 2:                                        # BatchNorm needs >= 2 samples
                continue
            idx = idx.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(s_tr[idx], None if i_tr is None else i_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        val = float(np.mean((predict(model, s_va, i_va) - yv) ** 2))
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


def prepare(res):
    path = os.path.join(OUT_DIR, f"fused_{res}m.parquet")
    for p in (path, IN_ALIGNED):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found - run steps 6 and 9 first")
    raw = pd.read_parquet(path)
    groups = setup.feature_groups(raw)
    df = setup.model_rows(raw)                                     # same rows as steps 11-17
    X_seq, has, n_read = build_sequences(df, res)
    X_img = df[groups["image"]].to_numpy(float)
    y = df[setup.TARGET].to_numpy(float)
    return df, X_seq, has, n_read, X_img, y


def fold_tensors(X_seq, has, X_img, y, sections, tr, res, f):
    ss = seq_scaler(X_seq, has, tr)
    si = fit_scalers(X_img, tr)
    mu, sd = y[tr].mean(), y[tr].std()
    fit_idx, val_idx = split_validation(sections, tr, seed=1000 * res + f)     # same blocks as steps 15/17
    s = to_t(ss(X_seq))
    i = to_t(si(X_img) / np.sqrt(X_img.shape[1]))                  # block weight 1/sqrt(1280)
    yt = to_t((y - mu) / sd)
    return s, i, yt, fit_idx, val_idx, mu, sd


# ----------------------------------------------------------------------------
# 4. Estimate and run
# ----------------------------------------------------------------------------
def estimate(resolutions, splits):
    total = 0.0
    mid = {"filters": 32, "kernel": 5, "dropout": 0.2, "lr": 1e-3}
    print(f"Estimated run time (device {DEVICE}; one 3-epoch run timed per model x input, ~45 epochs assumed, "
          f"{N_ITER} candidates + {len(SEEDS)} seeds per outer fold):")
    for res in resolutions:
        df, X_seq, has, n_read, X_img, y = prepare(res)
        folds = {k: v for k, v in load_folds(df, res).items() if k in splits}
        n_outer = sum(len(v) for v in folds.values())
        tr, _ = next(iter(folds.values()))[0]
        s, i, yt, fi, vi, _, _ = fold_tensors(X_seq, has, X_img, y, df.section_id.to_numpy(), tr, res, 1)
        sec = 0.0
        for m in MODELS:
            for inp in INPUTS:
                img = None if inp == "Vibration" else i
                args_ = (s[fi], None if img is None else img[fi], yt[fi], s[vi],
                         None if img is None else img[vi], yt[vi])
                train(m, mid, 0, *args_, max_epochs=1)                  # warm-up (not timed)
                t0 = time.time()
                train(m, mid, 0, *args_, max_epochs=3)
                sec += (time.time() - t0) / 3 * 45 * (N_ITER + len(SEEDS)) * n_outer
        print(f"  {res:>3} m: {sec / 60:6.1f} min  ({len(df):,} segments, {int(has.sum()):,} with a sequence, "
              f"median {int(np.median(n_read[has])) if has.any() else 0} readings per segment)")
        total += sec
    print(f"  total : {total / 60:6.1f} min (~{total / 3600:.1f} h; splits: {', '.join(splits)}). Treat as +-50%.")


def run(resolutions, splits, configs):
    fold_rows, param_rows = [], []
    t_start = time.time()
    for res in resolutions:
        df, X_seq, has, n_read, X_img, y = prepare(res)
        sections = df.section_id.to_numpy()
        folds = {k: v for k, v in load_folds(df, res).items() if k in splits}
        print(f"\n=== {res} m: {len(df):,} segments; sequences {STEPS[res]} steps x {len(CHANNELS)} channels "
              f"(resampled by {RESAMPLE_BY}); {int(has.sum()):,} with a sequence, {int((~has).sum())} without "
              f"(< {MIN_READINGS} readings, filled with the training mean); median readings "
              f"{int(np.median(n_read[has])) if has.any() else 0}")
        for scheme, outer in folds.items():
            for m in MODELS:
                for inp in INPUTS:
                    t0 = time.time()
                    for f, (tr, te) in enumerate(outer, 1):
                        s, i, yt, fi, vi, mu, sd = fold_tensors(X_seq, has, X_img, y, sections, tr, res, f)
                        img = None if inp == "Vibration" else i
                        sub = lambda idx: None if img is None else img[idx]
                        val = [train(m, cfg, SEARCH_SEED, s[fi], sub(fi), yt[fi], s[vi], sub(vi), yt[vi])[1]
                               for cfg in configs]
                        b = int(np.argmin(val))
                        cfg = configs[b]
                        preds, epochs = [], []
                        for seed in SEEDS:
                            model, _, ep = train(m, cfg, seed, s[fi], sub(fi), yt[fi], s[vi], sub(vi), yt[vi])
                            preds.append(predict(model, s[te], sub(te)) * sd + mu)
                            epochs.append(ep)
                        p = np.mean(preds, axis=0)
                        sc = scores(y[te], p)
                        inner = float(np.sqrt(val[b])) * sd
                        fold_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": m, "fold": f,
                                          "n_train": len(fi), "n_test": len(te), "pca_components": np.nan,
                                          "inner_cv_rmse": inner, **sc})
                        param_rows.append({"resolution_m": res, "split": scheme, "input": inp, "model": m, "fold": f,
                                           "inner_cv_rmse": round(inner, 4),
                                           "best_params": json.dumps({**cfg, "lr": round(cfg["lr"], 6),
                                                                      "best_epochs": epochs})})
                        print(f"    [{scheme:8s}] {m:8s} {inp:15s} fold {f}: f={cfg['filters']} k={cfg['kernel']} "
                              f"drop {cfg['dropout']:.2f} lr {cfg['lr']:.1e}  epochs {epochs}  RMSE {sc['rmse']:.3f}"
                              f"   [total {(time.time() - t_start) / 60:.0f} min]")
                    fr = pd.DataFrame([r for r in fold_rows
                                       if (r["resolution_m"], r["split"], r["model"], r["input"]) == (res, scheme, m, inp)])
                    print(f"    [{scheme:8s}] {m:8s} {inp:15s} RMSE {fr.rmse.mean():.3f} +- {fr.rmse.std():.3f}  "
                          f"R2 {fr.r2.mean():+.3f}   ({(time.time() - t0) / 60:.1f} min)")
                    save(fold_rows, param_rows)
    return fold_rows


# ----------------------------------------------------------------------------
# 5. Saving (append, replacing only this step's earlier rows)
# ----------------------------------------------------------------------------
def summarize(folds_df):
    keys = ["resolution_m", "split", "input", "model"]
    g = folds_df.groupby(keys, sort=False)
    s = g[["rmse", "mae", "r2", "pearson_r", "inner_cv_rmse"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["pca_components_mean"] = g.pca_components.mean()
    s["n_folds"] = g.size()
    return s.reset_index().round(4)


def replace_rows(path, new, done):
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old):
        old = old[~(old.model.isin(MODELS) & old.resolution_m.isin(done))]
    return pd.concat([old, new], ignore_index=True)


def save(fold_rows, param_rows):
    new = pd.DataFrame(fold_rows)
    done = set(new.resolution_m)
    replace_rows(F_FOLDS, new, done).to_csv(F_FOLDS, index=False)
    replace_rows(F_PARAMS, pd.DataFrame(param_rows), done).to_csv(F_PARAMS, index=False)
    replace_rows(F_SUMMARY, summarize(new), done).to_csv(F_SUMMARY, index=False)


def main():
    ap = argparse.ArgumentParser(description="1D-CNN and CNN-LSTM on raw vibration sequences")
    ap.add_argument("--blocks-only", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--include-10m", action="store_true", help="also run 10 m (32 steps) - supervisor approval")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    splits = ["blocks"] if args.blocks_only else ["blocks", "location"]
    resolutions = [100, 10] if args.include_10m else [100]
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("-" * 100)
    print(f"STAGE 7c - 1D-CNN and CNN-LSTM on raw vibration sequences, resolutions {resolutions} m "
          f"(device: {DEVICE})")
    print("-" * 100)
    estimate(resolutions, splits)
    if args.estimate_only:
        return
    if not args.yes:
        ans = input("\nStart now? [y = yes / b = blocks split only / n = no]: ").strip().lower()
        if ans.startswith("b"):
            splits = ["blocks"]
        elif not ans.startswith("y"):
            print("Stopped.")
            return

    run(resolutions, splits, sample_configs())
    summary = pd.read_csv(F_SUMMARY)
    print("\n" + "=" * 100)
    print("Sequence models vs the other tuned models (mean RMSE over outer folds)")
    print("=" * 100)
    for (res, scheme), s in summary[summary.resolution_m.isin(resolutions)].groupby(["resolution_m", "split"], sort=False):
        print(f"\n{res} m, split = {scheme}")
        t = s.sort_values("rmse_mean")[["input", "model", "rmse_mean", "rmse_std", "r2_mean"]]
        print(t.to_string(index=False))
    print(f"\nAppended 1D-CNN and CNN-LSTM rows to {F_FOLDS}, {F_SUMMARY}, {F_PARAMS}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
