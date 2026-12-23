"""
step14_attention_model.py  -  Stage 6a: attention-based fusion regressor (model only)
======================================================================================
Definition of the model trained in step 15. Follows the bidirectional
cross-attention + adaptive gating idea of Costa et al. (2026), adapted from
sequences to ONE feature vector per modality per road segment.

  vibration + quality vector (≈30)  --Linear-->  4 tokens x 64  + modality embedding
  image embedding (1,280)           --Linear-->  8 tokens x 64  + modality embedding
        vibration tokens  attend to  image tokens      (residual + LayerNorm)
        image tokens      attend to  vibration tokens  (residual + LayerNorm)
  mean-pool each side -> h_v, h_i (64 each)
  gate g = sigmoid(Linear([h_v, h_i]))  (64)      h = g * h_v + (1 - g) * h_i
  head 64 -> 32 -> 1 (ReLU, dropout 0.2)          -> IRI

forward(x_vib, x_img) returns (prediction, gate_mean): gate_mean near 1 means the
segment relied on vibration, near 0 on the image.

Inputs must already be standardised (fit the scaler on the training fold only, in step 15).

Run the self-test:  python step14_attention_model.py
Needs: torch
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # macOS OpenMP clash
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
from torch import nn

SEED = 42


class CrossAttentionBlock(nn.Module):
    """Queries from one modality attend to keys/values from the other,
    then residual connection + layer normalisation."""

    def __init__(self, d_model=64, n_heads=4, attn_dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=attn_dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query_tokens, context_tokens):
        out, weights = self.attn(query_tokens, context_tokens, context_tokens,
                                 need_weights=True, average_attn_weights=True)
        return self.norm(query_tokens + out), weights           # weights: (batch, n_query, n_context)


class AttentionFusionRegressor(nn.Module):
    def __init__(self, vib_dim=30, img_dim=1280, d_model=64, n_vib_tokens=4, n_img_tokens=8,
                 n_heads=4, head_hidden=32, dropout=0.2, attn_dropout=0.1):
        super().__init__()
        self.d, self.nv, self.ni = d_model, n_vib_tokens, n_img_tokens
        # 2. tokenisers: one vector -> a short sequence of tokens
        self.vib_tokens = nn.Linear(vib_dim, n_vib_tokens * d_model)
        self.img_tokens = nn.Linear(img_dim, n_img_tokens * d_model)
        self.vib_modality = nn.Parameter(torch.zeros(1, 1, d_model))     # learned "this is vibration"
        self.img_modality = nn.Parameter(torch.zeros(1, 1, d_model))     # learned "this is image"
        nn.init.normal_(self.vib_modality, std=0.02)
        nn.init.normal_(self.img_modality, std=0.02)
        # 3. bidirectional cross-attention
        self.vib_from_img = CrossAttentionBlock(d_model, n_heads, attn_dropout)
        self.img_from_vib = CrossAttentionBlock(d_model, n_heads, attn_dropout)
        # 4. adaptive gate
        self.gate = nn.Linear(2 * d_model, d_model)
        # 5. regression head
        self.head = nn.Sequential(nn.Linear(d_model, head_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, 1))

    def tokens(self, x_vib, x_img):
        b = x_vib.shape[0]
        tv = self.vib_tokens(x_vib).view(b, self.nv, self.d) + self.vib_modality
        ti = self.img_tokens(x_img).view(b, self.ni, self.d) + self.img_modality
        return tv, ti

    def forward(self, x_vib, x_img, return_attention=False):
        tv, ti = self.tokens(x_vib, x_img)
        # both directions use the ORIGINAL tokens of the other side (computed in parallel)
        tv2, w_v2i = self.vib_from_img(tv, ti)                  # vibration asks: which image tokens matter?
        ti2, w_i2v = self.img_from_vib(ti, tv)                  # image asks: which vibration tokens matter?
        h_v, h_i = tv2.mean(dim=1), ti2.mean(dim=1)             # average-pool tokens -> one vector each
        g = torch.sigmoid(self.gate(torch.cat([h_v, h_i], dim=1)))
        h = g * h_v + (1 - g) * h_i
        pred = self.head(h).squeeze(1)
        gate_mean = g.mean(dim=1)                               # 1 = vibration, 0 = image
        if return_attention:
            return pred, gate_mean, {"vib_to_img": w_v2i, "img_to_vib": w_i2v}
        return pred, gate_mean


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model):
    parts = {"tokenisers (vib + img)": [model.vib_tokens, model.img_tokens],
             "modality embeddings": [],
             "cross-attention (both directions)": [model.vib_from_img, model.img_from_vib],
             "gate": [model.gate], "regression head": [model.head]}
    out = {k: sum(p.numel() for m in v for p in m.parameters()) for k, v in parts.items()}
    out["modality embeddings"] = model.vib_modality.numel() + model.img_modality.numel()
    return out


# ----------------------------------------------------------------------------
# Self-test: can the model memorise 64 random segments?
# ----------------------------------------------------------------------------
def self_test(n=64, steps=200, vib_dim=30, img_dim=1280):
    torch.manual_seed(SEED)
    x_vib = torch.randn(n, vib_dim)                             # standardised inputs
    x_img = torch.randn(n, img_dim)
    y = torch.rand(n) * 8 + 1                                   # random IRI-like targets, 1-9 m/km
    y_mean, y_std = y.mean(), y.std()
    y_s = (y - y_mean) / y_std                                  # train on the standardised target

    model = AttentionFusionRegressor(vib_dim, img_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print("-" * 70)
    print("Self-test: AttentionFusionRegressor")
    print("-" * 70)
    print(f"Trainable parameters: {count_parameters(model):,}")
    for k, v in parameter_breakdown(model).items():
        print(f"  {k:36s} {v:9,}")

    pred, gate, att = model.eval()(x_vib[:2], x_img[:2], return_attention=True)
    print(f"Shapes: prediction {tuple(pred.shape)}, gate_mean {tuple(gate.shape)}, "
          f"vib->img attention {tuple(att['vib_to_img'].shape)}, img->vib {tuple(att['img_to_vib'].shape)}")

    def eval_loss():
        model.eval()
        with torch.no_grad():
            return loss_fn(model(x_vib, x_img)[0], y_s).item()

    start = eval_loss()
    print(f"\nTraining on {n} random segments for {steps} steps (Adam, lr 1e-3, full batch)")
    print(f"  step   0  MSE (standardised) {start:.4f}")
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x_vib, x_img)[0], y_s)
        loss.backward()
        opt.step()
        if step % 40 == 0:
            print(f"  step {step:3d}  MSE (standardised) {eval_loss():.4f}   (train-mode loss {loss.item():.4f})")
    end = eval_loss()

    model.eval()
    with torch.no_grad():
        p, g = model(x_vib, x_img)
    rmse = ((p * y_std + y_mean - y) ** 2).mean().sqrt().item()
    print(f"\nFinal: MSE {end:.4f} (start {start:.4f}); RMSE on the 64 targets {rmse:.3f} m/km")
    print(f"Gate mean over segments: {g.mean():.2f} (min {g.min():.2f}, max {g.max():.2f}); "
          f"1 = vibration, 0 = image")
    ok = end < 0.05 * start
    print("PASS: loss fell close to zero - the model can learn and gradients reach every part."
          if ok else "CHECK: loss did not fall far enough - something is blocking learning.")
    return ok


if __name__ == "__main__":
    self_test()
