#!/usr/bin/env python3
"""Modern Time-Series, GNN, and Uncertainty Quantification Benchmarks.

Runs on the exact same frozen WCN v1.2 splits as Stage 3.1 (Train t<4500, Val 4500<=t<5800,
Test t>=5800 stratified into Overall / Normal-Test / Event-A / Event-B / Recovery).

Models benchmarked with strict auditable convergence (max_epochs=30, patience=6, cosine LR):
  1. Adapted_RNN_GAN     (conditional RNN-GAN probabilistic forecaster)
                              Conditional GRU Generator + Discriminator, K=20 MC sampling
  2. Adapted_DualStream_GAT   (dual-stream edge-attention graph-temporal front-end)
                              Parallel 4-head Graph Attention on 63x63 A(t) + dynamic edge stream
  3. Temporal_Transformer     2-layer causal self-attention encoder on (L=12, C_seq) + context
  4. ST_GNN_GraphSAGE_GRU     2-layer directed GraphSAGE spatial encoder + temporal GRU across L=12
  5. Deep_Ensemble_5          5 independently seeded neural models (gold-standard epistemic UQ)

UQ & Calibration methods benchmarked side-by-side at alpha=0.01 (target coverage 0.99):
  - Uncalibrated
  - Temperature Scaling
  - MC-Dropout (K=20 stochastic passes on Temporal_Transformer; mean + z*std)
  - Deep Ensemble (5 members; mean + z*std AND Ensemble + Heteroscedastic Online ACI)
  - RNN-GAN MC empirical Q99 & mean + z*std [6] AND RNN-GAN + Heteroscedastic Online ACI
  - DualStream_GAT / Transformer / ST_GNN + Heteroscedastic Online ACI

Outputs:
  - Remote routing risk tables: outputs/prediction_calibration/sota_test_risk_tables.npz
  - Local-pull compact summaries: outputs/summary_for_local/{stage3_1c_summary.json,stage3_1c_report.md}
"""

import bz2
import json
import math
import os
import pickle
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
PROC_PATH = os.path.join(ROOT, "data/processed/wcn_features.npz")
RAW_RT_PATH = os.path.join(ROOT, "data/raw/harvard_wcn_v1.2/dataset_meshmon_rt.pkl.bz2")
OUT_PRED = os.path.join(ROOT, "outputs/prediction_calibration")
SUMMARY_DIR = os.path.join(ROOT, "outputs/summary_for_local")
os.makedirs(OUT_PRED, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

SEED = 42
TRAIN_END = 4500
VAL_END = 5800
LOOKBACK = 12
MAX_EPOCHS = 30
PATIENCE = 6
Z_99 = 2.326347874  # Standard normal 99th percentile for one-sided Gaussian upper bound


def set_seeds(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def recall_at_fpr(y_true, y_score, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = int(np.clip(np.searchsorted(fpr, target_fpr, side="right") - 1, 0, len(tpr) - 1))
    return float(tpr[idx])


def eval_prob_metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    has_both = 0 < y_true.sum() < len(y_true)
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else None,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else None,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "ece_uniform": compute_ece(y_true, y_prob, 15),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, 0.05) if has_both else None,
    }


def get_regime_masks(t_arr):
    return {
        "overall": np.ones(len(t_arr), dtype=bool),
        "normal_test": ((t_arr >= 5800) & (t_arr <= 6299)) | ((t_arr >= 6421) & (t_arr <= 7479)),
        "event_A_apr09": (t_arr >= 6300) & (t_arr <= 6420),
        "event_B_apr14": (t_arr >= 7480) & (t_arr <= 7665),
        "recovery": (t_arr >= 7666),
    }


def fit_temperature_scaling(val_logits, val_y):
    """1-parameter temperature scaling minimizing validation NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    y_t = torch.tensor(val_y, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.05, 20.0).item())


def probs_to_logits(p):
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def logits_to_probs(z):
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def compute_sigma(p_cal, delta=0.02):
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    return np.sqrt(p * (1.0 - p)) + delta


def run_online_aci_het(val_p, val_y, test_t, test_p, test_y,
                       alpha_target=0.01, eta=0.005, window=25000, horizon=1):
    sig_val = compute_sigma(val_p)
    sig_test = compute_sigma(test_p)
    val_scores = (val_y.astype(np.float64) - val_p.astype(np.float64)) / sig_val
    buf = deque(val_scores[-window:].tolist(), maxlen=window)
    alpha_t = float(alpha_target)
    pending = {}
    u_out = np.zeros(len(test_p), dtype=np.float32)

    order = np.argsort(test_t, kind="mergesort")
    sorted_t = test_t[order]
    uniq_t, starts, counts = np.unique(sorted_t, return_index=True, return_counts=True)
    for ut, st, cnt in zip(uniq_t, starts, counts):
        step_t = int(ut)
        matured = [k for k in pending if k <= step_t - horizon]
        for mk in sorted(matured):
            sc_m, q_m = pending.pop(mk)
            if len(sc_m) > 0:
                err_m = float(np.mean(sc_m > q_m))
                alpha_t = float(np.clip(alpha_t + eta * (alpha_target - err_m), 0.0005, 0.25))
                buf.extend(sc_m.tolist())
        pos = order[st : st + cnt]
        q_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
        q_t = float(np.quantile(np.fromiter(buf, dtype=np.float64, count=len(buf)), q_level))
        u_out[pos] = (max(0.0, q_t) * sig_test[pos]).astype(np.float32)
        sc_now = (test_y[pos].astype(np.float64) - test_p[pos].astype(np.float64)) / sig_test[pos]
        pending[step_t] = (sc_now, q_t)

    return np.clip(test_p.astype(np.float32) + u_out, 0.0, 1.0), u_out


def eval_upper_bound(y_true, p_base, p_bar, alpha_target=0.01):
    y_true = np.asarray(y_true, dtype=np.float64)
    p_base = np.asarray(p_base, dtype=np.float64)
    p_bar = np.clip(np.asarray(p_bar, dtype=np.float64), 0.0, 1.0)
    u_eff = np.maximum(0.0, p_bar - p_base)
    # One-sided coverage: if y==0 always covered; if y==1 covered when p_bar >= 1.0?
    # Standard conformal upper-bound validity for binary residual: y - p_base <= u_eff <=> y <= p_bar
    # Note: for continuous probability upper bound where y in {0,1}, exact comparison with Stage 3.1 uses
    # (y_true - p_base) <= u_raw; here using p_bar directly vs y_true is strictly tighter if clipped at 1.
    # For fair apples-to-apples comparison across MC-Dropout, Ensemble, RNN-GAN, and ACI, we measure:
    # (a) upper-bound residual coverage: (y_true <= p_bar + 1e-12) for clipped bounds AND
    # (b) unclipped score coverage when u_raw is given. Wait: if p_bar = clip(p + u, 0, 1), then for y=1,
    #     y <= p_bar holds iff p_bar == 1.0 (i.e. p + u >= 1.0), which IS identical to (y - p) <= u!
    covered = (y_true <= p_bar + 1e-9)
    pos_mask = y_true == 1
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "target_coverage": float(1.0 - alpha_target),
        "empirical_coverage": float(covered.mean()),
        "miscoverage_gap": float((1.0 - alpha_target) - covered.mean()),
        "mean_u": float(u_eff.mean()),
        "mean_p_bar": float(p_bar.mean()),
        "p_bar_on_failures_mean": float(p_bar[pos_mask].mean()) if pos_mask.any() else None,
        "high_conf_fail_rate_lt015": float(np.mean(p_bar[pos_mask] < 0.15)) if pos_mask.any() else 0.0,
    }


def eval_upper_bound_with_raw_u(y_true, p_base, p_bar, u_raw, alpha_target=0.01):
    y_true = np.asarray(y_true, dtype=np.float64)
    p_base = np.asarray(p_base, dtype=np.float64)
    p_bar = np.clip(np.asarray(p_bar, dtype=np.float64), 0.0, 1.0)
    u_raw = np.asarray(u_raw, dtype=np.float64)
    covered = (y_true - p_base) <= (u_raw + 1e-12)
    pos_mask = y_true == 1
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "target_coverage": float(1.0 - alpha_target),
        "empirical_coverage": float(covered.mean()),
        "miscoverage_gap": float((1.0 - alpha_target) - covered.mean()),
        "mean_u": float(np.maximum(0.0, u_raw).mean()),
        "mean_p_bar": float(p_bar.mean()),
        "p_bar_on_failures_mean": float(p_bar[pos_mask].mean()) if pos_mask.any() else None,
        "high_conf_fail_rate_lt015": float(np.mean(p_bar[pos_mask] < 0.15)) if pos_mask.any() else 0.0,
    }


# =====================================================================
# GPU Vectorized Edge Batching Helper
# =====================================================================
class GPUEdgeBank:
    def __init__(self, seq_tensor_np, X_tr, t_tr, eid_tr, y_tr,
                 X_va, t_va, eid_va, y_va, X_te, t_te, eid_te, y_te, device):
        self.device = device
        self.seq = torch.from_numpy(seq_tensor_np).to(device)  # (T, E, C) ~210MB
        self.offsets = torch.arange(-(LOOKBACK - 1), 1, device=device, dtype=torch.long)  # [-11..0]

        self.X_tr = torch.from_numpy(X_tr).to(device)
        self.t_tr = torch.from_numpy(t_tr.astype(np.int64)).to(device)
        self.eid_tr = torch.from_numpy(eid_tr.astype(np.int64)).to(device)
        self.y_tr = torch.from_numpy(y_tr.astype(np.float32)).to(device)

        self.X_va = torch.from_numpy(X_va).to(device)
        self.t_va = torch.from_numpy(t_va.astype(np.int64)).to(device)
        self.eid_va = torch.from_numpy(eid_va.astype(np.int64)).to(device)
        self.y_va = torch.from_numpy(y_va.astype(np.float32)).to(device)

        self.X_te = torch.from_numpy(X_te).to(device)
        self.t_te = torch.from_numpy(t_te.astype(np.int64)).to(device)
        self.eid_te = torch.from_numpy(eid_te.astype(np.int64)).to(device)
        self.y_te = torch.from_numpy(y_te.astype(np.float32)).to(device)

    def get_batch(self, split, idx):
        if split == "train":
            ti, ei, xi, yi = self.t_tr[idx], self.eid_tr[idx], self.X_tr[idx], self.y_tr[idx]
        elif split == "val":
            ti, ei, xi, yi = self.t_va[idx], self.eid_va[idx], self.X_va[idx], self.y_va[idx]
        else:
            ti, ei, xi, yi = self.t_te[idx], self.eid_te[idx], self.X_te[idx], self.y_te[idx]
        t_win = ti.unsqueeze(1) + self.offsets.unsqueeze(0)  # (B, L)
        s = self.seq[t_win, ei.unsqueeze(1)]                  # (B, L, C)
        return s, xi, yi

    def size(self, split):
        return len(self.t_tr) if split == "train" else (len(self.t_va) if split == "val" else len(self.t_te))


# =====================================================================
# Model 1: Temporal Transformer (supports MC-Dropout & Temperature Scaling)
# =====================================================================
class TemporalTransformerEdge(nn.Module):
    def __init__(self, seq_dim, tab_dim, d_model=64, nhead=4, num_layers=2, dropout=0.15):
        super().__init__()
        self.in_proj = nn.Linear(seq_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, LOOKBACK, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + 64, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, seq_x, tab_x):
        h = self.in_proj(seq_x) + self.pos_emb
        L = h.size(1)
        mask = torch.triu(torch.ones(L, L, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(h, mask=mask)[:, -1, :]
        t_h = self.tab_proj(tab_x)
        return self.head(torch.cat([h, t_h], dim=1)).squeeze(1)


# =====================================================================
# Model 2: Adapted Conditional RNN-GAN
# =====================================================================
class RNNGANGenerator(nn.Module):
    def __init__(self, seq_dim, tab_dim, noise_dim=16, hidden=64):
        super().__init__()
        self.noise_dim = noise_dim
        self.gru = nn.GRU(seq_dim, hidden, num_layers=2, batch_first=True, dropout=0.15)
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden + tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.gen_head = nn.Sequential(
            nn.Linear(64 + noise_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def encode_ctx(self, seq_x, tab_x):
        _, h = self.gru(seq_x)
        return self.ctx_proj(torch.cat([h[-1], tab_x], dim=1))

    def forward(self, seq_x, tab_x, z=None):
        ctx = self.encode_ctx(seq_x, tab_x)
        if z is None:
            z = torch.randn(ctx.size(0), self.noise_dim, device=ctx.device)
        logits = self.gen_head(torch.cat([ctx, z], dim=1)).squeeze(1)
        return logits, ctx


class RNNGANDiscriminator(nn.Module):
    def __init__(self, ctx_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim + 1, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, ctx, y_val):
        return self.net(torch.cat([ctx, y_val.unsqueeze(1)], dim=1)).squeeze(1)


def train_and_eval_rnngan(bank, seq_dim, tab_dim, device, mc_samples=20):
    t0 = time.time()
    set_seeds(SEED + 101)
    G = RNNGANGenerator(seq_dim, tab_dim).to(device)
    D = RNNGANDiscriminator(ctx_dim=64).to(device)
    opt_G = torch.optim.AdamW(G.parameters(), lr=2e-3, weight_decay=1e-4)
    opt_D = torch.optim.AdamW(D.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=MAX_EPOCHS)

    n_tr = bank.size("train")
    bs = 4096
    best_val_loss = float("inf")
    best_state = None
    best_ep = 0
    no_imp = 0
    history = []

    for ep in range(1, MAX_EPOCHS + 1):
        G.train()
        D.train()
        perm = torch.randperm(n_tr, device=device)
        tr_bce_sum = 0.0
        tr_d_sum = 0.0
        n_batches = 0
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            sx, tx, yy = bank.get_batch("train", idx)

            # 1) Update Discriminator
            with torch.no_grad():
                fake_logits, ctx_det = G(sx, tx)
                fake_p = torch.sigmoid(fake_logits)
            d_real = D(ctx_det, yy)
            d_fake = D(ctx_det, fake_p)
            loss_D = 0.5 * (
                F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
                + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
            )
            opt_D.zero_grad(set_to_none=True)
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 2.0)
            opt_D.step()

            # 2) Update Generator (supervised BCE + adversarial realism loss)
            gen_logits, ctx = G(sx, tx)
            gen_p = torch.sigmoid(gen_logits)
            bce = F.binary_cross_entropy_with_logits(gen_logits, yy)
            adv = F.binary_cross_entropy_with_logits(D(ctx.detach(), gen_p), torch.ones_like(gen_p))
            loss_G = bce + 0.05 * adv
            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 2.0)
            opt_G.step()

            tr_bce_sum += float(bce.item())
            tr_d_sum += float(loss_D.item())
            n_batches += 1
        sched_G.step()

        # Validation (K=8 fast MC during early stopping)
        G.eval()
        va_preds = []
        n_va = bank.size("val")
        with torch.no_grad():
            for st in range(0, n_va, 8192):
                idx = torch.arange(st, min(st + 8192, n_va), device=device)
                sx, tx, _ = bank.get_batch("val", idx)
                ctx = G.encode_ctx(sx, tx)
                ps = []
                for _ in range(8):
                    z = torch.randn(ctx.size(0), G.noise_dim, device=device)
                    ps.append(torch.sigmoid(G.gen_head(torch.cat([ctx, z], dim=1)).squeeze(1)))
                va_preds.append(torch.stack(ps, dim=0).mean(dim=0).cpu().numpy())
        p_va = np.concatenate(va_preds)
        y_va_np = bank.y_va.cpu().numpy()
        v_loss = float(log_loss(y_va_np, np.clip(p_va, 1e-6, 1 - 1e-6), labels=[0, 1]))
        v_ap = float(average_precision_score(y_va_np, p_va))
        history.append({"epoch": ep, "train_bce": round(tr_bce_sum / n_batches, 5),
                        "train_d_loss": round(tr_d_sum / n_batches, 5),
                        "val_loss": round(v_loss, 5), "val_ap": round(v_ap, 4)})
        if v_loss < best_val_loss - 1e-5:
            best_val_loss = v_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in G.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    G.load_state_dict(best_state)
    G.eval()

    def predict_mc(split, K=mc_samples):
        n_s = bank.size(split)
        means, stds, q99s = [], [], []
        t_inf0 = time.time()
        with torch.no_grad():
            for st in range(0, n_s, 8192):
                idx = torch.arange(st, min(st + 8192, n_s), device=device)
                sx, tx, _ = bank.get_batch(split, idx)
                ctx = G.encode_ctx(sx, tx)
                samples = []
                for _ in range(K):
                    z = torch.randn(ctx.size(0), G.noise_dim, device=device)
                    samples.append(torch.sigmoid(G.gen_head(torch.cat([ctx, z], dim=1)).squeeze(1)))
                S = torch.stack(samples, dim=0)  # (K, B)
                means.append(S.mean(dim=0).cpu().numpy())
                stds.append(S.std(dim=0).cpu().numpy())
                q99s.append(torch.quantile(S, 0.99, dim=0).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_sec = time.time() - t_inf0
        return np.concatenate(means).astype(np.float32), np.concatenate(stds).astype(np.float32), np.concatenate(q99s).astype(np.float32), inf_sec

    va_mean, va_std, va_q99, _ = predict_mc("val")
    te_mean, te_std, te_q99, inf_sec = predict_mc("test")
    ms_per_snap = 1000.0 * inf_sec / 2130.0
    print(f"  [Adapted_RNN_GAN] best_ep={best_ep}/{len(history)} val_loss={best_val_loss:.5f} "
          f"test_ap={average_precision_score(bank.y_te.cpu().numpy(), te_mean):.4f} "
          f"train_s={time.time()-t0:.1f}s inf={ms_per_snap:.3f}ms/snap", flush=True)
    return {
        "val_mean": va_mean, "val_std": va_std, "val_q99": va_q99,
        "test_mean": te_mean, "test_std": te_std, "test_q99": te_q99,
        "convergence": {"best_epoch": best_ep, "stopped_epoch": len(history), "best_val_loss": round(best_val_loss, 5), "history": history},
        "train_time_sec": round(time.time() - t0, 1),
        "inference_ms_per_snapshot": round(ms_per_snap, 4),
    }


# =====================================================================
# Generic Edge Neural Trainer (Transformer & Deep Ensemble members)
# =====================================================================
def train_edge_model(model, name, bank, device, seed=SEED, lr=2e-3, bs=4096):
    t0 = time.time()
    set_seeds(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    n_tr = bank.size("train")
    n_va = bank.size("val")
    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0
    history = []

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        nb = 0
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            sx, tx, yy = bank.get_batch("train", idx)
            opt.zero_grad(set_to_none=True)
            logits = model(sx, tx)
            loss = F.binary_cross_entropy_with_logits(logits, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        va_logits_list = []
        with torch.no_grad():
            for st in range(0, n_va, 8192):
                idx = torch.arange(st, min(st + 8192, n_va), device=device)
                sx, tx, _ = bank.get_batch("val", idx)
                va_logits_list.append(model(sx, tx).cpu().numpy())
        va_logits = np.concatenate(va_logits_list)
        va_p = logits_to_probs(va_logits)
        y_va_np = bank.y_va.cpu().numpy()
        v_loss = float(log_loss(y_va_np, np.clip(va_p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        v_ap = float(average_precision_score(y_va_np, va_p))
        history.append({"epoch": ep, "train_loss": round(tr_loss_sum / nb, 5),
                        "val_loss": round(v_loss, 5), "val_ap": round(v_ap, 4)})
        if v_loss < best_val_loss - 1e-5:
            best_val_loss = v_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    def predict_logits(split):
        n_s = bank.size(split)
        outs = []
        t_inf0 = time.time()
        with torch.no_grad():
            for st in range(0, n_s, 8192):
                idx = torch.arange(st, min(st + 8192, n_s), device=device)
                sx, tx, _ = bank.get_batch(split, idx)
                outs.append(model(sx, tx).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        return np.concatenate(outs).astype(np.float32), time.time() - t_inf0

    va_logits, _ = predict_logits("val")
    te_logits, inf_sec = predict_logits("test")
    ms_per_snap = 1000.0 * inf_sec / 2130.0
    print(f"  [{name}] best_ep={best_ep}/{len(history)} val_loss={best_val_loss:.5f} "
          f"test_ap={average_precision_score(bank.y_te.cpu().numpy(), logits_to_probs(te_logits)):.4f} "
          f"train_s={time.time()-t0:.1f}s inf={ms_per_snap:.3f}ms/snap", flush=True)
    return model, {
        "val_logits": va_logits, "test_logits": te_logits,
        "val_probs": logits_to_probs(va_logits), "test_probs": logits_to_probs(te_logits),
        "convergence": {"best_epoch": best_ep, "stopped_epoch": len(history), "best_val_loss": round(best_val_loss, 5), "history": history},
        "train_time_sec": round(time.time() - t0, 1),
        "inference_ms_per_snapshot": round(ms_per_snap, 4),
    }


def run_mc_dropout(model, bank, device, K=20):
    """MC-Dropout: enable Dropout layers during inference."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    def predict_mc(split):
        n_s = bank.size(split)
        means, stds = [], []
        t_inf0 = time.time()
        with torch.no_grad():
            for st in range(0, n_s, 8192):
                idx = torch.arange(st, min(st + 8192, n_s), device=device)
                sx, tx, _ = bank.get_batch(split, idx)
                ps = [torch.sigmoid(model(sx, tx)) for _ in range(K)]
                S = torch.stack(ps, dim=0)
                means.append(S.mean(dim=0).cpu().numpy())
                stds.append(S.std(dim=0).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        return np.concatenate(means).astype(np.float32), np.concatenate(stds).astype(np.float32), time.time() - t_inf0

    va_m, va_s, _ = predict_mc("val")
    te_m, te_s, inf_s = predict_mc("test")
    model.eval()
    return va_m, va_s, te_m, te_s, round(1000.0 * inf_s / 2130.0, 4)


# =====================================================================
# Model 3: Adapted Dual-Stream GAT-Temporal
# Model 4: ST-GNN (Directed GraphSAGE + Temporal GRU)
# =====================================================================
class DenseMultiHeadGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.15):
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.d_k = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.d_k) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.d_k) * 0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, H, A_bool):
        # H: (B, N, F), A_bool: (B, N, N)
        B, N, _ = H.shape
        Wh = self.W(H).view(B, N, self.heads, self.d_k).transpose(1, 2)  # (B, H, N, d_k)
        e_src = (Wh * self.a_src[None, :, None, :]).sum(-1)  # (B, H, N)
        e_dst = (Wh * self.a_dst[None, :, None, :]).sum(-1)  # (B, H, N)
        e = F.leaky_relu(e_src.unsqueeze(-1) + e_dst.unsqueeze(-2), 0.2)  # (B, H, N, N)
        # Add self-loops so isolated nodes don't produce NaN softmax
        eye = torch.eye(N, device=H.device, dtype=torch.bool).unsqueeze(0)
        mask = (A_bool | A_bool.transpose(1, 2) | eye).unsqueeze(1)  # (B, 1, N, N)
        e = e.masked_fill(~mask, -1e9)
        attn = self.drop(F.softmax(e, dim=-1))
        out = torch.matmul(attn, Wh).transpose(1, 2).contiguous().view(B, N, -1)
        return F.elu(out)


class AdaptedDualStreamGAT(nn.Module):
    """Dual-Stream GAT-Temporal edge-attention graph-temporal encoder.
    Stream 1: 2-layer multi-head GAT over snapshot directed topology A(t) + node states.
    Stream 2: Dynamic edge state stream over full 76-dim edge/telemetry/BMX6 features.
    Cross-stream attention gate fuses structural + dynamic embeddings to predict edge risk.
    """
    def __init__(self, node_dim, edge_dim, hid=64, dropout=0.15):
        super().__init__()
        self.node_in = nn.Sequential(nn.Linear(node_dim, hid), nn.LayerNorm(hid), nn.GELU())
        self.gat1 = DenseMultiHeadGATLayer(hid, hid, heads=4, dropout=dropout)
        self.gat2 = DenseMultiHeadGATLayer(hid, hid, heads=4, dropout=dropout)
        self.edge_stream = nn.Sequential(
            nn.Linear(edge_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, hid),
            nn.GELU(),
        )
        self.struct_proj = nn.Sequential(nn.Linear(hid * 3, hid), nn.LayerNorm(hid), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(hid * 2, hid), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.Linear(hid * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, node_x, adj_b, edge_b_idx, edge_u, edge_v, edge_feat):
        # node_x: (B, N, Fn), adj_b: (B, N, N)
        h = self.node_in(node_x)
        h = h + self.gat1(h, adj_b)
        h = h + self.gat2(h, adj_b)
        hu = h[edge_b_idx, edge_u]
        hv = h[edge_b_idx, edge_v]
        s_struct = self.struct_proj(torch.cat([hu, hv, hu - hv], dim=1))
        s_dyn = self.edge_stream(edge_feat)
        g = self.gate(torch.cat([s_struct, s_dyn], dim=1))
        fused = torch.cat([g * s_struct + (1.0 - g) * s_dyn, s_struct * s_dyn], dim=1)
        return self.head(fused).squeeze(1)


class DirectedGraphSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.15):
        super().__init__()
        self.lin = nn.Linear(in_dim * 3, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, H, A_f):
        # H: (B, N, F), A_f: (B, N, N) float
        deg_out = A_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        deg_in = A_f.transpose(1, 2).sum(dim=-1, keepdim=True).clamp(min=1.0)
        nbr_out = torch.bmm(A_f, H) / deg_out
        nbr_in = torch.bmm(A_f.transpose(1, 2), H) / deg_in
        out = self.lin(torch.cat([H, nbr_out, nbr_in], dim=-1))
        return self.drop(F.gelu(self.norm(out)))


class STGNNGraphSAGEGRU(nn.Module):
    """Spatiotemporal GNN (Directed GraphSAGE + Temporal GRU across L=6 snapshot window)."""
    def __init__(self, node_dim, edge_dim, hid=48, dropout=0.15):
        super().__init__()
        self.sage1 = DirectedGraphSAGELayer(node_dim, hid, dropout)
        self.sage2 = DirectedGraphSAGELayer(hid, hid, dropout)
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hid * 3 + 64, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, node_seq, adj_seq, edge_b_idx, edge_u, edge_v, edge_feat):
        # node_seq: (B, L_g, N, Fn), adj_seq: (B, L_g, N, N)
        B, Lg, N, Fn = node_seq.shape
        H = node_seq.reshape(B * Lg, N, Fn)
        A = adj_seq.reshape(B * Lg, N, N).float()
        H = self.sage1(H, A)
        H = H + self.sage2(H, A)
        # (B, Lg, N, hid) -> (B*N, Lg, hid)
        H_t = H.view(B, Lg, N, -1).permute(0, 2, 1, 3).reshape(B * N, Lg, -1)
        _, h_last = self.gru(H_t)
        Z = h_last[-1].view(B, N, -1)  # (B, N, hid)
        zu = Z[edge_b_idx, edge_u]
        zv = Z[edge_b_idx, edge_v]
        ef = self.edge_proj(edge_feat)
        return self.head(torch.cat([zu, zv, zu - zv, ef], dim=1)).squeeze(1)


def build_snapshot_node_tensors(data, adj_all):
    """Build dense (T, N, Fn) node feature tensor with train-only scaling from node_X."""
    T, N, _ = adj_all.shape
    node_X = data["node_X"]
    node_t = data["node_t"]
    node_v = data["node_v"]
    Fn = node_X.shape[1]

    scaler = StandardScaler()
    scaler.fit(node_X[node_t < TRAIN_END])
    node_X_s = np.clip(scaler.transform(node_X), -10.0, 10.0).astype(np.float32)

    dense_node = np.zeros((T, N, Fn + 1), dtype=np.float32)
    dense_node[node_t, node_v, :Fn] = node_X_s
    dense_node[node_t, node_v, Fn] = 1.0  # active node indicator
    return dense_node


def train_snapshot_gnn(model, name, dense_node, adj_all, X_s, t_arr, u_arr, v_arr, y_arr,
                       device, temporal_win=1, bs_snaps=64, lr=2e-3):
    t0 = time.time()
    set_seeds(SEED + (201 if temporal_win == 1 else 301))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    dense_node_t = torch.from_numpy(dense_node).to(device)
    adj_t = torch.from_numpy(adj_all).to(device)
    X_gpu = torch.from_numpy(X_s).to(device)
    u_gpu = torch.from_numpy(u_arr.astype(np.int64)).to(device)
    v_gpu = torch.from_numpy(v_arr.astype(np.int64)).to(device)
    y_gpu = torch.from_numpy(y_arr.astype(np.float32)).to(device)

    # Group edge row indices by timestamp t
    order = np.argsort(t_arr, kind="mergesort")
    sorted_t = t_arr[order]
    uniq_t, starts, counts = np.unique(sorted_t, return_index=True, return_counts=True)
    t_to_slice = {int(ut): torch.from_numpy(order[st : st + cnt]).to(device) for ut, st, cnt in zip(uniq_t, starts, counts)}

    tr_ts = [int(x) for x in uniq_t if x < TRAIN_END]
    va_ts = [int(x) for x in uniq_t if TRAIN_END <= x < VAL_END]
    te_ts = [int(x) for x in uniq_t if x >= VAL_END]

    def forward_snap_batch(ts_batch):
        b_indices = []
        row_indices = []
        for bi, ti in enumerate(ts_batch):
            rows = t_to_slice[ti]
            row_indices.append(rows)
            b_indices.append(torch.full((len(rows),), bi, device=device, dtype=torch.long))
        rows_cat = torch.cat(row_indices)
        b_cat = torch.cat(b_indices)
        eu = u_gpu[rows_cat]
        ev = v_gpu[rows_cat]
        ef = X_gpu[rows_cat]
        yy = y_gpu[rows_cat]
        ts_tensor = torch.tensor(ts_batch, device=device, dtype=torch.long)
        if temporal_win == 1:
            logits = model(dense_node_t[ts_tensor], adj_t[ts_tensor], b_cat, eu, ev, ef)
        else:
            offs = torch.arange(-(temporal_win - 1), 1, device=device, dtype=torch.long)
            tw = ts_tensor.unsqueeze(1) + offs.unsqueeze(0)  # (B, Lg)
            logits = model(dense_node_t[tw], adj_t[tw], b_cat, eu, ev, ef)
        return logits, yy, rows_cat

    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0
    history = []

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = np.random.permutation(tr_ts)
        tr_loss_sum = 0.0
        nb = 0
        for st in range(0, len(perm), bs_snaps):
            ts_b = perm[st : st + bs_snaps].tolist()
            opt.zero_grad(set_to_none=True)
            logits, yy, _ = forward_snap_batch(ts_b)
            loss = F.binary_cross_entropy_with_logits(logits, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            nb += 1
        sched.step()

        # Validation
        model.eval()
        va_logits_buf = np.zeros(len(t_arr), dtype=np.float32)
        va_mask = (t_arr >= TRAIN_END) & (t_arr < VAL_END)
        with torch.no_grad():
            for st in range(0, len(va_ts), bs_snaps):
                ts_b = va_ts[st : st + bs_snaps]
                logits, _, rows_cat = forward_snap_batch(ts_b)
                va_logits_buf[rows_cat.cpu().numpy()] = logits.cpu().numpy()
        va_p = logits_to_probs(va_logits_buf[va_mask])
        y_va_np = y_arr[va_mask]
        v_loss = float(log_loss(y_va_np, np.clip(va_p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        v_ap = float(average_precision_score(y_va_np, va_p))
        history.append({"epoch": ep, "train_loss": round(tr_loss_sum / nb, 5),
                        "val_loss": round(v_loss, 5), "val_ap": round(v_ap, 4)})
        if v_loss < best_val_loss - 1e-5:
            best_val_loss = v_loss
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    def predict_split(ts_list, mask):
        buf = np.zeros(len(t_arr), dtype=np.float32)
        t_inf0 = time.time()
        with torch.no_grad():
            for st in range(0, len(ts_list), bs_snaps):
                ts_b = ts_list[st : st + bs_snaps]
                logits, _, rows_cat = forward_snap_batch(ts_b)
                buf[rows_cat.cpu().numpy()] = logits.cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return buf[mask], time.time() - t_inf0

    va_mask = (t_arr >= TRAIN_END) & (t_arr < VAL_END)
    te_mask = t_arr >= VAL_END
    va_logits, _ = predict_split(va_ts, va_mask)
    te_logits, inf_sec = predict_split(te_ts, te_mask)
    ms_per_snap = 1000.0 * inf_sec / max(1, len(te_ts))
    print(f"  [{name}] best_ep={best_ep}/{len(history)} val_loss={best_val_loss:.5f} "
          f"test_ap={average_precision_score(y_arr[te_mask], logits_to_probs(te_logits)):.4f} "
          f"train_s={time.time()-t0:.1f}s inf={ms_per_snap:.3f}ms/snap", flush=True)
    return {
        "val_logits": va_logits, "test_logits": te_logits,
        "val_probs": logits_to_probs(va_logits), "test_probs": logits_to_probs(te_logits),
        "convergence": {"best_epoch": best_ep, "stopped_epoch": len(history), "best_val_loss": round(best_val_loss, 5), "history": history},
        "train_time_sec": round(time.time() - t0, 1),
        "inference_ms_per_snapshot": round(ms_per_snap, 4),
    }


def main():
    t0_all = time.time()
    set_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3.1c] Device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)

    data = np.load(PROC_PATH, allow_pickle=False)
    X = data["X"]
    t = data["t"]
    eid = data["eid"]
    u = data["u"]
    v = data["v"]
    y_all = data["y_all_H1"]
    seq_tensor = data["seq_tensor"]

    m_tr = t < TRAIN_END
    m_va = (t >= TRAIN_END) & (t < VAL_END)
    m_te = t >= VAL_END

    scaler = StandardScaler()
    scaler.fit(X[m_tr])
    X_s = np.clip(scaler.transform(X), -10.0, 10.0).astype(np.float32)

    bank = GPUEdgeBank(
        seq_tensor,
        X_s[m_tr], t[m_tr], eid[m_tr], y_all[m_tr],
        X_s[m_va], t[m_va], eid[m_va], y_all[m_va],
        X_s[m_te], t[m_te], eid[m_te], y_all[m_te],
        device
    )
    y_va = y_all[m_va]
    y_te = y_all[m_te]
    t_te = t[m_te]
    regimes = get_regime_masks(t_te)

    # Load raw adj matrices for GAT / ST-GNN
    with bz2.open(RAW_RT_PATH, "rb") as f:
        rt_dict = pickle.load(f)
    adj_all = np.stack([np.asarray(a, dtype=np.bool_) for a in rt_dict["adj"]], axis=0)
    for i in range(adj_all.shape[1]):
        adj_all[:, i, i] = False
    dense_node = build_snapshot_node_tensors(data, adj_all)

    summary = {
                "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "models": {},
        "uq_comparison_alpha001": {},
    }

    # 1. Adapted RNN-GAN [6]
    print("[1/5] Training Adapted_RNN_GAN [6]...", flush=True)
    rnngan = train_and_eval_rnngan(bank, seq_tensor.shape[2], X_s.shape[1], device, mc_samples=20)

    # 2. Temporal Transformer + Temperature Scaling + MC-Dropout
    print("[2/5] Training Temporal_Transformer...", flush=True)
    tf_model, tf_res = train_edge_model(
        TemporalTransformerEdge(seq_tensor.shape[2], X_s.shape[1]),
        "Temporal_Transformer", bank, device, seed=SEED + 1
    )
    print("  [MC-Dropout] Running K=20 stochastic passes on Temporal_Transformer...", flush=True)
    mcd_va_m, mcd_va_s, mcd_te_m, mcd_te_s, mcd_ms = run_mc_dropout(tf_model, bank, device, K=20)

    # 3. Adapted Dual-Stream GAT-Temporal [5]
    print("[3/5] Training Adapted_DualStream_GAT [5]...", flush=True)
    gat_res = train_snapshot_gnn(
        AdaptedDualStreamGAT(dense_node.shape[2], X_s.shape[1]),
        "Adapted_DualStream_GAT",
        dense_node, adj_all, X_s, t, u, v, y_all, device, temporal_win=1
    )

    # 4. ST-GNN (Directed GraphSAGE + Temporal GRU)
    print("[4/5] Training ST_GNN_GraphSAGE_GRU...", flush=True)
    stgnn_res = train_snapshot_gnn(
        STGNNGraphSAGEGRU(dense_node.shape[2], X_s.shape[1]),
        "ST_GNN_GraphSAGE_GRU",
        dense_node, adj_all, X_s, t, u, v, y_all, device, temporal_win=6
    )

    # 5. Deep Ensemble (5 independently seeded Temporal_Transformer models)
    print("[5/5] Training Deep_Ensemble (5 independent Temporal_Transformer members)...", flush=True)
    ens_va_list = [tf_res["val_probs"]]
    ens_te_list = [tf_res["test_probs"]]
    ens_conv = [tf_res["convergence"]]
    ens_time = tf_res["train_time_sec"]
    ens_inf = tf_res["inference_ms_per_snapshot"]
    for m_i in range(2, 6):
        _, m_res = train_edge_model(
            TemporalTransformerEdge(seq_tensor.shape[2], X_s.shape[1]),
            f"DeepEnsemble_m{m_i}", bank, device, seed=SEED + m_i * 17
        )
        ens_va_list.append(m_res["val_probs"])
        ens_te_list.append(m_res["test_probs"])
        ens_conv.append(m_res["convergence"])
        ens_time += m_res["train_time_sec"]
        ens_inf += m_res["inference_ms_per_snapshot"]

    ens_va_stack = np.stack(ens_va_list, axis=0)
    ens_te_stack = np.stack(ens_te_list, axis=0)
    ens_va_mean = ens_va_stack.mean(axis=0).astype(np.float32)
    ens_va_std = ens_va_stack.std(axis=0).astype(np.float32)
    ens_te_mean = ens_te_stack.mean(axis=0).astype(np.float32)
    ens_te_std = ens_te_stack.std(axis=0).astype(np.float32)

    # Evaluate all models (uncalibrated + Temperature Scaling)
    model_entries = [
        ("Adapted_RNN_GAN", rnngan["val_mean"], rnngan["test_mean"], probs_to_logits(rnngan["val_mean"]), probs_to_logits(rnngan["test_mean"]), rnngan["convergence"], rnngan["train_time_sec"], rnngan["inference_ms_per_snapshot"]),
        ("Adapted_DualStream_GAT", gat_res["val_probs"], gat_res["test_probs"], gat_res["val_logits"], gat_res["test_logits"], gat_res["convergence"], gat_res["train_time_sec"], gat_res["inference_ms_per_snapshot"]),
        ("Temporal_Transformer", tf_res["val_probs"], tf_res["test_probs"], tf_res["val_logits"], tf_res["test_logits"], tf_res["convergence"], tf_res["train_time_sec"], tf_res["inference_ms_per_snapshot"]),
        ("ST_GNN_GraphSAGE_GRU", stgnn_res["val_probs"], stgnn_res["test_probs"], stgnn_res["val_logits"], stgnn_res["test_logits"], stgnn_res["convergence"], stgnn_res["train_time_sec"], stgnn_res["inference_ms_per_snapshot"]),
        ("Deep_Ensemble_5", ens_va_mean, ens_te_mean, probs_to_logits(ens_va_mean), probs_to_logits(ens_te_mean), {"members_best_epochs": [c["best_epoch"] for c in ens_conv], "members_stopped_epochs": [c["stopped_epoch"] for c in ens_conv]}, round(ens_time, 1), round(ens_inf, 4)),
    ]

    temp_scaled_cache = {}
    for mname, vp, tp, vl, tl, conv, t_sec, inf_ms in model_entries:
        temp_opt = fit_temperature_scaling(vl, y_va)
        vp_ts = logits_to_probs(vl / temp_opt)
        tp_ts = logits_to_probs(tl / temp_opt)
        temp_scaled_cache[mname] = (vp_ts, tp_ts, temp_opt)

        summary["models"][mname] = {
            "train_time_sec": t_sec,
            "inference_ms_per_snapshot": inf_ms,
            "temperature_T": round(temp_opt, 4),
            "convergence": conv,
            "val_uncal": eval_prob_metrics(y_va, vp),
            "test_uncal_overall": eval_prob_metrics(y_te, tp),
            "test_temp_scaled_overall": eval_prob_metrics(y_te, tp_ts),
            "test_uncal_regimes": {r: eval_prob_metrics(y_te[rm], tp[rm]) for r, rm in regimes.items() if r != "overall"},
            "test_temp_scaled_regimes": {r: eval_prob_metrics(y_te[rm], tp_ts[rm]) for r, rm in regimes.items() if r != "overall"},
        }

    # Unified UQ Upper-Bound Comparison at alpha=0.01 (target coverage 0.99)
    # Compare raw epistemic/generative UQ bounds vs Heteroscedastic Online ACI
    uq_methods = {}

    # A. RNN-GAN [6] uncalibrated MC empirical Q99 & Gaussian mean + 2.326*std
    rnngan_pbar_z99 = np.clip(rnngan["test_mean"] + Z_99 * rnngan["test_std"], 0.0, 1.0)
    uq_methods["RNN_GAN_MC_Q99_uncal"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], rnngan["test_mean"][rm], rnngan["test_q99"][rm],
                                       np.maximum(0.0, rnngan["test_q99"][rm] - rnngan["test_mean"][rm]), 0.01)
        for r, rm in regimes.items()
    }
    uq_methods["RNN_GAN_MC_Gaussian99_uncal"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], rnngan["test_mean"][rm], rnngan_pbar_z99[rm],
                                       Z_99 * rnngan["test_std"][rm], 0.01)
        for r, rm in regimes.items()
    }

    # B. RNN-GAN + Temp Scaling + Heteroscedastic Online ACI
    vp_rg, tp_rg, _ = temp_scaled_cache["Adapted_RNN_GAN"]
    pbar_rg_aci, u_rg_aci = run_online_aci_het(vp_rg, y_va, t_te, tp_rg, y_te, alpha_target=0.01, eta=0.005)
    uq_methods["RNN_GAN_plus_OnlineACI"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], tp_rg[rm], pbar_rg_aci[rm], u_rg_aci[rm], 0.01)
        for r, rm in regimes.items()
    }

    # C. MC-Dropout (K=20) uncalibrated mean + 2.326*std
    mcd_pbar_z99 = np.clip(mcd_te_m + Z_99 * mcd_te_s, 0.0, 1.0)
    uq_methods["MC_Dropout_Gaussian99_uncal"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], mcd_te_m[rm], mcd_pbar_z99[rm], Z_99 * mcd_te_s[rm], 0.01)
        for r, rm in regimes.items()
    }

    # D. Deep Ensemble (5 members) uncalibrated mean + 2.326*std
    ens_pbar_z99 = np.clip(ens_te_mean + Z_99 * ens_te_std, 0.0, 1.0)
    uq_methods["DeepEnsemble_Gaussian99_uncal"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], ens_te_mean[rm], ens_pbar_z99[rm], Z_99 * ens_te_std[rm], 0.01)
        for r, rm in regimes.items()
    }

    # E. Deep Ensemble + Temp Scaling + Heteroscedastic Online ACI
    vp_en, tp_en, _ = temp_scaled_cache["Deep_Ensemble_5"]
    pbar_en_aci, u_en_aci = run_online_aci_het(vp_en, y_va, t_te, tp_en, y_te, alpha_target=0.01, eta=0.005)
    uq_methods["DeepEnsemble_plus_OnlineACI"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], tp_en[rm], pbar_en_aci[rm], u_en_aci[rm], 0.01)
        for r, rm in regimes.items()
    }

    # F. DualStream GAT + Temp Scaling + Heteroscedastic Online ACI
    vp_ga, tp_ga, _ = temp_scaled_cache["Adapted_DualStream_GAT"]
    pbar_ga_aci, u_ga_aci = run_online_aci_het(vp_ga, y_va, t_te, tp_ga, y_te, alpha_target=0.01, eta=0.005)
    uq_methods["DualStream_GAT_plus_OnlineACI"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], tp_ga[rm], pbar_ga_aci[rm], u_ga_aci[rm], 0.01)
        for r, rm in regimes.items()
    }

    # G. ST-GNN + Temp Scaling + Heteroscedastic Online ACI
    vp_st, tp_st, _ = temp_scaled_cache["ST_GNN_GraphSAGE_GRU"]
    pbar_st_aci, u_st_aci = run_online_aci_het(vp_st, y_va, t_te, tp_st, y_te, alpha_target=0.01, eta=0.005)
    uq_methods["ST_GNN_plus_OnlineACI"] = {
        r: eval_upper_bound_with_raw_u(y_te[rm], tp_st[rm], pbar_st_aci[rm], u_st_aci[rm], 0.01)
        for r, rm in regimes.items()
    }

    summary["uq_comparison_alpha001"] = uq_methods
    summary["mc_dropout_inference_ms_per_snapshot"] = mcd_ms
    summary["total_runtime_sec"] = round(time.time() - t0_all, 1)

    # Export SOTA test-period risk tables for Stage 3.2/3.3 routing benchmarks
    sota_risk_path = os.path.join(OUT_PRED, "sota_test_risk_tables.npz")
    np.savez_compressed(
        sota_risk_path,
        t_te=t_te.astype(np.int32),
        u_te=u[m_te].astype(np.int16),
        v_te=v[m_te].astype(np.int16),
        rnngan_p_mean=rnngan["test_mean"].astype(np.float32),
        rnngan_p_std=rnngan["test_std"].astype(np.float32),
        rnngan_p_bar_q99=rnngan["test_q99"].astype(np.float32),
        rnngan_p_bar_z99=rnngan_pbar_z99.astype(np.float32),
        rnngan_p_bar_aci=pbar_rg_aci.astype(np.float32),
        gat_p_ts=tp_ga.astype(np.float32),
        gat_p_bar_aci=pbar_ga_aci.astype(np.float32),
        stgnn_p_ts=tp_st.astype(np.float32),
        stgnn_p_bar_aci=pbar_st_aci.astype(np.float32),
        ens_p_mean=ens_te_mean.astype(np.float32),
        ens_p_bar_z99=ens_pbar_z99.astype(np.float32),
        ens_p_bar_aci=pbar_en_aci.astype(np.float32),
    )
    print(f"[Saved] {sota_risk_path} ({os.path.getsize(sota_risk_path)/1e6:.2f} MB)", flush=True)

    # Save JSON + Markdown report for local sync
    sum_json = os.path.join(SUMMARY_DIR, "stage3_1c_summary.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# Summary: Modern Time-Series, GNN, and UQ Benchmarks",
        "",
        f"- GPU: `{summary['gpu_name']}` | Runtime: `{summary['total_runtime_sec']}s`",
        f"- Strict convergence budget: `max_epochs={MAX_EPOCHS}`, `patience={PATIENCE}` on Val LogLoss",
        "",
        "## 1. Front-End Model Comparison (Test Overall, pos=2.10%)",
        "",
        "| Model | Best/Stop Ep | Val AP | Test PR-AUC | Test ROC-AUC | Uncal Brier | Uncal ECE | Temp-Scaled ECE (T) | Inf (ms/snap) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, mres in summary["models"].items():
        c = mres["convergence"]
        ep_str = f"{c['best_epoch']}/{c['stopped_epoch']}" if "best_epoch" in c else f"med {int(np.median(c['members_best_epochs']))}"
        u_m = mres["test_uncal_overall"]
        ts_m = mres["test_temp_scaled_overall"]
        md.append(
            f"| {mname} | {ep_str} | {mres['val_uncal']['pr_auc']:.4f} | {u_m['pr_auc']:.4f} | {u_m['roc_auc']:.4f} | "
            f"{u_m['brier']:.5f} | {u_m['ece_uniform']:.5f} | {ts_m['ece_uniform']:.5f} (T={mres['temperature_T']:.2f}) | {mres['inference_ms_per_snapshot']:.3f} |"
        )

    md.extend([
        "",
        "## 2. Uncertainty Quantification Upper-Bound Comparison (alpha=0.01 -> target coverage 0.9900)",
        "",
        "| UQ Method | Overall Cov (Gap) | Normal Mean u | Event-A Cov | Event-B Cov (Gap) | Event-B Mean u | Event-B HC-Fail (<0.15) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for uq_name, uq_res in summary["uq_comparison_alpha001"].items():
        ov = uq_res["overall"]
        nm = uq_res["normal_test"]
        ea = uq_res["event_A_apr09"]
        eb = uq_res["event_B_apr14"]
        md.append(
            f"| {uq_name} | {ov['empirical_coverage']:.4f} ({ov['miscoverage_gap']:+.4f}) | {nm['mean_u']:.4f} | "
            f"{ea['empirical_coverage']:.4f} | {eb['empirical_coverage']:.4f} ({eb['miscoverage_gap']:+.4f}) | "
            f"{eb['mean_u']:.4f} | {eb['high_conf_fail_rate_lt015']:.4f} |"
        )

    sum_md = os.path.join(SUMMARY_DIR, "stage3_1c_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
