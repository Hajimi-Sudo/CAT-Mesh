#!/usr/bin/env python3
"""Stage 3.1d: Diagnosis-Driven Innovative Architecture — AT-MeshNet-PLR & CAT-Mesh (Remote GPU).

Directly engineered from Stage 3.1 + Stage 3.1c SOTA failure-mode diagnosis:
  1. Avoids brittle multi-hop GNN spatial aggregation (which caused ST-GNN to crash from
     0.5950 Val AP -> 0.4955 Test AP under Event A/B topology drift).
  2. Injects 12-step causal DUAL-ENDPOINT NODE TELEMETRY SEQUENCES (u & v) alongside
     bidirectional edge (u,v)/(v,u) dynamics into a multi-scale gated temporal encoder.
  3. Uses Periodic-Linear-ReLU (PLR) numerical embeddings
     for heavy-tailed skewed router telemetry & BMX6 metrics.
  4. Combines standalone AT-MeshNet-PLR with enhanced asymmetric GBDT via a strict
     Val-only 4-parameter logit-space residual fusion (CAT-Mesh), and introduces
     Dual-Scale (Epistemic-Aleatoric) Heteroscedastic Online ACI:
       sigma_dual(e,t) = sqrt(p*(1-p) + kappa * Var_cross_paradigm(e,t)) + delta.

All scalers, medians, embeddings, fusion weights, and ACI initialization use Train/Val only.
Strict convergence standard: max_epochs=30, patience=6 on Val LogLoss.

Outputs:
  - Remote risk table: outputs/prediction_calibration/catmesh_test_risk_tables.npz
  - Local-pull summaries: outputs/summary_for_local/{stage3_1d_summary.json,stage3_1d_report.md}
"""

import json
import math
import os
import time
from collections import deque

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
PROC_PATH = os.path.join(ROOT, "data/processed/wcn_features.npz")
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


def probs_to_logits(p):
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def logits_to_probs(z):
    return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def compute_sigma_dual(p_cal, ep_var=None, kappa=4.0, delta=0.02):
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    aleat = p * (1.0 - p)
    if ep_var is not None:
        return np.sqrt(aleat + kappa * np.maximum(0.0, np.asarray(ep_var, dtype=np.float64))) + delta
    return np.sqrt(aleat) + delta


def run_online_aci_dual(val_p, val_y, test_t, test_p, test_y,
                        val_ep_var=None, test_ep_var=None, kappa=4.0,
                        alpha_target=0.01, eta=0.005, window=25000, horizon=1):
    sig_val = compute_sigma_dual(val_p, val_ep_var, kappa=kappa)
    sig_test = compute_sigma_dual(test_p, test_ep_var, kappa=kappa)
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


def eval_upper_bound(y_true, p_base, p_bar, u_raw, alpha_target=0.01):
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


def engineer_asymmetric_features(X, feature_names):
    """Add strictly causal asymmetric endpoint-contrast & stability-interaction features."""
    fn = {name: i for i, name in enumerate(feature_names)}
    extras = [
        # Endpoint asymmetry contrasts (u vs v)
        X[:, fn["u_idle.rate"]] - X[:, fn["v_idle.rate"]],
        X[:, fn["u_loadavg-m1"]] - X[:, fn["v_loadavg-m1"]],
        X[:, fn["u_txb.rate"]] - X[:, fn["v_txb.rate"]],
        X[:, fn["u_rxb.rate"]] - X[:, fn["v_rxb.rate"]],
        X[:, fn["u_diff.xb.rate"]] - X[:, fn["v_diff.xb.rate"]],
        X[:, fn["u_txe.rate"]] + X[:, fn["v_txe.rate"]],
        X[:, fn["u_rxe.rate"]] + X[:, fn["v_rxe.rate"]],
        # Link asymmetry & metric stability interactions
        X[:, fn["log_met_uv"]] - X[:, fn["log_met_vu"]],
        X[:, fn["pres_r12"]] - X[:, fn["rev_pres_r12"]],
        X[:, fn["pres_r3"]] - X[:, fn["pres_r12"]],
        X[:, fn["flip_r6"]] - X[:, fn["flip_r12"]],
        X[:, fn["u_out_deg"]] - X[:, fn["v_in_deg"]],
        # Combined instability x network stress interaction
        (1.0 - X[:, fn["pres_r12"]]) * np.maximum(0.0, -X[:, fn["net_edges_d1"]]),
        X[:, fn["u_tel_missing_frac"]] + X[:, fn["v_tel_missing_frac"]],
    ]
    extra_names = [
        "asym_idle_diff", "asym_load_diff", "asym_txb_diff", "asym_rxb_diff",
        "asym_diffxb_diff", "sum_txe_uv", "sum_rxe_uv",
        "asym_logmet_diff", "asym_pres12_diff", "pres_trend_3_12", "flip_accel_6_12",
        "asym_deg_uv", "instab_x_netdrop", "sum_tel_missing_uv",
    ]
    X_aug = np.hstack([X, np.column_stack(extras).astype(np.float32)]).astype(np.float32)
    return X_aug, feature_names + extra_names


def build_dense_node_tel_seq(data, T, N):
    """Build dense (T, N, C_nt) scaled node telemetry+topology sequence tensor (train-only scaler)."""
    node_X = data["node_X"]
    node_t = data["node_t"]
    node_v = data["node_v"]
    scaler = StandardScaler()
    scaler.fit(node_X[node_t < TRAIN_END])
    nx_s = np.clip(scaler.transform(node_X), -10.0, 10.0).astype(np.float32)
    # Use the 19 node telemetry + key local degree/churn channels (all 29 cols + active flag = 30)
    dense = np.zeros((T, N, nx_s.shape[1] + 1), dtype=np.float32)
    dense[node_t, node_v, :nx_s.shape[1]] = nx_s
    dense[node_t, node_v, nx_s.shape[1]] = 1.0
    return dense  # (7931, 63, 30) ~60 MB


# =====================================================================
# Innovative Architecture: AT-MeshNet-PLR
# =====================================================================
class PLREmbedding(nn.Module):
    """Periodic-Linear-ReLU numerical embeddings
    adapted for heavy-tailed wireless router telemetry & routing metrics."""
    def __init__(self, n_features, n_freq=8, d_embed=8, sigma=0.3):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        self.proj = nn.Linear(n_features * (2 * n_freq + 1), 128)
        self.norm = nn.LayerNorm(128)
        self.act = nn.GELU()

    def forward(self, x):
        # x: (B, F)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)  # (B, F, K)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles), x.unsqueeze(-1)], dim=-1)
        flat = periodic.reshape(x.size(0), -1)
        return self.act(self.norm(self.proj(flat)))


class MultiScaleCausalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.15):
        super().__init__()
        half = out_ch // 2
        self.c_short = nn.Conv1d(in_ch, half, kernel_size=3, dilation=1)
        self.c_long = nn.Conv1d(in_ch, out_ch - half, kernel_size=3, dilation=3)
        self.norm = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        # x: (B, C, L)
        h1 = self.c_short(F.pad(x, (2, 0)))
        h2 = self.c_long(F.pad(x, (6, 0)))
        h = self.drop(F.gelu(self.norm(torch.cat([h1, h2], dim=1))))
        return F.gelu(h + self.res(x))


class ATMeshNetPLR(nn.Module):
    """Asymmetric Telemetry-Topology Mesh Network with PLR Embeddings.
    Zero multi-hop GNN message passing -> immune to gateway-outage graph overfitting.
    Three local 1-hop streams:
      1) Bidirectional edge temporal stream (multi-scale causal conv + GRU over L=12)
      2) Shared-weight dual-endpoint telemetry temporal encoder (u & v over L=12)
         with explicit asymmetric interaction [h_u, h_v, h_u - h_v, h_u * h_v]
      3) PLR-embedded rich asymmetric tabular context (90 features)
    Fused via learned reliability gate + residual head.
    """
    def __init__(self, edge_seq_dim, node_seq_dim, tab_dim, hid=64, dropout=0.18):
        super().__init__()
        # Stream 1: Bidirectional edge temporal encoder
        self.edge_ms = MultiScaleCausalBlock(edge_seq_dim, hid, dropout=dropout)
        self.edge_gru = nn.GRU(hid, hid, num_layers=1, batch_first=True)

        # Stream 2: Shared dual-endpoint telemetry temporal encoder
        self.node_ms = MultiScaleCausalBlock(node_seq_dim, hid, dropout=dropout)
        self.node_gru = nn.GRU(hid, hid, num_layers=1, batch_first=True)
        self.asym_proj = nn.Sequential(
            nn.Linear(hid * 4, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stream 3: PLR numerical embedding for skewed router counters & asymmetric features
        self.plr = PLREmbedding(tab_dim, n_freq=6, sigma=0.25)
        self.tab_res = nn.Sequential(
            nn.Linear(128, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Cross-stream gated attention fusion
        self.stream_gate = nn.Sequential(
            nn.Linear(hid * 3, 3),
            nn.Softmax(dim=-1),
        )
        self.head = nn.Sequential(
            nn.Linear(hid * 4, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def encode_node_seq(self, x_seq):
        # x_seq: (B, L, Cn)
        h = self.node_ms(x_seq.transpose(1, 2)).transpose(1, 2)
        _, hn = self.node_gru(h)
        return hn[-1]

    def forward(self, edge_seq, u_seq, v_seq, tab_x):
        he = self.edge_ms(edge_seq.transpose(1, 2)).transpose(1, 2)
        _, he_last = self.edge_gru(he)
        s1 = he_last[-1]

        hu = self.encode_node_seq(u_seq)
        hv = self.encode_node_seq(v_seq)
        s2 = self.asym_proj(torch.cat([hu, hv, hu - hv, hu * hv], dim=1))

        s3 = self.tab_res(self.plr(tab_x))

        w = self.stream_gate(torch.cat([s1, s2, s3], dim=1))  # (B, 3)
        gated_mix = w[:, 0:1] * s1 + w[:, 1:2] * s2 + w[:, 2:3] * s3
        out = self.head(torch.cat([s1, s2, s3, gated_mix], dim=1)).squeeze(1)
        return out


class GPUDualSeqBank:
    def __init__(self, edge_seq_np, node_seq_np, X_tr, t_tr, eid_tr, u_tr, v_tr, y_tr,
                 X_va, t_va, eid_va, u_va, v_va, y_va,
                 X_te, t_te, eid_te, u_te, v_te, y_te, device):
        self.device = device
        self.edge_seq = torch.from_numpy(edge_seq_np).to(device)
        self.node_seq = torch.from_numpy(node_seq_np).to(device)
        self.offsets = torch.arange(-(LOOKBACK - 1), 1, device=device, dtype=torch.long)

        def to_dev(X, t, eid, u, v, y):
            return (
                torch.from_numpy(X).to(device),
                torch.from_numpy(t.astype(np.int64)).to(device),
                torch.from_numpy(eid.astype(np.int64)).to(device),
                torch.from_numpy(u.astype(np.int64)).to(device),
                torch.from_numpy(v.astype(np.int64)).to(device),
                torch.from_numpy(y.astype(np.float32)).to(device),
            )

        self.splits = {
            "train": to_dev(X_tr, t_tr, eid_tr, u_tr, v_tr, y_tr),
            "val": to_dev(X_va, t_va, eid_va, u_va, v_va, y_va),
            "test": to_dev(X_te, t_te, eid_te, u_te, v_te, y_te),
        }

    def size(self, split):
        return len(self.splits[split][1])

    def get_batch(self, split, idx):
        X, t, eid, u, v, y = self.splits[split]
        ti, ei, ui, vi = t[idx], eid[idx], u[idx], v[idx]
        t_win = ti.unsqueeze(1) + self.offsets.unsqueeze(0)  # (B, L)
        es = self.edge_seq[t_win, ei.unsqueeze(1)]
        us = self.node_seq[t_win, ui.unsqueeze(1)]
        vs = self.node_seq[t_win, vi.unsqueeze(1)]
        return es, us, vs, X[idx], y[idx]


def train_at_meshnet(bank, edge_dim, node_dim, tab_dim, device, seed=SEED):
    t0 = time.time()
    set_seeds(seed)
    model = ATMeshNetPLR(edge_dim, node_dim, tab_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    n_tr = bank.size("train")
    n_va = bank.size("val")
    bs = 4096
    best_val_loss = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0
    history = []
    y_va_np = bank.splits["val"][5].cpu().numpy()

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_sum = 0.0
        nb = 0
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            es, us, vs, tx, yy = bank.get_batch("train", idx)
            opt.zero_grad(set_to_none=True)
            logits = model(es, us, vs, tx)
            loss = F.binary_cross_entropy_with_logits(logits, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        va_l = []
        with torch.no_grad():
            for st in range(0, n_va, 8192):
                idx = torch.arange(st, min(st + 8192, n_va), device=device)
                es, us, vs, tx, _ = bank.get_batch("val", idx)
                va_l.append(model(es, us, vs, tx).cpu().numpy())
        va_logits = np.concatenate(va_l)
        va_p = logits_to_probs(va_logits)
        v_loss = float(log_loss(y_va_np, np.clip(va_p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        v_ap = float(average_precision_score(y_va_np, va_p))
        history.append({"epoch": ep, "train_loss": round(tr_sum / nb, 5), "val_loss": round(v_loss, 5), "val_ap": round(v_ap, 4)})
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

    def predict(split):
        n_s = bank.size(split)
        outs = []
        t_inf0 = time.time()
        with torch.no_grad():
            for st in range(0, n_s, 8192):
                idx = torch.arange(st, min(st + 8192, n_s), device=device)
                es, us, vs, tx, _ = bank.get_batch(split, idx)
                outs.append(model(es, us, vs, tx).cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        return np.concatenate(outs).astype(np.float32), time.time() - t_inf0

    va_logits, _ = predict("val")
    te_logits, inf_sec = predict("test")
    ms_per_snap = 1000.0 * inf_sec / 2130.0
    print(f"  [AT-MeshNet-PLR seed={seed}] best_ep={best_ep}/{len(history)} val_loss={best_val_loss:.5f} "
          f"val_ap={average_precision_score(y_va_np, logits_to_probs(va_logits)):.4f} "
          f"test_ap={average_precision_score(bank.splits['test'][5].cpu().numpy(), logits_to_probs(te_logits)):.4f} "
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
    print(f"[Stage 3.1d] Device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)

    data = np.load(PROC_PATH, allow_pickle=False)
    X_orig = data["X"]
    t = data["t"]
    eid = data["eid"]
    u = data["u"]
    v = data["v"]
    y_all = data["y_all_H1"]
    edge_seq = data["seq_tensor"]
    feature_names = data["feature_names"].tolist()

    T = edge_seq.shape[0]
    N = int(max(data["eu_arr"].max(), data["ev_arr"].max()) + 1)
    node_tel_seq = build_dense_node_tel_seq(data, T, N)
    X_aug, aug_names = engineer_asymmetric_features(X_orig, feature_names)
    print(f"[Features] Augmented tabular X_aug={X_aug.shape}, node_tel_seq={node_tel_seq.shape}", flush=True)

    m_tr = t < TRAIN_END
    m_va = (t >= TRAIN_END) & (t < VAL_END)
    m_te = t >= VAL_END
    y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]
    t_te = t[m_te]
    regimes = get_regime_masks(t_te)

    # Train-only scaling for neural branch
    scaler = StandardScaler()
    scaler.fit(X_aug[m_tr])
    X_aug_s = np.clip(scaler.transform(X_aug), -10.0, 10.0).astype(np.float32)

    bank = GPUDualSeqBank(
        edge_seq, node_tel_seq,
        X_aug_s[m_tr], t[m_tr], eid[m_tr], u[m_tr], v[m_tr], y_tr,
        X_aug_s[m_va], t[m_va], eid[m_va], u[m_va], v[m_va], y_va,
        X_aug_s[m_te], t[m_te], eid[m_te], u[m_te], v[m_te], y_te,
        device
    )

    # 1. Train standalone AT-MeshNet-PLR (3 seeds for stability & neural epistemic check)
    print("[1/3] Training AT-MeshNet-PLR (3 seeds)...", flush=True)
    at_runs = []
    for sd in [SEED, SEED + 17, SEED + 37]:
        at_runs.append(train_at_meshnet(bank, edge_seq.shape[2], node_tel_seq.shape[2], X_aug_s.shape[1], device, seed=sd))

    at_single = at_runs[0]
    at3_va_p = np.mean([r["val_probs"] for r in at_runs], axis=0).astype(np.float32)
    at3_te_p = np.mean([r["test_probs"] for r in at_runs], axis=0).astype(np.float32)
    at3_va_l = probs_to_logits(at3_va_p)
    at3_te_l = probs_to_logits(at3_te_p)

    # 2. Train Enhanced Asymmetric Tree Branch (multi-seed LightGBM + GPU XGBoost on X_aug)
    print("[2/3] Training Enhanced Asymmetric GBDT branch (3-seed LightGBM + 2-seed GPU XGBoost)...", flush=True)
    t_gb0 = time.time()
    lgb_va_list, lgb_te_list = [], []
    for sd in [SEED, SEED + 11, SEED + 23]:
        clf = lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.025, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            min_child_samples=60, reg_alpha=1.0, reg_lambda=5.0,
            n_jobs=12, random_state=sd, verbose=-1
        )
        clf.fit(X_aug[m_tr], y_tr, eval_set=[(X_aug[m_va], y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
        lgb_va_list.append(clf.predict_proba(X_aug[m_va])[:, 1])
        lgb_te_list.append(clf.predict_proba(X_aug[m_te])[:, 1])
    asym_lgb_va = np.mean(lgb_va_list, axis=0).astype(np.float32)
    asym_lgb_te = np.mean(lgb_te_list, axis=0).astype(np.float32)

    xgb_va_list, xgb_te_list = [], []
    for sd in [SEED, SEED + 19]:
        xclf = xgb.XGBClassifier(
            n_estimators=1500, learning_rate=0.025, max_depth=7,
            subsample=0.8, colsample_bytree=0.75, min_child_weight=30,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist",
            device="cuda" if device.type == "cuda" else "cpu",
            eval_metric="logloss", early_stopping_rounds=60,
            random_state=sd
        )
        xclf.fit(X_aug[m_tr], y_tr, eval_set=[(X_aug[m_va], y_va)], verbose=False)
        xgb_va_list.append(xclf.predict_proba(X_aug[m_va])[:, 1])
        xgb_te_list.append(xclf.predict_proba(X_aug[m_te])[:, 1])
    asym_xgb_va = np.mean(xgb_va_list, axis=0).astype(np.float32)
    asym_xgb_te = np.mean(xgb_te_list, axis=0).astype(np.float32)
    gb_time = round(time.time() - t_gb0, 1)
    print(f"  [Asym-LGBM] Val_AP={average_precision_score(y_va, asym_lgb_va):.4f} Test_AP={average_precision_score(y_te, asym_lgb_te):.4f}", flush=True)
    print(f"  [Asym-XGB ] Val_AP={average_precision_score(y_va, asym_xgb_va):.4f} Test_AP={average_precision_score(y_te, asym_xgb_te):.4f}", flush=True)

    # 3. CAT-Mesh: Strictly Val-only 4-parameter Logit-Space Calibrated Residual Fusion
    print("[3/3] Fitting CAT-Mesh Val-only calibrated fusion & Dual-Scale Online ACI...", flush=True)
    Z_va = np.column_stack([
        at3_va_l,
        probs_to_logits(asym_lgb_va),
        probs_to_logits(asym_xgb_va),
    ])
    Z_te = np.column_stack([
        at3_te_l,
        probs_to_logits(asym_lgb_te),
        probs_to_logits(asym_xgb_te),
    ])
    meta_lr = LogisticRegression(C=10.0, max_iter=500, random_state=SEED)
    meta_lr.fit(Z_va, y_va)
    cat_va_p = meta_lr.predict_proba(Z_va)[:, 1].astype(np.float32)
    cat_te_p = meta_lr.predict_proba(Z_te)[:, 1].astype(np.float32)
    fusion_weights = {
        "w_at_meshnet_plr": float(meta_lr.coef_[0, 0]),
        "w_asym_lgbm": float(meta_lr.coef_[0, 1]),
        "w_asym_xgb": float(meta_lr.coef_[0, 2]),
        "intercept": float(meta_lr.intercept_[0]),
    }
    print(f"  [CAT-Mesh Fusion Weights] {fusion_weights}", flush=True)
    print(f"  [CAT-Mesh] Val_AP={average_precision_score(y_va, cat_va_p):.4f} Test_AP={average_precision_score(y_te, cat_te_p):.4f} "
          f"Test_AUC={roc_auc_score(y_te, cat_te_p):.4f} Brier={brier_score_loss(y_te, cat_te_p):.5f} ECE={compute_ece(y_te, cat_te_p):.5f}", flush=True)

    # Cross-paradigm epistemic disagreement variance (Neural AT-MeshNet vs Tree LGBM vs Tree XGB)
    ep_var_va = np.var(np.stack([at3_va_p, asym_lgb_va, asym_xgb_va], axis=0), axis=0).astype(np.float32)
    ep_var_te = np.var(np.stack([at3_te_p, asym_lgb_te, asym_xgb_te], axis=0), axis=0).astype(np.float32)

    # Calibrate standalone AT-MeshNet-PLR (Platt on Val)
    platt_at = LogisticRegression(C=1e6, max_iter=500)
    platt_at.fit(at_single["val_logits"].reshape(-1, 1), y_va)
    at_va_cal = platt_at.predict_proba(at_single["val_logits"].reshape(-1, 1))[:, 1].astype(np.float32)
    at_te_cal = platt_at.predict_proba(at_single["test_logits"].reshape(-1, 1))[:, 1].astype(np.float32)

    # Run Online ACI variants at alpha=0.01 (target coverage 0.99) & alpha=0.02 (0.98)
    aci_results = {}
    exported = {}
    for alpha_t, eta_val in [(0.01, 0.005), (0.02, 0.01)]:
        # A. Standalone AT-MeshNet-PLR + Heteroscedastic Online ACI
        pbar_at_aci, u_at_aci = run_online_aci_dual(at_va_cal, y_va, t_te, at_te_cal, y_te, None, None, kappa=0.0, alpha_target=alpha_t, eta=eta_val)
        # B. CAT-Mesh + Static Heteroscedastic Split-CP (ablation)
        sig_va_s = compute_sigma_dual(cat_va_p, None, kappa=0.0)
        sig_te_s = compute_sigma_dual(cat_te_p, None, kappa=0.0)
        q_stat = max(0.0, float(np.quantile((y_va - cat_va_p) / sig_va_s, 1.0 - alpha_t)))
        u_cat_stat = (q_stat * sig_te_s).astype(np.float32)
        pbar_cat_stat = np.clip(cat_te_p + u_cat_stat, 0.0, 1.0)
        # C. CAT-Mesh + Aleatoric Heteroscedastic Online ACI (kappa=0)
        pbar_cat_aci, u_cat_aci = run_online_aci_dual(cat_va_p, y_va, t_te, cat_te_p, y_te, None, None, kappa=0.0, alpha_target=alpha_t, eta=eta_val)
        # D. CAT-Mesh + Dual-Scale (Epistemic-Aleatoric) Online ACI (kappa=4.0)
        pbar_cat_dual, u_cat_dual = run_online_aci_dual(cat_va_p, y_va, t_te, cat_te_p, y_te, ep_var_va, ep_var_te, kappa=4.0, alpha_target=alpha_t, eta=eta_val)

        akey = f"alpha_{alpha_t:.2f}"
        aci_results[akey] = {
            "AT_MeshNet_PLR_OnlineACI": {r: eval_upper_bound(y_te[rm], at_te_cal[rm], pbar_at_aci[rm], u_at_aci[rm], alpha_t) for r, rm in regimes.items()},
            "CAT_Mesh_StaticCP_Het": {r: eval_upper_bound(y_te[rm], cat_te_p[rm], pbar_cat_stat[rm], u_cat_stat[rm], alpha_t) for r, rm in regimes.items()},
            "CAT_Mesh_OnlineACI_Het": {r: eval_upper_bound(y_te[rm], cat_te_p[rm], pbar_cat_aci[rm], u_cat_aci[rm], alpha_t) for r, rm in regimes.items()},
            "CAT_Mesh_DualScale_OnlineACI": {r: eval_upper_bound(y_te[rm], cat_te_p[rm], pbar_cat_dual[rm], u_cat_dual[rm], alpha_t) for r, rm in regimes.items()},
        }
        if abs(alpha_t - 0.01) < 1e-6:
            exported["at_meshnet_p_cal"] = at_te_cal
            exported["at_meshnet_p_bar_aci_01"] = pbar_at_aci
            exported["cat_mesh_p_cal"] = cat_te_p
            exported["cat_mesh_ep_var"] = ep_var_te
            exported["cat_mesh_p_bar_static_01"] = pbar_cat_stat
            exported["cat_mesh_p_bar_aci_01"] = pbar_cat_aci
            exported["cat_mesh_u_aci_01"] = u_cat_aci
            exported["cat_mesh_p_bar_dual_aci_01"] = pbar_cat_dual
            exported["cat_mesh_u_dual_aci_01"] = u_cat_dual
        else:
            exported["cat_mesh_p_bar_aci_02"] = pbar_cat_aci
            exported["cat_mesh_p_bar_dual_aci_02"] = pbar_cat_dual

    # Save remote risk table for Stage 3.2 & Stage 3.3
    out_npz = os.path.join(OUT_PRED, "catmesh_test_risk_tables.npz")
    np.savez_compressed(
        out_npz,
        t_te=t_te.astype(np.int32),
        u_te=u[m_te].astype(np.int16),
        v_te=v[m_te].astype(np.int16),
        y_te=y_te.astype(np.int8),
        **exported,
    )
    print(f"[Saved] {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)", flush=True)

    # Assemble summary JSON & report
    models_dict = {
        "AT_MeshNet_PLR_single": {
            "convergence": at_single["convergence"],
            "train_time_sec": at_single["train_time_sec"],
            "inference_ms_per_snapshot": at_single["inference_ms_per_snapshot"],
            "val": eval_prob_metrics(y_va, at_single["val_probs"]),
            "test_overall": eval_prob_metrics(y_te, at_single["test_probs"]),
            "test_cal_overall": eval_prob_metrics(y_te, at_te_cal),
            "test_regimes": {r: eval_prob_metrics(y_te[rm], at_te_cal[rm]) for r, rm in regimes.items() if r != "overall"},
        },
        "AT_MeshNet_PLR_3seed": {
            "members_best_epochs": [r["convergence"]["best_epoch"] for r in at_runs],
            "val": eval_prob_metrics(y_va, at3_va_p),
            "test_overall": eval_prob_metrics(y_te, at3_te_p),
            "test_regimes": {r: eval_prob_metrics(y_te[rm], at3_te_p[rm]) for r, rm in regimes.items() if r != "overall"},
        },
        "Asym_LightGBM_3seed": {
            "val": eval_prob_metrics(y_va, asym_lgb_va),
            "test_overall": eval_prob_metrics(y_te, asym_lgb_te),
            "test_regimes": {r: eval_prob_metrics(y_te[rm], asym_lgb_te[rm]) for r, rm in regimes.items() if r != "overall"},
        },
        "Asym_XGBoost_2seed": {
            "val": eval_prob_metrics(y_va, asym_xgb_va),
            "test_overall": eval_prob_metrics(y_te, asym_xgb_te),
            "test_regimes": {r: eval_prob_metrics(y_te[rm], asym_xgb_te[rm]) for r, rm in regimes.items() if r != "overall"},
        },
        "CAT_Mesh_Proposed": {
            "fusion_weights": fusion_weights,
            "val": eval_prob_metrics(y_va, cat_va_p),
            "test_overall": eval_prob_metrics(y_te, cat_te_p),
            "test_regimes": {r: eval_prob_metrics(y_te[rm], cat_te_p[rm]) for r, rm in regimes.items() if r != "overall"},
        },
    }

    summary = {
                "seed": SEED,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "augmented_feature_count": len(aug_names),
        "gbdt_train_time_sec": gb_time,
        "total_runtime_sec": round(time.time() - t0_all, 1),
        "models": models_dict,
        "aci_comparison": aci_results,
    }
    sum_json = os.path.join(SUMMARY_DIR, "stage3_1d_summary.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# Stage 3.1d Summary: Diagnosis-Driven Innovative Models (AT-MeshNet-PLR & CAT-Mesh)",
        "",
        f"- GPU: `{summary['gpu_name']}` | Runtime: `{summary['total_runtime_sec']}s`",
        f"- CAT-Mesh Val-only fusion weights: `{fusion_weights}`",
        "",
        "## 1. Predictive Performance Comparison (Test Overall, pos=2.10%)",
        "",
        "| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Brier | LogLoss | ECE | Recall@5%FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, mres in models_dict.items():
        vm = mres["val"]
        tm = mres["test_overall"]
        md.append(
            f"| {mname} | {vm['pr_auc']:.4f} | {tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | "
            f"{tm['brier']:.5f} | {tm['log_loss']:.5f} | {tm['ece_uniform']:.5f} | {tm['recall_at_5pct_fpr']:.4f} |"
        )

    md.extend([
        "",
        "## 2. Drift-Robust Uncertainty Bounds (alpha=0.01 -> target coverage 0.9900)",
        "",
        "| Method | Overall Cov (Gap) | Normal Mean u | Event-A Cov | Event-B Cov (Gap) | Event-B Mean u | Event-B HC-Fail (<0.15) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for uname, ures in aci_results["alpha_0.01"].items():
        ov, nm, ea, eb = ures["overall"], ures["normal_test"], ures["event_A_apr09"], ures["event_B_apr14"]
        md.append(
            f"| {uname} | {ov['empirical_coverage']:.4f} ({ov['miscoverage_gap']:+.4f}) | {nm['mean_u']:.4f} | "
            f"{ea['empirical_coverage']:.4f} | {eb['empirical_coverage']:.4f} ({eb['miscoverage_gap']:+.4f}) | "
            f"{eb['mean_u']:.4f} | {eb['high_conf_fail_rate_lt015']:.4f} |"
        )

    sum_md = os.path.join(SUMMARY_DIR, "stage3_1d_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
