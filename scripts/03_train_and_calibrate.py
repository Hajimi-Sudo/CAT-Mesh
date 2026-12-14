#!/usr/bin/env python3
"""Stage 3.1b: WCN Prediction Models, Feature Ablations, Calibration & Online ACI (Remote GPU).

Runs on remote RTX 2080 Ti server:
  1. Controlled H=1 model benchmark (Persistence, Rolling Instability, BMX6 Inverse Metric,
     Standardized Logistic Regression, Random Forest, LightGBM, XGBoost CUDA, GPU GRU, GPU TCN).
  2. Feature-group ablations (Full vs No Telemetry / No BMX6 / No Graph / No Temporal Edge).
  3. Multi-horizon & multi-target evaluation (H in {1,3,6} for y_all & y_link; y_deg50_H1)
     plus 3-fold rolling-origin temporal CV inside [12, 5799].
  4. Calibration & Drift-Robust Uncertainty suite:
     Uncalibrated, Static Platt, Static Isotonic, Static Split-Conformal, Online ACI,
     and Group-Stratified Online ACI (gateway-adjacent vs peripheral links) evaluated across:
       Overall Test, Normal-Test, Event-A (Secondary Outage), Event-B (Major Outage), Recovery.
  5. Auxiliary Node-Unavailability predictor (LightGBM + Platt + Online ACI) for correlated-failure
     routing sensitivity in Stage 3.2.
  6. Exports remote test-period edge/node risk tables for Stage 3.2/3.3 and compact local summaries.
"""

import json
import os
import time
from collections import deque

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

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


def set_seeds(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece(y_true, y_prob, n_bins=15, strategy="uniform"):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 3:
            edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins_info = []
    n = len(y_true)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        conf = float(y_prob[m].mean())
        acc = float(y_true[m].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins_info.append({"lo": float(lo), "hi": float(hi), "count": cnt, "mean_prob": conf, "emp_rate": acc})
    return float(ece), bins_info


def recall_at_fpr(y_true, y_score, target_fpr=0.05):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = int(np.clip(idx, 0, len(tpr) - 1))
    return float(tpr[idx])


def eval_prob_metrics(y_true, y_prob, include_bins=False):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pos_rate = float(y_true.mean())
    out = {
        "n": int(len(y_true)),
        "pos_rate": pos_rate,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if 0 < y_true.sum() < len(y_true) else None,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if 0 < y_true.sum() < len(y_true) else None,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, 0.05) if 0 < y_true.sum() < len(y_true) else None,
        "recall_at_10pct_fpr": recall_at_fpr(y_true, y_prob, 0.10) if 0 < y_true.sum() < len(y_true) else None,
    }
    ece_u, bins_u = compute_ece(y_true, y_prob, n_bins=15, strategy="uniform")
    ece_q, _ = compute_ece(y_true, y_prob, n_bins=15, strategy="quantile")
    out["ece_uniform"] = ece_u
    out["ece_adaptive"] = ece_q
    if include_bins:
        out["reliability_bins_uniform"] = bins_u
    return out


def get_regime_masks(t_arr):
    return {
        "overall": np.ones(len(t_arr), dtype=bool),
        "normal_test": ((t_arr >= 5800) & (t_arr <= 6299)) | ((t_arr >= 6421) & (t_arr <= 7479)),
        "event_A_apr09": (t_arr >= 6300) & (t_arr <= 6420),
        "event_B_apr14": (t_arr >= 7480) & (t_arr <= 7665),
        "recovery": (t_arr >= 7666),
    }


def fit_platt(val_probs, val_y):
    p = np.clip(val_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=500)
    lr.fit(logits, val_y)
    return lr


def apply_platt(cal, probs):
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def compute_sigma(p_cal, delta=0.02):
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    return np.sqrt(p * (1.0 - p)) + delta


def run_online_aci_one_sided(val_p, val_y, test_t, test_p, test_y,
                             alpha_target=0.01, eta=0.005, window=25000, horizon=1,
                             group_val=None, group_test=None, heteroscedastic=True):
    """Strictly causal Online Adaptive Conformal Inference
    for one-sided conservative upper risk bounds using variance-normalized scores:
      sigma(e,t) = sqrt(p_cal*(1-p_cal)) + 0.02  (or 1.0 if homoscedastic)
      score s_i = (y_i - p_cal_i) / sigma_i
      upper bound p_bar_t(e) = clip(p_cal(e,t) + max(0, q_t) * sigma(e,t), 0, 1)
    Outcomes from step t are observed only at step t + horizon (zero future leakage).
    """
    n_test = len(test_p)
    u_out = np.zeros(n_test, dtype=np.float32)
    alpha_trace = {}

    sig_val = compute_sigma(val_p) if heteroscedastic else np.ones(len(val_p), dtype=np.float64)
    sig_test = compute_sigma(test_p) if heteroscedastic else np.ones(n_test, dtype=np.float64)

    if group_test is None:
        groups = [0]
        group_val = np.zeros(len(val_p), dtype=np.int32)
        group_test = np.zeros(n_test, dtype=np.int32)
    else:
        groups = sorted(np.unique(group_test).tolist())

    unique_ts = np.unique(test_t)
    t_to_pos = {}
    order = np.argsort(test_t, kind="mergesort")
    sorted_t = test_t[order]
    uniq_t, starts, counts = np.unique(sorted_t, return_index=True, return_counts=True)
    for ut, st, cnt in zip(uniq_t, starts, counts):
        t_to_pos[int(ut)] = order[st : st + cnt]

    for g in groups:
        mg = (group_val == g)
        if mg.sum() > 0:
            val_scores_g = (val_y[mg].astype(np.float64) - val_p[mg].astype(np.float64)) / sig_val[mg]
        else:
            val_scores_g = (val_y.astype(np.float64) - val_p.astype(np.float64)) / sig_val
        buf = deque(val_scores_g[-window:].tolist(), maxlen=window)
        alpha_t = float(alpha_target)
        pending = {}  # step_t -> (scores_array, q_used)
        g_trace = []

        for step_t in unique_ts:
            step_t = int(step_t)
            matured_keys = [k for k in pending.keys() if k <= step_t - horizon]
            for mk in sorted(matured_keys):
                sc_m, q_m = pending.pop(mk)
                if len(sc_m) > 0:
                    err_m = float(np.mean(sc_m > q_m))
                    alpha_t = float(np.clip(alpha_t + eta * (alpha_target - err_m), 0.0005, 0.25))
                    buf.extend(sc_m.tolist())

            pos = t_to_pos[step_t]
            pos_g = pos[group_test[pos] == g]
            if len(pos_g) == 0:
                continue

            q_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            q_t = float(np.quantile(np.fromiter(buf, dtype=np.float64, count=len(buf)), q_level))
            q_pos = max(0.0, q_t)
            u_out[pos_g] = (q_pos * sig_test[pos_g]).astype(np.float32)

            sc_now = (test_y[pos_g].astype(np.float64) - test_p[pos_g].astype(np.float64)) / sig_test[pos_g]
            pending[step_t] = (sc_now, q_t)

            if step_t % 50 == 0 or (6300 <= step_t <= 6420 and step_t % 10 == 0) or (7480 <= step_t <= 7665 and step_t % 10 == 0):
                g_trace.append({"t": step_t, "alpha_t": round(alpha_t, 5), "q_t": round(q_pos, 5), "mean_u_t": round(float(u_out[pos_g].mean()), 5)})

        alpha_trace[f"group_{g}"] = g_trace

    p_bar = np.clip(test_p.astype(np.float32) + u_out, 0.0, 1.0)
    return p_bar, u_out, alpha_trace


def eval_upper_bound(y_true, p_cal, p_bar, u_vec, alpha_target=0.05):
    y_true = np.asarray(y_true, dtype=np.float64)
    p_cal = np.asarray(p_cal, dtype=np.float64)
    p_bar = np.asarray(p_bar, dtype=np.float64)
    u_vec = np.asarray(u_vec, dtype=np.float64)
    # One-sided coverage: y - p_cal <= u (equivalently y <= p_bar when not clipped at 1.0, or y==0 always covered)
    covered = (y_true - p_cal) <= (u_vec + 1e-12)
    pos_mask = y_true == 1
    # High-confidence failure rate: true failure where upper risk bound stayed dangerously low (< 0.15)
    hc_fail_15 = float(np.mean(p_bar[pos_mask] < 0.15)) if pos_mask.any() else 0.0
    hc_fail_25 = float(np.mean(p_bar[pos_mask] < 0.25)) if pos_mask.any() else 0.0
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "target_coverage": float(1.0 - alpha_target),
        "empirical_coverage": float(covered.mean()),
        "miscoverage_gap": float((1.0 - alpha_target) - covered.mean()),
        "mean_u": float(u_vec.mean()),
        "mean_p_bar": float(p_bar.mean()),
        "p_bar_on_failures_mean": float(p_bar[pos_mask].mean()) if pos_mask.any() else None,
        "high_conf_fail_rate_lt015": hc_fail_15,
        "high_conf_fail_rate_lt025": hc_fail_25,
    }


class SeqEdgeDataset(torch.utils.data.Dataset):
    def __init__(self, seq_tensor, X_tab_scaled, t_arr, eid_arr, y_arr, lookback=12):
        self.seq = seq_tensor
        self.X = X_tab_scaled
        self.t = t_arr
        self.eid = eid_arr
        self.y = y_arr
        self.L = lookback

    def __len__(self):
        return len(self.t)

    def __getitem__(self, idx):
        ti = int(self.t[idx])
        ei = int(self.eid[idx])
        s = self.seq[ti - self.L + 1 : ti + 1, ei, :]  # (L, C)
        return (
            torch.from_numpy(s),
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class GRUEdgeModel(nn.Module):
    def __init__(self, seq_dim, tab_dim, hidden=64):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden + tab_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq_x, tab_x):
        _, h = self.gru(seq_x)
        feat = torch.cat([h[-1], tab_x], dim=1)
        return self.head(feat).squeeze(1)


class CausalConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=k, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.15)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.bn(self.conv(h))))
        return self.act(h + self.res(x))


class TCNEdgeModel(nn.Module):
    def __init__(self, seq_dim, tab_dim, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            CausalConvBlock(seq_dim, ch, k=3, dilation=1),
            CausalConvBlock(ch, ch, k=3, dilation=2),
            CausalConvBlock(ch, ch, k=3, dilation=4),
        )
        self.head = nn.Sequential(
            nn.Linear(ch + tab_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq_x, tab_x):
        # seq_x: (B, L, C) -> (B, C, L)
        h = self.net(seq_x.transpose(1, 2))[:, :, -1]
        feat = torch.cat([h, tab_x], dim=1)
        return self.head(feat).squeeze(1)


def train_pytorch_model(model_cls, name, seq_tensor, X_tr_s, X_va_s, X_te_s,
                        t_tr, eid_tr, y_tr, t_va, eid_va, y_va, t_te, eid_te, y_te,
                        epochs=8, batch_size=2048):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_cls(seq_tensor.shape[2], X_tr_s.shape[1]).to(device)

    ds_tr = SeqEdgeDataset(seq_tensor, X_tr_s, t_tr, eid_tr, y_tr, LOOKBACK)
    ds_va = SeqEdgeDataset(seq_tensor, X_va_s, t_va, eid_va, y_va, LOOKBACK)
    ds_te = SeqEdgeDataset(seq_tensor, X_te_s, t_te, eid_te, y_te, LOOKBACK)

    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=4096, shuffle=False, num_workers=4, pin_memory=True)
    dl_te = torch.utils.data.DataLoader(ds_te, batch_size=4096, shuffle=False, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for sx, tx, yy in dl_tr:
            sx = sx.to(device, non_blocking=True)
            tx = tx.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(sx, tx)
            loss = loss_fn(logits, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validate
        model.eval()
        va_probs = []
        va_losses = []
        with torch.no_grad():
            for sx, tx, yy in dl_va:
                sx = sx.to(device, non_blocking=True)
                tx = tx.to(device, non_blocking=True)
                yy = yy.to(device, non_blocking=True)
                logits = model(sx, tx)
                va_losses.append(float(loss_fn(logits, yy).item()) * len(yy))
                va_probs.append(torch.sigmoid(logits).cpu().numpy())
        va_loss = sum(va_losses) / len(ds_va)
        va_p = np.concatenate(va_probs)
        va_ap = average_precision_score(y_va, va_p)
        print(f"  [{name}] ep={ep}/{epochs} val_loss={va_loss:.5f} val_ap={va_ap:.4f}", flush=True)
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def predict_loader(dl):
        preds = []
        with torch.no_grad():
            for sx, tx, _ in dl:
                sx = sx.to(device, non_blocking=True)
                tx = tx.to(device, non_blocking=True)
                preds.append(torch.sigmoid(model(sx, tx)).cpu().numpy())
        return np.concatenate(preds).astype(np.float32)

    p_va = predict_loader(dl_va)
    p_te = predict_loader(dl_te)
    print(f"  [{name}] done in {time.time()-t0:.1f}s (device={device})", flush=True)
    return p_va, p_te


def main():
    t0_all = time.time()
    set_seeds(SEED)
    data = np.load(PROC_PATH, allow_pickle=False)
    X = data["X"]
    t = data["t"]
    eid = data["eid"]
    u = data["u"]
    v = data["v"]
    seq_tensor = data["seq_tensor"]
    feature_names = data["feature_names"].tolist()
    group_slices = json.loads(str(data["group_slices_json"]))
    idx_gw24 = int(data["idx_gw24"])
    idx_hub76 = int(data["idx_hub76"])

    y_all_H1 = data["y_all_H1"]
    m_tr = t < TRAIN_END
    m_va = (t >= TRAIN_END) & (t < VAL_END)
    m_te = t >= VAL_END

    X_tr, y_tr, t_tr, eid_tr = X[m_tr], y_all_H1[m_tr], t[m_tr], eid[m_tr]
    X_va, y_va, t_va, eid_va = X[m_va], y_all_H1[m_va], t[m_va], eid[m_va]
    X_te, y_te, t_te, eid_te = X[m_te], y_all_H1[m_te], t[m_te], eid[m_te]
    u_te, v_te = u[m_te], v[m_te]

    print(f"[Split] Train={len(X_tr):,} (pos={y_tr.mean():.4f}), Val={len(X_va):,} (pos={y_va.mean():.4f}), "
          f"Test={len(X_te):,} (pos={y_te.mean():.4f})", flush=True)

    # Train-only StandardScaler (for LR, GRU, TCN)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    # Clip extreme outliers in scaled features for neural stability
    X_tr_s = np.clip(X_tr_s, -10.0, 10.0)
    X_va_s = np.clip(X_va_s, -10.0, 10.0)
    X_te_s = np.clip(X_te_s, -10.0, 10.0)

    results = {
                "seed": SEED,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "split_sizes": {"train": int(len(X_tr)), "val": int(len(X_va)), "test": int(len(X_te))},
        "feature_count": len(feature_names),
        "group_slices": group_slices,
        "h1_model_benchmark": {},
    }

    val_preds = {}
    test_preds = {}

    # 1. Persistence base rate
    base_rate = float(y_tr.mean())
    val_preds["Persistence_BaseRate"] = np.full(len(y_va), base_rate, dtype=np.float32)
    test_preds["Persistence_BaseRate"] = np.full(len(y_te), base_rate, dtype=np.float32)

    # 2. Rolling instability baseline (1 - pres_r12)
    idx_pr12 = feature_names.index("pres_r12")
    val_preds["Rolling_Instability"] = (1.0 - X_va[:, idx_pr12]).astype(np.float32)
    test_preds["Rolling_Instability"] = (1.0 - X_te[:, idx_pr12]).astype(np.float32)

    # 3. BMX6 inverse metric baseline (normalized on Train max)
    idx_lmet = feature_names.index("log_met_uv")
    lmet_max = float(np.max(X_tr[:, idx_lmet])) + 1e-6
    val_preds["BMX6_Inverse_Metric"] = np.clip(1.0 - X_va[:, idx_lmet] / lmet_max, 0.0, 1.0).astype(np.float32)
    test_preds["BMX6_Inverse_Metric"] = np.clip(1.0 - X_te[:, idx_lmet] / lmet_max, 0.0, 1.0).astype(np.float32)

    # 4. Standardized Logistic Regression
    print("[Model] Training LogisticRegression...", flush=True)
    lr = LogisticRegression(C=0.5, max_iter=300, random_state=SEED)
    lr.fit(X_tr_s, y_tr)
    val_preds["LogisticRegression"] = lr.predict_proba(X_va_s)[:, 1].astype(np.float32)
    test_preds["LogisticRegression"] = lr.predict_proba(X_te_s)[:, 1].astype(np.float32)

    # 5. Random Forest
    print("[Model] Training RandomForest...", flush=True)
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=14, min_samples_leaf=20,
        max_features="sqrt", n_jobs=12, random_state=SEED
    )
    rf.fit(X_tr, y_tr)
    val_preds["RandomForest"] = rf.predict_proba(X_va)[:, 1].astype(np.float32)
    test_preds["RandomForest"] = rf.predict_proba(X_te)[:, 1].astype(np.float32)

    # 6. LightGBM
    print("[Model] Training LightGBM...", flush=True)
    gbm = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        reg_lambda=2.0, n_jobs=12, random_state=SEED, verbose=-1
    )
    gbm.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    val_preds["LightGBM"] = gbm.predict_proba(X_va)[:, 1].astype(np.float32)
    test_preds["LightGBM"] = gbm.predict_proba(X_te)[:, 1].astype(np.float32)

    # Top 20 LightGBM feature importances
    fi = sorted(zip(feature_names, gbm.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)
    results["lgbm_top20_features"] = [{"feature": k, "importance": int(val)} for k, val in fi[:20]]

    # 7. XGBoost (GPU)
    print("[Model] Training XGBoost (CUDA)...", flush=True)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.03, max_depth=7,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
        reg_lambda=2.0, tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        eval_metric="logloss", early_stopping_rounds=50,
        random_state=SEED,
    )
    xgb_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_preds["XGBoost"] = xgb_clf.predict_proba(X_va)[:, 1].astype(np.float32)
    test_preds["XGBoost"] = xgb_clf.predict_proba(X_te)[:, 1].astype(np.float32)

    # 8. GPU GRU
    print("[Model] Training GRU (CUDA)...", flush=True)
    val_preds["GRU"], test_preds["GRU"] = train_pytorch_model(
        GRUEdgeModel, "GRU", seq_tensor, X_tr_s, X_va_s, X_te_s,
        t_tr, eid_tr, y_tr, t_va, eid_va, y_va, t_te, eid_te, y_te, epochs=8
    )

    # 9. GPU TCN
    print("[Model] Training TCN (CUDA)...", flush=True)
    val_preds["TCN"], test_preds["TCN"] = train_pytorch_model(
        TCNEdgeModel, "TCN", seq_tensor, X_tr_s, X_va_s, X_te_s,
        t_tr, eid_tr, y_tr, t_va, eid_va, y_va, t_te, eid_te, y_te, epochs=8
    )

    # Also evaluate a clean LightGBM+GRU ensemble (50/50)
    val_preds["Ensemble_LGBM_GRU"] = (0.5 * val_preds["LightGBM"] + 0.5 * val_preds["GRU"]).astype(np.float32)
    test_preds["Ensemble_LGBM_GRU"] = (0.5 * test_preds["LightGBM"] + 0.5 * test_preds["GRU"]).astype(np.float32)

    regimes = get_regime_masks(t_te)
    for mname in val_preds:
        results["h1_model_benchmark"][mname] = {
            "val": eval_prob_metrics(y_va, val_preds[mname]),
            "test_overall": eval_prob_metrics(y_te, test_preds[mname]),
            "test_regimes": {
                rname: eval_prob_metrics(y_te[rmask], test_preds[mname][rmask])
                for rname, rmask in regimes.items() if rname != "overall"
            },
        }
        print(f"  [Benchmark] {mname:22s} Val_AP={results['h1_model_benchmark'][mname]['val']['pr_auc']:.4f} "
              f"Test_AP={results['h1_model_benchmark'][mname]['test_overall']['pr_auc']:.4f} "
              f"Test_AUC={results['h1_model_benchmark'][mname]['test_overall']['roc_auc']:.4f} "
              f"Brier={results['h1_model_benchmark'][mname]['test_overall']['brier']:.5f} "
              f"ECE={results['h1_model_benchmark'][mname]['test_overall']['ece_uniform']:.5f}", flush=True)

    # PART B: Feature-Group Ablations (LightGBM, H=1)
    print("[Ablation] Running feature-group ablations...", flush=True)
    ablation_res = {}
    all_idx = list(range(len(feature_names)))
    ablation_configs = {
        "full": all_idx,
        "no_telemetry": [i for i in all_idx if not (group_slices["node_telemetry"][0] <= i < group_slices["node_telemetry"][1])],
        "no_bmx6": [i for i in all_idx if not (group_slices["bmx6_routing"][0] <= i < group_slices["bmx6_routing"][1])],
        "no_graph_context": [i for i in all_idx if not (group_slices["graph_context"][0] <= i < group_slices["graph_context"][1])],
        "no_temporal_edge": [i for i in all_idx if not (group_slices["temporal_edge"][0] <= i < group_slices["temporal_edge"][1])],
        "temporal_edge_only": list(range(group_slices["temporal_edge"][0], group_slices["temporal_edge"][1])),
    }
    for aname, cols in ablation_configs.items():
        if aname == "full":
            ablation_res[aname] = results["h1_model_benchmark"]["LightGBM"]["test_overall"]
            continue
        m_ab = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.03, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            reg_lambda=2.0, n_jobs=12, random_state=SEED, verbose=-1
        )
        m_ab.fit(X_tr[:, cols], y_tr, eval_set=[(X_va[:, cols], y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        p_ab = m_ab.predict_proba(X_te[:, cols])[:, 1]
        ablation_res[aname] = eval_prob_metrics(y_te, p_ab)
        print(f"  [Ablation] {aname:20s} Test_AP={ablation_res[aname]['pr_auc']:.4f} Test_AUC={ablation_res[aname]['roc_auc']:.4f}", flush=True)
    results["feature_ablation_lgbm_H1"] = ablation_res

    # PART C: Multi-Horizon & Multi-Target (H=1,3,6 y_all & y_link; y_deg50_H1) + Rolling-Origin CV
    print("[Multi-Target] Running H in {1,3,6} y_all/y_link and y_deg50_H1...", flush=True)
    multi_res = {}
    for tname in ["y_all_H1", "y_all_H3", "y_all_H6", "y_link_H1", "y_link_H3", "y_link_H6", "y_deg50_H1"]:
        y_vec = data[tname]
        v_tr = m_tr & (y_vec >= 0)
        v_va = m_va & (y_vec >= 0)
        v_te = m_te & (y_vec >= 0)
        if tname == "y_all_H1":
            p_lgb = test_preds["LightGBM"]
        else:
            clf = lgb.LGBMClassifier(
                n_estimators=800, learning_rate=0.03, num_leaves=63,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
                reg_lambda=2.0, n_jobs=12, random_state=SEED, verbose=-1
            )
            clf.fit(X[v_tr], y_vec[v_tr], eval_set=[(X[v_va], y_vec[v_va])], callbacks=[lgb.early_stopping(40, verbose=False)])
            p_lgb = clf.predict_proba(X[v_te])[:, 1]
        p_roll = (1.0 - X[v_te, idx_pr12])
        multi_res[tname] = {
            "rolling_instability": eval_prob_metrics(y_vec[v_te], p_roll),
            "lightgbm": eval_prob_metrics(y_vec[v_te], p_lgb),
        }
        print(f"  [Target] {tname:12s} pos={y_vec[v_te].mean():.4f} Roll_AP={multi_res[tname]['rolling_instability']['pr_auc']:.4f} "
              f"LGBM_AP={multi_res[tname]['lightgbm']['pr_auc']:.4f}", flush=True)
    results["multi_horizon_targets"] = multi_res

    # 3-fold expanding rolling-origin CV inside normal period [12, 5799]
    print("[RollingCV] Running 3-fold expanding rolling-origin CV...", flush=True)
    rolling_folds = [(12, 2500, 2500, 3500), (12, 3500, 3500, 4500), (12, 4500, 4500, 5800)]
    cv_res = []
    for fi_idx, (a, b, c, d_end) in enumerate(rolling_folds):
        f_tr = (t >= a) & (t < b)
        f_ev = (t >= c) & (t < d_end)
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            reg_lambda=2.0, n_jobs=12, random_state=SEED + fi_idx, verbose=-1
        )
        clf.fit(X[f_tr], y_all_H1[f_tr])
        p_ev = clf.predict_proba(X[f_ev])[:, 1]
        m_ev = eval_prob_metrics(y_all_H1[f_ev], p_ev)
        cv_res.append({"fold": fi_idx + 1, "train_range": [a, b], "eval_range": [c, d_end], "metrics": m_ev})
    results["rolling_origin_cv_normal"] = cv_res

    # PART D: Calibration & Drift-Robust Online ACI (evaluated on top tabular LightGBM & top neural GRU)
    # Pick primary model by Val PR-AUC among LightGBM, XGBoost, GRU, TCN, Ensemble
    cand_models = ["LightGBM", "XGBoost", "GRU", "TCN", "Ensemble_LGBM_GRU"]
    best_model = max(cand_models, key=lambda m: results["h1_model_benchmark"][m]["val"]["pr_auc"])
    print(f"[Calibration] Primary selected by Val PR-AUC: {best_model}", flush=True)
    results["primary_selected_model"] = best_model

    # Evaluate full calibration suite on BOTH primary selected model AND LightGBM (if different) AND GRU
    cal_models_to_audit = list(dict.fromkeys([best_model, "LightGBM", "GRU"]))
    cal_summary = {}
    exported_test_arrays = {}

    # Gateway/Hub adjacency group for Group-Stratified ACI (group 1 = endpoint within 1 hop of gw24 or hub76)
    idx_ud24 = feature_names.index("u_dist_gw24")
    idx_vd24 = feature_names.index("v_dist_gw24")
    idx_ud76 = feature_names.index("u_dist_hub76")
    idx_vd76 = feature_names.index("v_dist_hub76")
    grp_va = ((X_va[:, idx_ud24] <= 1) | (X_va[:, idx_vd24] <= 1) | (X_va[:, idx_ud76] <= 1) | (X_va[:, idx_vd76] <= 1)).astype(np.int32)
    grp_te = ((X_te[:, idx_ud24] <= 1) | (X_te[:, idx_vd24] <= 1) | (X_te[:, idx_ud76] <= 1) | (X_te[:, idx_vd76] <= 1)).astype(np.int32)

    for mname in cal_models_to_audit:
        pv = val_preds[mname]
        pt = test_preds[mname]

        # Static Platt
        platt = fit_platt(pv, y_va)
        pv_platt = apply_platt(platt, pv).astype(np.float32)
        pt_platt = apply_platt(platt, pt).astype(np.float32)

        # Static Isotonic
        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(pv, y_va)
        pv_iso = iso.predict(pv).astype(np.float32)
        pt_iso = iso.predict(pt).astype(np.float32)

        # Pick better static base calibrator by Val Brier
        brier_platt = brier_score_loss(y_va, pv_platt)
        brier_iso = brier_score_loss(y_va, pv_iso)
        base_cal_name = "Platt" if brier_platt <= brier_iso else "Isotonic"
        pv_cal = pv_platt if base_cal_name == "Platt" else pv_iso
        pt_cal = pt_platt if base_cal_name == "Platt" else pt_iso

        m_cal_res = {
            "base_calibrator_for_cp": base_cal_name,
            "point_calibration": {
                "uncalibrated": {r: eval_prob_metrics(y_te[rm], pt[rm], include_bins=(r == "overall")) for r, rm in regimes.items()},
                "platt": {r: eval_prob_metrics(y_te[rm], pt_platt[rm], include_bins=(r == "overall")) for r, rm in regimes.items()},
                "isotonic": {r: eval_prob_metrics(y_te[rm], pt_iso[rm], include_bins=(r == "overall")) for r, rm in regimes.items()},
            },
            "uncertainty_bounds": {},
        }

        sig_va = compute_sigma(pv_cal)
        sig_te = compute_sigma(pt_cal)
        val_scores_het = (y_va.astype(np.float64) - pv_cal.astype(np.float64)) / sig_va
        val_scores_flat = (y_va.astype(np.float64) - pv_cal.astype(np.float64))

        for alpha_t, eta_val in [(0.01, 0.005), (0.02, 0.01)]:
            # Static Split-Conformal (heteroscedastic variance-normalized)
            q_static_het = max(0.0, float(np.quantile(val_scores_het, 1.0 - alpha_t)))
            u_static_het = (q_static_het * sig_te).astype(np.float32)
            pbar_static_het = np.clip(pt_cal + u_static_het, 0.0, 1.0)

            # Static Split-Conformal (homoscedastic flat additive, for ablation)
            q_static_flat = max(0.0, float(np.quantile(val_scores_flat, 1.0 - alpha_t)))
            u_static_flat = np.full(len(pt_cal), q_static_flat, dtype=np.float32)
            pbar_static_flat = np.clip(pt_cal + u_static_flat, 0.0, 1.0)

            # Online ACI (heteroscedastic, global)
            pbar_aci, u_aci, trace_aci = run_online_aci_one_sided(
                pv_cal, y_va, t_te, pt_cal, y_te, alpha_target=alpha_t, eta=eta_val,
                window=25000, horizon=1, heteroscedastic=True
            )
            # Group-Stratified Online ACI (heteroscedastic, gateway/hub-adjacent vs peripheral)
            pbar_gaci, u_gaci, trace_gaci = run_online_aci_one_sided(
                pv_cal, y_va, t_te, pt_cal, y_te, alpha_target=alpha_t, eta=eta_val,
                window=25000, horizon=1, group_val=grp_va, group_test=grp_te, heteroscedastic=True
            )

            akey = f"alpha_{alpha_t:.2f}"
            m_cal_res["uncertainty_bounds"][akey] = {
                "static_split_cp_flat": {r: eval_upper_bound(y_te[rm], pt_cal[rm], pbar_static_flat[rm], u_static_flat[rm], alpha_t) for r, rm in regimes.items()},
                "static_split_cp_het": {r: eval_upper_bound(y_te[rm], pt_cal[rm], pbar_static_het[rm], u_static_het[rm], alpha_t) for r, rm in regimes.items()},
                "online_aci_het": {r: eval_upper_bound(y_te[rm], pt_cal[rm], pbar_aci[rm], u_aci[rm], alpha_t) for r, rm in regimes.items()},
                "group_aci_het": {r: eval_upper_bound(y_te[rm], pt_cal[rm], pbar_gaci[rm], u_gaci[rm], alpha_t) for r, rm in regimes.items()},
            }
            if mname == best_model and abs(alpha_t - 0.01) < 1e-6:
                m_cal_res["aci_alpha_trace_sample"] = trace_aci["group_0"]
                exported_test_arrays["p_raw"] = pt.astype(np.float32)
                exported_test_arrays["p_platt"] = pt_platt.astype(np.float32)
                exported_test_arrays["p_iso"] = pt_iso.astype(np.float32)
                exported_test_arrays["p_cal"] = pt_cal.astype(np.float32)
                exported_test_arrays["p_bar_static_cp_flat_01"] = pbar_static_flat.astype(np.float32)
                exported_test_arrays["p_bar_static_cp_01"] = pbar_static_het.astype(np.float32)
                exported_test_arrays["u_static_cp_01"] = u_static_het.astype(np.float32)
                exported_test_arrays["p_bar_aci_01"] = pbar_aci.astype(np.float32)
                exported_test_arrays["u_aci_01"] = u_aci.astype(np.float32)
                exported_test_arrays["p_bar_gaci_01"] = pbar_gaci.astype(np.float32)
                exported_test_arrays["u_gaci_01"] = u_gaci.astype(np.float32)
            if mname == best_model and abs(alpha_t - 0.02) < 1e-6:
                exported_test_arrays["p_bar_static_cp_02"] = pbar_static_het.astype(np.float32)
                exported_test_arrays["p_bar_aci_02"] = pbar_aci.astype(np.float32)
                exported_test_arrays["p_bar_gaci_02"] = pbar_gaci.astype(np.float32)

        cal_summary[mname] = m_cal_res
    results["calibration_and_aci"] = cal_summary

    # PART E: Auxiliary Pure-Link & Node-Unavailability models (for Correlated-Failure R_corr in Stage 3.2)
    print("[CorrelatedRisk] Training pure-link (y_link_H1) and node-unavailability models...", flush=True)
    y_link_H1 = data["y_link_H1"]
    clf_link = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        reg_lambda=2.0, n_jobs=12, random_state=SEED, verbose=-1
    )
    clf_link.fit(X_tr, y_link_H1[m_tr], eval_set=[(X_va, y_link_H1[m_va])], callbacks=[lgb.early_stopping(40, verbose=False)])
    pv_link = clf_link.predict_proba(X_va)[:, 1]
    pt_link = clf_link.predict_proba(X_te)[:, 1]
    pl_link = fit_platt(pv_link, y_link_H1[m_va])
    pv_link_c = apply_platt(pl_link, pv_link).astype(np.float32)
    pt_link_c = apply_platt(pl_link, pt_link).astype(np.float32)
    pbar_link_aci, _, _ = run_online_aci_one_sided(pv_link_c, y_link_H1[m_va], t_te, pt_link_c, y_link_H1[m_te], alpha_target=0.01, eta=0.005, heteroscedastic=True)

    node_X = data["node_X"]
    node_t = data["node_t"]
    node_v = data["node_v"]
    node_y = data["node_y_H1"]
    nm_tr = node_t < TRAIN_END
    nm_va = (node_t >= TRAIN_END) & (node_t < VAL_END)
    nm_te = node_t >= VAL_END
    clf_node = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
        reg_lambda=2.0, n_jobs=12, random_state=SEED, verbose=-1
    )
    clf_node.fit(node_X[nm_tr], node_y[nm_tr], eval_set=[(node_X[nm_va], node_y[nm_va])], callbacks=[lgb.early_stopping(40, verbose=False)])
    pv_node = clf_node.predict_proba(node_X[nm_va])[:, 1]
    pt_node = clf_node.predict_proba(node_X[nm_te])[:, 1]
    pl_node = fit_platt(pv_node, node_y[nm_va])
    pv_node_c = apply_platt(pl_node, pv_node).astype(np.float32)
    pt_node_c = apply_platt(pl_node, pt_node).astype(np.float32)
    pbar_node_aci, _, _ = run_online_aci_one_sided(pv_node_c, node_y[nm_va], node_t[nm_te], pt_node_c, node_y[nm_te], alpha_target=0.01, eta=0.005, window=10000, heteroscedastic=True)

    results["node_unavailability_H1"] = {
        "val": eval_prob_metrics(node_y[nm_va], pv_node_c),
        "test_overall": eval_prob_metrics(node_y[nm_te], pt_node_c),
    }

    # Save remote routing risk tables for Stage 3.2 & Stage 3.3
    risk_out = os.path.join(OUT_PRED, "test_edge_risk_tables.npz")
    np.savez_compressed(
        risk_out,
        primary_model=np.array(best_model),
        t_te=t_te.astype(np.int32),
        u_te=u_te.astype(np.int16),
        v_te=v_te.astype(np.int16),
        y_te=y_te.astype(np.int8),
        p_bar_link_aci_01=pbar_link_aci.astype(np.float32),
        node_t_te=node_t[nm_te].astype(np.int32),
        node_v_te=node_v[nm_te].astype(np.int16),
        node_p_cal=pt_node_c.astype(np.float32),
        node_p_bar_aci_01=pbar_node_aci.astype(np.float32),
        **exported_test_arrays,
    )
    print(f"[Saved] {risk_out} ({os.path.getsize(risk_out)/1e6:.2f} MB)", flush=True)

    # Save compact summaries for local sync
    results["total_runtime_sec"] = round(time.time() - t0_all, 1)
    sum_json = os.path.join(SUMMARY_DIR, "stage3_1_summary.json")
    with open(sum_json, "w") as f:
        json.dump(results, f, indent=2)

    # Write human-readable Markdown summary
    md = [
        "# Stage 3.1 Summary: WCN Link-Failure Prediction, Calibration & Online ACI",
        "",
        f"- GPU: `{results['gpu_name']}` | Runtime: `{results['total_runtime_sec']}s`",
        f"- Split sizes: Train=`{results['split_sizes']['train']:,}`, Val/Cal=`{results['split_sizes']['val']:,}`, Test=`{results['split_sizes']['test']:,}`",
        f"- Primary model selected by Val PR-AUC: **`{best_model}`**",
        "",
        "## 1. H=1 Model Benchmark (Test Overall)",
        "",
        "| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Brier | LogLoss | ECE (Unif) | Recall@5%FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, mres in results["h1_model_benchmark"].items():
        v_m, t_m = mres["val"], mres["test_overall"]
        md.append(
            f"| {mname} | {v_m['pr_auc']:.4f} | {t_m['pr_auc']:.4f} | {t_m['roc_auc']:.4f} | "
            f"{t_m['brier']:.5f} | {t_m['log_loss']:.5f} | {t_m['ece_uniform']:.5f} | {t_m['recall_at_5pct_fpr']:.4f} |"
        )

    md.extend([
        "",
        "## 2. Feature-Group Ablation (LightGBM, H=1 Test Overall)",
        "",
        "| Feature Set | PR-AUC | ROC-AUC | Brier | ECE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for aname, ares in results["feature_ablation_lgbm_H1"].items():
        md.append(f"| {aname} | {ares['pr_auc']:.4f} | {ares['roc_auc']:.4f} | {ares['brier']:.5f} | {ares['ece_uniform']:.5f} |")

    md.extend([
        "",
        "## 3. Multi-Horizon & Target Generalization (Test Overall)",
        "",
        "| Target | Pos Rate | Rolling PR-AUC | LightGBM PR-AUC | LightGBM ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for tname, tres in results["multi_horizon_targets"].items():
        r_m, l_m = tres["rolling_instability"], tres["lightgbm"]
        md.append(f"| {tname} | {l_m['pos_rate']:.4f} | {r_m['pr_auc']:.4f} | {l_m['pr_auc']:.4f} | {l_m['roc_auc']:.4f} |")

    md.extend([
        "",
        f"## 4. Calibration & Drift-Robust Online ACI (`{best_model}`, alpha=0.01 -> target coverage 0.99)",
        "",
        "| Method | Regime | Coverage | Gap | Mean u | Mean p_bar | HC-Fail (<0.15) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    ub = results["calibration_and_aci"][best_model]["uncertainty_bounds"]["alpha_0.01"]
    for cname in ["static_split_cp_flat", "static_split_cp_het", "online_aci_het", "group_aci_het"]:
        for rname in ["overall", "normal_test", "event_A_apr09", "event_B_apr14", "recovery"]:
            u_m = ub[cname][rname]
            md.append(
                f"| {cname} | {rname} | {u_m['empirical_coverage']:.4f} | {u_m['miscoverage_gap']:+.4f} | "
                f"{u_m['mean_u']:.4f} | {u_m['mean_p_bar']:.4f} | {u_m['high_conf_fail_rate_lt015']:.4f} |"
            )

    sum_md = os.path.join(SUMMARY_DIR, "stage3_1_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
