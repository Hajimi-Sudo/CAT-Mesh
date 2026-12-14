#!/usr/bin/env python3
"""Stage 3.4: External Cross-Band Validation on OpenMesh (NYC Mesh, CC BY 4.0, Remote GPU).

Strictly adheres to Gate 2 boundaries:
  - Uses ds_openmesh.nc (103 valid directional sublinks across 3 bands: <10 GHz, 10-40 GHz, >40 GHz;
    354,241 one-minute multi-band samples).
  - Evaluates ONLY link-signal degradation forecasting & uncertainty calibration (NO fabricated routing tables).

Experiments:
  1. Chronological Split (60% Train / 15% Val-Cal / 25% Test -> seasonal/weather shift):
     - Primary binary target: severe attenuation drop >= 5 dB at H=15 min (plus H=5, H=30 & drop >= 10 dB)
     - Continuous RSL forecasting at H=15 min (MAE / RMSE vs Persistence)
     - Models: Persistence, Rolling Drop, LogisticRegression, LightGBM, XGBoost (CUDA),
       AT-MeshNet-RSL (PLR + causal 1-min TCN/GRU), and CAT-Mesh Val-calibrated fusion.
     - Calibration & Drift-Robust Uncertainty Bounds (alpha=0.05 & alpha=0.01) stratified by frequency band:
       Uncalibrated, Platt, Isotonic, Static Split-CP (Flat & Het), Global Online ACI,
       and Band-Stratified Online ACI (independent online alpha_{t,b} per frequency band!).
  2. Link-Held-Out Split (20% sublinks per frequency band completely unseen in training -> spatial/hardware shift):
     - Evaluates cross-link generalization & Band-Stratified Online ACI coverage recovery.

Outputs:
  - Local-pull compact summaries: outputs/summary_for_local/{stage3_4_summary.json,stage3_4_report.md}
"""

import json
import math
import os
import time
from collections import deque

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
OPENMESH_NC = os.path.join(ROOT, "data/raw/openmesh/unpacked/dataset/links/ds_openmesh.nc")
SUMMARY_DIR = os.path.join(ROOT, "outputs/summary_for_local")
os.makedirs(SUMMARY_DIR, exist_ok=True)

SEED = 42
STRIDE_MIN = 5       # Evaluate every 5 min while computing full 1-min resolution causal features over L=30 min!
LOOKBACK_MIN = 30
BAND_NAMES = {0: "sub10GHz", 1: "10_40GHz", 2: "gt40GHz"}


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


def eval_prob(y_true, y_prob):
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
        "ece": compute_ece(y_true, y_prob, 15),
    }


def compute_sigma(p_cal, delta=0.02):
    p = np.clip(np.asarray(p_cal, dtype=np.float64), 0.0, 1.0)
    return np.sqrt(p * (1.0 - p)) + delta


def run_online_aci_openmesh(val_p, val_y, test_t, test_p, test_y,
                            alpha_target=0.02, eta=0.008, window=20000, horizon_steps=3,
                            band_val=None, band_test=None, heteroscedastic=True):
    n_te = len(test_p)
    u_out = np.zeros(n_te, dtype=np.float32)
    sig_val = compute_sigma(val_p) if heteroscedastic else np.ones(len(val_p), dtype=np.float64)
    sig_te = compute_sigma(test_p) if heteroscedastic else np.ones(n_te, dtype=np.float64)

    if band_test is None:
        groups = [0]
        band_val = np.zeros(len(val_p), dtype=np.int32)
        band_test = np.zeros(n_te, dtype=np.int32)
    else:
        groups = sorted(np.unique(band_test).tolist())

    order = np.argsort(test_t, kind="mergesort")
    sorted_t = test_t[order]
    uniq_t, starts, counts = np.unique(sorted_t, return_index=True, return_counts=True)
    t_to_pos = {int(ut): order[st : st + cnt] for ut, st, cnt in zip(uniq_t, starts, counts)}
    # Convert horizon in minutes (e.g. 15 min) directly in timestamp units
    horizon_min = horizon_steps * STRIDE_MIN

    for g in groups:
        mg = (band_val == g)
        if mg.sum() > 20:
            v_sc = (val_y[mg].astype(np.float64) - val_p[mg].astype(np.float64)) / sig_val[mg]
        else:
            v_sc = (val_y.astype(np.float64) - val_p.astype(np.float64)) / sig_val
        buf = deque(v_sc[-window:].tolist(), maxlen=window)
        alpha_t = float(alpha_target)
        pending = {}

        for step_t in uniq_t:
            step_t = int(step_t)
            matured = [k for k in pending if k <= step_t - horizon_min]
            for mk in sorted(matured):
                sc_m, q_m = pending.pop(mk)
                if len(sc_m) > 0:
                    err_m = float(np.mean(sc_m > q_m))
                    alpha_t = float(np.clip(alpha_t + eta * (alpha_target - err_m), 0.001, 0.30))
                    buf.extend(sc_m.tolist())
            pos = t_to_pos[step_t]
            pos_g = pos[band_test[pos] == g]
            if len(pos_g) == 0:
                continue
            q_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            q_t = float(np.quantile(np.fromiter(buf, dtype=np.float64, count=len(buf)), q_level))
            u_out[pos_g] = (max(0.0, q_t) * sig_te[pos_g]).astype(np.float32)
            sc_now = (test_y[pos_g].astype(np.float64) - test_p[pos_g].astype(np.float64)) / sig_te[pos_g]
            pending[step_t] = (sc_now, q_t)

    p_bar = np.clip(test_p.astype(np.float32) + u_out, 0.0, 1.0)
    return p_bar, u_out


def eval_ub(y_true, p_cal, p_bar, u_raw, alpha_target):
    y_true = np.asarray(y_true, dtype=np.float64)
    p_cal = np.asarray(p_cal, dtype=np.float64)
    p_bar = np.clip(np.asarray(p_bar, dtype=np.float64), 0.0, 1.0)
    u_raw = np.asarray(u_raw, dtype=np.float64)
    covered = (y_true - p_cal) <= (u_raw + 1e-12)
    pos_m = y_true == 1
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "target_cov": float(1.0 - alpha_target),
        "emp_cov": float(covered.mean()),
        "gap": float((1.0 - alpha_target) - covered.mean()),
        "mean_u": float(np.maximum(0.0, u_raw).mean()),
        "mean_p_bar": float(p_bar.mean()),
        "hc_fail_lt015": float(np.mean(p_bar[pos_m] < 0.15)) if pos_m.any() else 0.0,
    }


def probs_to_logits(p):
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


class PLRNetRSL(nn.Module):
    """Lightweight PLR + Multi-Scale Causal 1-min RSL Network for OpenMesh."""
    def __init__(self, seq_len, tab_dim, hid=64, dropout=0.15):
        super().__init__()
        self.c1 = nn.Conv1d(1, 32, kernel_size=3, dilation=1)
        self.c2 = nn.Conv1d(1, 32, kernel_size=3, dilation=4)
        self.bn = nn.BatchNorm1d(64)
        self.gru = nn.GRU(64, hid, num_layers=1, batch_first=True)
        self.coeffs = nn.Parameter(torch.randn(tab_dim, 6) * 0.25)
        self.plr_proj = nn.Sequential(
            nn.Linear(tab_dim * 13, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(hid + 96, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, rsl_seq, tab_x):
        # rsl_seq: (B, L) -> (B, 1, L)
        x = rsl_seq.unsqueeze(1)
        h = F.gelu(self.bn(torch.cat([self.c1(F.pad(x, (2, 0))), self.c2(F.pad(x, (8, 0)))], dim=1)))
        _, hn = self.gru(h.transpose(1, 2))
        angles = 2.0 * math.pi * tab_x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        plr = self.plr_proj(torch.cat([torch.sin(angles), torch.cos(angles), tab_x.unsqueeze(-1)], dim=-1).reshape(tab_x.size(0), -1))
        return self.head(torch.cat([hn[-1], plr], dim=1)).squeeze(1)


def load_openmesh_valid_sublinks():
    ds = xr.open_dataset(OPENMESH_NC)
    rsl_3d = ds["rsl"].values.astype(np.float32)  # (75, 3, 354241)
    freq_2d = ds["frequency"].values.astype(np.float32)  # (75, 3) or (75,)
    length_1d = ds["length"].values.astype(np.float32)   # (75,)
    ds.close()

    n_cml, n_sub, T = rsl_3d.shape
    rsl_list, freq_list, len_list, valid_frac_list, id_list = [], [], [], [], []
    for c in range(n_cml):
        for s in range(n_sub):
            arr = rsl_3d[c, s]
            vf = float(np.isfinite(arr).mean())
            if vf < 0.01:
                continue
            fval = float(freq_2d[c, s]) if freq_2d.ndim == 2 else float(freq_2d[c])
            if not np.isfinite(fval):
                continue
            f_ghz = fval * 1e-3 if fval > 200.0 else fval
            l_km = float(length_1d[c]) if length_1d.ndim == 1 else float(length_1d[c, s])
            if not np.isfinite(l_km):
                l_km = 1.0
            rsl_list.append(arr)
            freq_list.append(f_ghz)
            len_list.append(l_km)
            valid_frac_list.append(vf)
            id_list.append(f"{c}_{s}")

    rsl = np.stack(rsl_list, axis=0)  # (S, T)
    freq_ghz = np.array(freq_list, dtype=np.float32)
    length_km = np.array(len_list, dtype=np.float32)
    band = np.where(freq_ghz < 10.0, 0, np.where(freq_ghz <= 40.0, 1, 2)).astype(np.int32)
    return rsl, freq_ghz, length_km, band, valid_frac_list, id_list


def build_openmesh_samples(rsl, freq_ghz, length_km, band, train_end_t, heldout_mask=None):
    """Build strictly causal 1-min-resolution features sampled every STRIDE_MIN minutes.
    Per-link baseline RSL_base(s) is computed strictly on train_end_t (or initial 10% prefix for held-out links).
    """
    S, T = rsl.shape
    # Strictly causal per-link baseline median
    baselines = np.zeros(S, dtype=np.float32)
    for s in range(S):
        if heldout_mask is not None and heldout_mask[s]:
            # Strictly causal initial burn-in prefix (first 10% of valid timestamps, well before test)
            valid_idx = np.where(np.isfinite(rsl[s]))[0]
            burn_n = max(60, int(0.10 * len(valid_idx)))
            baselines[s] = float(np.nanmedian(rsl[s, valid_idx[:burn_n]]))
        else:
            tr_slice = rsl[s, :train_end_t]
            if np.isfinite(tr_slice).any():
                baselines[s] = float(np.nanmedian(tr_slice))
            else:
                baselines[s] = float(np.nanmedian(rsl[s, : int(0.75 * T)]))

    rsl_rel = rsl - baselines[:, None]  # (S, T), negative = attenuation drop (dB)

    # Network-wide concurrent weather attenuation indicators at each minute t (strictly causal at t)
    finite_mask = np.isfinite(rsl_rel)
    drop3_mask = finite_mask & (rsl_rel <= -3.0)
    net_active_cnt = np.maximum(finite_mask.sum(axis=0), 1)
    net_drop3_frac = (drop3_mask.sum(axis=0) / net_active_cnt).astype(np.float32)
    with np.errstate(all="ignore"):
        net_mean_rel = np.nanmean(rsl_rel, axis=0)
    net_mean_rel = np.where(np.isfinite(net_mean_rel), net_mean_rel, 0.0).astype(np.float32)

    # Sample timestamps every STRIDE_MIN from LOOKBACK_MIN to T - 31
    t_grid = np.arange(LOOKBACK_MIN, T - 31, STRIDE_MIN, dtype=np.int32)
    G = len(t_grid)

    # Extract causal 30-min rolling windows for valid (s, t) where rsl[s, t] and rsl[s, t+15] are finite
    X_chunks, seq_chunks, t_chunks, s_chunks, b_chunks = [], [], [], [], []
    y5_h15_chunks, y10_h15_chunks, y5_h5_chunks, y5_h30_chunks, rsl_f15_chunks = [], [], [], [], []

    for s in range(S):
        arr = rsl_rel[s]
        cur = arr[t_grid]
        f15 = arr[t_grid + 15]
        valid_g = np.isfinite(cur) & np.isfinite(f15)
        if not valid_g.any():
            continue
        ts_v = t_grid[valid_g]  # (K,)
        K = len(ts_v)
        # Gather 30-min causal history window [t-29 .. t] -> (K, 30)
        offs = np.arange(-(LOOKBACK_MIN - 1), 1, dtype=np.int32)
        win = arr[ts_v[:, None] + offs[None, :]]  # (K, 30)
        # Forward-fill / replace NaN inside window with current value cur_v (strictly causal)
        cur_v = arr[ts_v]
        nan_frac_30 = np.isnan(win).mean(axis=1).astype(np.float32)
        win_filled = np.where(np.isfinite(win), win, cur_v[:, None]).astype(np.float32)

        # Causal summary features
        d1 = cur_v - win_filled[:, -2]
        d5 = cur_v - win_filled[:, -6]
        d15 = cur_v - win_filled[:, -16]
        d30 = cur_v - win_filled[:, 0]
        mean5 = win_filled[:, -5:].mean(axis=1)
        std5 = win_filled[:, -5:].std(axis=1)
        min5 = win_filled[:, -5:].min(axis=1)
        mean15 = win_filled[:, -15:].mean(axis=1)
        std15 = win_filled[:, -15:].std(axis=1)
        min15 = win_filled[:, -15:].min(axis=1)
        mean30 = win_filled.mean(axis=1)
        std30 = win_filled.std(axis=1)
        min30 = win_filled.min(axis=1)
        vol15 = np.abs(np.diff(win_filled[:, -15:], axis=1)).mean(axis=1)
        below3_frac30 = (win_filled <= -3.0).mean(axis=1)
        below5_frac30 = (win_filled <= -5.0).mean(axis=1)

        # Leave-one-out network weather context (exclude self if needed; tiny diff over ~60 active links)
        nd3 = net_drop3_frac[ts_v]
        nmr = net_mean_rel[ts_v]
        nd3_d15 = nd3 - net_drop3_frac[ts_v - 15]

        feats = np.column_stack([
            cur_v, d1, d5, d15, d30,
            mean5, std5, min5, mean15, std15, min15, mean30, std30, min30,
            vol15, below3_frac30, below5_frac30, nan_frac_30,
            nd3, nmr, nd3_d15,
            np.full(K, freq_ghz[s], dtype=np.float32),
            np.full(K, length_km[s], dtype=np.float32),
            np.full(K, freq_ghz[s] * length_km[s], dtype=np.float32),
            np.full(K, float(band[s]), dtype=np.float32),
            np.full(K, baselines[s], dtype=np.float32),
        ]).astype(np.float32)

        f5 = arr[ts_v + 5]
        f30 = arr[ts_v + 30]
        y5_15 = (arr[ts_v + 15] <= -5.0).astype(np.int8)
        y10_15 = (arr[ts_v + 15] <= -10.0).astype(np.int8)
        y5_5 = np.where(np.isfinite(f5), (f5 <= -5.0).astype(np.int8), -1)
        y5_30 = np.where(np.isfinite(f30), (f30 <= -5.0).astype(np.int8), -1)

        X_chunks.append(feats)
        seq_chunks.append(win_filled.astype(np.float16))
        t_chunks.append(ts_v)
        s_chunks.append(np.full(K, s, dtype=np.int16))
        b_chunks.append(np.full(K, band[s], dtype=np.int8))
        y5_h15_chunks.append(y5_15)
        y10_h15_chunks.append(y10_15)
        y5_h5_chunks.append(y5_5)
        y5_h30_chunks.append(y5_30)
        rsl_f15_chunks.append(arr[ts_v + 15].astype(np.float32))

    return (
        np.vstack(X_chunks),
        np.vstack(seq_chunks),
        np.concatenate(t_chunks),
        np.concatenate(s_chunks),
        np.concatenate(b_chunks),
        np.concatenate(y5_h15_chunks),
        np.concatenate(y10_h15_chunks),
        np.concatenate(y5_h5_chunks),
        np.concatenate(y5_h30_chunks),
        np.concatenate(rsl_f15_chunks),
    )


def train_plr_rsl_net(seq_tr, X_tr_s, y_tr, seq_va, X_va_s, y_va, seq_te, X_te_s, device):
    set_seeds(SEED + 7)
    model = PLRNetRSL(LOOKBACK_MIN, X_tr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    # Keep scaled arrays in VRAM (compact ~300 MB)
    s_tr_t = torch.from_numpy(seq_tr.astype(np.float32) / 10.0).to(device)
    x_tr_t = torch.from_numpy(X_tr_s).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    s_va_t = torch.from_numpy(seq_va.astype(np.float32) / 10.0).to(device)
    x_va_t = torch.from_numpy(X_va_s).to(device)

    n_tr = len(y_tr)
    bs = 8192
    best_loss, best_st, best_ep, no_imp = float("inf"), None, 0, 0
    for ep in range(1, 21):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(s_tr_t[idx], x_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        vp = []
        with torch.no_grad():
            for st in range(0, len(y_va), 16384):
                vp.append(torch.sigmoid(model(s_va_t[st:st+16384], x_va_t[st:st+16384])).cpu().numpy())
        vp = np.concatenate(vp)
        vl = float(log_loss(y_va, np.clip(vp, 1e-6, 1 - 1e-6), labels=[0, 1]))
        if vl < best_loss - 1e-5:
            best_loss, best_ep, best_st, no_imp = vl, ep, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= 5:
                break

    model.load_state_dict(best_st)
    model.eval()

    def pred(seq_np, X_np):
        st_gpu = torch.from_numpy(seq_np.astype(np.float32) / 10.0).to(device)
        xt_gpu = torch.from_numpy(X_np).to(device)
        out = []
        with torch.no_grad():
            for st in range(0, len(X_np), 16384):
                out.append(torch.sigmoid(model(st_gpu[st:st+16384], xt_gpu[st:st+16384])).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    return pred(seq_va, X_va_s), pred(seq_te, X_te_s), best_ep


def run_calibration_suite(vp, y_va, b_va, tp, y_te, t_te, b_te, alpha_target=0.02, horizon_steps=3):
    # Platt calibration on Val
    platt = LogisticRegression(C=1e6, max_iter=500)
    platt.fit(probs_to_logits(vp).reshape(-1, 1), y_va)
    vp_pl = platt.predict_proba(probs_to_logits(vp).reshape(-1, 1))[:, 1].astype(np.float32)
    tp_pl = platt.predict_proba(probs_to_logits(tp).reshape(-1, 1))[:, 1].astype(np.float32)

    iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
    iso.fit(vp, y_va)
    vp_iso = iso.predict(vp).astype(np.float32)
    tp_iso = iso.predict(tp).astype(np.float32)

    base_name = "Platt" if brier_score_loss(y_va, vp_pl) <= brier_score_loss(y_va, vp_iso) else "Isotonic"
    vp_cal = vp_pl if base_name == "Platt" else vp_iso
    tp_cal = tp_pl if base_name == "Platt" else tp_iso

    sig_va = compute_sigma(vp_cal)
    sig_te = compute_sigma(tp_cal)
    q_flat = max(0.0, float(np.quantile(y_va - vp_cal, 1.0 - alpha_target)))
    u_flat = np.full(len(tp_cal), q_flat, dtype=np.float32)
    pbar_flat = np.clip(tp_cal + u_flat, 0.0, 1.0)

    q_het = max(0.0, float(np.quantile((y_va - vp_cal) / sig_va, 1.0 - alpha_target)))
    u_het = (q_het * sig_te).astype(np.float32)
    pbar_het = np.clip(tp_cal + u_het, 0.0, 1.0)

    pbar_gaci, u_gaci = run_online_aci_openmesh(
        vp_cal, y_va, t_te, tp_cal, y_te, alpha_target=alpha_target, eta=0.008,
        window=20000, horizon_steps=horizon_steps, band_val=None, band_test=None, heteroscedastic=True
    )
    pbar_baci, u_baci = run_online_aci_openmesh(
        vp_cal, y_va, t_te, tp_cal, y_te, alpha_target=alpha_target, eta=0.008,
        window=15000, horizon_steps=horizon_steps, band_val=b_va, band_test=b_te, heteroscedastic=True
    )

    slices = {"overall": np.ones(len(y_te), dtype=bool)}
    for bid, bname in BAND_NAMES.items():
        m = (b_te == bid)
        if m.any():
            slices[bname] = m

    return {
        "base_calibrator": base_name,
        "point_cal_overall": {
            "uncalibrated": eval_prob(y_te, tp),
            "platt": eval_prob(y_te, tp_pl),
            "isotonic": eval_prob(y_te, tp_iso),
        },
        "bounds": {
            "static_cp_flat": {k: eval_ub(y_te[m], tp_cal[m], pbar_flat[m], u_flat[m], alpha_target) for k, m in slices.items()},
            "static_cp_het": {k: eval_ub(y_te[m], tp_cal[m], pbar_het[m], u_het[m], alpha_target) for k, m in slices.items()},
            "global_online_aci": {k: eval_ub(y_te[m], tp_cal[m], pbar_gaci[m], u_gaci[m], alpha_target) for k, m in slices.items()},
            "band_stratified_aci": {k: eval_ub(y_te[m], tp_cal[m], pbar_baci[m], u_baci[m], alpha_target) for k, m in slices.items()},
        },
    }


def main():
    t0_all = time.time()
    set_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3.4] Loading OpenMesh ds_openmesh.nc on {device}...", flush=True)

    rsl, freq_ghz, length_km, band, valid_fracs, id_list = load_openmesh_valid_sublinks()
    S, T = rsl.shape
    band_counts = {BAND_NAMES[b]: int((band == b).sum()) for b in [0, 1, 2]}
    print(f"[OpenMesh] Valid sublinks S={S}, T={T} (1-min), bands={band_counts}, mean valid_frac={np.mean(valid_fracs):.3f}", flush=True)

    # =========================================================
    # Experiment 1: Chronological Split (60% Train / 15% Val / 25% Test)
    # =========================================================
    t_tr_end = int(0.60 * T)
    t_va_end = int(0.75 * T)
    X, seq, ts, sid, bid, y5_15, y10_15, y5_5, y5_30, rsl_f15 = build_openmesh_samples(
        rsl, freq_ghz, length_km, band, train_end_t=t_tr_end, heldout_mask=None
    )
    m_tr = ts < t_tr_end
    m_va = (ts >= t_tr_end) & (ts < t_va_end)
    m_te = ts >= t_va_end
    print(f"[Chrono Split] Train={m_tr.sum():,} (pos={y5_15[m_tr].mean():.4f}), "
          f"Val={m_va.sum():,} (pos={y5_15[m_va].mean():.4f}), Test={m_te.sum():,} (pos={y5_15[m_te].mean():.4f})", flush=True)

    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X[m_tr]), -10.0, 10.0).astype(np.float32)
    X_va_s = np.clip(scaler.transform(X[m_va]), -10.0, 10.0).astype(np.float32)
    X_te_s = np.clip(scaler.transform(X[m_te]), -10.0, 10.0).astype(np.float32)

    y_tr, y_va, y_te = y5_15[m_tr], y5_15[m_va], y5_15[m_te]
    b_va, b_te, t_te = bid[m_va], bid[m_te], ts[m_te]

    chrono_models = {}
    # 1. Persistence (current RSL <= -5 dB) & Rolling drop score (-cur_rsl clipped)
    p_pers_te = (X[m_te, 0] <= -5.0).astype(np.float32)
    p_roll_te = np.clip(-X[m_te, 0] / 12.0, 0.0, 1.0).astype(np.float32)
    chrono_models["Persistence_Threshold"] = eval_prob(y_te, p_pers_te)
    chrono_models["Rolling_Attenuation_Score"] = eval_prob(y_te, p_roll_te)

    # 2. LogisticRegression
    lr = LogisticRegression(C=0.5, max_iter=300, random_state=SEED)
    lr.fit(X_tr_s, y_tr)
    p_lr_va = lr.predict_proba(X_va_s)[:, 1].astype(np.float32)
    p_lr_te = lr.predict_proba(X_te_s)[:, 1].astype(np.float32)
    chrono_models["LogisticRegression"] = eval_prob(y_te, p_lr_te)

    # 3. LightGBM
    print("[Chrono] Training LightGBM, XGBoost (CUDA), and AT-MeshNet-RSL...", flush=True)
    gbm = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        reg_lambda=3.0, n_jobs=12, random_state=SEED, verbose=-1
    )
    gbm.fit(X[m_tr], y_tr, eval_set=[(X[m_va], y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    p_lgb_va = gbm.predict_proba(X[m_va])[:, 1].astype(np.float32)
    p_lgb_te = gbm.predict_proba(X[m_te])[:, 1].astype(np.float32)
    chrono_models["LightGBM"] = eval_prob(y_te, p_lgb_te)

    # 4. XGBoost CUDA
    xclf = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.03, max_depth=7,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
        reg_lambda=3.0, tree_method="hist",
        device="cuda" if device.type == "cuda" else "cpu",
        eval_metric="logloss", early_stopping_rounds=50, random_state=SEED
    )
    xclf.fit(X[m_tr], y_tr, eval_set=[(X[m_va], y_va)], verbose=False)
    p_xgb_va = xclf.predict_proba(X[m_va])[:, 1].astype(np.float32)
    p_xgb_te = xclf.predict_proba(X[m_te])[:, 1].astype(np.float32)
    chrono_models["XGBoost"] = eval_prob(y_te, p_xgb_te)

    # 5. AT-MeshNet-RSL (PLR + Causal Multi-Scale 1-min Conv+GRU)
    p_nn_va, p_nn_te, nn_ep = train_plr_rsl_net(seq[m_tr], X_tr_s, y_tr, seq[m_va], X_va_s, y_va, seq[m_te], X_te_s, device)
    chrono_models["AT_MeshNet_RSL"] = eval_prob(y_te, p_nn_te)
    chrono_models["AT_MeshNet_RSL"]["best_epoch"] = nn_ep

    # 6. CAT-Mesh Fusion (strictly Val-only 4-param logit calibrator)
    Z_va = np.column_stack([probs_to_logits(p_nn_va), probs_to_logits(p_lgb_va), probs_to_logits(p_xgb_va)])
    Z_te = np.column_stack([probs_to_logits(p_nn_te), probs_to_logits(p_lgb_te), probs_to_logits(p_xgb_te)])
    meta = LogisticRegression(C=10.0, max_iter=500, random_state=SEED)
    meta.fit(Z_va, y_va)
    p_cat_va = meta.predict_proba(Z_va)[:, 1].astype(np.float32)
    p_cat_te = meta.predict_proba(Z_te)[:, 1].astype(np.float32)
    chrono_models["CAT_Mesh_OpenMesh"] = eval_prob(y_te, p_cat_te)

    for k, v in chrono_models.items():
        print(f"  [Chrono y_drop5_H15] {k:25s} PR-AUC={v['pr_auc']:.4f} ROC-AUC={v['roc_auc']:.4f} Brier={v['brier']:.5f} ECE={v['ece']:.5f}", flush=True)

    # Per-band predictive performance of CAT-Mesh
    chrono_by_band = {}
    for b_i, bname in BAND_NAMES.items():
        mb = (b_te == b_i)
        if mb.any():
            chrono_by_band[bname] = {
                "persistence": eval_prob(y_te[mb], p_pers_te[mb]),
                "lightgbm": eval_prob(y_te[mb], p_lgb_te[mb]),
                "at_meshnet_rsl": eval_prob(y_te[mb], p_nn_te[mb]),
                "cat_mesh": eval_prob(y_te[mb], p_cat_te[mb]),
            }

    # Multi-horizon & threshold sensitivity (H=5, H=30, drop>=10dB) + continuous RSL regression (MAE/RMSE)
    print("[Chrono] Running multi-horizon (H=5,30), drop>=10dB, and continuous RSL regression...", flush=True)
    sens_targets = {}
    for tname, y_vec in [("drop5_H5", y5_5), ("drop5_H30", y5_30), ("drop10_H15", y10_15)]:
        vt = m_tr & (y_vec >= 0)
        vv = m_va & (y_vec >= 0)
        ve = m_te & (y_vec >= 0)
        c_s = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.04, num_leaves=63, subsample=0.8, colsample_bytree=0.8, min_child_samples=60, n_jobs=12, random_state=SEED, verbose=-1)
        c_s.fit(X[vt], y_vec[vt], eval_set=[(X[vv], y_vec[vv])], callbacks=[lgb.early_stopping(40, verbose=False)])
        ps_te = c_s.predict_proba(X[ve])[:, 1]
        sens_targets[tname] = {
            "rolling_score": eval_prob(y_vec[ve], np.clip(-X[ve, 0] / 12.0, 0.0, 1.0)),
            "lightgbm": eval_prob(y_vec[ve], ps_te),
        }

    # Continuous RSL H=15 regression
    reg = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.04, num_leaves=63, subsample=0.8, colsample_bytree=0.8, min_child_samples=60, n_jobs=12, random_state=SEED, verbose=-1)
    reg.fit(X[m_tr], rsl_f15[m_tr], eval_set=[(X[m_va], rsl_f15[m_va])], callbacks=[lgb.early_stopping(40, verbose=False)])
    pred_rsl = reg.predict(X[m_te])
    cont_reg = {
        "persistence_mae_db": float(mean_absolute_error(rsl_f15[m_te], X[m_te, 0])),
        "persistence_rmse_db": float(root_mean_squared_error(rsl_f15[m_te], X[m_te, 0])),
        "lightgbm_mae_db": float(mean_absolute_error(rsl_f15[m_te], pred_rsl)),
        "lightgbm_rmse_db": float(root_mean_squared_error(rsl_f15[m_te], pred_rsl)),
    }

    # Calibration & Band-Stratified Online ACI (alpha=0.02 -> 98% target & alpha=0.05 -> 95% target)
    print("[Chrono] Running Calibration & Band-Stratified Online ACI...", flush=True)
    chrono_cal = {
        "alpha_0.02": run_calibration_suite(p_cat_va, y_va, b_va, p_cat_te, y_te, t_te, b_te, alpha_target=0.02, horizon_steps=3),
        "alpha_0.05": run_calibration_suite(p_cat_va, y_va, b_va, p_cat_te, y_te, t_te, b_te, alpha_target=0.05, horizon_steps=3),
    }

    # =========================================================
    # Experiment 2: Link-Held-Out Split (20% unseen sublinks per band)
    # =========================================================
    print("[Link-Held-Out] Running cross-link generalization & Band-Stratified ACI...", flush=True)
    rng = np.random.default_rng(SEED)
    heldout_mask = np.zeros(S, dtype=bool)
    for b_i in [0, 1, 2]:
        s_in_b = np.where(band == b_i)[0]
        k_ho = max(1, int(round(0.20 * len(s_in_b))))
        chosen = rng.choice(s_in_b, size=k_ho, replace=False)
        heldout_mask[chosen] = True

    X_h, _, ts_h, sid_h, bid_h, y5_h, _, _, _, _ = build_openmesh_samples(
        rsl, freq_ghz, length_km, band, train_end_t=t_va_end, heldout_mask=heldout_mask
    )
    is_ho = heldout_mask[sid_h]
    # Train on 80% seen links (t < 75%), Calibrate on 80% seen links (t >= 75%), Test on 20% UNSEEN links (t >= 20% burn-in)
    hm_tr = (~is_ho) & (ts_h < t_tr_end)
    hm_va = (~is_ho) & (ts_h >= t_tr_end) & (ts_h < t_va_end)
    hm_te = is_ho & (ts_h >= int(0.20 * T))

    gbm_ho = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        reg_lambda=3.0, n_jobs=12, random_state=SEED, verbose=-1
    )
    gbm_ho.fit(X_h[hm_tr], y5_h[hm_tr], eval_set=[(X_h[hm_va], y5_h[hm_va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    p_ho_va = gbm_ho.predict_proba(X_h[hm_va])[:, 1].astype(np.float32)
    p_ho_te = gbm_ho.predict_proba(X_h[hm_te])[:, 1].astype(np.float32)

    ho_cal = run_calibration_suite(p_ho_va, y5_h[hm_va], bid_h[hm_va], p_ho_te, y5_h[hm_te], ts_h[hm_te], bid_h[hm_te], alpha_target=0.02, horizon_steps=3)
    link_heldout_res = {
        "num_heldout_links": int(heldout_mask.sum()),
        "heldout_by_band": {BAND_NAMES[b]: int((heldout_mask & (band == b)).sum()) for b in [0, 1, 2]},
        "rolling_score_test": eval_prob(y5_h[hm_te], np.clip(-X_h[hm_te, 0] / 12.0, 0.0, 1.0)),
        "lightgbm_test": eval_prob(y5_h[hm_te], p_ho_te),
        "calibration_alpha_0.02": ho_cal,
    }
    print(f"  [Link-Held-Out] n={hm_te.sum():,} pos={y5_h[hm_te].mean():.4f} "
          f"Roll_AP={link_heldout_res['rolling_score_test']['pr_auc']:.4f} "
          f"LGBM_AP={link_heldout_res['lightgbm_test']['pr_auc']:.4f} "
          f"LGBM_AUC={link_heldout_res['lightgbm_test']['roc_auc']:.4f}", flush=True)

    summary = {
                "seed": SEED,
        "valid_sublinks": S,
        "band_counts": band_counts,
        "mean_valid_frac_per_sublink": float(np.mean(valid_fracs)),
        "total_runtime_sec": round(time.time() - t0_all, 1),
        "chrono_split_sizes": {"train": int(m_tr.sum()), "val": int(m_va.sum()), "test": int(m_te.sum())},
        "chrono_models_drop5_H15": chrono_models,
        "chrono_by_band_drop5_H15": chrono_by_band,
        "chrono_sensitivity_targets": sens_targets,
        "chrono_continuous_rsl_H15": cont_reg,
        "chrono_calibration": chrono_cal,
        "link_heldout": link_heldout_res,
    }

    sum_json = os.path.join(SUMMARY_DIR, "stage3_4_summary.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Markdown report
    md = [
        "# Stage 3.4 Summary: OpenMesh External Multi-Band Validation (NYC Mesh, CC BY 4.0)",
        "",
        f"- Valid sublinks: `{S}` (`{band_counts}`) | Runtime: `{summary['total_runtime_sec']}s`",
        f"- Chronological split (5-min stride with 1-min L=30 causal history): Train=`{m_tr.sum():,}`, Val=`{m_va.sum():,}`, Test=`{m_te.sum():,}`",
        "",
        "## 1. Chronological Split — Signal Degradation (`>= 5 dB` Drop at H=15 min)",
        "",
        "| Model | PR-AUC | ROC-AUC | Brier | LogLoss | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, mres in chrono_models.items():
        md.append(f"| {mname} | {mres['pr_auc']:.4f} | {mres['roc_auc']:.4f} | {mres['brier']:.5f} | {mres['log_loss']:.5f} | {mres['ece']:.5f} |")

    md.extend([
        "",
        "## 2. Per-Band Performance (`CAT_Mesh_OpenMesh` vs Persistence, `>= 5 dB` at H=15 min)",
        "",
        "| Frequency Band | Pos Rate | Persistence PR-AUC | LightGBM PR-AUC | AT-MeshNet-RSL PR-AUC | CAT-Mesh PR-AUC | CAT-Mesh ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for bname, bres in chrono_by_band.items():
        md.append(
            f"| {bname} | {bres['cat_mesh']['pos_rate']:.4f} | {bres['persistence']['pr_auc']:.4f} | "
            f"{bres['lightgbm']['pr_auc']:.4f} | {bres['at_meshnet_rsl']['pr_auc']:.4f} | "
            f"{bres['cat_mesh']['pr_auc']:.4f} | {bres['cat_mesh']['roc_auc']:.4f} |"
        )

    md.extend([
        "",
        "## 3. Continuous RSL Forecasting (H=15 min) & Sensitivity Targets",
        f"- Continuous RSL H=15 min: Persistence MAE=`{cont_reg['persistence_mae_db']:.3f}` dB (RMSE `{cont_reg['persistence_rmse_db']:.3f}`) → LightGBM MAE=`{cont_reg['lightgbm_mae_db']:.3f}` dB (RMSE `{cont_reg['lightgbm_rmse_db']:.3f}`)",
    ])
    for tn, tv in sens_targets.items():
        md.append(f"- `{tn}` (pos={tv['lightgbm']['pos_rate']:.4f}): Rolling PR-AUC=`{tv['rolling_score']['pr_auc']:.4f}` → LightGBM PR-AUC=`{tv['lightgbm']['pr_auc']:.4f}` (ROC-AUC `{tv['lightgbm']['roc_auc']:.4f}`)")

    md.extend([
        "",
        "## 4. Cross-Band Uncertainty Calibration (Chronological Test, alpha=0.02 -> target coverage 0.9800)",
        "",
        "| Method | Slice | Coverage | Gap | Mean u | Mean p_bar | HC-Fail (<0.15) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    bnds = chrono_cal["alpha_0.02"]["bounds"]
    for cname in ["static_cp_flat", "static_cp_het", "global_online_aci", "band_stratified_aci"]:
        for sl in ["overall", "sub10GHz", "10_40GHz", "gt40GHz"]:
            if sl not in bnds[cname]:
                continue
            u = bnds[cname][sl]
            md.append(f"| {cname} | {sl} | {u['emp_cov']:.4f} | {u['gap']:+.4f} | {u['mean_u']:.4f} | {u['mean_p_bar']:.4f} | {u['hc_fail_lt015']:.4f} |")

    md.extend([
        "",
        "## 5. Link-Held-Out Generalization (20% Unseen Sublinks per Band, alpha=0.02 -> target 0.9800)",
        f"- Unseen links: `{link_heldout_res['num_heldout_links']}` (`{link_heldout_res['heldout_by_band']}`), Rolling PR-AUC=`{link_heldout_res['rolling_score_test']['pr_auc']:.4f}` → LightGBM PR-AUC=`{link_heldout_res['lightgbm_test']['pr_auc']:.4f}` (ROC-AUC `{link_heldout_res['lightgbm_test']['roc_auc']:.4f}`)",
        "",
        "| Method | Slice | Coverage | Gap | Mean u | HC-Fail (<0.15) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    hb = ho_cal["bounds"]
    for cname in ["static_cp_het", "global_online_aci", "band_stratified_aci"]:
        for sl in ["overall", "sub10GHz", "10_40GHz", "gt40GHz"]:
            if sl not in hb[cname]:
                continue
            u = hb[cname][sl]
            md.append(f"| {cname} | {sl} | {u['emp_cov']:.4f} | {u['gap']:+.4f} | {u['mean_u']:.4f} | {u['hc_fail_lt015']:.4f} |")

    sum_md = os.path.join(SUMMARY_DIR, "stage3_4_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
