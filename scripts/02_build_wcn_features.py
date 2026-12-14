#!/usr/bin/env python3
"""Stage 3.1a: Build strictly causal WCN feature matrix & sequence tensors (Remote Only).

Strictly follows Gate 2 frozen splits:
  - Train: t in [12, 4499] (used for ALL medians, baselines, and scalers)
  - Val/Cal: t in [4500, 5799]
  - Test: t in [5800, 7930 - H] (contains Event A [6330..6383] & Event B [7511..7631])

Outputs (remote only):
  <CATMESH_ROOT>/data/processed/wcn_features.npz
"""

import bz2
import json
import os
import pickle
import time
from collections import deque

import numpy as np
import pandas as pd

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RAW_HARVARD = os.path.join(ROOT, "data/raw/harvard_wcn_v1.2")
PROC_DIR = os.path.join(ROOT, "data/processed")
os.makedirs(PROC_DIR, exist_ok=True)

TRAIN_END = 4500  # Train is t < 4500 (strictly causal)
LOOKBACK = 12

TEL_PREFIXES = [
    "loadavg-m1",
    "processes",
    "idle.rate",
    "softirq.rate",
    "system.rate",
    "txb.rate",
    "rxb.rate",
    "txe.rate",
    "rxe.rate",
    "txp.rate",
    "rxp.rate",
    "sum.xb.rate",
    "diff.xb.rate",
]


def bfs_distances_to_target(adj_bool, target_idx, cap=15):
    """Directed shortest-hop distance from every node u to target_idx (reverse BFS)."""
    n = adj_bool.shape[0]
    dist = np.full(n, cap, dtype=np.int16)
    dist[target_idx] = 0
    q = deque([target_idx])
    while q:
        curr = q.popleft()
        d_next = dist[curr] + 1
        if d_next >= cap:
            continue
        # predecessors of curr: u such that adj_bool[u, curr] is True
        preds = np.where(adj_bool[:, curr])[0]
        for p in preds:
            if dist[p] > d_next:
                dist[p] = d_next
                q.append(int(p))
    return dist


def load_node_telemetry(uid_map, n_steps):
    """Load wide telemetry CSV and align into (T, N, F_tel + 1_missing) with train-only imputation."""
    t0 = time.time()
    csv_path = os.path.join(RAW_HARVARD, "dataset_meshmon.gz")
    df = pd.read_csv(csv_path, compression="gzip", low_memory=False)
    assert len(df) == n_steps, f"Row mismatch: {len(df)} != {n_steps}"

    n_nodes = len(uid_map)
    n_feat = len(TEL_PREFIXES)
    tel_raw = np.full((n_steps, n_nodes, n_feat), np.nan, dtype=np.float32)

    cols_set = set(df.columns)
    for nid, idx in uid_map.items():
        for f_i, pref in enumerate(TEL_PREFIXES):
            cname = f"{pref}-{nid}"
            if cname in cols_set:
                vals = pd.to_numeric(df[cname], errors="coerce").to_numpy(dtype=np.float32)
                tel_raw[:, idx, f_i] = vals

    # Explicit node-level missingness fraction across telemetry metrics at each (t, node)
    tel_missing = np.isnan(tel_raw).mean(axis=2).astype(np.float32)  # (T, N)

    # Train-only median imputation per (node, feature), fallback to train-only global feature median, then 0
    train_slice = tel_raw[:TRAIN_END]
    with np.errstate(all="ignore"):
        global_med = np.nanmedian(train_slice, axis=(0, 1))
        global_med = np.where(np.isnan(global_med), 0.0, global_med).astype(np.float32)
        node_med = np.nanmedian(train_slice, axis=0)  # (N, F)
    for f_i in range(n_feat):
        bad = np.isnan(node_med[:, f_i])
        node_med[bad, f_i] = global_med[f_i]

    tel_imp = tel_raw.copy()
    for idx in range(n_nodes):
        for f_i in range(n_feat):
            m = np.isnan(tel_imp[:, idx, f_i])
            if m.any():
                tel_imp[m, idx, f_i] = node_med[idx, f_i]

    # Log-compress heavy-tailed traffic/rate counters (indices 5..12) with signed log1p
    for f_i in range(5, n_feat):
        x = tel_imp[:, :, f_i]
        tel_imp[:, :, f_i] = np.sign(x) * np.log1p(np.abs(x))

    # Also compute 3-step rolling deltas for key telemetry metrics (loadavg, txb, rxb, txe, rxe)
    delta_indices = [0, 5, 6, 7, 8]
    tel_delta3 = np.zeros((n_steps, n_nodes, len(delta_indices)), dtype=np.float32)
    tel_delta3[3:] = tel_imp[3:, :, delta_indices] - tel_imp[:-3, :, delta_indices]

    tel_full = np.concatenate([tel_imp, tel_delta3, tel_missing[:, :, None]], axis=2).astype(np.float32)
    tel_names = (
        list(TEL_PREFIXES)
        + [f"{TEL_PREFIXES[i]}_d3" for i in delta_indices]
        + ["tel_missing_frac"]
    )
    print(f"[Telemetry] Loaded shape={tel_full.shape} in {time.time()-t0:.1f}s", flush=True)
    return tel_full, tel_names


def main():
    t_start = time.time()
    rt_path = os.path.join(RAW_HARVARD, "dataset_meshmon_rt.pkl.bz2")
    with bz2.open(rt_path, "rb") as f:
        rt_dict = pickle.load(f)

    uid_map = rt_dict["uid"]
    dates = rt_dict["date"]
    adj_list = rt_dict["adj"]
    rt_list = rt_dict["rt"]
    metric_list = rt_dict["metric"]

    T = len(adj_list)
    N = len(uid_map)
    idx_gw24 = int(uid_map[24])
    idx_hub76 = int(uid_map[76])
    print(f"[Load] T={T}, N={N}, gw24_idx={idx_gw24}, hub76_idx={idx_hub76}", flush=True)

    # Stack into contiguous arrays
    adj = np.stack([np.asarray(a, dtype=np.bool_) for a in adj_list], axis=0)      # (T, N, N)
    rt_arr = np.stack([np.asarray(r, dtype=np.int16) for r in rt_list], axis=0)    # (T, N, N)
    met_raw = np.stack([np.asarray(m, dtype=np.int64) for m in metric_list], axis=0)
    # Positive metric log1p; -1 or <=0 -> 0.0
    log_met = np.where(met_raw > 0, np.log1p(np.maximum(met_raw, 0).astype(np.float64)), 0.0).astype(np.float32)
    # Remove self-loops from adj
    for i in range(N):
        adj[:, i, i] = False

    # Load aligned node telemetry
    tel_node, tel_names = load_node_telemetry(uid_map, T)

    # Active nodes at each t: nodes with in-degree + out-degree > 0
    out_deg = adj.sum(axis=2, dtype=np.int32)          # (T, N)
    in_deg = adj.sum(axis=1, dtype=np.int32)           # (T, N)
    tot_deg = out_deg + in_deg                         # (T, N)
    node_active = tot_deg > 0                          # (T, N)
    net_edges = adj.sum(axis=(1, 2), dtype=np.int32)   # (T,)
    net_nodes = node_active.sum(axis=1, dtype=np.int32)

    # Neighbor Jaccard turnover (1 - Jaccard of combined in/out neighbors) over lag 1 and lag 6
    nbr_sym = adj | np.transpose(adj, (0, 2, 1))       # (T, N, N) bool
    turnover_1 = np.zeros((T, N), dtype=np.float32)
    turnover_6 = np.zeros((T, N), dtype=np.float32)
    for lag, out_arr in [(1, turnover_1), (6, turnover_6)]:
        inter = (nbr_sym[lag:] & nbr_sym[:-lag]).sum(axis=2, dtype=np.float32)
        union = (nbr_sym[lag:] | nbr_sym[:-lag]).sum(axis=2, dtype=np.float32)
        out_arr[lag:] = np.where(union > 0, 1.0 - inter / np.maximum(union, 1.0), 0.0)

    # Routing-table load on directed edge (u, v): fraction of valid destinations at u using next-hop v
    # And routing-table churn at node u: fraction of destinations changing next-hop from t-1 to t
    rt_edge_load = np.zeros((T, N, N), dtype=np.float32)
    rt_churn_1 = np.zeros((T, N), dtype=np.float32)
    valid_rt_mask = (rt_arr >= 0) & (rt_arr < N)
    valid_cnt = valid_rt_mask.sum(axis=2, dtype=np.float32)  # (T, N)
    for t in range(T):
        r_t = rt_arr[t]
        for u in range(N):
            vc = valid_cnt[t, u]
            if vc > 0:
                nhs = r_t[u][valid_rt_mask[t, u]]
                bc = np.bincount(nhs, minlength=N)
                rt_edge_load[t, u] = bc / vc
        if t > 0:
            changed = (rt_arr[t] != rt_arr[t - 1]) & (valid_rt_mask[t] | valid_rt_mask[t - 1])
            denom = (valid_rt_mask[t] | valid_rt_mask[t - 1]).sum(axis=1, dtype=np.float32)
            rt_churn_1[t] = np.where(denom > 0, changed.sum(axis=1, dtype=np.float32) / np.maximum(denom, 1.0), 0.0)

    # BFS distances to gateway 24 and hub 76
    dist_gw24 = np.zeros((T, N), dtype=np.int16)
    dist_hub76 = np.zeros((T, N), dtype=np.int16)
    for t in range(T):
        dist_gw24[t] = bfs_distances_to_target(adj[t], idx_gw24, cap=15)
        dist_hub76[t] = bfs_distances_to_target(adj[t], idx_hub76, cap=15)

    # Identify all unique directed edges ever observed
    ever_present = adj.any(axis=0)
    eu_arr, ev_arr = np.where(ever_present)
    E = len(eu_arr)
    edge_lookup = np.full((N, N), -1, dtype=np.int32)
    for eid, (u, v) in enumerate(zip(eu_arr, ev_arr)):
        edge_lookup[u, v] = eid
    rev_eid = np.array([edge_lookup[v, u] for u, v in zip(eu_arr, ev_arr)], dtype=np.int32)
    print(f"[Edges] Unique directed edges observed across 31 days: E={E}", flush=True)

    # Dense per-edge time series (T, E)
    pres = adj[:, eu_arr, ev_arr].astype(np.uint8)              # (T, E)
    emet = log_met[:, eu_arr, ev_arr].astype(np.float32)        # (T, E)
    emet_raw = met_raw[:, eu_arr, ev_arr].astype(np.float64)    # (T, E)
    eload = rt_edge_load[:, eu_arr, ev_arr].astype(np.float32)  # (T, E)

    # Train-only per-edge baseline median raw metric (for degradation target y_deg50)
    train_met_pos = np.where((pres[:TRAIN_END] == 1) & (emet_raw[:TRAIN_END] > 0), emet_raw[:TRAIN_END], np.nan)
    with np.errstate(all="ignore"):
        edge_met_base = np.nanmedian(train_met_pos, axis=0)
        global_met_base = float(np.nanmedian(train_met_pos))
    edge_met_base = np.where(np.isnan(edge_met_base), global_met_base, edge_met_base)

    # Rolling temporal features along axis=0 (strictly causal)
    streak = np.zeros((T, E), dtype=np.int32)
    time_since_drop = np.zeros((T, E), dtype=np.int32)
    for t in range(T):
        if t == 0:
            streak[t] = pres[t]
            time_since_drop[t] = pres[t]
        else:
            streak[t] = np.where(pres[t] == 1, streak[t - 1] + 1, 0)
            time_since_drop[t] = np.where(pres[t] == 0, 0, time_since_drop[t - 1] + 1)

    pres_f = pres.astype(np.float32)
    csum_pres = np.vstack([np.zeros((1, E), dtype=np.float32), np.cumsum(pres_f, axis=0)])
    flips = np.vstack([np.zeros((1, E), dtype=np.float32), np.abs(np.diff(pres_f, axis=0))])
    csum_flips = np.vstack([np.zeros((1, E), dtype=np.float32), np.cumsum(flips, axis=0)])

    def rolling_mean(csum, win):
        out = np.zeros((T, E), dtype=np.float32)
        out[win - 1:] = (csum[win:] - csum[:-win]) / float(win)
        return out

    pres_r3 = rolling_mean(csum_pres, 3)
    pres_r6 = rolling_mean(csum_pres, 6)
    pres_r12 = rolling_mean(csum_pres, 12)
    flip_r6 = np.zeros((T, E), dtype=np.float32)
    flip_r6[6:] = (csum_flips[7:] - csum_flips[1:-6]) / 6.0
    flip_r12 = np.zeros((T, E), dtype=np.float32)
    flip_r12[12:] = (csum_flips[13:] - csum_flips[1:-12]) / 12.0

    # Rolling metric stats over L=12 (masked by presence)
    met_pres = np.where(pres == 1, emet, 0.0).astype(np.float32)
    csum_met = np.vstack([np.zeros((1, E), dtype=np.float32), np.cumsum(met_pres, axis=0)])
    csum_met2 = np.vstack([np.zeros((1, E), dtype=np.float32), np.cumsum(met_pres * met_pres, axis=0)])
    met_mean12 = np.zeros((T, E), dtype=np.float32)
    met_std12 = np.zeros((T, E), dtype=np.float32)
    met_cnt12 = np.maximum(csum_pres[12:] - csum_pres[:-12], 1.0)
    m12 = (csum_met[12:] - csum_met[:-12]) / met_cnt12
    v12 = np.maximum((csum_met2[12:] - csum_met2[:-12]) / met_cnt12 - m12 * m12, 0.0)
    met_mean12[11:] = m12
    met_std12[11:] = np.sqrt(v12)
    met_slope6 = np.zeros((T, E), dtype=np.float32)
    met_slope6[6:] = (emet[6:] - emet[:-6]) / 6.0
    met_ratio12 = np.where(met_mean12 > 0, emet / np.maximum(met_mean12, 1e-3), 1.0).astype(np.float32)

    # Compact per-(t, eid) sequence tensor for GPU GRU/TCN (C_seq = 12 channels)
    # Channels: pres, rev_pres, emet, met_delta1, eload, u_deg, v_deg, u_turn1, v_turn1, u_churn1, v_churn1, net_edges_norm
    rev_pres_mat = np.where(rev_eid[None, :] >= 0, pres[:, np.maximum(rev_eid, 0)], 0).astype(np.float32)
    rev_pres_r12_mat = np.where(rev_eid[None, :] >= 0, pres_r12[:, np.maximum(rev_eid, 0)], 0.0).astype(np.float32)
    rev_met_mat = np.where(rev_eid[None, :] >= 0, emet[:, np.maximum(rev_eid, 0)], 0.0).astype(np.float32)

    emet_d1 = np.zeros_like(emet)
    emet_d1[1:] = emet[1:] - emet[:-1]

    seq_tensor = np.stack([
        pres_f,
        rev_pres_mat,
        emet / 25.0,
        emet_d1 / 5.0,
        eload,
        (out_deg[:, eu_arr] + in_deg[:, eu_arr]).astype(np.float32) / 30.0,
        (out_deg[:, ev_arr] + in_deg[:, ev_arr]).astype(np.float32) / 30.0,
        turnover_1[:, eu_arr],
        turnover_1[:, ev_arr],
        rt_churn_1[:, eu_arr],
        rt_churn_1[:, ev_arr],
        np.broadcast_to((net_edges[:, None].astype(np.float32) / 280.0), (T, E)),
    ], axis=2).astype(np.float32)  # (T, E, 12)
    print(f"[SeqTensor] Built shape={seq_tensor.shape} ({seq_tensor.nbytes/1e6:.1f} MB)", flush=True)

    # Assemble tabular rows for all active directed edges at t in [LOOKBACK, T - 2]
    # Note: we keep up to T - 2 so H=1 is always defined; for H=3/6 we mask valid t <= T - 1 - H
    deg_d1 = np.zeros((T, N), dtype=np.int32)
    deg_d1[1:] = tot_deg[1:] - tot_deg[:-1]
    deg_d3 = np.zeros((T, N), dtype=np.int32)
    deg_d3[3:] = tot_deg[3:] - tot_deg[:-3]
    net_d1 = np.zeros(T, dtype=np.int32)
    net_d1[1:] = net_edges[1:] - net_edges[:-1]
    net_d3 = np.zeros(T, dtype=np.int32)
    net_d3[3:] = net_edges[3:] - net_edges[:-3]

    t_indices, eid_indices = np.where(pres[LOOKBACK : T - 1] == 1)
    t_indices = (t_indices + LOOKBACK).astype(np.int32)
    eid_indices = eid_indices.astype(np.int32)
    u_indices = eu_arr[eid_indices].astype(np.int16)
    v_indices = ev_arr[eid_indices].astype(np.int16)
    M = len(t_indices)
    print(f"[Tabular] Extracting M={M:,} active edge-time samples...", flush=True)

    # Group 1: Temporal edge features (9)
    g1_names = [
        "log_streak", "pres_r3", "pres_r6", "pres_r12",
        "flip_r6", "flip_r12", "rev_present", "rev_pres_r12", "log_time_since_drop"
    ]
    G1 = np.column_stack([
        np.log1p(streak[t_indices, eid_indices]).astype(np.float32),
        pres_r3[t_indices, eid_indices],
        pres_r6[t_indices, eid_indices],
        pres_r12[t_indices, eid_indices],
        flip_r6[t_indices, eid_indices],
        flip_r12[t_indices, eid_indices],
        rev_pres_mat[t_indices, eid_indices],
        rev_pres_r12_mat[t_indices, eid_indices],
        np.log1p(time_since_drop[t_indices, eid_indices]).astype(np.float32),
    ])

    # Group 2: Local graph & topology context (20)
    g2_names = [
        "u_out_deg", "u_in_deg", "v_out_deg", "v_in_deg",
        "u_deg_d1", "u_deg_d3", "v_deg_d1", "v_deg_d3",
        "u_turn1", "u_turn6", "v_turn1", "v_turn6",
        "net_edges", "net_edges_d1", "net_edges_d3", "net_nodes",
        "u_dist_gw24", "v_dist_gw24", "u_dist_hub76", "v_dist_hub76",
    ]
    G2 = np.column_stack([
        out_deg[t_indices, u_indices].astype(np.float32),
        in_deg[t_indices, u_indices].astype(np.float32),
        out_deg[t_indices, v_indices].astype(np.float32),
        in_deg[t_indices, v_indices].astype(np.float32),
        deg_d1[t_indices, u_indices].astype(np.float32),
        deg_d3[t_indices, u_indices].astype(np.float32),
        deg_d1[t_indices, v_indices].astype(np.float32),
        deg_d3[t_indices, v_indices].astype(np.float32),
        turnover_1[t_indices, u_indices],
        turnover_6[t_indices, u_indices],
        turnover_1[t_indices, v_indices],
        turnover_6[t_indices, v_indices],
        net_edges[t_indices].astype(np.float32),
        net_d1[t_indices].astype(np.float32),
        net_d3[t_indices].astype(np.float32),
        net_nodes[t_indices].astype(np.float32),
        dist_gw24[t_indices, u_indices].astype(np.float32),
        dist_gw24[t_indices, v_indices].astype(np.float32),
        dist_hub76[t_indices, u_indices].astype(np.float32),
        dist_hub76[t_indices, v_indices].astype(np.float32),
    ])

    # Group 3: BMX6 metric & routing context (9)
    g3_names = [
        "log_met_uv", "log_met_vu", "met_mean12", "met_std12",
        "met_ratio12", "met_slope6", "rt_edge_load", "u_rt_churn1", "v_rt_churn1",
    ]
    G3 = np.column_stack([
        emet[t_indices, eid_indices],
        rev_met_mat[t_indices, eid_indices],
        met_mean12[t_indices, eid_indices],
        met_std12[t_indices, eid_indices],
        met_ratio12[t_indices, eid_indices],
        met_slope6[t_indices, eid_indices],
        eload[t_indices, eid_indices],
        rt_churn_1[t_indices, u_indices],
        rt_churn_1[t_indices, v_indices],
    ])

    # Group 4: Node telemetry for endpoints u and v (2 * 19 = 38)
    g4_names = [f"u_{c}" for c in tel_names] + [f"v_{c}" for c in tel_names]
    G4 = np.hstack([tel_node[t_indices, u_indices], tel_node[t_indices, v_indices]]).astype(np.float32)

    X = np.hstack([G1, G2, G3, G4]).astype(np.float32)
    feature_names = g1_names + g2_names + g3_names + g4_names
    group_slices = {
        "temporal_edge": [0, len(g1_names)],
        "graph_context": [len(g1_names), len(g1_names) + len(g2_names)],
        "bmx6_routing": [len(g1_names) + len(g2_names), len(g1_names) + len(g2_names) + len(g3_names)],
        "node_telemetry": [len(g1_names) + len(g2_names) + len(g3_names), len(feature_names)],
    }

    # Build targets for H in {1, 3, 6}
    targets = {}
    for H in [1, 3, 6]:
        t_fut = np.minimum(t_indices + H, T - 1)
        valid_h = (t_indices + H) < T
        absent = (pres[t_fut, eid_indices] == 0)
        both_alive = node_active[t_fut, u_indices] & node_active[t_fut, v_indices]
        y_all = np.where(valid_h, absent.astype(np.int8), -1)
        y_link = np.where(valid_h, (absent & both_alive).astype(np.int8), -1)
        targets[f"y_all_H{H}"] = y_all
        targets[f"y_link_H{H}"] = y_link

    # Severe degradation target at H=1: disappears OR raw metric < 50% of train-only edge baseline
    t_f1 = t_indices + 1
    deg50 = (pres[t_f1, eid_indices] == 0) | (emet_raw[t_f1, eid_indices] < 0.5 * edge_met_base[eid_indices])
    targets["y_deg50_H1"] = deg50.astype(np.int8)

    # Also build compact node-unavailability dataset for correlated-failure sensitivity (Stage 3.2)
    # For every active node v at t in [LOOKBACK, T-2], predict whether node v becomes inactive at t+1
    nt_idx, nv_idx = np.where(node_active[LOOKBACK : T - 1])
    nt_idx = (nt_idx + LOOKBACK).astype(np.int32)
    nv_idx = nv_idx.astype(np.int16)
    node_X = np.hstack([
        out_deg[nt_idx, nv_idx][:, None].astype(np.float32),
        in_deg[nt_idx, nv_idx][:, None].astype(np.float32),
        deg_d1[nt_idx, nv_idx][:, None].astype(np.float32),
        deg_d3[nt_idx, nv_idx][:, None].astype(np.float32),
        turnover_1[nt_idx, nv_idx][:, None],
        turnover_6[nt_idx, nv_idx][:, None],
        rt_churn_1[nt_idx, nv_idx][:, None],
        net_edges[nt_idx][:, None].astype(np.float32),
        net_d1[nt_idx][:, None].astype(np.float32),
        dist_gw24[nt_idx, nv_idx][:, None].astype(np.float32),
        tel_node[nt_idx, nv_idx],
    ]).astype(np.float32)
    node_y_H1 = (~node_active[nt_idx + 1, nv_idx]).astype(np.int8)

    out_path = os.path.join(PROC_DIR, "wcn_features.npz")
    np.savez(
        out_path,
        X=X,
        t=t_indices,
        eid=eid_indices,
        u=u_indices,
        v=v_indices,
        eu_arr=eu_arr.astype(np.int16),
        ev_arr=ev_arr.astype(np.int16),
        seq_tensor=seq_tensor,
        node_X=node_X,
        node_t=nt_idx,
        node_v=nv_idx,
        node_y_H1=node_y_H1,
        feature_names=np.array(feature_names),
        group_slices_json=np.array(json.dumps(group_slices)),
        idx_gw24=np.int32(idx_gw24),
        idx_hub76=np.int32(idx_hub76),
        **targets,
    )
    print(f"[Saved] {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) in {time.time()-t_start:.1f}s", flush=True)
    print(f"  X={X.shape}, node_X={node_X.shape}, y_all_H1 pos={targets['y_all_H1'].mean():.4f}, "
          f"y_link_H1 pos={targets['y_link_H1'].mean():.4f}, y_deg50_H1 pos={targets['y_deg50_H1'].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
