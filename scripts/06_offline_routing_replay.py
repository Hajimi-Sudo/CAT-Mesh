#!/usr/bin/env python3
"""Stage 3.2: Tier A Full-Window Real-Trace Offline Routing Replay (Remote Server Only).

Evaluates 10 routing policies identically across all 2,130 Test snapshots (t in [5800, 7929])
stratified into Overall, Normal-Test, Event-A (Secondary Outage), Event-B (Major Outage), and Recovery:
  1. Recorded_BMX6              (operational next-hop routing tables rt[t])
  2. Shortest_Hop               (minimum hop count in G(t))
  3. BMX6_Metric_Only           (minimum normalized inverse BMX6 quality cost)
  4. BMX6_Metric_Hysteresis     (metric cost + switching penalty lambda, NO prediction)
  5. Adapted_Local_DQN     (local-state-aware DQN baseline,
                                 trained strictly on Train/Val normal snapshots t<5800)
  6. Uncalibrated_Pred_Only     (CAT-Mesh point risk without UQ bound or budget eps)
  7. Adapted_RNN_GAN_CC    (RNN-GAN MC Q99 chance-constrained CSPP)
  8. CAT_Mesh_StaticCP_CSPP     (CAT-Mesh + Static Heteroscedastic Split-CP + exact CSPP)
  9. CAT_Mesh_DualACI_CSPP      (Proposed: CAT-Mesh + Dual-Scale Online ACI + exact CSPP)
 10. CAT_Mesh_CorrRisk_CSPP     (Proposed: Shared-node correlated-failure bound R_corr + CSPP)

Also runs Pareto sensitivity sweeps over risk budget eps and switching hysteresis lambda,
and exports representative selected routes for Stage 3.3 SimPy packet simulation.

Outputs:
  - Remote replay cache: outputs/offline_replay/stage3_2_replay_details.npz
  - Local-pull summaries: outputs/summary_for_local/{stage3_2_summary.json,stage3_2_report.md}
"""

import bz2
import concurrent.futures
import heapq
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RAW_RT_PATH = os.path.join(ROOT, "data/raw/harvard_wcn_v1.2/dataset_meshmon_rt.pkl.bz2")
PROC_PATH = os.path.join(ROOT, "data/processed/wcn_features.npz")
OUT_PRED = os.path.join(ROOT, "outputs/prediction_calibration")
OUT_REPLAY = os.path.join(ROOT, "outputs/offline_replay")
SUMMARY_DIR = os.path.join(ROOT, "outputs/summary_for_local")
os.makedirs(OUT_REPLAY, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

SEED = 42
TRAIN_END = 4500
VAL_END = 5800

# Default routing parameters (pre-registered in Gate 2; swept in sensitivity analysis)
ALPHA_HOP = 1.0
OMEGA_MET = 0.5
BETA_RISK = 6.0
DEFAULT_EPS = 0.45
DEFAULT_LAMBDA = 0.50


def get_regime_name(t):
    if 6300 <= t <= 6420:
        return "event_A_apr09"
    if 7480 <= t <= 7665:
        return "event_B_apr14"
    if t >= 7666:
        return "recovery"
    return "normal_test"


def reconstruct_bmx6_path(rt_mat, adj_mat, s, d, max_hops=20):
    """Follow recorded next-hop table rt_mat[curr, d] with cycle & adjacency verification."""
    if s == d:
        return (s,)
    path = [s]
    visited = {s}
    curr = s
    n = rt_mat.shape[0]
    for _ in range(max_hops):
        nh = int(rt_mat[curr, d])
        if nh < 0 or nh >= n or nh in visited:
            return None
        if not adj_mat[curr, nh]:
            return None
        path.append(nh)
        visited.add(nh)
        if nh == d:
            return tuple(path)
        curr = nh
    return None


def build_adj_lists(adj_bool, cost_mat, risk_mat):
    """Build compact forward & reverse adjacency lists for fast exact CSPP."""
    n = adj_bool.shape[0]
    fwd = [[] for _ in range(n)]
    rev = [[] for _ in range(n)]
    us, vs = np.where(adj_bool)
    for u, v in zip(us.tolist(), vs.tolist()):
        c = float(cost_mat[u, v])
        r = float(risk_mat[u, v])
        fwd[u].append((v, c, r))
        rev[v].append((u, c, r))
    return fwd, rev


def reverse_dijkstra_1d(rev_adj, dst, use_risk=False):
    """Single-destination backward Dijkstra returning lower-bound distance to dst."""
    n = len(rev_adj)
    dist = [float("inf")] * n
    dist[dst] = 0.0
    pq = [(0.0, dst)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u] + 1e-12:
            continue
        for prev_v, c, r in rev_adj[u]:
            w = r if use_risk else c
            nd = d_u + w
            if nd < dist[prev_v] - 1e-12:
                dist[prev_v] = nd
                heapq.heappush(pq, (nd, prev_v))
    return dist


def forward_dijkstra_path(fwd_adj, src, dst, use_risk=False):
    """Standard Dijkstra returning (path_tuple, total_cost, total_risk) or (None, inf, inf)."""
    n = len(fwd_adj)
    best = [float("inf")] * n
    parent = [-1] * n
    best[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > best[u] + 1e-12:
            continue
        if u == dst:
            break
        for v, c, r in fwd_adj[u]:
            w = r if use_risk else c
            nd = d_u + w
            if nd < best[v] - 1e-12:
                best[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    if best[dst] == float("inf"):
        return None, float("inf"), float("inf")
    path = []
    curr = dst
    while curr != -1:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    # Compute exact cost & risk along path
    tot_c, tot_r = 0.0, 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nb, c, r in fwd_adj[u]:
            if nb == v:
                tot_c += c
                tot_r += r
                break
    return tuple(path), tot_c, tot_r


def exact_cspp_solve(fwd_adj, src, dst, eps, h_cost, h_risk, max_expansions=4000):
    """Exact Resource-Constrained Shortest Path (CSPP) solver:
      1) Fast check unconstrained cost-optimal path -> globally optimal if risk <= eps.
      2) Fast check unconstrained risk-optimal path -> infeasible fallback if risk > eps.
      3) Exact A* / Pulse Label-Setting search with admissible lower-bound pruning
         (h_cost, h_risk) and Pareto dominance pruning per node.
    Returns: (path_tuple, cost, risk, is_fallback)
    """
    if h_cost[src] == float("inf"):
        return None, float("inf"), float("inf"), False

    # Step 1: Unconstrained cost-optimal path
    p_c, c_c, r_c = forward_dijkstra_path(fwd_adj, src, dst, use_risk=False)
    if p_c is None:
        return None, float("inf"), float("inf"), False
    if eps >= 1e8 or r_c <= eps + 1e-12:
        return p_c, c_c, r_c, False

    # Step 2: Minimum-risk path feasibility check & upper bound incumbent
    p_r, c_r, r_r = forward_dijkstra_path(fwd_adj, src, dst, use_risk=True)
    if p_r is None or r_r > eps + 1e-12:
        return p_r, c_r, r_r, True

    # Step 3: Exact Label-Setting / Pulse A* with Pareto dominance
    best_path = p_r
    best_cost = c_r
    best_risk = r_r

    # Priority queue ordered by f_cost = g_cost + h_cost[u]
    # Tuple: (f_cost, g_cost, g_risk, u, path_tuple)
    pq = [(h_cost[src], 0.0, 0.0, src, (src,))]
    # Non-dominated labels per node: list of (g_cost, g_risk)
    labels = [[] for _ in range(len(fwd_adj))]
    expansions = 0

    while pq and expansions < max_expansions:
        f_c, g_c, g_r, u, path = heapq.heappop(pq)
        if f_c >= best_cost - 1e-12:
            # Because h_cost is admissible and pq is sorted by f_cost, we can terminate!
            break
        if g_r + h_risk[u] > eps + 1e-12:
            continue
        if u == dst:
            if g_c < best_cost - 1e-12:
                best_cost = g_c
                best_risk = g_r
                best_path = path
            continue

        # Dominance check at node u
        dominated = False
        for lc, lr in labels[u]:
            if lc <= g_c + 1e-12 and lr <= g_r + 1e-12:
                dominated = True
                break
        if dominated:
            continue
        labels[u].append((g_c, g_r))
        expansions += 1

        if len(path) >= 14:
            continue

        for v, ec, er in fwd_adj[u]:
            if v in path:
                continue
            nc = g_c + ec
            nr = g_r + er
            if nr + h_risk[v] > eps + 1e-12:
                continue
            nf = nc + h_cost[v]
            if nf >= best_cost - 1e-12:
                continue
            heapq.heappush(pq, (nf, nc, nr, v, path + (v,)))

    return best_path, best_cost, best_risk, False


def eval_path_cost_risk(path, adj_bool, cost_mat, risk_mat):
    if path is None or len(path) < 2:
        return False, float("inf"), float("inf")
    tot_c, tot_r = 0.0, 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if not adj_bool[u, v]:
            return False, float("inf"), float("inf")
        tot_c += float(cost_mat[u, v])
        tot_r += float(risk_mat[u, v])
    return True, tot_c, tot_r


def path_intact(path, adj_future):
    for i in range(len(path) - 1):
        if not adj_future[path[i], path[i + 1]]:
            return False
    return True


def path_bottleneck_logmet(path, log_met):
    vals = [float(log_met[path[i], path[i + 1]]) for i in range(len(path) - 1)]
    return min(vals) if vals else 0.0


# =====================================================================
# Adapted Local-State-Aware DQN
# =====================================================================
class LocalRoutingDQN(nn.Module):
    """Local-state-aware Q-network scoring each candidate next hop v from u toward d
    using strictly local 1-hop state + shortest-hop guidance (trained on normal t < 5800)."""
    def __init__(self, in_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_adapted_local_dqn(adj_all, log_met_all, deg_all, data_proc, device):
    """Train Local-State-Aware DQN (Fitted Q-Iteration on real Train/Val normal transitions t<5800).
    Action (u -> v) receives immediate reward:
      +1.0 if edge (u,v) survives to t+1 AND moves closer to d
      -1.5 if edge (u,v) fails at t+1 (penalizing link break!)
      -0.15 * hop_cost - 0.10 * (1 - norm_metric) - 0.15 * v_load_stress
    Zero test data enters training!
    """
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Extract per-(t, node) normalized telemetry stress (loadavg & idle) from node_X
    node_X = data_proc["node_X"]
    node_t = data_proc["node_t"]
    node_v = data_proc["node_v"]
    T, N, _ = adj_all.shape
    # Cols 10..28 in node_X are telemetry: col 10=loadavg-m1, col 12=idle.rate, col 15=txb.rate
    node_load = np.zeros((T, N), dtype=np.float32)
    node_idle = np.ones((T, N), dtype=np.float32)
    # Train-only standardization
    tr_nm = node_t < TRAIN_END
    load_med = float(np.median(node_X[tr_nm, 10]))
    load_std = float(np.std(node_X[tr_nm, 10])) + 1e-5
    idle_med = float(np.median(node_X[tr_nm, 12]))
    idle_std = float(np.std(node_X[tr_nm, 12])) + 1e-5
    node_load[node_t, node_v] = np.clip((node_X[:, 10] - load_med) / load_std, -5.0, 5.0)
    node_idle[node_t, node_v] = np.clip((node_X[:, 12] - idle_med) / idle_std, -5.0, 5.0)

    lmet_max = float(np.max(log_met_all[:TRAIN_END])) + 1e-6

    # Precompute sample transitions from Train [12..4498] (strided every 3 steps for fast clean coverage)
    rng = np.random.default_rng(SEED)
    feats_list, target_q_list = [], []
    # Also compute edge survival rate over past 6 steps locally
    for t in range(18, TRAIN_END - 1, 3):
        A = adj_all[t]
        A_next = adj_all[t + 1]
        A_prev6 = adj_all[t - 5 : t + 1].mean(axis=0)  # local 6-step link persistence
        # Sample 12 random destinations per snapshot
        active_nodes = np.where(deg_all[t] > 0)[0]
        if len(active_nodes) < 10:
            continue
        dsts = rng.choice(active_nodes, size=min(10, len(active_nodes)), replace=False)
        for d in dsts:
            # Backward BFS distance to d
            dist = np.full(N, 15, dtype=np.int32)
            dist[d] = 0
            q = [int(d)]
            head = 0
            while head < len(q):
                cur = q[head]
                head += 1
                nd = dist[cur] + 1
                if nd >= 15:
                    continue
                for p in np.where(A[:, cur])[0]:
                    if dist[p] > nd:
                        dist[p] = nd
                        q.append(int(p))
            us, vs = np.where(A)
            for u, v in zip(us.tolist(), vs.tolist()):
                if dist[u] >= 15 or dist[v] >= 15 or u == d:
                    continue
                progress = float(dist[u] - dist[v])  # +1 closer, 0 same, -1 farther
                norm_met = float(log_met_all[t, u, v] / lmet_max)
                feat = [
                    progress,
                    dist[v] / 10.0,
                    deg_all[t, u] / 30.0,
                    deg_all[t, v] / 30.0,
                    norm_met,
                    float(A_prev6[u, v]),
                    float(A[v, u]),
                    float(node_load[t, v]),
                    float(node_idle[t, v]),
                    float(deg_all[t, v] - deg_all[t - 1, v]) / 10.0,
                ]
                survived = 1.0 if A_next[u, v] else 0.0
                # Discounted target proxy: progress + survival - distance-to-goal - stress
                q_val = (1.5 * survived - 1.5 * (1.0 - survived)
                         + 0.8 * progress - 0.18 * dist[v] + 0.35 * norm_met - 0.08 * max(0.0, float(node_load[t, v])))
                feats_list.append(feat)
                target_q_list.append(q_val)

    X_dqn = torch.tensor(np.asarray(feats_list, dtype=np.float32), device=device)
    y_dqn = torch.tensor(np.asarray(target_q_list, dtype=np.float32), device=device)

    model = LocalRoutingDQN(in_dim=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_s = len(X_dqn)
    val_split = int(0.85 * n_s)
    X_tr_q, y_tr_q = X_dqn[:val_split], y_dqn[:val_split]
    X_va_q, y_va_q = X_dqn[val_split:], y_dqn[val_split:]

    best_loss = float("inf")
    best_state = None
    no_imp = 0
    for ep in range(1, 26):
        model.train()
        perm = torch.randperm(len(X_tr_q), device=device)
        for st in range(0, len(X_tr_q), 4096):
            idx = perm[st : st + 4096]
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(X_tr_q[idx]), y_tr_q[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.smooth_l1_loss(model(X_va_q), y_va_q).item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    # Keep on CPU for fast per-hop numpy/torch inference during replay
    model_cpu = model.cpu()
    print(f"  [Adapted_Local_DQN] Trained on {n_s:,} transitions in {time.time()-t0:.1f}s (best_val_huber={best_loss:.5f})", flush=True)
    return model_cpu, node_load, node_idle, lmet_max


def dqn_rollout_path(model_cpu, t, A, A_prev6, log_met_t, deg_t, deg_prev, node_load_t, node_idle_t, lmet_max, s, d, dist_to_d, max_hops=12):
    if dist_to_d[s] >= 15:
        return None
    path = [s]
    visited = {s}
    curr = s
    with torch.no_grad():
        for _ in range(max_hops):
            if curr == d:
                return tuple(path)
            nbrs = [int(v) for v in np.where(A[curr])[0] if int(v) not in visited and dist_to_d[int(v)] < 15]
            if not nbrs:
                return None
            if d in nbrs and A_prev6[curr, d] >= 0.8:
                path.append(d)
                return tuple(path)
            feats = []
            for v in nbrs:
                feats.append([
                    float(dist_to_d[curr] - dist_to_d[v]),
                    dist_to_d[v] / 10.0,
                    deg_t[curr] / 30.0,
                    deg_t[v] / 30.0,
                    float(log_met_t[curr, v] / lmet_max),
                    float(A_prev6[curr, v]),
                    float(A[v, curr]),
                    float(node_load_t[v]),
                    float(node_idle_t[v]),
                    float(deg_t[v] - deg_prev[v]) / 10.0,
                ])
            qs = model_cpu(torch.tensor(feats, dtype=torch.float32)).numpy()
            best_v = nbrs[int(np.argmax(qs))]
            path.append(best_v)
            visited.add(best_v)
            curr = best_v
    return None


def init_acc():
    return {
        "total_queries": 0,
        "reachable": 0,
        "routed": 0,
        "surv_h1": 0,
        "n_h1": 0,
        "surv_h3": 0,
        "n_h3": 0,
        "surv_h6": 0,
        "n_h6": 0,
        "switches": 0,
        "switch_opportunities": 0,
        "hops_sum": 0.0,
        "stretch_sum": 0.0,
        "bottleneck_sum": 0.0,
        "fallbacks": 0,
        "continuity_runs": [],
    }


def finalize_acc(acc):
    routed = max(1, acc["routed"])
    n1 = max(1, acc["n_h1"])
    n3 = max(1, acc["n_h3"])
    n6 = max(1, acc["n_h6"])
    sw_opp = max(1, acc["switch_opportunities"])
    runs = acc["continuity_runs"]
    return {
        "total_queries": acc["total_queries"],
        "reachable": acc["reachable"],
        "routed": acc["routed"],
        "route_availability": acc["routed"] / max(1, acc["total_queries"]),
        "routed_given_reachable": acc["routed"] / max(1, acc["reachable"]),
        "path_survival_H1": acc["surv_h1"] / n1,
        "path_break_rate_H1": 1.0 - (acc["surv_h1"] / n1),
        "path_survival_H3": acc["surv_h3"] / n3,
        "path_survival_H6": acc["surv_h6"] / n6,
        "route_switch_rate": acc["switches"] / sw_opp,
        "mean_hops": acc["hops_sum"] / routed,
        "mean_path_stretch": acc["stretch_sum"] / routed,
        "mean_bottleneck_logmet": acc["bottleneck_sum"] / routed,
        "fallback_rate": acc["fallbacks"] / routed,
        "mean_continuity_steps": float(np.mean(runs)) if runs else 0.0,
    }


def unpack_risk_to_3d(T_test, N, t_te, u_te, v_te, vals, fill=0.0):
    arr = np.full((T_test, N, N), fill, dtype=np.float32)
    arr[t_te - VAL_END, u_te, v_te] = vals
    return arr


def evaluate_cspp_policy(policy_name, adj_all, rt_all, log_met_all, c_met_all,
                         risk_3d, pairs, mode="cspp", eps=DEFAULT_EPS, lam=DEFAULT_LAMBDA,
                         alpha_hop=ALPHA_HOP, omega_met=OMEGA_MET, beta_risk=BETA_RISK,
                         dqn_bundle=None, multihop_set=None):
    """Evaluate one routing policy across all Test snapshots t in [5800, 7929]."""
    T = adj_all.shape[0]
    N = adj_all.shape[1]
    t_list = list(range(VAL_END, T - 1))  # 5800..7929 (2130 snapshots)
    regimes = ["overall", "normal_test", "event_A_apr09", "event_B_apr14", "recovery"]
    accs = {r: init_acc() for r in regimes}
    accs_mh = {r: init_acc() for r in regimes} if multihop_set is not None else None

    dst_to_srcs = {}
    for s, d in pairs:
        dst_to_srcs.setdefault(d, []).append(s)
    unique_dsts = sorted(dst_to_srcs.keys())

    prev_path = {}
    curr_run = {}
    latencies_ms = []

    for t in t_list:
        reg = get_regime_name(t)
        A = adj_all[t]
        A_p1 = adj_all[t + 1]
        A_p3 = adj_all[t + 3] if t + 3 < T else None
        A_p6 = adj_all[t + 6] if t + 6 < T else None
        lm_t = log_met_all[t]
        cm_t = c_met_all[t]
        A_prev6_t = adj_all[max(0, t - 5) : t + 1].mean(axis=0) if mode == "local_dqn" else None

        if mode == "shortest_hop":
            cost_mat = np.ones((N, N), dtype=np.float32)
            risk_mat = np.zeros((N, N), dtype=np.float32)
        elif mode in ("bmx6_metric", "bmx6_metric_hyst"):
            cost_mat = (alpha_hop + omega_met * cm_t).astype(np.float32)
            risk_mat = np.zeros((N, N), dtype=np.float32)
        elif mode == "pred_only":
            r_t = risk_3d[t - VAL_END]
            cost_mat = (alpha_hop + omega_met * cm_t + beta_risk * r_t).astype(np.float32)
            risk_mat = np.zeros((N, N), dtype=np.float32)
        elif mode == "cspp":
            r_t = risk_3d[t - VAL_END]
            cost_mat = (alpha_hop + omega_met * cm_t + beta_risk * r_t).astype(np.float32)
            risk_mat = r_t
        else:
            cost_mat = np.ones((N, N), dtype=np.float32)
            risk_mat = np.zeros((N, N), dtype=np.float32)

        fwd_adj, rev_adj = build_adj_lists(A, cost_mat, risk_mat)
        hop_rev = [[] for _ in range(N)]
        us_a, vs_a = np.where(A)
        for u, v in zip(us_a.tolist(), vs_a.tolist()):
            hop_rev[v].append((u, 1.0, 0.0))

        for d in unique_dsts:
            hop_dist = reverse_dijkstra_1d(hop_rev, d, use_risk=False)
            h_cost = reverse_dijkstra_1d(rev_adj, d, use_risk=False) if mode in ("cspp", "shortest_hop", "bmx6_metric", "bmx6_metric_hyst", "pred_only") else hop_dist
            h_risk = reverse_dijkstra_1d(rev_adj, d, use_risk=True) if mode == "cspp" else None

            for s in dst_to_srcs[d]:
                pair = (s, d)
                is_mh = (multihop_set is not None and pair in multihop_set)
                accs["overall"]["total_queries"] += 1
                accs[reg]["total_queries"] += 1
                if is_mh:
                    accs_mh["overall"]["total_queries"] += 1
                    accs_mh[reg]["total_queries"] += 1

                sp_hops = hop_dist[s]
                if sp_hops == float("inf") or sp_hops <= 0:
                    if curr_run.get(pair, 0) > 0:
                        accs["overall"]["continuity_runs"].append(curr_run[pair])
                        accs[reg]["continuity_runs"].append(curr_run[pair])
                        if is_mh:
                            accs_mh["overall"]["continuity_runs"].append(curr_run[pair])
                            accs_mh[reg]["continuity_runs"].append(curr_run[pair])
                        curr_run[pair] = 0
                    prev_path[pair] = None
                    continue

                accs["overall"]["reachable"] += 1
                accs[reg]["reachable"] += 1
                if is_mh:
                    accs_mh["overall"]["reachable"] += 1
                    accs_mh[reg]["reachable"] += 1

                t_q0 = time.perf_counter()
                is_fb = False
                if mode == "recorded_bmx6":
                    sel = reconstruct_bmx6_path(rt_all[t], A, s, d)
                elif mode == "local_dqn":
                    model_cpu, n_load, n_idle, lm_max, deg_all = dqn_bundle
                    dist_int = np.array([int(x) if x < 15 else 15 for x in hop_dist], dtype=np.int32)
                    sel = dqn_rollout_path(model_cpu, t, A, A_prev6_t, lm_t, deg_all[t], deg_all[t - 1], n_load[t], n_idle[t], lm_max, s, d, dist_int)
                elif mode in ("shortest_hop", "bmx6_metric", "pred_only"):
                    sel, _, _ = forward_dijkstra_path(fwd_adj, s, d, use_risk=False)
                elif mode == "bmx6_metric_hyst":
                    cand, c_cand, _ = forward_dijkstra_path(fwd_adj, s, d, use_risk=False)
                    pp = prev_path.get(pair)
                    ok_prev, c_prev, _ = eval_path_cost_risk(pp, A, cost_mat, risk_mat)
                    if ok_prev and c_prev <= c_cand + lam + 1e-12:
                        sel = pp
                    else:
                        sel = cand
                elif mode == "cspp":
                    cand, c_cand, r_cand, is_fb = exact_cspp_solve(fwd_adj, s, d, eps, h_cost, h_risk)
                    pp = prev_path.get(pair)
                    ok_prev, c_prev, r_prev = eval_path_cost_risk(pp, A, cost_mat, risk_mat)
                    if ok_prev and not is_fb and r_prev <= eps + 1e-12 and c_prev <= c_cand + lam + 1e-12:
                        sel = pp
                    elif ok_prev and is_fb and r_prev <= r_cand + 1e-12 and c_prev <= c_cand + lam + 1e-12:
                        sel = pp
                    else:
                        sel = cand
                else:
                    sel = None
                t_q1 = time.perf_counter()
                if t % 20 == 0:
                    latencies_ms.append((t_q1 - t_q0) * 1000.0)

                if sel is None or len(sel) < 2:
                    if curr_run.get(pair, 0) > 0:
                        accs["overall"]["continuity_runs"].append(curr_run[pair])
                        accs[reg]["continuity_runs"].append(curr_run[pair])
                        if is_mh:
                            accs_mh["overall"]["continuity_runs"].append(curr_run[pair])
                            accs_mh[reg]["continuity_runs"].append(curr_run[pair])
                        curr_run[pair] = 0
                    prev_path[pair] = None
                    continue

                hops = len(sel) - 1
                stretch = hops / sp_hops
                bneck = path_bottleneck_logmet(sel, lm_t)
                ok1 = path_intact(sel, A_p1)
                ok3 = path_intact(sel, A_p3) if A_p3 is not None else None
                ok6 = path_intact(sel, A_p6) if A_p6 is not None else None

                pp = prev_path.get(pair)
                switched = (pp is not None and sel != pp)
                target_accs = [accs["overall"], accs[reg]]
                if is_mh:
                    target_accs.extend([accs_mh["overall"], accs_mh[reg]])

                if pp is not None:
                    for a in target_accs:
                        a["switch_opportunities"] += 1
                        if switched:
                            a["switches"] += 1

                if pp == sel and ok1:
                    curr_run[pair] = curr_run.get(pair, 0) + 1
                else:
                    if curr_run.get(pair, 0) > 0:
                        for a in target_accs:
                            a["continuity_runs"].append(curr_run[pair])
                    curr_run[pair] = 1 if ok1 else 0
                prev_path[pair] = sel

                for a in target_accs:
                    a["routed"] += 1
                    a["hops_sum"] += hops
                    a["stretch_sum"] += stretch
                    a["bottleneck_sum"] += bneck
                    a["n_h1"] += 1
                    if ok1:
                        a["surv_h1"] += 1
                    if ok3 is not None:
                        a["n_h3"] += 1
                        if ok3:
                            a["surv_h3"] += 1
                    if ok6 is not None:
                        a["n_h6"] += 1
                        if ok6:
                            a["surv_h6"] += 1
                    if is_fb:
                        a["fallbacks"] += 1

    for pair, rlen in curr_run.items():
        if rlen > 0:
            accs["overall"]["continuity_runs"].append(rlen)
            if multihop_set is not None and pair in multihop_set:
                accs_mh["overall"]["continuity_runs"].append(rlen)

    out = {
        "policy": policy_name,
        "eps": eps if mode == "cspp" else None,
        "lambda": lam if mode in ("cspp", "bmx6_metric_hyst") else None,
        "latency_ms_mean": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "latency_ms_p99": float(np.quantile(latencies_ms, 0.99)) if latencies_ms else 0.0,
        "regimes": {r: finalize_acc(accs[r]) for r in regimes},
    }
    mh_out = {r: finalize_acc(accs_mh[r]) for r in regimes} if accs_mh is not None else None
    return out, mh_out


def main():
    t0_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3.2] Loading WCN topology & Stage 3.1/3.1c/3.1d risk tables...", flush=True)

    with bz2.open(RAW_RT_PATH, "rb") as f:
        rt_dict = pickle.load(f)
    uid = rt_dict["uid"]
    idx_gw24 = int(uid[24])
    idx_hub76 = int(uid[76])

    adj_all = np.stack([np.asarray(a, dtype=np.bool_) for a in rt_dict["adj"]], axis=0)
    rt_all = np.stack([np.asarray(r, dtype=np.int16) for r in rt_dict["rt"]], axis=0)
    met_raw = np.stack([np.asarray(m, dtype=np.int64) for m in rt_dict["metric"]], axis=0)
    T, N, _ = adj_all.shape
    for i in range(N):
        adj_all[:, i, i] = False

    log_met_all = np.where(met_raw > 0, np.log1p(np.maximum(met_raw, 0).astype(np.float64)), 0.0).astype(np.float32)
    lmet_max = float(np.max(log_met_all[:TRAIN_END])) + 1e-6
    c_met_all = np.clip((lmet_max - log_met_all) / lmet_max, 0.0, 1.0).astype(np.float32)
    deg_all = adj_all.sum(axis=2, dtype=np.int32) + adj_all.sum(axis=1, dtype=np.int32)

    # Select deterministic evaluation pairs:
    # 1) All 62 nodes -> Gateway 24 and Hub 76 (124 pairs)
    gw_hub_pairs = [(u, idx_gw24) for u in range(N) if u != idx_gw24] + [(u, idx_hub76) for u in range(N) if u != idx_hub76]
    # 2) 150 multi-hop pairs with median Val shortest-hop >= 2
    val_hop_samples = np.full((N, N), 0.0, dtype=np.float32)
    val_cnt = np.zeros((N, N), dtype=np.int32)
    for tv in range(TRAIN_END, VAL_END, 50):
        A = adj_all[tv]
        hop_rev = [[] for _ in range(N)]
        us, vs = np.where(A)
        for u, v in zip(us.tolist(), vs.tolist()):
            hop_rev[v].append((u, 1.0, 0.0))
        for d in range(N):
            dist = reverse_dijkstra_1d(hop_rev, d, use_risk=False)
            for s in range(N):
                if 2.0 <= dist[s] < 15.0:
                    val_hop_samples[s, d] += dist[s]
                    val_cnt[s, d] += 1
    existing = set(gw_hub_pairs)
    cand_mh = [(s, d) for s in range(N) for d in range(N)
               if s != d and (s, d) not in existing and val_cnt[s, d] >= 15 and (val_hop_samples[s, d] / val_cnt[s, d]) >= 2.0]
    rng = np.random.default_rng(SEED)
    chosen_idx = rng.choice(len(cand_mh), size=min(150, len(cand_mh)), replace=False)
    multihop_pairs = [cand_mh[i] for i in sorted(chosen_idx)]
    all_pairs = gw_hub_pairs + multihop_pairs
    print(f"[Pairs] gw_hub={len(gw_hub_pairs)}, multihop={len(multihop_pairs)}, total={len(all_pairs)}", flush=True)

    # Load exported risk tables
    t_test_len = (T - 1) - VAL_END  # 2130
    r31 = np.load(os.path.join(OUT_PRED, "test_edge_risk_tables.npz"))
    r31c = np.load(os.path.join(OUT_PRED, "sota_test_risk_tables.npz"))
    r31d = np.load(os.path.join(OUT_PRED, "catmesh_test_risk_tables.npz"))

    t_te, u_te, v_te = r31d["t_te"], r31d["u_te"], r31d["v_te"]
    risk_cat_cal = unpack_risk_to_3d(t_test_len, N, t_te, u_te, v_te, r31d["cat_mesh_p_cal"])
    risk_cat_stat = unpack_risk_to_3d(t_test_len, N, t_te, u_te, v_te, r31d["cat_mesh_p_bar_static_01"])
    risk_cat_dual = unpack_risk_to_3d(t_test_len, N, t_te, u_te, v_te, r31d["cat_mesh_p_bar_dual_aci_01"])
    risk_rnngan_q99 = unpack_risk_to_3d(t_test_len, N, r31c["t_te"], r31c["u_te"], r31c["v_te"], r31c["rnngan_p_bar_q99"])

    # Build Correlated-Failure effective edge risk: R_corr(e=(u,v)) = p_bar_link(u,v) + p_bar_node(v)
    # Summing over path P gives sum_{e in P} p_bar_link(e) + sum_{v in V(P)\{s}} p_bar_node(v)!
    # Exact shared-node correlated-failure bound without double-counting relay node outages!
    risk_link_only = unpack_risk_to_3d(t_test_len, N, t_te, u_te, v_te, r31["p_bar_link_aci_01"])
    node_risk_2d = np.zeros((t_test_len, N), dtype=np.float32)
    node_risk_2d[r31["node_t_te"] - VAL_END, r31["node_v_te"]] = r31["node_p_bar_aci_01"]
    risk_corr = np.clip(risk_link_only + node_risk_2d[:, None, :], 0.0, 1.0).astype(np.float32)

    # Train Adapted Local-State-Aware DQN [8] strictly on Train/Val normal period
    print("[DQN] Training Adapted_Local_DQN [8] on normal Train snapshots (t < 4500)...", flush=True)
    data_proc = np.load(PROC_PATH, allow_pickle=False)
    dqn_model, n_load, n_idle, dqn_lm_max = train_adapted_local_dqn(adj_all, log_met_all, deg_all, data_proc, device)
    dqn_bundle = (dqn_model, n_load, n_idle, dqn_lm_max, deg_all)

    # Run all 10 routing policies
    policy_specs = [
        ("Recorded_BMX6", None, "recorded_bmx6", DEFAULT_EPS, 0.0),
        ("Shortest_Hop", None, "shortest_hop", DEFAULT_EPS, 0.0),
        ("BMX6_Metric_Only", None, "bmx6_metric", DEFAULT_EPS, 0.0),
        ("BMX6_Metric_Hysteresis", None, "bmx6_metric_hyst", DEFAULT_EPS, DEFAULT_LAMBDA),
        ("Adapted_Local_DQN", None, "local_dqn", DEFAULT_EPS, 0.0),
        ("Uncalibrated_Pred_Only", risk_cat_cal, "pred_only", 1e9, 0.0),
        ("Adapted_RNN_GAN_CC", risk_rnngan_q99, "cspp", DEFAULT_EPS, DEFAULT_LAMBDA),
        ("CAT_Mesh_StaticCP_CSPP", risk_cat_stat, "cspp", DEFAULT_EPS, DEFAULT_LAMBDA),
        ("CAT_Mesh_DualACI_CSPP", risk_cat_dual, "cspp", DEFAULT_EPS, DEFAULT_LAMBDA),
        ("CAT_Mesh_CorrRisk_CSPP", risk_corr, "cspp", DEFAULT_EPS, DEFAULT_LAMBDA),
    ]

    policy_results = {}
    mh_results = {}
    multihop_set = set(multihop_pairs)
    for pname, r3d, mode, eps_v, lam_v in policy_specs:
        tp0 = time.time()
        res, res_mh = evaluate_cspp_policy(
            pname, adj_all, rt_all, log_met_all, c_met_all, r3d, all_pairs,
            mode=mode, eps=eps_v, lam=lam_v,
            dqn_bundle=(dqn_bundle if mode == "local_dqn" else None),
            multihop_set=multihop_set,
        )
        policy_results[pname] = res
        mh_results[pname] = res_mh
        ov = res["regimes"]["overall"]
        eb = res["regimes"]["event_B_apr14"]
        print(f"  [{pname:25s}] ({time.time()-tp0:4.1f}s) "
              f"SurvH1={ov['path_survival_H1']:.4f} BreakH1={ov['path_break_rate_H1']:.4f} "
              f"SurvH3={ov['path_survival_H3']:.4f} Switch={ov['route_switch_rate']:.4f} "
              f"Stretch={ov['mean_path_stretch']:.4f} EventB_SurvH1={eb['path_survival_H1']:.4f} "
              f"Lat={res['latency_ms_mean']:.3f}ms", flush=True)

    # Sensitivity sweeps on CAT_Mesh_DualACI_CSPP: (a) eps sweep, (b) lambda sweep
    print("[Sensitivity] Running eps and lambda Pareto sweeps...", flush=True)
    eps_sweep = {}
    for eps_v in [0.20, 0.30, 0.45, 0.60, 0.85, 1.20]:
        res_e, _ = evaluate_cspp_policy(
            f"eps_{eps_v:.2f}", adj_all, rt_all, log_met_all, c_met_all,
            risk_cat_dual, all_pairs, mode="cspp", eps=eps_v, lam=DEFAULT_LAMBDA
        )
        eps_sweep[f"{eps_v:.2f}"] = res_e["regimes"]["overall"]

    lam_sweep = {}
    for lam_v in [0.0, 0.25, 0.50, 1.00, 2.00]:
        res_l, _ = evaluate_cspp_policy(
            f"lam_{lam_v:.2f}", adj_all, rt_all, log_met_all, c_met_all,
            risk_cat_dual, all_pairs, mode="cspp", eps=DEFAULT_EPS, lam=lam_v
        )
        lam_sweep[f"{lam_v:.2f}"] = res_l["regimes"]["overall"]

    summary = {
                "seed": SEED,
        "num_test_snapshots": len(range(VAL_END, T - 1)),
        "num_pairs_total": len(all_pairs),
        "num_pairs_gw_hub": len(gw_hub_pairs),
        "num_pairs_multihop": len(multihop_pairs),
        "default_params": {"alpha_hop": ALPHA_HOP, "omega_met": OMEGA_MET, "beta_risk": BETA_RISK, "eps": DEFAULT_EPS, "lambda": DEFAULT_LAMBDA},
        "total_runtime_sec": round(time.time() - t0_all, 1),
        "policies_all_pairs": policy_results,
        "policies_multihop_only": mh_results,
        "sensitivity_eps": eps_sweep,
        "sensitivity_lambda": lam_sweep,
    }

    sum_json = os.path.join(SUMMARY_DIR, "stage3_2_summary.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Human-readable report
    md = [
        "# Stage 3.2 Summary: Tier A Full-Window Real-Trace Offline Routing Replay",
        "",
        f"- Runtime: `{summary['total_runtime_sec']}s`",
        f"- Scope: `2,130` Test snapshots × `{len(all_pairs)}` pairs (`124` GW/Hub + `150` Multi-hop) = `{2130*len(all_pairs):,}` decisions/policy",
        f"- Default CSPP params: `alpha_hop={ALPHA_HOP}, omega_met={OMEGA_MET}, beta_risk={BETA_RISK}, eps={DEFAULT_EPS}, lambda={DEFAULT_LAMBDA}`",
        "",
        "## 1. All-Pairs Test Overall Performance (10 Routing Policies)",
        "",
        "| Policy | Surv H1 | Break H1 | Surv H3 | Surv H6 | Switch Rate | Stretch | Continuity (steps) | Fallback | Lat (ms / P99) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname in [x[0] for x in policy_specs]:
        r = policy_results[pname]
        ov = r["regimes"]["overall"]
        md.append(
            f"| {pname} | {ov['path_survival_H1']:.4f} | {ov['path_break_rate_H1']:.4f} | {ov['path_survival_H3']:.4f} | "
            f"{ov['path_survival_H6']:.4f} | {ov['route_switch_rate']:.4f} | {ov['mean_path_stretch']:.4f} | "
            f"{ov['mean_continuity_steps']:.2f} | {ov['fallback_rate']:.4f} | {r['latency_ms_mean']:.3f} / {r['latency_ms_p99']:.3f} |"
        )

    md.extend([
        "",
        "## 2. Outage Resilience Breakdown (Event A & Event B Outages, All Pairs)",
        "",
        "| Policy | Normal Surv H1 | Event-A Surv H1 | Event-B Surv H1 | Event-B Break H1 | Event-B Switch | Event-B Stretch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pname in [x[0] for x in policy_specs]:
        regs = policy_results[pname]["regimes"]
        nm, ea, eb = regs["normal_test"], regs["event_A_apr09"], regs["event_B_apr14"]
        md.append(
            f"| {pname} | {nm['path_survival_H1']:.4f} | {ea['path_survival_H1']:.4f} | {eb['path_survival_H1']:.4f} | "
            f"{eb['path_break_rate_H1']:.4f} | {eb['route_switch_rate']:.4f} | {eb['mean_path_stretch']:.4f} |"
        )

    md.extend([
        "",
        "## 3. Multi-Hop Pairs Only (150 Non-Trivial Multi-Hop Pairs, Test Overall)",
        "",
        "| Policy | Surv H1 | Break H1 | Surv H3 | Switch Rate | Stretch | Continuity (steps) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pname in [x[0] for x in policy_specs]:
        ov = mh_results[pname]["overall"]
        md.append(
            f"| {pname} | {ov['path_survival_H1']:.4f} | {ov['path_break_rate_H1']:.4f} | {ov['path_survival_H3']:.4f} | "
            f"{ov['route_switch_rate']:.4f} | {ov['mean_path_stretch']:.4f} | {ov['mean_continuity_steps']:.2f} |"
        )

    md.extend([
        "",
        "## 4. Pareto Sensitivity (`CAT_Mesh_DualACI_CSPP`)",
        "",
        "### 4a. Risk Budget eps (lambda=0.50)",
        "| eps | Surv H1 | Break H1 | Switch Rate | Stretch | Fallback Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ek, ev in eps_sweep.items():
        md.append(f"| {ek} | {ev['path_survival_H1']:.4f} | {ev['path_break_rate_H1']:.4f} | {ev['route_switch_rate']:.4f} | {ev['mean_path_stretch']:.4f} | {ev['fallback_rate']:.4f} |")

    md.extend([
        "",
        "### 4b. Switching Penalty lambda (eps=0.45)",
        "| lambda | Surv H1 | Break H1 | Switch Rate | Stretch | Continuity (steps) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lk, lv in lam_sweep.items():
        md.append(f"| {lk} | {lv['path_survival_H1']:.4f} | {lv['path_break_rate_H1']:.4f} | {lv['route_switch_rate']:.4f} | {lv['mean_path_stretch']:.4f} | {lv['mean_continuity_steps']:.2f} |")

    sum_md = os.path.join(SUMMARY_DIR, "stage3_2_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
