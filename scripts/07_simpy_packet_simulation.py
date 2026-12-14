#!/usr/bin/env python3
"""Stage 3.3: Tier B Trace-Driven Packet & Queue Discrete-Event Simulation (SimPy, 10-Core Parallel).

Drives SimPy packet-level simulation strictly from real WCN v1.2 topology & BMX6 quality traces
(zero fabricated topologies). Models:
  - Directed link effective goodput B(u,v,t) in [1.2, 9.0] Mbps mapped from real BMX6 metric
  - Quality-dependent physical PER + mid-epoch stochastic link breaks when adj[t+1][u,v] == False
    (shared break timestamps per seed across all protocols for paired fairness)
  - Finite per-link FIFO drop-tail buffers (cap=35 pkts, 1000B/pkt) -> congestion drops & queuing delay
  - Route-switching convergence blackout (150 ms) & control packet signaling overhead (2*|P| ctrl pkts)

Benchmarks 8 protocols across 3 Test windows (Normal, Event A, Event B) x 3 offered loads (Low/Med/High)
x 5 random seeds = 360 full packet-level discrete-event simulations:
  1. Recorded_BMX6
  2. Shortest_Hop
  3. BMX6_Metric_Hysteresis
  4. Adapted_CBAR            (buffer occupancy + empirical node reliability, inspired by [4])
  5. Adapted_RNN_GAN_CC      (RNN-GAN MC Q99 chance-constrained CSPP, inspired by [6])
  6. Adapted_Local_DQN       (local-state-aware DQN trained on normal Train snapshots, [8])
  7. CAT_Mesh_DualACI_CSPP        (CAT-Mesh Dual-Scale Online ACI CSPP, risk-only ablation)
  8. CAT_Mesh_CongAware_CSPP      (Proposed full framework: Dual-Scale Online ACI CSPP +
                                   live queue-fill & sequential anti-herding load penalty)

Outputs:
  - Local-pull summaries: outputs/summary_for_local/{stage3_3_summary.json,stage3_3_report.md}
"""

import bz2
import concurrent.futures
import heapq
import json
import os
import pickle
import time

import numpy as np
import simpy
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RAW_RT_PATH = os.path.join(ROOT, "data/raw/harvard_wcn_v1.2/dataset_meshmon_rt.pkl.bz2")
PROC_PATH = os.path.join(ROOT, "data/processed/wcn_features.npz")
OUT_PRED = os.path.join(ROOT, "outputs/prediction_calibration")
OUT_SIM = os.path.join(ROOT, "outputs/sim_simpy")
SUMMARY_DIR = os.path.join(ROOT, "outputs/summary_for_local")
os.makedirs(OUT_SIM, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

SEED = 42
TRAIN_END = 4500
VAL_END = 5800

# Realistic outdoor community Wi-Fi mesh physical & MAC-abstraction parameters
EPOCH_SEC = 2.0            # Simulated duration per real 5-min topology snapshot
PKT_BITS = 8000.0          # 1,000-byte UDP payload
PROP_MAC_DELAY = 0.0025    # 2.5 ms per-hop propagation + CSMA access overhead
QUEUE_CAP = 35             # Finite FIFO buffer per directed outgoing link (packets)
SWITCH_BLACKOUT = 0.15     # 150 ms transient reconvergence stall on route switch
LOAD_RATES = {"low": 25.0, "medium": 65.0, "high": 115.0}  # packets/sec per flow
SEEDS = [101, 102, 103, 104, 105]

WINDOWS = {
    "normal_win": (6000, 6039),     # 40 snapshots, steady normal operation
    "event_A_win": (6315, 6364),    # 50 snapshots, secondary gateway outage
    "event_B_win": (7495, 7564),    # 70 snapshots, major gateway outage
}

# Global shared read-only state populated before ProcessPoolExecutor fork (zero pickle overhead!)
G_STATE = {}


# =====================================================================
# Fast Exact CSPP & Routing Helpers
# =====================================================================
def build_adj_lists(adj_bool, cost_mat, risk_mat):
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


def reverse_dijkstra(rev_adj, dst, use_risk=False):
    n = len(rev_adj)
    dist = [float("inf")] * n
    dist[dst] = 0.0
    pq = [(0.0, dst)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u] + 1e-12:
            continue
        for pv, c, r in rev_adj[u]:
            nd = d_u + (r if use_risk else c)
            if nd < dist[pv] - 1e-12:
                dist[pv] = nd
                heapq.heappush(pq, (nd, pv))
    return dist


def forward_dijkstra(fwd_adj, src, dst, use_risk=False):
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
            nd = d_u + (r if use_risk else c)
            if nd < best[v] - 1e-12:
                best[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    if best[dst] == float("inf"):
        return None, float("inf"), float("inf")
    path = []
    cur = dst
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    tc, tr = 0.0, 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nb, c, r in fwd_adj[u]:
            if nb == v:
                tc += c
                tr += r
                break
    return tuple(path), tc, tr


def exact_cspp(fwd_adj, rev_adj, src, dst, eps, max_expansions=3000, soft_fallback_mu=None):
    p_c, c_c, r_c = forward_dijkstra(fwd_adj, src, dst, use_risk=False)
    if p_c is None:
        return None, float("inf"), float("inf"), False
    if eps >= 1e8 or r_c <= eps + 1e-12:
        return p_c, c_c, r_c, False

    p_r, c_r, r_r = forward_dijkstra(fwd_adj, src, dst, use_risk=True)
    if p_r is None or r_r > eps + 1e-12:
        if soft_fallback_mu is not None and p_r is not None:
            # Congestion-aware soft-risk fallback: argmin { C_cong(P) + mu_fb * R(P) }
            # Prevents all fallback flows during outages from herding onto one saturated link!
            n = len(fwd_adj)
            soft_fwd = [[(v, c + soft_fallback_mu * r, r) for (v, c, r) in fwd_adj[u]] for u in range(n)]
            p_sf, _, r_sf = forward_dijkstra(soft_fwd, src, dst, use_risk=False)
            if p_sf is not None:
                # Recompute original additive cost C_cong along p_sf
                c_sf = 0.0
                for i in range(len(p_sf) - 1):
                    u_i, v_i = p_sf[i], p_sf[i + 1]
                    for nb, cc, _ in fwd_adj[u_i]:
                        if nb == v_i:
                            c_sf += cc
                            break
                return p_sf, c_sf, r_sf, True
        return p_r, c_r, r_r, True

    h_cost = reverse_dijkstra(rev_adj, dst, use_risk=False)
    h_risk = reverse_dijkstra(rev_adj, dst, use_risk=True)
    best_path, best_cost, best_risk = p_r, c_r, r_r
    pq = [(h_cost[src], 0.0, 0.0, src, (src,))]
    labels = [[] for _ in range(len(fwd_adj))]
    exp = 0

    while pq and exp < max_expansions:
        fc, gc, gr, u, path = heapq.heappop(pq)
        if fc >= best_cost - 1e-12:
            break
        if gr + h_risk[u] > eps + 1e-12:
            continue
        if u == dst:
            if gc < best_cost - 1e-12:
                best_cost, best_risk, best_path = gc, gr, path
            continue
        if any(lc <= gc + 1e-12 and lr <= gr + 1e-12 for lc, lr in labels[u]):
            continue
        labels[u].append((gc, gr))
        exp += 1
        if len(path) >= 14:
            continue
        for v, ec, er in fwd_adj[u]:
            if v in path:
                continue
            nc, nr = gc + ec, gr + er
            if nr + h_risk[v] > eps + 1e-12:
                continue
            if nc + h_cost[v] >= best_cost - 1e-12:
                continue
            heapq.heappush(pq, (nc + h_cost[v], nc, nr, v, path + (v,)))
    return best_path, best_cost, best_risk, False


def reconstruct_bmx6(rt_mat, adj_mat, s, d, max_hops=16):
    path = [s]
    vis = {s}
    cur = s
    n = rt_mat.shape[0]
    for _ in range(max_hops):
        nh = int(rt_mat[cur, d])
        if nh < 0 or nh >= n or nh in vis or not adj_mat[cur, nh]:
            return None
        path.append(nh)
        vis.add(nh)
        if nh == d:
            return tuple(path)
        cur = nh
    return None


def eval_path_cr(path, adj_b, cost_mat, risk_mat):
    if path is None or len(path) < 2:
        return False, float("inf"), float("inf")
    tc, tr = 0.0, 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if not adj_b[u, v]:
            return False, float("inf"), float("inf")
        tc += float(cost_mat[u, v])
        tr += float(risk_mat[u, v])
    return True, tc, tr


# =====================================================================
# Local-DQN [8] (same compact model trained strictly on Train t < 4500)
# =====================================================================
class LocalRoutingDQN(nn.Module):
    def __init__(self, in_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_local_dqn_weights(adj_all, log_met_all, deg_all, data_proc):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    node_X, node_t, node_v = data_proc["node_X"], data_proc["node_t"], data_proc["node_v"]
    T, N, _ = adj_all.shape
    node_load = np.zeros((T, N), dtype=np.float32)
    node_idle = np.ones((T, N), dtype=np.float32)
    tr_nm = node_t < TRAIN_END
    lm, ls = float(np.median(node_X[tr_nm, 10])), float(np.std(node_X[tr_nm, 10])) + 1e-5
    im, istd = float(np.median(node_X[tr_nm, 12])), float(np.std(node_X[tr_nm, 12])) + 1e-5
    node_load[node_t, node_v] = np.clip((node_X[:, 10] - lm) / ls, -5.0, 5.0)
    node_idle[node_t, node_v] = np.clip((node_X[:, 12] - im) / istd, -5.0, 5.0)
    lmet_max = float(np.max(log_met_all[:TRAIN_END])) + 1e-6

    rng = np.random.default_rng(SEED)
    feats, targets = [], []
    for t in range(18, TRAIN_END - 1, 4):
        A, A_next = adj_all[t], adj_all[t + 1]
        A_p6 = adj_all[t - 5 : t + 1].mean(axis=0)
        act = np.where(deg_all[t] > 0)[0]
        if len(act) < 10:
            continue
        for d in rng.choice(act, size=min(8, len(act)), replace=False):
            dist = np.full(N, 15, dtype=np.int32)
            dist[d] = 0
            q = [int(d)]
            hd = 0
            while hd < len(q):
                cur = q[hd]; hd += 1
                nd = dist[cur] + 1
                if nd >= 15: continue
                for p in np.where(A[:, cur])[0]:
                    if dist[p] > nd:
                        dist[p] = nd
                        q.append(int(p))
            us, vs = np.where(A)
            for u, v in zip(us.tolist(), vs.tolist()):
                if dist[u] >= 15 or dist[v] >= 15 or u == d:
                    continue
                prog = float(dist[u] - dist[v])
                nm = float(log_met_all[t, u, v] / lmet_max)
                feats.append([prog, dist[v]/10.0, deg_all[t, u]/30.0, deg_all[t, v]/30.0,
                              nm, float(A_p6[u, v]), float(A[v, u]), float(node_load[t, v]),
                              float(node_idle[t, v]), float(deg_all[t, v] - deg_all[t-1, v])/10.0])
                surv = 1.0 if A_next[u, v] else 0.0
                targets.append(1.5*surv - 1.5*(1.0-surv) + 0.8*prog - 0.18*dist[v] + 0.35*nm - 0.08*max(0.0, float(node_load[t, v])))

    X_q = torch.tensor(np.asarray(feats, dtype=np.float32), device=device)
    y_q = torch.tensor(np.asarray(targets, dtype=np.float32), device=device)
    model = LocalRoutingDQN(10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sp = int(0.85 * len(X_q))
    best_l, best_st, no_imp = float("inf"), None, 0
    for _ in range(20):
        model.train()
        perm = torch.randperm(sp, device=device)
        for st in range(0, sp, 4096):
            idx = perm[st:st+4096]
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(X_q[idx]), y_q[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(F.smooth_l1_loss(model(X_q[sp:]), y_q[sp:]).item())
        if vl < best_l - 1e-5:
            best_l, best_st, no_imp = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= 4: break
    # Extract numpy weights for zero-overhead CPU inference inside forked workers!
    w_np = {k: v.numpy() for k, v in best_st.items()}
    print(f"[DQN] Trained weights ready (best_val={best_l:.5f})", flush=True)
    return w_np, node_load, node_idle, lmet_max


def dqn_infer_np(w_np, X_mat):
    h = np.maximum(0.0, X_mat @ w_np["net.0.weight"].T + w_np["net.0.bias"])
    h = np.maximum(0.0, h @ w_np["net.2.weight"].T + w_np["net.2.bias"])
    return (h @ w_np["net.4.weight"].T + w_np["net.4.bias"]).reshape(-1)


def dqn_rollout_np(w_np, A, A_prev6, lm_t, deg_t, deg_prev, n_load_t, n_idle_t, lm_max, s, d, dist_to_d, q_fill_mat):
    if dist_to_d[s] >= 15:
        return None
    path = [s]
    vis = {s}
    cur = s
    for _ in range(12):
        if cur == d:
            return tuple(path)
        nbrs = [int(v) for v in np.where(A[cur])[0] if int(v) not in vis and dist_to_d[int(v)] < 15]
        if not nbrs:
            return None
        if d in nbrs and A_prev6[cur, d] >= 0.8:
            path.append(d)
            return tuple(path)
        feats = np.array([[
            float(dist_to_d[cur] - dist_to_d[v]),
            dist_to_d[v] / 10.0,
            deg_t[cur] / 30.0,
            deg_t[v] / 30.0,
            float(lm_t[cur, v] / lm_max),
            float(A_prev6[cur, v]),
            float(A[v, cur]),
            float(n_load_t[v]),
            float(n_idle_t[v]),
            float(deg_t[v] - deg_prev[v]) / 10.0,
        ] for v in nbrs], dtype=np.float32)
        qs = dqn_infer_np(w_np, feats) - 0.6 * np.array([q_fill_mat[cur, v] for v in nbrs], dtype=np.float32)
        bv = nbrs[int(np.argmax(qs))]
        path.append(bv)
        vis.add(bv)
        cur = bv
    return None


# =====================================================================
# Single SimPy Trace-Driven Run Worker
# =====================================================================
def run_single_sim(args):
    win_name, load_name, seed, policy_name = args
    t_start, t_end = WINDOWS[win_name]
    rate_pps = LOAD_RATES[load_name]

    adj_all = G_STATE["adj_all"]
    rt_all = G_STATE["rt_all"]
    log_met_all = G_STATE["log_met_all"]
    c_met_all = G_STATE["c_met_all"]
    deg_all = G_STATE["deg_all"]
    lmet_max = G_STATE["lmet_max"]
    node_rel_hist = G_STATE["node_rel_hist"]
    flows = G_STATE["flows"]
    dqn_w = G_STATE["dqn_w"]
    n_load = G_STATE["n_load"]
    n_idle = G_STATE["n_idle"]

    N = adj_all.shape[1]
    # Select risk matrix array if needed
    risk_3d = None
    if policy_name == "Adapted_RNN_GAN_CC":
        risk_3d = G_STATE["risk_rnngan_q99"]
    elif policy_name in ("CAT_Mesh_DualACI_CSPP", "CAT_Mesh_CongAware_CSPP"):
        risk_3d = G_STATE["risk_cat_dual"]

    # Deterministic paired random stream for intra-epoch link breaks & traffic arrivals
    # IMPORTANT: break_rng depends ONLY on (win_name, seed) so ALL policies face the EXACT same physical link break times!
    break_seed = seed * 1000 + (1 if win_name == "normal_win" else (2 if win_name == "event_A_win" else 3))
    break_rng = np.random.default_rng(break_seed)
    pkt_rng = np.random.default_rng(break_seed * 17 + int(rate_pps))

    # Pre-generate paired intra-epoch break times for every (t, u, v) that breaks between t and t+1
    break_times = {}
    for ep_idx, t in enumerate(range(t_start, t_end + 1)):
        A_t = adj_all[t]
        A_next = adj_all[min(t + 1, adj_all.shape[0] - 1)]
        broken_u, broken_v = np.where(A_t & (~A_next))
        ep_t0 = ep_idx * EPOCH_SEC
        for u, v in zip(broken_u.tolist(), broken_v.tolist()):
            break_times[(ep_idx, u, v)] = ep_t0 + float(break_rng.uniform(0.15, 0.85) * EPOCH_SEC)

    # Pre-generate paired per-epoch physical goodput (Mbps -> pkts/s) & physical PER
    # Track dynamic link queue occupancy (SimPy resource + explicit queue counter)
    env = simpy.Environment()
    link_res = {}
    link_q_len = np.zeros((N, N), dtype=np.int32)
    link_q_ema = np.zeros((N, N), dtype=np.float32)  # Smoothed queue fill ratio in [0, 1]

    # Metrics counters
    stats = {
        "generated": 0,
        "delivered": 0,
        "drop_no_route": 0,
        "drop_blackout": 0,
        "drop_link_break": 0,
        "drop_phy_per": 0,
        "drop_congestion": 0,
        "control_pkts": 0,
        "route_switches": 0,
        "switch_opps": 0,
        "delivered_hops_sum": 0,
    }
    delays = []

    # Shared mutable epoch state for packet forwarding processes
    active_paths = {fi: None for fi in range(len(flows))}
    flow_blackout_until = {fi: -1.0 for fi in range(len(flows))}
    cur_epoch_ref = [0]
    cur_t_ref = [t_start]
    cur_bw_pps = [np.zeros((N, N), dtype=np.float32)]
    cur_per = [np.zeros((N, N), dtype=np.float32)]

    def get_link_res(u, v):
        key = (u, v)
        res = link_res.get(key)
        if res is None:
            res = simpy.Resource(env, capacity=1)
            link_res[key] = res
        return res

    def transmit_packet(fi, path, t_gen):
        for hop_i in range(len(path) - 1):
            u, v = path[hop_i], path[hop_i + 1]
            ep_idx = cur_epoch_ref[0]
            # Check if link already broke mid-epoch or disappeared
            bt = break_times.get((ep_idx, u, v), None)
            if (bt is not None and env.now >= bt) or (not adj_all[cur_t_ref[0], u, v]):
                stats["drop_link_break"] += 1
                return
            # Check finite FIFO queue capacity
            if link_q_len[u, v] >= QUEUE_CAP:
                stats["drop_congestion"] += 1
                return
            link_q_len[u, v] += 1
            res = get_link_res(u, v)
            with res.request() as req:
                yield req
                # Re-check link break after queuing!
                ep_now = cur_epoch_ref[0]
                bt2 = break_times.get((ep_now, u, v), None)
                if (bt2 is not None and env.now >= bt2) or (not adj_all[cur_t_ref[0], u, v]):
                    link_q_len[u, v] -= 1
                    stats["drop_link_break"] += 1
                    return
                bw_pps = float(cur_bw_pps[0][u, v])
                tx_time = (1.0 / max(bw_pps, 50.0)) + PROP_MAC_DELAY
                yield env.timeout(tx_time)
                link_q_len[u, v] -= 1
                # Physical wireless PER check
                if pkt_rng.random() < float(cur_per[0][u, v]):
                    stats["drop_phy_per"] += 1
                    return
        stats["delivered"] += 1
        stats["delivered_hops_sum"] += (len(path) - 1)
        delays.append(env.now - t_gen)

    def flow_generator(fi):
        total_sim_time = (t_end - t_start + 1) * EPOCH_SEC
        mean_ia = 1.0 / rate_pps
        while True:
            ia = float(pkt_rng.exponential(mean_ia))
            if env.now + ia >= total_sim_time:
                break
            yield env.timeout(ia)
            stats["generated"] += 1
            p = active_paths[fi]
            if p is None:
                stats["drop_no_route"] += 1
            elif env.now < flow_blackout_until[fi]:
                stats["drop_blackout"] += 1
            else:
                env.process(transmit_packet(fi, p, env.now))

    def routing_controller():
        prev_paths = {fi: None for fi in range(len(flows))}
        for ep_idx, t in enumerate(range(t_start, t_end + 1)):
            cur_epoch_ref[0] = ep_idx
            cur_t_ref[0] = t
            A = adj_all[t]
            lm_t = log_met_all[t]
            cm_t = c_met_all[t]

            # Update physical link goodput (1.2..9.0 Mbps -> 150..1125 pkts/s) & PER
            q_norm = np.clip(lm_t / lmet_max, 0.0, 1.0)
            bw_mbps = 1.2 + 7.8 * (q_norm ** 2)
            bw_pps_mat = (bw_mbps * 1e6 / PKT_BITS).astype(np.float32)
            per_mat = (0.003 + 0.06 * ((1.0 - q_norm) ** 2)).astype(np.float32)
            cur_bw_pps[0] = bw_pps_mat
            cur_per[0] = per_mat

            # Update smoothed queue occupancy ratio from live SimPy queues
            q_now = np.clip(link_q_len.astype(np.float32) / float(QUEUE_CAP), 0.0, 1.0)
            ema_decay = 0.75 if policy_name == "CAT_Mesh_CongAware_CSPP" else 0.55
            link_q_ema[:] = ema_decay * link_q_ema + (1.0 - ema_decay) * q_now

            # Prepare base cost/risk matrices for this epoch
            eps_val = 0.60
            lam_val = 0.75
            if policy_name == "Shortest_Hop":
                cost_mat = np.ones((N, N), dtype=np.float32)
                risk_mat = np.zeros((N, N), dtype=np.float32)
            elif policy_name == "BMX6_Metric_Hysteresis":
                cost_mat = (1.0 + 0.5 * cm_t).astype(np.float32)
                risk_mat = np.zeros((N, N), dtype=np.float32)
                lam_val = 0.50
            elif policy_name == "Adapted_CBAR":
                # Buffer occupancy + empirical node reliability penalty [4]
                node_unrel = (1.0 - node_rel_hist[t])[None, :]  # (1, N) target node unreliability
                cost_mat = (1.0 + 0.5 * cm_t + 3.5 * (link_q_ema ** 2) + 4.0 * node_unrel).astype(np.float32)
                risk_mat = np.zeros((N, N), dtype=np.float32)
                lam_val = 0.35
            elif policy_name in ("Adapted_RNN_GAN_CC", "CAT_Mesh_DualACI_CSPP"):
                r_t = risk_3d[t - VAL_END]
                cost_mat = (1.0 + 0.5 * cm_t + 6.0 * r_t).astype(np.float32)
                risk_mat = r_t
            elif policy_name == "CAT_Mesh_CongAware_CSPP":
                # Calibrated Pareto sweet spot + damped queue feedback + strong sequential water-filling below
                r_t = risk_3d[t - VAL_END]
                eps_val = 0.75
                lam_val = 0.85
                cost_mat = (1.0 + 0.25 * cm_t + 5.0 * r_t + 1.5 * (link_q_ema ** 2)).astype(np.float32)
                risk_mat = r_t
            else:
                cost_mat = np.ones((N, N), dtype=np.float32)
                risk_mat = np.zeros((N, N), dtype=np.float32)

            # Precompute hop distances if DQN
            hop_rev = None
            A_prev6_t = None
            if policy_name == "Adapted_Local_DQN":
                hop_rev = [[] for _ in range(N)]
                us_a, vs_a = np.where(A)
                for u, v in zip(us_a.tolist(), vs_a.tolist()):
                    hop_rev[v].append((u, 1.0, 0.0))
                A_prev6_t = adj_all[max(0, t - 5) : t + 1].mean(axis=0)
                dst_dist_cache = {}

            # Static graph lists for non-sequential policies
            if policy_name in ("Shortest_Hop", "BMX6_Metric_Hysteresis", "Adapted_CBAR",
                               "Adapted_RNN_GAN_CC", "CAT_Mesh_DualACI_CSPP"):
                fwd_adj, rev_adj = build_adj_lists(A, cost_mat, risk_mat)

            # Sequential offered-load water-filling tracker (pkts/s assigned per link) for Anti-Herding!
            assigned_load = np.zeros((N, N), dtype=np.float32)

            for fi, (s, d) in enumerate(flows):
                pp = prev_paths[fi]
                if policy_name == "Recorded_BMX6":
                    sel = reconstruct_bmx6(rt_all[t], A, s, d)
                elif policy_name == "Shortest_Hop":
                    sel, _, _ = forward_dijkstra(fwd_adj, s, d, use_risk=False)
                elif policy_name in ("BMX6_Metric_Hysteresis", "Adapted_CBAR"):
                    cand, c_cand, _ = forward_dijkstra(fwd_adj, s, d, use_risk=False)
                    ok_p, c_p, _ = eval_path_cr(pp, A, cost_mat, risk_mat)
                    sel = pp if (ok_p and c_p <= c_cand + lam_val + 1e-12) else cand
                elif policy_name == "Adapted_Local_DQN":
                    if d not in dst_dist_cache:
                        hd = reverse_dijkstra(hop_rev, d, use_risk=False)
                        dst_dist_cache[d] = np.array([int(x) if x < 15 else 15 for x in hd], dtype=np.int32)
                    sel = dqn_rollout_np(
                        dqn_w, A, A_prev6_t, lm_t, deg_all[t], deg_all[t - 1],
                        n_load[t], n_idle[t], lmet_max, s, d, dst_dist_cache[d], link_q_ema
                    )
                elif policy_name in ("Adapted_RNN_GAN_CC", "CAT_Mesh_DualACI_CSPP"):
                    cand, c_cand, r_cand, is_fb = exact_cspp(fwd_adj, rev_adj, s, d, eps_val)
                    ok_p, c_p, r_p = eval_path_cr(pp, A, cost_mat, risk_mat)
                    if ok_p and not is_fb and r_p <= eps_val + 1e-12 and c_p <= c_cand + lam_val + 1e-12:
                        sel = pp
                    elif ok_p and is_fb and r_p <= r_cand + 1e-12 and c_p <= c_cand + lam_val + 1e-12:
                        sel = pp
                    else:
                        sel = cand
                elif policy_name == "CAT_Mesh_CongAware_CSPP":
                    # Proactive convex water-filling utilization penalty + congestion-aware soft-risk fallback
                    util = assigned_load / np.maximum(bw_pps_mat, 100.0)
                    dyn_cost = cost_mat + 8.0 * (util ** 2)
                    fwd_d, rev_d = build_adj_lists(A, dyn_cost, risk_mat)
                    cand, c_cand, r_cand, is_fb = exact_cspp(fwd_d, rev_d, s, d, eps_val, soft_fallback_mu=4.0)
                    ok_p, c_p, r_p = eval_path_cr(pp, A, dyn_cost, risk_mat)
                    if ok_p and not is_fb and r_p <= eps_val + 1e-12 and c_p <= c_cand + lam_val + 1e-12:
                        sel = pp
                    elif ok_p and is_fb and (c_p + 4.0 * r_p) <= (c_cand + 4.0 * r_cand) + lam_val + 1e-12:
                        sel = pp
                    else:
                        sel = cand
                    if sel is not None:
                        for i in range(len(sel) - 1):
                            assigned_load[sel[i], sel[i + 1]] += rate_pps
                else:
                    sel = None

                # Track switching & convergence overhead
                if pp is not None:
                    stats["switch_opps"] += 1
                    if sel != pp:
                        stats["route_switches"] += 1
                        if sel is not None:
                            stats["control_pkts"] += 2 * (len(sel) - 1)
                            flow_blackout_until[fi] = env.now + SWITCH_BLACKOUT
                elif sel is not None:
                    stats["control_pkts"] += 2 * (len(sel) - 1)

                active_paths[fi] = sel
                prev_paths[fi] = sel

            yield env.timeout(EPOCH_SEC)

    env.process(routing_controller())
    for fi in range(len(flows)):
        env.process(flow_generator(fi))
    env.run(until=(t_end - t_start + 1) * EPOCH_SEC)

    gen = max(1, stats["generated"])
    deliv = stats["delivered"]
    total_sim_sec = (t_end - t_start + 1) * EPOCH_SEC
    return {
        "window": win_name,
        "load": load_name,
        "seed": seed,
        "policy": policy_name,
        "generated": stats["generated"],
        "delivered": deliv,
        "pdr": deliv / gen,
        "throughput_mbps": (deliv * PKT_BITS / 1e6) / total_sim_sec,
        "delay_mean_ms": float(np.mean(delays) * 1000.0) if delays else 0.0,
        "delay_p95_ms": float(np.quantile(delays, 0.95) * 1000.0) if delays else 0.0,
        "drop_rate_link_break": stats["drop_link_break"] / gen,
        "drop_rate_congestion": stats["drop_congestion"] / gen,
        "drop_rate_phy_per": stats["drop_phy_per"] / gen,
        "drop_rate_blackout": stats["drop_blackout"] / gen,
        "drop_rate_no_route": stats["drop_no_route"] / gen,
        "switch_rate": stats["route_switches"] / max(1, stats["switch_opps"]),
        "ctrl_overhead_ratio": stats["control_pkts"] / max(1, deliv),
        "mean_hops_delivered": stats["delivered_hops_sum"] / max(1, deliv),
    }


def main():
    t0_all = time.time()
    print("[Stage 3.3] Loading WCN topology, metrics & risk tables for SimPy simulation...", flush=True)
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

    # Empirical rolling node reliability (past 48 snapshots = 4h) for CBAR [4]
    node_act = (deg_all > 0).astype(np.float32)
    cs = np.vstack([np.zeros((1, N), dtype=np.float32), np.cumsum(node_act, axis=0)])
    node_rel_hist = np.ones((T, N), dtype=np.float32)
    win_rel = 48
    node_rel_hist[win_rel - 1 :] = (cs[win_rel:] - cs[:-win_rel]) / float(win_rel)

    # Unpack Test risk tables
    t_test_len = (T - 1) - VAL_END
    r31c = np.load(os.path.join(OUT_PRED, "sota_test_risk_tables.npz"))
    r31d = np.load(os.path.join(OUT_PRED, "catmesh_test_risk_tables.npz"))
    t_te, u_te, v_te = r31d["t_te"], r31d["u_te"], r31d["v_te"]

    risk_cat_dual = np.zeros((t_test_len, N, N), dtype=np.float32)
    risk_cat_dual[t_te - VAL_END, u_te, v_te] = r31d["cat_mesh_p_bar_dual_aci_01"]

    risk_rnngan_q99 = np.zeros((t_test_len, N, N), dtype=np.float32)
    risk_rnngan_q99[r31c["t_te"] - VAL_END, r31c["u_te"], r31c["v_te"]] = r31c["rnngan_p_bar_q99"]

    # Deterministic 24-flow multi-hop workload (selected strictly on Val topology t=5000):
    # 14 uplink flows toward Hub 76 (8 flows) and Gateway 24 (6 flows) + 10 multi-hop peer flows
    A_val = adj_all[5000]
    hop_rev_v = [[] for _ in range(N)]
    us, vs = np.where(A_val)
    for u, v in zip(us.tolist(), vs.tolist()):
        hop_rev_v[v].append((u, 1.0, 0.0))
    d_hub = reverse_dijkstra(hop_rev_v, idx_hub76)
    d_gw = reverse_dijkstra(hop_rev_v, idx_gw24)
    rng = np.random.default_rng(SEED)

    cands_hub = [u for u in range(N) if 2 <= d_hub[u] <= 6 and u != idx_gw24]
    cands_gw = [u for u in range(N) if 2 <= d_gw[u] <= 6 and u != idx_hub76]
    uplink_hub = [(int(u), idx_hub76) for u in rng.choice(cands_hub, size=min(8, len(cands_hub)), replace=False)]
    uplink_gw = [(int(u), idx_gw24) for u in rng.choice(cands_gw, size=min(6, len(cands_gw)), replace=False)]
    peer_cands = []
    for dst in range(N):
        if dst in (idx_hub76, idx_gw24):
            continue
        dd = reverse_dijkstra(hop_rev_v, dst)
        for src in range(N):
            if 3 <= dd[src] <= 6 and src not in (idx_hub76, idx_gw24):
                peer_cands.append((src, dst))
    peer_idx = rng.choice(len(peer_cands), size=min(10, len(peer_cands)), replace=False)
    peer_flows = [peer_cands[i] for i in sorted(peer_idx)]
    flows = uplink_hub + uplink_gw + peer_flows
    print(f"[Flows] Total={len(flows)} (hub={len(uplink_hub)}, gw24={len(uplink_gw)}, peer={len(peer_flows)})", flush=True)

    # Train Local-DQN weights once on GPU before forking workers
    data_proc = np.load(PROC_PATH, allow_pickle=False)
    dqn_w, n_load, n_idle, _ = train_local_dqn_weights(adj_all, log_met_all, deg_all, data_proc)

    # Populate read-only global state before fork
    G_STATE.update({
        "adj_all": adj_all,
        "rt_all": rt_all,
        "log_met_all": log_met_all,
        "c_met_all": c_met_all,
        "deg_all": deg_all,
        "lmet_max": lmet_max,
        "node_rel_hist": node_rel_hist,
        "flows": flows,
        "dqn_w": dqn_w,
        "n_load": n_load,
        "n_idle": n_idle,
        "risk_cat_dual": risk_cat_dual,
        "risk_rnngan_q99": risk_rnngan_q99,
    })

    policies = [
        "Recorded_BMX6",
        "Shortest_Hop",
        "BMX6_Metric_Hysteresis",
        "Adapted_CBAR",
        "Adapted_RNN_GAN_CC",
        "Adapted_Local_DQN",
        "CAT_Mesh_DualACI_CSPP",
        "CAT_Mesh_CongAware_CSPP",
    ]
    tasks = [
        (w, l, s, p)
        for w in WINDOWS.keys()
        for l in ["low", "medium", "high"]
        for s in SEEDS
        for p in policies
    ]
    print(f"[SimPy] Launching {len(tasks)} discrete-event runs across 10 CPU workers...", flush=True)

    all_rows = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for row in ex.map(run_single_sim, tasks, chunksize=2):
            all_rows.append(row)
            done += 1
            if done % 40 == 0 or done == len(tasks):
                print(f"  [Progress] {done}/{len(tasks)} runs finished ({time.time()-t0_all:.1f}s)", flush=True)

    # Aggregate mean +/- std across the 5 seeds per (window, load, policy)
    agg = {}
    metrics_keys = [
        "pdr", "throughput_mbps", "delay_mean_ms", "delay_p95_ms",
        "drop_rate_link_break", "drop_rate_congestion", "drop_rate_phy_per",
        "drop_rate_blackout", "drop_rate_no_route", "switch_rate", "ctrl_overhead_ratio"
    ]
    for w in WINDOWS.keys():
        agg[w] = {}
        for l in ["low", "medium", "high"]:
            agg[w][l] = {}
            for p in policies:
                sub = [r for r in all_rows if r["window"] == w and r["load"] == l and r["policy"] == p]
                entry = {}
                for k in metrics_keys:
                    vals = [r[k] for r in sub]
                    entry[k + "_mean"] = float(np.mean(vals))
                    entry[k + "_std"] = float(np.std(vals))
                agg[w][l][p] = entry

    # Also compute overall average across all 3 windows per load level
    agg_overall = {}
    for l in ["low", "medium", "high"]:
        agg_overall[l] = {}
        for p in policies:
            sub = [r for r in all_rows if r["load"] == l and r["policy"] == p]
            entry = {}
            for k in metrics_keys:
                vals = [r[k] for r in sub]
                entry[k + "_mean"] = float(np.mean(vals))
                entry[k + "_std"] = float(np.std(vals))
            agg_overall[l][p] = entry

    summary = {
                "total_runs": len(all_rows),
        "seeds": SEEDS,
        "windows": WINDOWS,
        "load_rates_pps": LOAD_RATES,
        "queue_cap_pkts": QUEUE_CAP,
        "epoch_sec": EPOCH_SEC,
        "num_flows": len(flows),
        "total_runtime_sec": round(time.time() - t0_all, 1),
        "overall_by_load": agg_overall,
        "by_window_and_load": agg,
    }

    sum_json = os.path.join(SUMMARY_DIR, "stage3_3_summary.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Build Markdown report
    md = [
        "# Stage 3.3 Summary: Tier B Trace-Driven Packet & Queue Simulation (SimPy)",
        "",
        f"- Runs: `{len(all_rows)}` (3 windows × 3 loads × 5 seeds × 8 policies) | Runtime: `{summary['total_runtime_sec']}s`",
        f"- Parameters: `{len(flows)}` concurrent flows, `QUEUE_CAP={QUEUE_CAP}` pkts, `EPOCH_SEC={EPOCH_SEC}s`, `SWITCH_BLACKOUT={SWITCH_BLACKOUT*1000:.0f}ms`, BMX6 goodput `1.2–9.0 Mbps`",
    ]

    for l in ["low", "medium", "high"]:
        md.extend([
            "",
            f"## Overall Across All 3 Windows — Offered Load: `{l.upper()}` ({LOAD_RATES[l]:.0f} pkts/s/flow)",
            "",
            "| Policy | PDR (mean ± std) | Throughput (Mbps) | Mean Delay (ms) | P95 Delay (ms) | Link-Break Drop | Cong Drop | Switch Rate | Ctrl Ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for p in policies:
            e = agg_overall[l][p]
            md.append(
                f"| {p} | {e['pdr_mean']:.4f} ± {e['pdr_std']:.4f} | {e['throughput_mbps_mean']:.2f} | "
                f"{e['delay_mean_ms_mean']:.2f} | {e['delay_p95_ms_mean']:.2f} | "
                f"{e['drop_rate_link_break_mean']:.4f} | {e['drop_rate_congestion_mean']:.4f} | "
                f"{e['switch_rate_mean']:.4f} | {e['ctrl_overhead_ratio_mean']:.5f} |"
            )

    # Also highlight Event B (Major Outage) at Medium & High load!
    for l in ["medium", "high"]:
        md.extend([
            "",
            f"## Event B (Major Outage) Breakdown — Load: `{l.upper()}`",
            "",
            "| Policy | PDR | Throughput (Mbps) | Mean Delay (ms) | P95 Delay (ms) | Link-Break Drop | Cong Drop | Switch Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for p in policies:
            e = agg["event_B_win"][l][p]
            md.append(
                f"| {p} | {e['pdr_mean']:.4f} ± {e['pdr_std']:.4f} | {e['throughput_mbps_mean']:.2f} | "
                f"{e['delay_mean_ms_mean']:.2f} | {e['delay_p95_ms_mean']:.2f} | "
                f"{e['drop_rate_link_break_mean']:.4f} | {e['drop_rate_congestion_mean']:.4f} | {e['switch_rate_mean']:.4f} |"
            )

    sum_md = os.path.join(SUMMARY_DIR, "stage3_3_report.md")
    with open(sum_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Saved] {sum_json} and {sum_md}", flush=True)


if __name__ == "__main__":
    main()
