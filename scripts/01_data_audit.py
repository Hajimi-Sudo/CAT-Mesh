#!/usr/bin/env python3
"""Gate 1 Go/No-Go Data & Topology Audit (Remote Server Only).

Audits:
1. Harvard Dataverse Production WCN v1.2 (dataset_meshmon.gz + dataset_meshmon_rt.pkl.bz2)
   - Schema, timestamps, missingness, node counts, node-24 outage window
   - Topology stats, directed edge asymmetry, multi-path redundancy to gateway & node pairs
   - Short-horizon link-disappearance base rates (distinguishing node missing vs link drop)
   - Quick chronological predictability check vs persistence baseline
2. OpenMesh (Zenodo 15287692)
   - Archive inventory, NetCDF/CSV schema, sublinks, frequency bands, sampling & missingness
   - Multi-hop graph connectivity check (whether sublinks share endpoints)
   - Signal degradation event rates across bands

Writes compact reviewed summaries to:
  <CATMESH_ROOT>/outputs/summary_for_local/
    - gate1_audit_summary.json
    - gate1_audit_report.md
"""

import bz2
import gzip
import json
import os
import pickle
import traceback
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
HARVARD_DIR = os.path.join(ROOT, "data/raw/harvard_wcn_v1.2")
OPENMESH_DIR = os.path.join(ROOT, "data/raw/openmesh/unpacked")
SUMMARY_DIR = os.path.join(ROOT, "outputs/summary_for_local")
os.makedirs(SUMMARY_DIR, exist_ok=True)


def safe_json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, set):
        return sorted(list(obj))
    return str(obj)


def describe_object(obj, depth=0, max_depth=2):
    t = type(obj).__name__
    if depth >= max_depth:
        return {"type": t}
    if isinstance(obj, dict):
        keys = list(obj.keys())
        sample_keys = keys[:10]
        return {
            "type": "dict",
            "len": len(keys),
            "sample_keys": [str(k) for k in sample_keys],
            "sample_values": {str(k): describe_object(obj[k], depth + 1, max_depth) for k in sample_keys[:5]},
        }
    if isinstance(obj, (list, tuple)):
        return {
            "type": t,
            "len": len(obj),
            "first_elem": describe_object(obj[0], depth + 1, max_depth) if len(obj) > 0 else None,
        }
    if isinstance(obj, pd.DataFrame):
        return {
            "type": "DataFrame",
            "shape": list(obj.shape),
            "columns": [str(c) for c in obj.columns[:30]],
            "index_type": type(obj.index).__name__,
            "index_sample": [str(x) for x in obj.index[:5]],
        }
    if isinstance(obj, np.ndarray):
        return {"type": "ndarray", "shape": list(obj.shape), "dtype": str(obj.dtype)}
    return {"type": t, "repr": repr(obj)[:160]}


def audit_harvard_telemetry():
    path = os.path.join(HARVARD_DIR, "dataset_meshmon.gz")
    res = {"file": path, "status": "ok"}
    try:
        with gzip.open(path, "rt", errors="replace") as f:
            head_lines = [f.readline().strip() for _ in range(5)]
        res["raw_head_lines"] = [line[:200] for line in head_lines]

        df = pd.read_csv(path, compression="gzip", low_memory=False)
        res["shape"] = list(df.shape)
        res["columns"] = [str(c) for c in df.columns]
        res["missing_rate_overall"] = float(df.isna().mean().mean())

        node_col = None
        for cand in ["nodeid", "node_id", "node", "id"]:
            for c in df.columns:
                if c.lower() == cand:
                    node_col = c
                    break
            if node_col:
                break

        time_col = None
        for cand in ["timestamp", "time", "date", "datetime", "ts", "sample"]:
            for c in df.columns:
                if cand in c.lower():
                    time_col = c
                    break
            if time_col:
                break

        res["detected_node_col"] = node_col
        res["detected_time_col"] = time_col

        if node_col:
            nodes = df[node_col].dropna().unique()
            res["unique_nodes"] = int(len(nodes))
            counts = df[node_col].value_counts()
            res["rows_per_node_min_median_max"] = [
                int(counts.min()), float(counts.median()), int(counts.max())
            ]
            node24_rows = df[df[node_col].astype(str) == "24"]
            res["node_24_row_count"] = int(len(node24_rows))

        if time_col:
            t_raw = df[time_col]
            res["time_col_dtype"] = str(t_raw.dtype)
            res["time_sample_first5"] = [str(x) for x in t_raw.dropna().head(5).tolist()]
            res["time_sample_last5"] = [str(x) for x in t_raw.dropna().tail(5).tolist()]
            res["unique_timestamps"] = int(t_raw.nunique())
            try:
                if np.issubdtype(t_raw.dtype, np.number):
                    t_dt = pd.to_datetime(t_raw, unit="s", utc=True)
                else:
                    t_dt = pd.to_datetime(t_raw, utc=True, errors="coerce")
                uniq_t = pd.Series(t_dt.dropna().unique()).sort_values()
                diffs = uniq_t.diff().dropna().dt.total_seconds()
                res["time_min_utc"] = uniq_t.iloc[0].isoformat() if len(uniq_t) else None
                res["time_max_utc"] = uniq_t.iloc[-1].isoformat() if len(uniq_t) else None
                if len(diffs):
                    res["sampling_interval_sec_median"] = float(diffs.median())
                    res["sampling_interval_sec_p95"] = float(diffs.quantile(0.95))
                    res["sampling_gaps_gt_600s"] = int((diffs > 600).sum())
            except Exception as e:
                res["time_parse_note"] = str(e)
    except Exception as e:
        res["status"] = "error"
        res["error"] = str(e)
        res["traceback"] = traceback.format_exc()[-1500:]
    return res


def extract_directed_graphs_from_rt(rt_obj):
    """Attempt to extract time-indexed directed graphs from dataset_meshmon_rt.pkl.bz2."""
    graphs = []
    meta = {"extraction_mode": None}

    # Case A: pandas DataFrame where columns include adjacency/routing/links or indexed by time
    if isinstance(rt_obj, pd.DataFrame):
        meta["extraction_mode"] = "dataframe_inspect"
        meta["columns"] = [str(c) for c in rt_obj.columns]
        # Look for columns that hold adjacency matrices or routing dicts
        for col in rt_obj.columns:
            sample = rt_obj[col].dropna().iloc[0] if rt_obj[col].notna().any() else None
            meta[f"col_{col}_sample_type"] = describe_object(sample, max_depth=1)
        # Check if an adjacency column exists
        adj_col = None
        for col in rt_obj.columns:
            if any(k in str(col).lower() for k in ["adj", "graph", "neigh", "link"]):
                adj_col = col
                break
        if adj_col is not None:
            meta["chosen_adj_col"] = str(adj_col)
            for idx, val in rt_obj[adj_col].items():
                if isinstance(val, np.ndarray) and val.ndim == 2:
                    G = nx.from_numpy_array((val > 0).astype(int), create_using=nx.DiGraph)
                    graphs.append((idx, G))
                elif hasattr(val, "toarray"):
                    arr = val.toarray()
                    G = nx.from_numpy_array((arr > 0).astype(int), create_using=nx.DiGraph)
                    graphs.append((idx, G))
                elif isinstance(val, nx.Graph):
                    graphs.append((idx, nx.DiGraph(val)))
                elif isinstance(val, dict):
                    G = nx.DiGraph()
                    for u, nbrs in val.items():
                        if isinstance(nbrs, dict):
                            for v, w in nbrs.items():
                                if w is not None and w != 0:
                                    G.add_edge(u, v, weight=w)
                        elif isinstance(nbrs, (list, set, tuple)):
                            for v in nbrs:
                                G.add_edge(u, v)
                    graphs.append((idx, G))
        return graphs, meta

    # Case B: dict with keys like 'adj', 'rt', 'metrics', 'timestamps', or timestamp -> dict/matrix
    if isinstance(rt_obj, dict):
        keys = list(rt_obj.keys())
        meta["dict_len"] = len(keys)
        meta["first_10_keys"] = [str(k) for k in keys[:10]]
        lower_map = {str(k).lower(): k for k in keys}
        # Subcase B1: top-level named containers (e.g., adj / routing / metrics)
        for cand in ["adj", "adjacency", "adjacencies", "adj_matrices", "graph", "graphs", "links", "rt", "routes", "routing"]:
            for lk, orig_k in lower_map.items():
                if cand == lk or cand in lk:
                    val = rt_obj[orig_k]
                    meta[f"key_{orig_k}_desc"] = describe_object(val, max_depth=2)
                    if isinstance(val, np.ndarray) and val.ndim == 3:
                        meta["extraction_mode"] = f"dict_3d_array:{orig_k}"
                        for t in range(val.shape[0]):
                            mat = val[t]
                            G = nx.from_numpy_array((mat > 0).astype(int), create_using=nx.DiGraph)
                            graphs.append((t, G))
                        return graphs, meta
                    if isinstance(val, list) and len(val) > 10:
                        first = val[0]
                        if isinstance(first, np.ndarray) and first.ndim == 2:
                            meta["extraction_mode"] = f"dict_list_2d_array:{orig_k}"
                            for t, mat in enumerate(val):
                                G = nx.from_numpy_array((mat > 0).astype(int), create_using=nx.DiGraph)
                                graphs.append((t, G))
                            return graphs, meta
                        if hasattr(first, "toarray"):
                            meta["extraction_mode"] = f"dict_list_sparse:{orig_k}"
                            for t, mat in enumerate(val):
                                arr = mat.toarray()
                                G = nx.from_numpy_array((arr > 0).astype(int), create_using=nx.DiGraph)
                                graphs.append((t, G))
                            return graphs, meta
        # Subcase B2: dict keyed directly by timestamps/sample index -> adjacency matrix or node->nbrs dict
        if len(keys) > 100:
            first_v = rt_obj[keys[0]]
            if isinstance(first_v, np.ndarray) and first_v.ndim == 2:
                meta["extraction_mode"] = "timestamp_dict_2d_array"
                for k in sorted(keys):
                    mat = rt_obj[k]
                    G = nx.from_numpy_array((mat > 0).astype(int), create_using=nx.DiGraph)
                    graphs.append((k, G))
                return graphs, meta
            if isinstance(first_v, dict):
                meta["extraction_mode"] = "timestamp_dict_nested"
                meta["first_val_desc"] = describe_object(first_v, max_depth=2)
                for k in sorted(keys):
                    sub = rt_obj[k]
                    # If sub looks like {'adj': ..., 'rt': ...}
                    if any(str(sk).lower() in ("adj", "adjacency", "rt", "metric", "metrics") for sk in sub.keys()):
                        for sk in sub.keys():
                            if "adj" in str(sk).lower():
                                mat = sub[sk]
                                if isinstance(mat, np.ndarray) and mat.ndim == 2:
                                    graphs.append((k, nx.from_numpy_array((mat > 0).astype(int), create_using=nx.DiGraph)))
                                elif hasattr(mat, "toarray"):
                                    graphs.append((k, nx.from_numpy_array((mat.toarray() > 0).astype(int), create_using=nx.DiGraph)))
                                break
                    else:
                        G = nx.DiGraph()
                        for u, nbrs in sub.items():
                            if isinstance(nbrs, dict):
                                for v, w in nbrs.items():
                                    if w:
                                        G.add_edge(u, v)
                            elif isinstance(nbrs, (list, set, tuple)):
                                for v in nbrs:
                                    G.add_edge(u, v)
                        if G.number_of_edges() > 0:
                            graphs.append((k, G))
                return graphs, meta

    return graphs, meta


def analyze_graph_sequence(graphs):
    """Compute Gate 1 Go/No-Go topology, multipath redundancy, and link-failure predictability."""
    T = len(graphs)
    res = {"num_snapshots": T}
    if T == 0:
        return res

    edge_counts = []
    active_node_counts = []
    asymmetry_rates = []
    # Sample snapshots evenly for multipath redundancy (up to 120 snapshots to stay fast)
    stride = max(1, T // 120)
    sampled_indices = list(range(0, T, stride))

    pair_reachable_fracs = []
    pair_ge2_edgedisj_fracs = []
    pair_ge2_simple_fracs = []
    hub_ge2_edgedisj_fracs = []
    hub_ge2_simple_fracs = []
    node_degree_counter = Counter()

    for t_idx, (_, G) in enumerate(graphs):
        edges = list(G.edges())
        edge_set = set(edges)
        n_edges = len(edges)
        edge_counts.append(n_edges)
        active_nodes = {u for u, v in edges} | {v for u, v in edges}
        active_node_counts.append(len(active_nodes))
        if n_edges > 0:
            asym = sum(1 for (u, v) in edge_set if (v, u) not in edge_set) / n_edges
            asymmetry_rates.append(asym)
        for u in active_nodes:
            node_degree_counter[u] += G.in_degree(u) + G.out_degree(u)

        if t_idx in sampled_indices and len(active_nodes) >= 5:
            nodes_list = sorted(active_nodes)
            # Identify hub (highest in+out degree, or node 24 if present)
            hub = 24 if 24 in active_nodes else max(nodes_list, key=lambda n: G.in_degree(n) + G.out_degree(n))

            # Hub reachability & >=2 edge-disjoint / simple paths to hub
            hub_reach = 0
            hub_ge2_ed = 0
            hub_ge2_sp = 0
            for s in nodes_list:
                if s == hub:
                    continue
                if nx.has_path(G, s, hub):
                    hub_reach += 1
                    # Edge connectivity >= 2 means at least 2 edge-disjoint paths
                    try:
                        ec = nx.edge_connectivity(G, s, hub)
                        if ec >= 2:
                            hub_ge2_ed += 1
                    except Exception:
                        pass
                    # Check if >= 2 distinct simple paths exist (cutoff shortest + 3)
                    try:
                        sp_len = nx.shortest_path_length(G, s, hub)
                        gen = nx.all_simple_paths(G, s, hub, cutoff=min(sp_len + 3, 10))
                        c = 0
                        for _ in gen:
                            c += 1
                            if c >= 2:
                                break
                        if c >= 2:
                            hub_ge2_sp += 1
                    except Exception:
                        pass
            if hub_reach > 0:
                hub_ge2_edgedisj_fracs.append(hub_ge2_ed / hub_reach)
                hub_ge2_simple_fracs.append(hub_ge2_sp / hub_reach)

            # Sample up to 150 ordered source-destination pairs
            rng = np.random.default_rng(42 + t_idx)
            n_n = len(nodes_list)
            cand_pairs = [(nodes_list[i], nodes_list[j]) for i in range(n_n) for j in range(n_n) if i != j]
            if len(cand_pairs) > 150:
                idxs = rng.choice(len(cand_pairs), size=150, replace=False)
                cand_pairs = [cand_pairs[i] for i in idxs]
            reach = 0
            ge2_ed = 0
            ge2_sp = 0
            for s, d in cand_pairs:
                if nx.has_path(G, s, d):
                    reach += 1
                    try:
                        if nx.edge_connectivity(G, s, d) >= 2:
                            ge2_ed += 1
                    except Exception:
                        pass
                    try:
                        sp_len = nx.shortest_path_length(G, s, d)
                        gen = nx.all_simple_paths(G, s, d, cutoff=min(sp_len + 3, 10))
                        c = 0
                        for _ in gen:
                            c += 1
                            if c >= 2:
                                break
                        if c >= 2:
                            ge2_sp += 1
                    except Exception:
                        pass
            pair_reachable_fracs.append(reach / len(cand_pairs) if cand_pairs else 0.0)
            if reach > 0:
                pair_ge2_edgedisj_fracs.append(ge2_ed / reach)
                pair_ge2_simple_fracs.append(ge2_sp / reach)

    res["active_nodes_min_median_max"] = [int(np.min(active_node_counts)), float(np.median(active_node_counts)), int(np.max(active_node_counts))]
    res["directed_edges_min_median_max"] = [int(np.min(edge_counts)), float(np.median(edge_counts)), int(np.max(edge_counts))]
    res["asymmetry_rate_mean"] = float(np.mean(asymmetry_rates)) if asymmetry_rates else None
    res["multipath_audit"] = {
        "sampled_snapshots": len(sampled_indices),
        "all_pairs_reachable_mean": float(np.mean(pair_reachable_fracs)) if pair_reachable_fracs else None,
        "all_pairs_ge2_edge_disjoint_given_reachable_mean": float(np.mean(pair_ge2_edgedisj_fracs)) if pair_ge2_edgedisj_fracs else None,
        "all_pairs_ge2_simple_paths_given_reachable_mean": float(np.mean(pair_ge2_simple_fracs)) if pair_ge2_simple_fracs else None,
        "to_hub_ge2_edge_disjoint_given_reachable_mean": float(np.mean(hub_ge2_edgedisj_fracs)) if hub_ge2_edgedisj_fracs else None,
        "to_hub_ge2_simple_paths_given_reachable_mean": float(np.mean(hub_ge2_simple_fracs)) if hub_ge2_simple_fracs else None,
    }

    # Link disappearance rates for H in [1, 3, 6]
    edge_sets = [set(G.edges()) for _, G in graphs]
    active_sets = [{u for u, v in es} | {v for u, v in es} for es in edge_sets]
    failure_stats = {}
    for H in [1, 3, 6]:
        total_present = 0
        total_absent = 0
        absent_endpoints_alive = 0
        absent_endpoint_missing = 0
        for t in range(T - H):
            es_t = edge_sets[t]
            es_f = edge_sets[t + H]
            act_f = active_sets[t + H]
            total_present += len(es_t)
            dropped = es_t - es_f
            total_absent += len(dropped)
            for u, v in dropped:
                if u in act_f and v in act_f:
                    absent_endpoints_alive += 1
                else:
                    absent_endpoint_missing += 1
        failure_stats[f"H={H}"] = {
            "total_edge_time_samples": int(total_present),
            "disappear_count": int(total_absent),
            "disappear_rate": float(total_absent / total_present) if total_present else None,
            "disappear_rate_endpoints_alive": float(absent_endpoints_alive / total_present) if total_present else None,
            "disappear_rate_endpoint_missing": float(absent_endpoint_missing / total_present) if total_present else None,
        }
    res["link_disappearance_stats"] = failure_stats

    # Quick chronological predictability check for H=1 (edges present at t, predict absent at t+1)
    # Features: edge streak age, recent presence rate in L=12, flip count in L=12, reverse-edge present, u/v out/in degrees
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        import lightgbm as lgb

        L = 12
        # Track rolling edge history using lightweight counters
        all_edges = sorted(set().union(*edge_sets))
        edge_to_id = {e: i for i, e in enumerate(all_edges)}
        E = len(all_edges)
        res["total_unique_directed_edges_observed"] = E

        # Subsample every k steps if huge, or run full if <= 10k snapshots
        step_stride = 1 if T * (np.mean(edge_counts) if edge_counts else 1) <= 1_200_000 else 2
        pres_mat = np.zeros((T, E), dtype=np.uint8)
        for t, es in enumerate(edge_sets):
            for e in es:
                pres_mat[t, edge_to_id[e]] = 1

        # Compute cumulative streaks and rolling stats
        X_list, y_list, t_list = [], [], []
        streak = np.zeros(E, dtype=np.int32)
        for t in range(T - 1):
            streak = np.where(pres_mat[t] == 1, streak + 1, 0)
            if t < L or (t % step_stride != 0):
                continue
            active_e = np.where(pres_mat[t] == 1)[0]
            if len(active_e) == 0:
                continue
            window = pres_mat[t - L + 1 : t + 1, active_e]  # (L, k)
            pres_rate = window.mean(axis=0)
            flips = np.abs(np.diff(window, axis=0)).sum(axis=0)
            last3_rate = window[-3:].mean(axis=0)
            # Also track network-wide edge count & recent drop
            net_edges_t = pres_mat[t].sum()
            net_edges_prev = pres_mat[t - 1].sum()
            net_delta = net_edges_t - net_edges_prev

            feats = np.column_stack([
                np.log1p(streak[active_e]),
                pres_rate,
                flips / float(L - 1),
                last3_rate,
                np.full(len(active_e), net_edges_t, dtype=np.float32),
                np.full(len(active_e), net_delta, dtype=np.float32),
            ])
            labels = (pres_mat[t + 1, active_e] == 0).astype(np.uint8)
            X_list.append(feats)
            y_list.append(labels)
            t_list.append(np.full(len(active_e), t, dtype=np.int32))

        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        ts = np.concatenate(t_list)
        split_t = int(T * 0.7)
        tr = ts < split_t
        te = ts >= split_t

        base_rate_tr = float(y[tr].mean())
        base_rate_te = float(y[te].mean())

        # Heuristic baseline: 1 - rolling presence rate (instability score)
        heur_score = 1.0 - X[te, 1]
        heur_ap = float(average_precision_score(y[te], heur_score))
        heur_auc = float(roc_auc_score(y[te], heur_score))

        # Logistic regression
        lr = LogisticRegression(max_iter=300)
        lr.fit(X[tr], y[tr])
        lr_prob = lr.predict_proba(X[te])[:, 1]
        lr_ap = float(average_precision_score(y[te], lr_prob))
        lr_auc = float(roc_auc_score(y[te], lr_prob))

        # LightGBM
        gbm = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, num_leaves=31,
            random_state=42, n_jobs=4, verbose=-1
        )
        gbm.fit(X[tr], y[tr])
        gbm_prob = gbm.predict_proba(X[te])[:, 1]
        gbm_ap = float(average_precision_score(y[te], gbm_prob))
        gbm_auc = float(roc_auc_score(y[te], gbm_prob))

        res["chronological_predictability_H1"] = {
            "train_samples": int(tr.sum()),
            "test_samples": int(te.sum()),
            "test_positive_rate": base_rate_te,
            "train_positive_rate": base_rate_tr,
            "rolling_instability_baseline": {"pr_auc": heur_ap, "roc_auc": heur_auc},
            "logistic_regression": {"pr_auc": lr_ap, "roc_auc": lr_auc},
            "lightgbm": {"pr_auc": gbm_ap, "roc_auc": gbm_auc},
            "pr_auc_lift_over_base_rate": float(gbm_ap / base_rate_te) if base_rate_te > 0 else None,
        }
    except Exception as e:
        res["chronological_predictability_error"] = str(e)
        res["chronological_predictability_tb"] = traceback.format_exc()[-1000:]

    return res


def audit_harvard_rt():
    path = os.path.join(HARVARD_DIR, "dataset_meshmon_rt.pkl.bz2")
    res = {"file": path, "status": "ok"}
    try:
        with bz2.open(path, "rb") as f:
            rt_obj = pickle.load(f)
        res["object_structure"] = describe_object(rt_obj, max_depth=2)
        graphs, meta = extract_directed_graphs_from_rt(rt_obj)
        res["extraction_meta"] = meta
        if graphs:
            res["graph_analysis"] = analyze_graph_sequence(graphs)
        else:
            res["graph_analysis"] = {"note": "Could not auto-extract graphs on first pass; inspect object_structure."}
    except Exception as e:
        res["status"] = "error"
        res["error"] = str(e)
        res["traceback"] = traceback.format_exc()[-1500:]
    return res


def audit_openmesh():
    res = {"root": OPENMESH_DIR, "status": "ok", "files": []}
    try:
        all_files = []
        for dirpath, _, filenames in os.walk(OPENMESH_DIR):
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, OPENMESH_DIR)
                all_files.append((rel, os.path.getsize(full), full))
        res["total_unpacked_files"] = len(all_files)
        res["files"] = [{"relpath": r, "size_bytes": s} for r, s, _ in all_files[:60]]

        # Inspect NetCDF files via xarray if present
        nc_files = [full for _, _, full in all_files if full.endswith(".nc") or full.endswith(".nc4")]
        csv_files = [full for _, _, full in all_files if full.endswith(".csv")]
        res["nc_count"] = len(nc_files)
        res["csv_count"] = len(csv_files)

        if nc_files:
            import xarray as xr
            nc_summaries = []
            for p in nc_files[:10]:
                try:
                    ds = xr.open_dataset(p)
                    info = {
                        "file": os.path.basename(p),
                        "dims": {k: int(v) for k, v in ds.sizes.items()},
                        "coords": list(ds.coords.keys()),
                        "data_vars": {k: list(v.dims) for k, v in ds.data_vars.items()},
                    }
                    # Check RSL & link metadata & graph endpoints if present
                    for var_name in ds.data_vars:
                        if "rsl" in var_name.lower():
                            arr = ds[var_name].values.astype(float)
                            info["rsl_var"] = var_name
                            info["rsl_shape"] = list(arr.shape)
                            info["rsl_nan_frac"] = float(np.isnan(arr).mean())
                            valid = arr[~np.isnan(arr)]
                            if len(valid):
                                info["rsl_quantiles_05_50_95"] = [
                                    float(np.quantile(valid, 0.05)),
                                    float(np.quantile(valid, 0.50)),
                                    float(np.quantile(valid, 0.95)),
                                ]
                    # Check frequency bands
                    for cname in list(ds.coords.keys()) + list(ds.data_vars.keys()):
                        if "freq" in cname.lower():
                            vals = ds[cname].values
                            vals = vals[~np.isnan(vals.astype(float))]
                            info["freq_var"] = cname
                            info["freq_min_max"] = [float(np.min(vals)), float(np.max(vals))] if len(vals) else None
                            # Bucket into C (<10GHz), K (10-40GHz), V (>40GHz)
                            if len(vals):
                                # Handle MHz vs GHz
                                scale = 1e-3 if np.median(vals) > 200 else 1.0
                                ghz = vals * scale
                                info["band_counts"] = {
                                    "sub10GHz": int((ghz < 10).sum()),
                                    "10_40GHz": int(((ghz >= 10) & (ghz <= 40)).sum()),
                                    "gt40GHz": int((ghz > 40).sum()),
                                }
                    # Check node/site coordinates to test multi-hop graph connectivity
                    coord_keys = [k for k in list(ds.coords.keys()) + list(ds.data_vars.keys()) if any(x in k.lower() for x in ["site", "node", "lat", "lon"])]
                    info["spatial_or_node_fields"] = coord_keys
                    ds.close()
                    nc_summaries.append(info)
                except Exception as e:
                    nc_summaries.append({"file": os.path.basename(p), "error": str(e)})
            res["netcdf_summaries"] = nc_summaries

        if csv_files:
            csv_summaries = []
            for p in csv_files[:10]:
                try:
                    df = pd.read_csv(p, nrows=2000)
                    info = {
                        "file": os.path.relpath(p, OPENMESH_DIR),
                        "columns": list(df.columns),
                        "sample_rows_loaded": int(len(df)),
                    }
                    # If this looks like a link metadata table with site/node endpoints, check graph connectivity
                    full_df = pd.read_csv(p)
                    info["total_rows"] = int(len(full_df))
                    # Look for pair of site/node columns
                    cols_l = [c.lower() for c in full_df.columns]
                    endpoint_pairs = [
                        ("site_0", "site_1"), ("node_a", "node_b"), ("src", "dst"),
                        ("tx_site", "rx_site"), ("site_a", "site_b"),
                        ("site_0_lat", "site_1_lat"),
                    ]
                    for c1, c2 in endpoint_pairs:
                        if c1 in cols_l and c2 in cols_l:
                            a = full_df.columns[cols_l.index(c1)]
                            b = full_df.columns[cols_l.index(c2)]
                            G = nx.DiGraph()
                            for u, v in zip(full_df[a], full_df[b]):
                                if pd.notna(u) and pd.notna(v):
                                    G.add_edge(str(u), str(v))
                            UG = G.to_undirected()
                            comps = sorted([len(c) for c in nx.connected_components(UG)], reverse=True)
                            info["graph_from_csv"] = {
                                "endpoint_cols": [a, b],
                                "nodes": G.number_of_nodes(),
                                "directed_edges": G.number_of_edges(),
                                "undirected_edges": UG.number_of_edges(),
                                "connected_component_sizes_top10": comps[:10],
                                "largest_component_diameter": int(nx.diameter(UG.subgraph(max(nx.connected_components(UG), key=len)))) if comps and comps[0] > 1 else 0,
                            }
                            break
                    csv_summaries.append(info)
                except Exception as e:
                    csv_summaries.append({"file": os.path.basename(p), "error": str(e)})
            res["csv_summaries"] = csv_summaries
    except Exception as e:
        res["status"] = "error"
        res["error"] = str(e)
        res["traceback"] = traceback.format_exc()[-1500:]
    return res


def write_markdown_report(summary):
    lines = [
        "# Gate 1 Go/No-Go Data & Topology Audit Report",
        "",
        "- Audit Summary",
        "",
        "## 1. Harvard Dataverse Production WCN (v1.2)",
    ]
    tel = summary.get("harvard_telemetry", {})
    lines.append(f"- Telemetry status: `{tel.get('status')}`, shape: `{tel.get('shape')}`, unique nodes: `{tel.get('unique_nodes')}`, unique timestamps: `{tel.get('unique_timestamps')}`")
    lines.append(f"- Time range (UTC): `{tel.get('time_min_utc')}` to `{tel.get('time_max_utc')}`, median interval: `{tel.get('sampling_interval_sec_median')}` s")
    lines.append(f"- Node 24 rows: `{tel.get('node_24_row_count')}`")

    rt = summary.get("harvard_rt", {})
    lines.append(f"- Routing/Topology pickle status: `{rt.get('status')}`, extraction mode: `{rt.get('extraction_meta', {}).get('extraction_mode')}`")
    ga = rt.get("graph_analysis", {})
    if "num_snapshots" in ga:
        lines.append(f"- Graph snapshots: `{ga.get('num_snapshots')}`, active nodes (min/med/max): `{ga.get('active_nodes_min_median_max')}`, directed edges: `{ga.get('directed_edges_min_median_max')}`")
        lines.append(f"- Edge asymmetry rate (mean): `{ga.get('asymmetry_rate_mean')}`")
        mp = ga.get("multipath_audit", {})
        lines.append(f"- Multi-path redundancy (to hub, >=2 edge-disjoint | >=2 simple): `{mp.get('to_hub_ge2_edge_disjoint_given_reachable_mean')}` | `{mp.get('to_hub_ge2_simple_paths_given_reachable_mean')}`")
        lines.append(f"- Multi-path redundancy (all pairs, >=2 edge-disjoint | >=2 simple): `{mp.get('all_pairs_ge2_edge_disjoint_given_reachable_mean')}` | `{mp.get('all_pairs_ge2_simple_paths_given_reachable_mean')}`")
        lines.append("- Link disappearance stats:")
        for hk, hv in ga.get("link_disappearance_stats", {}).items():
            lines.append(f"  - `{hk}`: rate=`{hv.get('disappear_rate')}` (endpoints alive=`{hv.get('disappear_rate_endpoints_alive')}`, endpoint missing=`{hv.get('disappear_rate_endpoint_missing')}`, n=`{hv.get('total_edge_time_samples')}`)")
        cp = ga.get("chronological_predictability_H1", {})
        if cp:
            lines.append(f"- Chronological H=1 predictability (test pos rate=`{cp.get('test_positive_rate')}`):")
            lines.append(f"  - Rolling instability baseline: PR-AUC=`{cp.get('rolling_instability_baseline', {}).get('pr_auc')}`, ROC-AUC=`{cp.get('rolling_instability_baseline', {}).get('roc_auc')}`")
            lines.append(f"  - Logistic regression: PR-AUC=`{cp.get('logistic_regression', {}).get('pr_auc')}`, ROC-AUC=`{cp.get('logistic_regression', {}).get('roc_auc')}`")
            lines.append(f"  - LightGBM: PR-AUC=`{cp.get('lightgbm', {}).get('pr_auc')}`, ROC-AUC=`{cp.get('lightgbm', {}).get('roc_auc')}` (lift=`{cp.get('pr_auc_lift_over_base_rate')}`x)")

    lines.extend(["", "## 2. OpenMesh (Zenodo 15287692)"])
    om = summary.get("openmesh", {})
    lines.append(f"- Status: `{om.get('status')}`, unpacked files: `{om.get('total_unpacked_files')}` (NetCDF: `{om.get('nc_count')}`, CSV: `{om.get('csv_count')}`)")
    for nc in om.get("netcdf_summaries", []):
        lines.append(f"- NetCDF `{nc.get('file')}`: dims=`{nc.get('dims')}`, rsl_nan=`{nc.get('rsl_nan_frac')}`, bands=`{nc.get('band_counts')}`")
    for cs in om.get("csv_summaries", []):
        lines.append(f"- CSV `{cs.get('file')}`: rows=`{cs.get('total_rows')}`, graph=`{cs.get('graph_from_csv')}`")

    out_md = os.path.join(SUMMARY_DIR, "gate1_audit_report.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", out_md)


def main():
    summary = {
                "harvard_telemetry": audit_harvard_telemetry(),
        "harvard_rt": audit_harvard_rt(),
        "openmesh": audit_openmesh(),
    }
    out_json = os.path.join(SUMMARY_DIR, "gate1_audit_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, default=safe_json)
    print("Wrote", out_json)
    write_markdown_report(summary)


if __name__ == "__main__":
    main()
