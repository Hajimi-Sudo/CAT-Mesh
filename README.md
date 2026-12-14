# CAT-Mesh

**Drift-Robust Conformal Risk Modelling and Trace-Driven Discrete-Event Simulation for Proactive Wireless Mesh Routing**

CAT-Mesh is an end-to-end, calibration-first stochastic risk-and-queue modelling framework and reproducible trace-driven simulation benchmark for dynamic wireless community mesh networks.

## Key Components

1. **Drift-Immune Local Asymmetric Risk Modelling (`AT-MeshNet-PLR` & `CAT-Mesh`)**:
   - Strictly 0-/1-hop causal local predictor combining Periodic-Linear-ReLU (PLR) numerical embeddings, dual-endpoint telemetry sequence encoders, and directional asymmetric interaction gating without multi-hop GNN neighborhood smoothing.
   - Validation-only logit-residual fusion of neural (`AT-MeshNet-PLR`) and asymmetric tree (`LightGBM`, `XGBoost`) branches that jointly outputs calibrated failure probabilities and zero-overhead cross-branch epistemic disagreement.
2. **Dual-Scale and Band-Stratified Online Adaptive Conformal Inference (ACI)**:
   - Heteroscedastic nonconformity normalizer coupling Bernoulli aleatoric variance with cross-branch epistemic variance under strictly causal delayed feedback.
   - Emits a single non-overlapping conservative risk upper bound per directed link, with per-band stratification for multi-frequency outdoor wireless traces.
3. **Exact Constrained Shortest Path Problem (CSPP) with Anti-Herding Queue Control**:
   - Exact solver combining Dijkstra fast-path, Lagrangian dual initialization, and Pulse/Yen branch-and-bound with exact loop-free route-switching hysteresis.
   - Two-timescale congestion control uniting exponentially smoothed interface queue occupancy, sequential convex water-filling utilization, and Congestion-Aware Soft-Risk Fallback.
4. **Two-Tier Real-Trace Validation & Paired-CRN SimPy Discrete-Event Simulation**:
   - **Tier A**: Full-window real-trace offline routing replay with Pareto frontier sweeps over risk budget and switching hysteresis.
   - **Tier B**: Paired Common-Random-Numbers (CRN) SimPy packet-level discrete-event simulation with trace-driven goodput/PER mapping, finite per-link FIFO drop-tail queues, intra-epoch link breaks, reconvergence blackouts, and six-state packet conservation accounting.
   - **External Multi-Band Validation**: Chronological seasonal-shift and link-held-out cross-band calibration benchmarks on outdoor multi-frequency signal attenuation traces.

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
└── scripts/
    ├── 01_data_audit.py                    # Pre-modeling topology, telemetry, and target audit
    ├── 02_build_wcn_features.py            # Strictly causal 0-/1-hop feature & sequence extraction
    ├── 03_train_and_calibrate.py           # Classical/neural baselines, ablations, and conformal calibration
    ├── 04_baseline_and_uq_benchmarks.py    # Modern neural/GNN/generative baselines and UQ benchmarks
    ├── 05_catmesh_model_and_aci.py         # AT-MeshNet-PLR, CAT-Mesh fusion, and Dual-Scale Online ACI
    ├── 06_offline_routing_replay.py        # Tier A full-window offline routing replay & Pareto sweeps
    ├── 07_simpy_packet_simulation.py       # Tier B paired-CRN SimPy discrete-event packet-queue simulation
    ├── 08_openmesh_multiband_validation.py # External multi-band chronological & link-held-out validation
    └── 09_generate_figures.py              # Reproducible figure generation from exported JSON summaries
```

## Public Datasets

All experiments use publicly archived, open-licence operational wireless mesh datasets (not redistributed in this repository):

1. **Production Wireless Community Network (WCN v1.2)**
   - Persistent identifier: `doi:10.7910/DVN/NKTFZM` (CC0 1.0)
   - Place the extracted raw files under:
     `data/raw/harvard_wcn_v1.2/` (including `dataset_meshmon_rt.pkl.bz2` and telemetry archive files).
2. **OpenMesh Multi-Band Wireless Link Attenuation Dataset**
   - Persistent identifier: `doi:10.5281/zenodo.15287692` (CC BY 4.0)
   - Place `ds_openmesh.nc` under:
     `data/raw/openmesh/` (or the dataset path configured under `CATMESH_ROOT`).

## Environment Setup

Python 3.10+ with PyTorch (CUDA recommended for neural training) is required:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `CATMESH_ROOT` to the directory containing `data/` and `outputs/` (defaults to the repository root):

```bash
export CATMESH_ROOT="$(pwd)"
```

## Reproducing the Pipeline

Run the scripts in sequential order from the repository root:

```bash
# 1. Audit raw datasets and verify topology/telemetry integrity
python scripts/01_data_audit.py

# 2. Extract strictly causal 0-/1-hop edge and dual-endpoint telemetry tensors
python scripts/02_build_wcn_features.py

# 3. Train classical/neural baselines, run feature ablations, and static/online calibration
python scripts/03_train_and_calibrate.py

# 4. Run modern neural/GNN/generative predictor and UQ benchmarks
python scripts/04_baseline_and_uq_benchmarks.py

# 5. Train AT-MeshNet-PLR, fit CAT-Mesh fusion, and run Dual-Scale Online ACI
python scripts/05_catmesh_model_and_aci.py

# 6. Tier A: Full-window real-trace offline routing replay and Pareto sweeps
python scripts/06_offline_routing_replay.py

# 7. Tier B: 360-run paired-CRN SimPy discrete-event packet-queue simulation
python scripts/07_simpy_packet_simulation.py

# 8. External multi-band chronological and 20% link-held-out OpenMesh validation
python scripts/08_openmesh_multiband_validation.py

# 9. Generate PNG figures from exported summary JSON files
python scripts/09_generate_figures.py
```

Outputs are written under `$CATMESH_ROOT/outputs/` (`prediction_calibration/`, `offline_replay/`, `sim_simpy/`, `summary_for_local/`, and `figures/`).

## License

This codebase is released under the MIT License. See [LICENSE](LICENSE) for details.
