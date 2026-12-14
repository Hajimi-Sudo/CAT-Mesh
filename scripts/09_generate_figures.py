#!/usr/bin/env python3
"""
Publication-grade figure generation from frozen experimental summary JSON files.
Reads experimental summary JSON files from RES_DIR.
Outputs 300-dpi PNG figures into FIG_DIR.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.environ.get("CATMESH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RES_DIR = os.environ.get("CATMESH_SUMMARY_DIR", os.path.join(ROOT, "outputs", "summary_for_local"))
FIG_DIR = os.environ.get("CATMESH_FIG_DIR", os.path.join(ROOT, "outputs", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# Publication typography & styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
})

# Colorblind-safe Okabe-Ito inspired publication palette
C_NAVY   = "#1B365D"
C_BLUE   = "#0072B2"
C_SKY    = "#56B4E9"
C_TEAL   = "#009E73"
C_ORANGE = "#E69F00"
C_VERM   = "#D55E00"
C_PURPLE = "#882255"
C_GRAY   = "#7A8288"
C_LGRAY  = "#B8C0C8"


def load_json(name):
    with open(os.path.join(RES_DIR, name), "r") as f:
        return json.load(f)


def save_fig(fig, stem):
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf & .png")


# ==============================================================================
# FIGURE 1: Rich Graphical End-to-End CAT-Mesh Architecture Diagram
# ==============================================================================
def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.8, 5.55))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    def panel_bg(x, y, w, h, title, header_c, border_c, fill_c):
        sh = FancyBboxPatch((x + 0.04, y - 0.04), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.12",
                            facecolor="#DCE3EC", edgecolor="none", alpha=0.55, zorder=1)
        ax.add_patch(sh)
        bg = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.12",
                            facecolor=fill_c, edgecolor=border_c, linewidth=1.15, zorder=2)
        ax.add_patch(bg)
        hd = FancyBboxPatch((x, y + h - 0.42), w, 0.42,
                            boxstyle="round,pad=0.02,rounding_size=0.10",
                            facecolor=header_c, edgecolor=border_c, linewidth=1.0, zorder=3)
        ax.add_patch(hd)
        ax.text(x + w / 2, y + h - 0.21, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="white", zorder=4)

    def subcard(x, y, w, h, title, ec, fc="white", title_c=C_NAVY, lw=0.95):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.10, title, ha="center", va="top",
                fontsize=6.85, fontweight="bold", color=title_c, zorder=5)

    def arrow(x1, y1, x2, y2, color=C_NAVY, lw=1.35, rad=0.0, ls="-", z=8, style="-|>"):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            connectionstyle=f"arc3,rad={rad}",
                            arrowstyle=f"{style},head_length=4.8,head_width=2.8",
                            color=color, linewidth=lw, linestyle=ls, zorder=z)
        ax.add_patch(a)

    def draw_mini_tree(cx, cy, scale=1.0, col=C_TEAL):
        dx1, dy1 = 0.21 * scale, 0.20 * scale
        dx2, dy2 = 0.105 * scale, 0.19 * scale
        pts_l1 = [(cx - dx1, cy - dy1), (cx + dx1, cy - dy1)]
        for px, py in pts_l1:
            ax.plot([cx, px], [cy, py], color="#556677", lw=0.85, zorder=5)
            for sgn in (-1, 1):
                lx, ly = px + sgn * dx2, py - dy2
                ax.plot([px, lx], [py, ly], color="#778899", lw=0.75, zorder=5)
                ax.scatter([lx], [ly], s=14 * scale, c=col, edgecolor="#222", lw=0.4, zorder=6)
        ax.scatter([cx], [cy], s=22 * scale, c=C_NAVY, edgecolor="white", lw=0.5, zorder=7)
        ax.scatter([p[0] for p in pts_l1], [p[1] for p in pts_l1], s=17 * scale,
                   c="#E2F4EC", edgecolor=col, lw=0.7, zorder=6)

    def draw_queue_slots(x, y, w=0.40, h=0.14, n=4, filled=3, fill_col=C_VERM):
        sw = w / n
        for k in range(n):
            fc = fill_col if k < filled else "#F4F6F8"
            r = patches.Rectangle((x + k * sw, y), sw, h, facecolor=fc,
                                  edgecolor="#333333", linewidth=0.65, zorder=6)
            ax.add_patch(r)

    # Top Title Banner
    ax.text(6.90, 5.38, "CAT-Mesh: Calibration-First Link-Failure Prediction and Risk-Aware Wireless Mesh Routing",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_NAVY)

    # Four Main Stage Panels
    panel_bg(0.14, 0.16, 3.04, 4.98, r"(1) Strictly Causal Inputs ($\leq t$)", C_BLUE, C_BLUE, "#F3F8FD")
    panel_bg(3.48, 0.16, 3.54, 4.98, "(2) CAT-Mesh Hybrid Predictor (0-/1-Hop)", "#007A5A", C_TEAL, "#F1FAF6")
    panel_bg(7.32, 0.16, 3.06, 4.98, "(3) Drift-Robust Online ACI", "#B87300", C_ORANGE, "#FFFBF2")
    panel_bg(10.68, 0.16, 2.98, 4.98, "(4) Exact CSPP & Queue Fallback", "#B84700", C_VERM, "#FEF6F3")

    # ==========================================================================
    # STAGE 1: OPERATIONAL MESH GRAPH + TELEMETRY SPARKLINES + 3-BAND RSL
    # ==========================================================================
    subcard(0.28, 2.26, 2.76, 2.38, "Production WCN (Guifi.net / qMp)", C_BLUE, "white", C_NAVY)

    # Graphic 1A-left: Mini Directed Mesh Topology Graph
    nodes = {
        "u":  (0.56, 3.52, C_BLUE, "u"),
        "v":  (1.38, 3.78, C_BLUE, "v"),
        "r1": (0.85, 2.94, C_SKY,  ""),
        "r2": (1.40, 3.10, C_SKY,  ""),
        "gw": (0.96, 4.10, C_VERM, "GW"),
    }
    for a, b in [("u", "r1"), ("r1", "r2"), ("r2", "v"), ("r1", "v"), ("u", "gw")]:
        x1, y1, _, _ = nodes[a]
        x2, y2, _, _ = nodes[b]
        ax.plot([x1, x2], [y1, y2], color="#9BB6D3", lw=0.95, zorder=4)
    # Outage link gw -> v (red dashed + X shifted cleanly between GW ring and v)
    ax.plot([0.96, 1.38], [4.10, 3.78], color=C_VERM, ls="--", lw=1.1, zorder=5)
    ax.text(1.22, 3.96, "×", color=C_VERM, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=7)
    # Asymmetric directed pair (u,v) solid & (v,u) dashed
    arrow(0.64, 3.59, 1.28, 3.78, C_BLUE, lw=1.25, rad=0.14, z=6)
    arrow(1.28, 3.71, 0.66, 3.51, C_TEAL, lw=1.05, rad=0.14, ls="--", z=6)
    for k, (nx, ny, nc, lbl) in nodes.items():
        sz = 130 if k in ("u", "v", "gw") else 58
        ax.scatter([nx], [ny], s=sz, c=nc, edgecolor="white", lw=0.85, zorder=7)
        if lbl:
            fs = 6.1 if k != "gw" else 5.0
            ax.text(nx, ny, lbl, color="white", fontsize=fs, fontweight="bold", ha="center", va="center", zorder=8)
    ax.add_patch(patches.Circle((0.96, 4.10), 0.135, fill=False, edgecolor=C_VERM, ls=":", lw=0.85, zorder=6))
    ax.text(0.98, 2.78, "Asym. (u,v)/(v,u)\n& BMX6 Graph", ha="center", va="top", fontsize=5.9, color="#334455", linespacing=1.15, zorder=6)

    # Graphic 1A-right: Mini Dual-Endpoint Telemetry Sparklines (clear top headroom for labels)
    sx = np.linspace(1.79, 2.90, 28)
    sp_u = 3.75 + 0.08 * np.sin(np.linspace(0, 4.5, 28)) + np.exp(-((sx - 2.68) / 0.13) ** 2) * 0.16
    sp_v = 3.04 + 0.07 * np.cos(np.linspace(0, 5.2, 28)) + np.exp(-((sx - 2.58) / 0.15) ** 2) * 0.13
    for y0, y_sig, col, tag in [(3.60, sp_u, C_VERM, "Node u: CPU/IRQ"), (2.90, sp_v, C_BLUE, "Node v: TX/Err")]:
        ax.add_patch(patches.Rectangle((1.76, y0), 1.17, 0.58, facecolor="#FAFBFD", edgecolor="#CBD5E1", lw=0.7, zorder=4))
        ax.add_patch(patches.Rectangle((2.50, y0 + 0.01), 0.36, 0.56, facecolor="#FDE2DF", edgecolor="none", alpha=0.55, zorder=4))
        ax.plot(sx, y_sig, color=col, lw=1.15, zorder=6)
        ax.text(1.80, y0 + 0.54, tag, fontsize=5.55, fontweight="bold", color="#333333", va="top", zorder=7)
    ax.text(2.35, 2.78, "L=12 Causal\nTelemetry History", ha="center", va="top", fontsize=5.9, color="#334455", linespacing=1.15, zorder=6)
    ax.text(1.66, 2.32, "63 nodes · 7,931 snaps (5 min) · 2 real outages", ha="center", va="bottom",
            fontsize=5.8, style="italic", color="#445566", zorder=6)

    # Card 1B: External Multi-Band OpenMesh
    subcard(0.28, 0.30, 2.76, 1.80, "Multi-Band Traces (NYC OpenMesh)", C_SKY, "white", C_NAVY)
    rx = np.linspace(0.45, 2.86, 48)
    r_sub10 = 1.56 + 0.03 * np.sin(rx * 5.0)
    r_mid   = 1.28 + 0.04 * np.sin(rx * 4.2 + 1.0) - 0.09 * np.exp(-((rx - 1.98) / 0.24) ** 2)
    r_mmw   = 0.99 + 0.03 * np.cos(rx * 6.0) - 0.26 * np.exp(-((rx - 1.98) / 0.20) ** 2)
    ax.add_patch(patches.Rectangle((0.42, 0.64), 2.48, 1.16, facecolor="#FAFBFD", edgecolor="#CBD5E1", lw=0.7, zorder=4))
    # Subtle rain-storm zone around fade peak
    ax.add_patch(patches.Rectangle((1.72, 0.65), 0.52, 1.14, facecolor="#E6F2FA", edgecolor="none", alpha=0.65, zorder=4))
    ax.text(1.98, 1.76, "Rain Storm", fontsize=5.2, color=C_BLUE, fontweight="bold", ha="center", va="top", zorder=7)
    ax.plot(rx, r_sub10, color=C_BLUE, lw=1.2, zorder=6)
    ax.plot(rx, r_mid,   color=C_TEAL, lw=1.2, zorder=6)
    ax.plot(rx, r_mmw,   color=C_VERM, lw=1.35, zorder=6)
    ax.plot([0.44, 2.88], [0.83, 0.83], color="#666666", ls=":", lw=0.8, zorder=5)
    ax.text(0.47, 1.65, "<10 GHz", fontsize=5.45, color=C_BLUE, fontweight="bold", zorder=7)
    ax.text(0.47, 1.37, "10–40 GHz", fontsize=5.45, color=C_TEAL, fontweight="bold", zorder=7)
    ax.text(0.47, 1.08, ">40 GHz (mmWave)", fontsize=5.45, color=C_VERM, fontweight="bold", zorder=7)
    ax.text(2.85, 0.85, "-5 dB fade", fontsize=5.2, color="#555555", ha="right", va="bottom", zorder=7)
    ax.text(1.66, 0.37, "103 sublinks · 1-min RSL · 3× seasonal shift", ha="center", va="bottom",
            fontsize=5.8, style="italic", color="#445566", zorder=6)

    # ==========================================================================
    # STAGE 2: AT-MeshNet-PLR (3 VISUAL STREAMS) + ASYM-GBDT TREES + FUSION
    # ==========================================================================
    subcard(3.62, 2.48, 3.26, 2.16, "Neural: AT-MeshNet-PLR (0-/1-Hop Local)", C_TEAL, "white", "#005E44")

    stream_specs = [
        (3.72, 3.34, 0.96, 0.94, "Stream s1\nBidir. Edge", "#EBF7F2", C_TEAL),
        (4.77, 3.34, 0.96, 0.94, "Stream s2\nDual (u,v)",  "#EBF7F2", C_TEAL),
        (5.82, 3.34, 0.96, 0.94, "Stream s3\nPLR (K=6)",   "#EBF7F2", C_TEAL),
    ]
    for sx0, sy0, sw0, sh0, stitle, sfc, sec in stream_specs:
        ax.add_patch(FancyBboxPatch((sx0, sy0), sw0, sh0, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor=sfc, edgecolor=sec, lw=0.8, zorder=4))
        ax.text(sx0 + sw0 / 2, sy0 + sh0 - 0.05, stitle, ha="center", va="top",
                fontsize=5.9, fontweight="bold", color="#00553D", linespacing=1.12, zorder=6)

    # Graphic inside Stream s1: dilated 1D-conv bars + GRU
    for bi, bh in enumerate([0.15, 0.23, 0.19, 0.27]):
        ax.add_patch(patches.Rectangle((3.82 + bi * 0.11, 3.60), 0.07, bh, facecolor=C_TEAL, alpha=0.78, zorder=5))
    ax.add_patch(FancyBboxPatch((4.28, 3.60), 0.34, 0.25, boxstyle="round,pad=0.01,rounding_size=0.04",
                                facecolor=C_NAVY, edgecolor="none", zorder=5))
    ax.text(4.45, 3.725, "GRU", color="white", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(4.20, 3.41, "1D-Conv (d=1,3)", fontsize=5.2, color="#334455", ha="center", zorder=6)

    # Graphic inside Stream s2: u & v nodes -> asym contrast
    ax.scatter([4.97, 5.53], [3.75, 3.75], s=42, c=[C_BLUE, C_VERM], edgecolor="white", lw=0.6, zorder=6)
    ax.text(4.97, 3.75, "u", color="white", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(5.53, 3.75, "v", color="white", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=7)
    ax.plot([5.04, 5.46], [3.75, 3.75], color="#445566", lw=0.9, zorder=5)
    ax.text(5.25, 3.45, r"$h_u\!-\!h_v,\;h_u\!\odot\!h_v$", fontsize=5.6, color="#004D36", ha="center", zorder=6)

    # Graphic inside Stream s3: Sinusoidal PLR waves
    px = np.linspace(5.90, 6.70, 44)
    ax.plot(px, 3.72 + 0.11 * np.sin(2 * np.pi * (px - 5.90) / 0.40), color=C_BLUE, lw=1.05, zorder=6)
    ax.plot(px, 3.72 + 0.11 * np.cos(2 * np.pi * (px - 5.90) / 0.27), color=C_VERM, lw=0.95, ls="--", zorder=6)
    ax.text(6.30, 3.41, r"$\sin/\cos \rightarrow \mathrm{GELU}$", fontsize=5.3, color="#334455", ha="center", zorder=6)

    # Cross-stream Softmax Gate pill below the 3 streams
    ax.add_patch(FancyBboxPatch((3.90, 2.60), 2.70, 0.42, boxstyle="round,pad=0.02,rounding_size=0.07",
                                facecolor="#D6F0E6", edgecolor="#006B4E", lw=0.95, zorder=5))
    ax.text(5.25, 2.81, r"Cross-Stream Softmax Gate  $\sum g_m \mathbf{s}_m \rightarrow z_{\mathrm{NN}}$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#004D36", zorder=6)
    for sx_c in (4.20, 5.25, 6.30):
        arrow(sx_c, 3.32, sx_c, 3.04, C_TEAL, lw=1.0, z=6)

    # Card 2B: Asymmetric GBDT Branch with Mini Decision Trees
    subcard(3.62, 1.30, 3.26, 0.98, "Tabular: Asym-GBDT (90 Directed Feats)", C_TEAL, "white", "#005E44")
    draw_mini_tree(4.10, 1.94, scale=0.92, col=C_TEAL)
    draw_mini_tree(4.78, 1.94, scale=0.92, col=C_BLUE)
    ax.text(4.10, 1.37, "3-seed LGB", fontsize=5.5, ha="center", color="#005E44", fontweight="bold", zorder=6)
    ax.text(4.78, 1.37, "2-seed XGB", fontsize=5.5, ha="center", color=C_BLUE, fontweight="bold", zorder=6)
    ax.text(5.96, 1.70, "Sharp telemetry splits\n& asymmetric ratios\n" + r"$\rightarrow\; z_{\mathrm{LGB}},\, z_{\mathrm{XGB}}$",
            ha="center", va="center", fontsize=6.15, color="#223344", linespacing=1.24, zorder=6)

    # Card 2C: Val-Only Logit Residual Fusion
    subcard(3.62, 0.30, 3.26, 0.80, "Val-Only Logit Residual Fusion", "#005E44", "#E1F5EC", "#004733", lw=1.15)
    ax.text(5.25, 0.59, r"$\hat{p}_{\mathrm{cal}}=\sigma(w_1 z_{\mathrm{NN}}+w_2 z_{\mathrm{LGB}}+w_3 z_{\mathrm{XGB}}+b)$" +
            "\n" + r"Free epistemic signal: $\mathrm{Var}_{\mathrm{branch}}$",
            ha="center", va="center", fontsize=6.4, color="#112233", linespacing=1.25, zorder=6)

    # Clean vertical arrows with breathing room
    arrow(5.25, 2.46, 5.25, 2.30, C_TEAL, lw=1.15)
    arrow(5.25, 1.28, 5.25, 1.12, "#005E44", lw=1.2)

    # ==========================================================================
    # STAGE 3: ADAPTIVE CONFORMAL RIBBON PLOT + 3-BAND DELAYED FEEDBACK
    # ==========================================================================
    subcard(7.46, 2.06, 2.78, 2.58, "Dual-Scale Heteroscedastic Bounds", C_ORANGE, "white", "#8A5400")

    ax.add_patch(patches.Rectangle((7.60, 2.98), 2.50, 1.34, facecolor="#FFFDF9", edgecolor="#E2CFA8", lw=0.75, zorder=4))
    tx = np.linspace(7.64, 10.06, 60)
    ax.add_patch(patches.Rectangle((8.38, 2.99), 0.90, 1.32, facecolor="#FDE2DF", edgecolor="none", alpha=0.65, zorder=4))
    ax.text(8.83, 4.27, "Outage / Storm", fontsize=5.55, color="#A82818", fontweight="bold", ha="center", va="top", zorder=7)
    p_hat = 3.22 + 0.07 * np.sin(tx * 4.0) + 0.22 * np.exp(-((tx - 8.75) / 0.42) ** 2)
    margin = 0.16 + 0.34 * np.exp(-((tx - 8.85) / 0.48) ** 2)
    p_bar = np.minimum(p_hat + margin, 4.18)
    ax.fill_between(tx, p_hat, p_bar, color=C_ORANGE, alpha=0.32, zorder=5)
    ax.plot(tx, p_hat, color=C_BLUE, lw=1.2, zorder=6)
    ax.plot(tx, p_bar, color=C_VERM, lw=1.45, zorder=7)
    ax.text(7.68, 3.04, r"$\hat{p}_{\mathrm{cal}}$", fontsize=6.1, color=C_BLUE, fontweight="bold",
            bbox=dict(facecolor="#FFFDF9", edgecolor="none", alpha=0.85, pad=0.4), zorder=8)
    ax.text(9.72, 3.74, r"$\bar{p}_t(e)$", fontsize=6.3, color=C_VERM, fontweight="bold", ha="center", zorder=8)
    ax.annotate(r"Adaptive $u_t$", xy=(8.92, 3.76), xytext=(9.36, 4.04),
                fontsize=5.45, color="#8A5400", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8A5400", lw=0.75), zorder=8)

    ax.text(8.85, 2.70, r"$\sigma_{\mathrm{dual}}=\sqrt{\hat{p}(1\!-\!\hat{p})+\kappa\,\mathrm{Var}_{\mathrm{branch}}}+\delta$",
            ha="center", va="center", fontsize=6.35, color="#222222", zorder=6)
    ax.add_patch(FancyBboxPatch((7.58, 2.16), 2.54, 0.34, boxstyle="round,pad=0.01,rounding_size=0.06",
                                facecolor="#FFF3D6", edgecolor=C_ORANGE, lw=0.8, zorder=5))
    ax.text(8.85, 2.33, r"$\bar{p}_t(e)=\mathrm{clip}(\hat{p}_{\mathrm{cal}}+q_t^{(g)}\sigma_{\mathrm{dual}},\,0,\,1)$",
            ha="center", va="center", fontsize=6.25, fontweight="bold", color="#7A4900", zorder=6)

    # Card 3B: Delayed Causal Feedback & Band Stratification
    subcard(7.46, 0.30, 2.78, 1.42, r"Delayed Causal Feedback ($t - H$)", C_ORANGE, "#FFF7E8", "#8A5400")
    band_pills = [
        (7.58, "<10 GHz",   C_BLUE),
        (8.46, "10–40 GHz", C_TEAL),
        (9.34, ">40 GHz",   C_VERM),
    ]
    for bx, blbl, bcol in band_pills:
        ax.add_patch(FancyBboxPatch((bx, 1.12), 0.78, 0.27, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    facecolor=bcol, edgecolor="none", alpha=0.92, zorder=5))
        ax.text(bx + 0.39, 1.255, blbl, color="white", fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(8.85, 0.94, "Independent per-band trackers (OpenMesh)", ha="center", va="center",
            fontsize=5.7, color="#664411", zorder=6)
    ax.text(8.85, 0.58, r"$\alpha_{t+1}^{(g)}=\mathrm{clip}(\alpha_t^{(g)}+\eta(\alpha^\star-\mathrm{err}_t^{(g)}))$" +
            "\n" + r"Long-run drift bound: $O(1/T)$",
            ha="center", va="center", fontsize=6.2, color="#222222", linespacing=1.24, zorder=6)

    # Clean bidirectional loop arrows between 3A and 3B
    arrow(8.42, 2.04, 8.42, 1.74, C_ORANGE, lw=1.25)
    arrow(9.28, 1.74, 9.28, 2.04, C_ORANGE, lw=1.25, ls="--")
    ax.text(8.30, 1.89, r"$y(t\!-\!H)$", fontsize=5.55, color="#8A5400", ha="right", va="center")
    ax.text(9.39, 1.89, r"$q_{t+1}^{(g)}$", fontsize=5.75, color="#8A5400", ha="left", va="center")

    # ==========================================================================
    # STAGE 4: DIRECTED S->D ROUTING GRAPH + QUEUE BUFFER SLOTS + WATER-FILLING
    # ==========================================================================
    subcard(10.82, 1.98, 2.70, 2.66, "Exact CSPP + Switching Hysteresis", C_VERM, "white", "#943600")

    ax.add_patch(patches.Rectangle((10.94, 2.98), 2.46, 1.36, facecolor="#FFFDFB", edgecolor="#ECC9BA", lw=0.75, zorder=4))
    rnodes = {
        "s":  (11.16, 3.68, C_NAVY, "s"),
        "r1": (12.17, 4.12, C_LGRAY, "r1"),
        "r2": (12.17, 3.68, C_ORANGE, "r2"),
        "r3": (12.17, 3.26, C_TEAL, "r3"),
        "d":  (13.18, 3.68, C_NAVY, "d"),
    }
    # Top path: pruned high-risk
    ax.plot([11.24, 12.09], [3.73, 4.10], color=C_VERM, ls="--", lw=1.1, alpha=0.82, zorder=5)
    ax.plot([12.25, 13.10], [4.10, 3.73], color=C_VERM, ls="--", lw=1.1, alpha=0.82, zorder=5)
    ax.text(11.65, 4.02, "×", color=C_VERM, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(12.76, 4.15, r"Pruned ($R>\varepsilon$)", color=C_VERM, fontsize=5.35, fontweight="bold", ha="center", zorder=7)

    # Middle path: congested (amber line + 4-slot FIFO buffer icon)
    ax.plot([11.24, 12.09], [3.68, 3.68], color=C_ORANGE, lw=1.15, zorder=5)
    ax.plot([12.25, 13.10], [3.68, 3.68], color=C_ORANGE, lw=1.15, zorder=5)
    draw_queue_slots(12.46, 3.615, w=0.40, h=0.13, n=4, filled=3, fill_col=C_ORANGE)

    # Bottom path: optimal P* (bold teal glowing path)
    arrow(11.24, 3.62, 12.08, 3.29, C_TEAL, lw=2.0, z=6)
    arrow(12.26, 3.29, 13.10, 3.62, C_TEAL, lw=2.0, z=6)
    ax.text(12.17, 3.04, r"Optimal $P^\star$ (safe & low-queue)", color="#006B4E",
            fontsize=5.55, fontweight="bold", ha="center", zorder=7)

    for k, (rx0, ry0, rcol, rlbl) in rnodes.items():
        sz = 122 if k in ("s", "d") else 92
        ax.scatter([rx0], [ry0], s=sz, c=rcol, edgecolor="white", lw=0.8, zorder=7)
        ax.text(rx0, ry0, rlbl, color="white" if k != "r1" else "#333333",
                fontsize=5.7, fontweight="bold", ha="center", va="center", zorder=8)

    # Equations below routing graph
    ax.text(12.17, 2.70, r"$\min\; C(P,t)+\lambda\,\mathbf{1}(P\neq P_{\mathrm{prev}})$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#222222", zorder=6)
    ax.text(12.17, 2.44, r"$\mathrm{s.t.}\;\; R(P,t)\leq \varepsilon$  (Union / CorrRisk)",
            ha="center", va="center", fontsize=6.1, color="#333333", zorder=6)
    ax.add_patch(FancyBboxPatch((10.94, 2.06), 2.46, 0.26, boxstyle="round,pad=0.01,rounding_size=0.05",
                                facecolor="#FCEAE5", edgecolor=C_VERM, lw=0.75, zorder=5))
    ax.text(12.17, 2.19, "Lagrangian + Pulse/Yen · 0.038 ms/dec.",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color="#943600", zorder=6)

    # Card 4B: Congestion-Aware Soft-Risk Fallback
    subcard(10.82, 0.30, 2.70, 1.46, "Congestion-Aware Soft-Risk Fallback", C_VERM, "#FDF1EC", "#943600")
    # Mini Queue Water-Filling Graphic (label cleanly above bidirectional arrow)
    ax.text(11.38, 1.34, "Relay A", fontsize=5.45, color="#444444", ha="center", fontweight="bold", zorder=6)
    draw_queue_slots(11.10, 1.07, w=0.56, h=0.14, n=4, filled=2, fill_col=C_TEAL)
    ax.text(12.96, 1.34, "Relay B", fontsize=5.45, color="#444444", ha="center", fontweight="bold", zorder=6)
    draw_queue_slots(12.68, 1.07, w=0.56, h=0.14, n=4, filled=2, fill_col=C_TEAL)
    ax.text(12.17, 1.29, "EMA water-fill", fontsize=5.35, color="#006B4E", fontweight="bold", ha="center", va="center", zorder=6)
    arrow(11.72, 1.14, 12.62, 1.14, C_TEAL, lw=1.0, ls="--", z=6, style="<|-|>")

    ax.text(12.17, 0.78, r"$c_{\mathrm{cong}}=8\tilde{\rho}^2$ · Fallback: $\arg\min(C_{\mathrm{cong}}\!+\!4R)$",
            ha="center", va="center", fontsize=6.0, color="#222222", zorder=6)
    ax.text(12.17, 0.46, "Anti-herding · Tier A Replay + Tier B SimPy",
            ha="center", va="center", fontsize=5.8, style="italic", color="#6E2800", zorder=6)

    arrow(12.17, 1.96, 12.17, 1.78, C_VERM, lw=1.2)

    # ==========================================================================
    # INTER-STAGE CONNECTING ARROWS (CLEAN GUTTERS, ZERO OVERLAP)
    # ==========================================================================
    arrow(3.18, 3.50, 3.48, 3.50, C_BLUE, lw=1.8)
    arrow(3.18, 1.48, 3.48, 1.68, C_SKY, lw=1.5, ls="--")
    # Stage 2 (Val-Only Fusion bottom) -> Stage 3 (Online ACI) through clean gutter x=7.17
    ax.plot([7.02, 7.17, 7.17], [0.70, 0.70, 3.30], color="#006B4E", lw=1.7, zorder=8)
    arrow(7.16, 3.30, 7.32, 3.30, "#006B4E", lw=1.7)
    # Stage 3 -> Stage 4 (calibrated risk upper bound p_bar)
    arrow(10.38, 3.30, 10.68, 3.30, C_VERM, lw=1.8)

    save_fig(fig, "fig1_framework_architecture")


# ==============================================================================
# FIGURE 2: 18-Model Leaderboard, PR Curves & Feature Ablation
# ==============================================================================
def make_fig2_prediction_benchmark(s31, s31c, s31d, curves):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # --- Panel (a): 18-Model Test PR-AUC Leaderboard ---
    ax = axes[0]
    rows = []
    # Collect from s31, s31c, s31d
    name_map = {
        "Persistence_BaseRate": ("Persistence Base Rate", "Heuristic"),
        "BMX6_Inverse_Metric": ("BMX6 Inverse Metric", "Heuristic"),
        "Rolling_Instability": ("Rolling Instability", "Heuristic"),
        "LogisticRegression": ("Logistic Regression", "Classical ML"),
        "RandomForest": ("Random Forest", "Classical ML"),
        "LightGBM": ("LightGBM (76-feat)", "Classical ML"),
        "XGBoost": ("XGBoost (76-feat)", "Classical ML"),
        "GRU": ("GRU", "Std Neural"),
        "TCN": ("TCN", "Std Neural"),
        "Ensemble_LGBM_GRU": ("LGBM + GRU Blend", "Std Neural"),
    }
    for k, (lbl, grp) in name_map.items():
        rows.append((lbl, s31["h1_model_benchmark"][k]["test_overall"]["pr_auc"], grp))

    sota_map = {
        "ST_GNN_GraphSAGE_GRU": ("ST-GNN (GraphSAGE-GRU)", "Modern Neural / GNN"),
        "Adapted_DualStream_GAT": ("DualStream-GAT", "Modern Neural / GNN"),
        "Adapted_RNN_GAN": ("RNN-GAN", "Modern Neural / GNN"),
        "Temporal_Transformer": ("Temporal Transformer", "Modern Neural / GNN"),
        "Deep_Ensemble_5": ("Deep Ensemble (5x)", "Modern Neural / GNN"),
    }
    for k, (lbl, grp) in sota_map.items():
        rows.append((lbl, s31c["models"][k]["test_uncal_overall"]["pr_auc"], grp))

    prop_map = {
        "AT_MeshNet_PLR_single": ("AT-MeshNet-PLR (Ours, NN)", "Proposed"),
        "Asym_XGBoost_2seed": ("Asym-XGBoost (2-seed)", "Proposed Branch"),
        "Asym_LightGBM_3seed": ("Asym-LightGBM (3-seed)", "Proposed Branch"),
        "CAT_Mesh_Proposed": ("CAT-Mesh (Proposed)", "Proposed"),
    }
    for k, (lbl, grp) in prop_map.items():
        rows.append((lbl, s31d["models"][k]["test_overall"]["pr_auc"], grp))

    # Keep top 16 (drop Persistence 0.021 and BMX6 Inverse 0.108? No, keep all 18 or top 16 — let's show all 18 except Asym_XGB? Wait: 10 + 5 + 4 = 19, let's show 18 distinct excluding Persistence=0.0210 or include all 18 cleanly!)
    # Actually 18 models = all except Asym_XGBoost_2seed or all 19; let's sort ascending and show all 18 (combining/showing all 18 cleanly, excluding Persistence note in caption or showing all 18). Let's drop Asym_XGBoost_2seed from bar chart (mentioned in table) so it's exactly 18 clean bars!
    rows = [r for r in rows if r[0] != "Asym-XGBoost (2-seed)"]
    rows.sort(key=lambda x: x[1])

    grp_colors = {
        "Heuristic": C_LGRAY,
        "Classical ML": C_SKY,
        "Std Neural": "#8FAADC",
        "Modern Neural / GNN": C_ORANGE,
        "Proposed Branch": C_TEAL,
        "Proposed": C_VERM,
    }
    y_pos = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [grp_colors[r[2]] for r in rows]
    bars = ax.barh(y_pos, vals, color=cols, edgecolor="#333333", linewidth=0.45, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    for i, (lbl, val, grp) in enumerate(rows):
        fw = "bold" if grp == "Proposed" else "normal"
        ax.text(val + 0.008, i, f"{val:.4f}", va="center", ha="left", fontsize=6.7, fontweight=fw,
                color=C_VERM if grp == "Proposed" else "#222222")
    ax.set_xlim(0, 0.74)
    ax.set_ylim(-0.7, 17.7)
    ax.set_xlabel("Test PR-AUC (H=1, Pos. Rate = 2.10%)")
    ax.set_title("(a) 18-Model Benchmark Leaderboard")
    handles = [
        patches.Patch(facecolor=C_VERM, edgecolor="#333", label="Proposed"),
        patches.Patch(facecolor=C_ORANGE, edgecolor="#333", label="Modern Neural/GNN"),
        patches.Patch(facecolor=C_SKY, edgecolor="#333", label="Classical ML"),
        patches.Patch(facecolor="#8FAADC", edgecolor="#333", label="Std Neural"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=2, frameon=True, framealpha=0.94,
              fontsize=5.9, columnspacing=0.6, handlelength=1.1, borderpad=0.3)

    # --- Panel (b): Precision-Recall Curves ---
    ax = axes[1]
    pr_specs = [
        ("CAT_Mesh_Proposed", "CAT-Mesh (Ours)", C_VERM, "-", 2.0),
        ("LightGBM", "LightGBM (Isotonic)", C_BLUE, "--", 1.4),
        ("AT_MeshNet_PLR_single", "AT-MeshNet-PLR (NN)", C_TEAL, "-", 1.6),
        ("Deep_Ensemble_5", "Deep Ensemble (5x)", C_PURPLE, "-.", 1.3),
        ("Adapted_RNN_GAN", "RNN-GAN", C_ORANGE, "--", 1.3),
        ("Adapted_DualStream_GAT", "DualStream-GAT", "#B8860B", ":", 1.4),
        ("ST_GNN_GraphSAGE_GRU", "ST-GNN (GraphSAGE)", C_GRAY, "-.", 1.3),
    ]
    for key, lbl, col, ls, lw in pr_specs:
        d = curves["pr_curves"][key]
        ax.plot(d["recall"], d["precision"], label=f"{lbl} ({d['ap']:.3f})", color=col, linestyle=ls, linewidth=lw)
    ax.axhline(0.0210, color="#666666", linestyle=":", linewidth=0.9, label="Base Rate (0.021)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(b) Precision-Recall Curves (WCN Test)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel (c): Feature-Group Ablation & Multi-Horizon ---
    ax = axes[2]
    ab = s31["feature_ablation_lgbm_H1"]
    full_ap = ab["full"]["pr_auc"]
    ab_items = [
        ("Full (76 feats)", ab["full"]["pr_auc"], C_BLUE),
        ("w/o Graph Context", ab["no_graph_context"]["pr_auc"], C_SKY),
        ("w/o BMX6 Metrics", ab["no_bmx6"]["pr_auc"], C_SKY),
        ("w/o Temporal Edge", ab["no_temporal_edge"]["pr_auc"], C_ORANGE),
        ("w/o Node Telemetry", ab["no_telemetry"]["pr_auc"], C_VERM),
        ("Temporal Edge Only", ab["temporal_edge_only"]["pr_auc"], C_GRAY),
    ]
    y_ab = np.arange(len(ab_items))[::-1]
    ax.barh(y_ab, [x[1] for x in ab_items], color=[x[2] for x in ab_items],
            edgecolor="#333333", linewidth=0.5, height=0.62)
    ax.axvline(full_ap, color=C_NAVY, linestyle="--", linewidth=0.9, zorder=1)
    ax.set_yticks(y_ab)
    ax.set_yticklabels([x[0] for x in ab_items], fontsize=7.2)
    for y_i, (_, val, _) in zip(y_ab, ab_items):
        delta = val - full_ap
        txt = f"{val:.4f}" if abs(delta) < 1e-6 else f"{val:.4f} ({delta:+.4f})"
        ax.text(val + 0.0025, y_i, txt, va="center", ha="left", fontsize=6.5,
                fontweight="bold" if delta < -0.03 else "normal",
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88), zorder=4)
    ax.set_xlim(0.50, 0.702)
    ax.set_xlabel("Test PR-AUC (LightGBM, H=1)")
    ax.set_title("(c) Feature-Group Ablation")

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig2_prediction_benchmark_and_ablation")


# ==============================================================================
# FIGURE 3: Reliability Diagram, Event-B Frontier & Dynamic ACI Trace
# ==============================================================================
def make_fig3_calibration_and_aci(s31, s31c, s31d, curves):
    fig = plt.figure(figsize=(11.2, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.36, wspace=0.26)

    # --- Panel (a): 10-Bin Reliability Diagram ---
    ax_rel = fig.add_subplot(gs[0, 0])
    ax_rel.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    rel_specs = [
        ("CAT_Mesh_Proposed", "CAT-Mesh (ECE=0.0011)", C_VERM, "o-", 1.9),
        ("AT_MeshNet_PLR_single", "AT-MeshNet-PLR (0.0015)", C_TEAL, "s-", 1.5),
        ("Adapted_RNN_GAN", "RNN-GAN (0.0012)", C_ORANGE, "^--", 1.3),
        ("Adapted_DualStream_GAT", "DualStream-GAT (0.0025)", C_PURPLE, "D:", 1.3),
        ("ST_GNN_GraphSAGE_GRU", "ST-GNN (0.0057)", C_GRAY, "v-.", 1.3),
    ]
    for key, lbl, col, fmt, lw in rel_specs:
        bins = curves["reliability_10bin"][key]["bins"]
        xs = [b["mean_pred"] for b in bins if b["count"] >= 20]
        ys = [b["emp_rate"] for b in bins if b["count"] >= 20]
        ax_rel.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=4.0, label=lbl)
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.set_xlabel("Mean Predicted Failure Probability")
    ax_rel.set_ylabel("Empirical Failure Frequency")
    ax_rel.set_title("(a) Reliability Diagram (WCN Test Overall)")
    ax_rel.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # --- Panel (b): Event B Coverage vs Mean Width Frontier (alpha=0.01) ---
    ax_fr = fig.add_subplot(gs[0, 1])
    uq31c = s31c["uq_comparison_alpha001"]
    aci31d = s31d["aci_comparison"]["alpha_0.01"]
    flat_eb = s31["calibration_and_aci"]["LightGBM"]["uncertainty_bounds"]["alpha_0.01"]["static_split_cp_flat"]["event_B_apr14"]

    pts = [
        ("RNN-GAN Q99 (Uncal.)", uq31c["RNN_GAN_MC_Q99_uncal"]["event_B_apr14"]["mean_u"],
         uq31c["RNN_GAN_MC_Q99_uncal"]["event_B_apr14"]["empirical_coverage"], C_ORANGE, "X", 70, (14, -14), True),
        ("MC-Dropout / DeepEns (Uncal.)", uq31c["DeepEnsemble_Gaussian99_uncal"]["event_B_apr14"]["mean_u"],
         uq31c["DeepEnsemble_Gaussian99_uncal"]["event_B_apr14"]["empirical_coverage"], C_PURPLE, "X", 70, (16, 12), True),
        ("CAT-Mesh Static CP", aci31d["CAT_Mesh_StaticCP_Het"]["event_B_apr14"]["mean_u"],
         aci31d["CAT_Mesh_StaticCP_Het"]["event_B_apr14"]["empirical_coverage"], C_BLUE, "s", 65, (-78, -24), True),
        ("CAT-Mesh Dual-Scale ACI (Ours)", aci31d["CAT_Mesh_DualScale_OnlineACI"]["event_B_apr14"]["mean_u"],
         aci31d["CAT_Mesh_DualScale_OnlineACI"]["event_B_apr14"]["empirical_coverage"], C_VERM, "*", 175, (-34, -40), True),
        ("AT-MeshNet + ACI", aci31d["AT_MeshNet_PLR_OnlineACI"]["event_B_apr14"]["mean_u"],
         aci31d["AT_MeshNet_PLR_OnlineACI"]["event_B_apr14"]["empirical_coverage"], C_TEAL, "o", 60, (-12, 16), True),
        ("RNN-GAN + ACI", uq31c["RNN_GAN_plus_OnlineACI"]["event_B_apr14"]["mean_u"],
         uq31c["RNN_GAN_plus_OnlineACI"]["event_B_apr14"]["empirical_coverage"], C_ORANGE, "o", 55, (-16, 18), True),
        ("DeepEns + ACI", uq31c["DeepEnsemble_plus_OnlineACI"]["event_B_apr14"]["mean_u"],
         uq31c["DeepEnsemble_plus_OnlineACI"]["event_B_apr14"]["empirical_coverage"], C_PURPLE, "o", 55, (6, -26), True),
        ("GAT/ST-GNN + ACI", uq31c["DualStream_GAT_plus_OnlineACI"]["event_B_apr14"]["mean_u"],
         uq31c["DualStream_GAT_plus_OnlineACI"]["event_B_apr14"]["empirical_coverage"], C_GRAY, "o", 55, (-44, 16), True),
    ]
    ax_fr.axhline(0.9900, color=C_NAVY, linestyle="--", linewidth=1.1, label="Target Coverage (0.990)")
    ax_fr.axhspan(0.9890, 0.9920, color=C_TEAL, alpha=0.08)
    for lbl, x, y, col, mk, sz, offs, use_arr in pts:
        ax_fr.scatter(x, y, c=col, marker=mk, s=sz, edgecolor="#222222", linewidth=0.6, zorder=5)
        ap = dict(arrowstyle="-", color="#777777", lw=0.6) if use_arr else None
        ax_fr.annotate(lbl, (x, y), xytext=offs, textcoords="offset points",
                       fontsize=6.2, fontweight="bold" if "Ours" in lbl else "normal",
                       color=C_VERM if "Ours" in lbl else "#222222", arrowprops=ap)
    ax_fr.text(0.358, 0.9710, f"Note: Flat Split-CP lies\nfar right at u={flat_eb['mean_u']:.3f}\n(cov={flat_eb['empirical_coverage']:.4f})",
               fontsize=6.1, color="#444444", ha="right", va="bottom",
               bbox=dict(boxstyle="round,pad=0.25", fc="#F5F5F5", ec=C_LGRAY))
    ax_fr.set_xlim(-0.015, 0.368)
    ax_fr.set_ylim(0.9680, 0.9980)
    ax_fr.set_xlabel("Event B Mean Uncertainty Margin u (Tighter is Better)")
    ax_fr.set_ylabel("Event B Empirical Coverage")
    ax_fr.set_title("(b) Event B Coverage–Tightness Frontier (alpha = 0.01)")
    ax_fr.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)

    # --- Panel (c): Real-Time Event B Dynamic Rolling Coverage & Adaptive Width ---
    eb = curves["event_b_trace_1h_rolling"]
    t_arr = np.array(eb["t"])
    hours = (t_arr - 7511) * 5.0 / 60.0  # hours relative to Event B outage onset (idx 7511)
    outage_end_h = (7631 - 7511) * 5.0 / 60.0  # +10.0 hours

    ax_c1 = fig.add_subplot(gs[1, 0])
    ax_c2 = fig.add_subplot(gs[1, 1])

    for ax_sub in (ax_c1, ax_c2):
        ax_sub.axvspan(0.0, outage_end_h, color="#FDE2DF", alpha=0.55, label="Gateway Outage (Event B)")

    m_eb = eb["methods"]
    ax_c1.axhline(0.9900, color=C_NAVY, linestyle="--", linewidth=1.0, label="Target 0.990")
    ax_c1.plot(hours, m_eb["CAT_Mesh_DualScale_OnlineACI"]["cov_1h"], color=C_VERM, linewidth=1.9, label="CAT-Mesh Dual-Scale ACI")
    ax_c1.plot(hours, m_eb["CAT_Mesh_StaticCP_Het"]["cov_1h"], color=C_BLUE, linestyle="--", linewidth=1.4, label="CAT-Mesh Static CP (Het)")
    ax_c1.plot(hours, m_eb["RNN_GAN_MC_Q99_uncal"]["cov_1h"], color=C_ORANGE, linestyle=":", linewidth=1.5, label="RNN-GAN Q99 (Uncal.)")
    ax_c1.set_xlim(hours[0], hours[-1])
    ax_c1.set_ylim(0.925, 1.005)
    ax_c1.set_xlabel("Time Relative to Event B Onset (Hours)")
    ax_c1.set_ylabel("1-Hour Rolling Coverage")
    ax_c1.set_title("(c) Dynamic Coverage Tracking During Event B")
    ax_c1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    ax_c2.plot(hours, m_eb["CAT_Mesh_DualScale_OnlineACI"]["mean_u_1h"], color=C_VERM, linewidth=1.9, label="CAT-Mesh Dual-Scale ACI")
    ax_c2.plot(hours, m_eb["DeepEnsemble_plus_OnlineACI"]["mean_u_1h"], color=C_PURPLE, linestyle="-.", linewidth=1.4, label="DeepEnsemble + ACI")
    ax_c2.plot(hours, m_eb["CAT_Mesh_StaticCP_Het"]["mean_u_1h"], color=C_BLUE, linestyle="--", linewidth=1.3, label="CAT-Mesh Static CP (Het)")
    ax_c2.plot(hours, m_eb["RNN_GAN_MC_Q99_uncal"]["mean_u_1h"], color=C_ORANGE, linestyle=":", linewidth=1.4, label="RNN-GAN Q99 (Uncal.)")
    ax_c2.set_xlim(hours[0], hours[-1])
    ax_c2.set_ylim(-0.01, 0.45)
    ax_c2.set_xlabel("Time Relative to Event B Onset (Hours)")
    ax_c2.set_ylabel("1-Hour Rolling Mean Margin u_t")
    ax_c2.set_title("(d) Self-Adapting Uncertainty Margin u_t Across Outage")
    ax_c2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    save_fig(fig, "fig3_calibration_and_eventb_aci")


# ==============================================================================
# FIGURE 4: Tier A Offline Routing Replay & Pareto Frontier
# ==============================================================================
def make_fig4_offline_routing(s32):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1))

    # --- Panel (a): BreakH1 All-Pairs vs Multi-Hop ---
    ax = axes[0]
    order = [
        ("Shortest_Hop", "Shortest-Hop"),
        ("BMX6_Metric_Only", "BMX6 Metric"),
        ("Recorded_BMX6", "Recorded BMX6"),
        ("Adapted_Local_DQN", "Local-DQN"),
        ("BMX6_Metric_Hysteresis", "BMX6 + Hyst."),
        ("Adapted_RNN_GAN_CC", "RNN-GAN CC"),
        ("Uncalibrated_Pred_Only", "Uncal. Pred."),
        ("CAT_Mesh_CorrRisk_CSPP", "CAT-Mesh CorrRisk"),
        ("CAT_Mesh_DualACI_CSPP", "CAT-Mesh DualACI"),
    ]
    y = np.arange(len(order))
    h = 0.36
    b_all = [s32["policies_all_pairs"][k]["regimes"]["overall"]["path_break_rate_H1"] * 100 for k, _ in order]
    b_mh  = [s32["policies_multihop_only"][k]["overall"]["path_break_rate_H1"] * 100 for k, _ in order]

    ax.barh(y + h / 2, b_all, height=h, color=C_BLUE, edgecolor="#333", linewidth=0.45, label="All 274 Pairs")
    ax.barh(y - h / 2, b_mh, height=h, color=C_VERM, edgecolor="#333", linewidth=0.45, alpha=0.88, label="150 Multi-Hop Pairs")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=7.0)
    for i, (va, vm) in enumerate(zip(b_all, b_mh)):
        ax.text(vm + 0.08, i - h / 2, f"{vm:.2f}%", va="center", fontsize=6.2, color="#8B2500",
                fontweight="bold" if i >= 7 else "normal")
    ax.set_xlim(0, 7.0)
    ax.set_xlabel("Next-Step Path Breakage Rate (%) — Lower is Better")
    ax.set_title("(a) Path Breakage (583k Decisions)", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    # --- Panel (b): Pareto Frontier (BreakH1 vs Switch Rate) ---
    ax = axes[1]
    eps_dict = s32["sensitivity_eps"]
    eps_keys = sorted(eps_dict.keys(), key=lambda z: float(z))
    sw_eps = [eps_dict[k]["route_switch_rate"] * 100 for k in eps_keys]
    br_eps = [eps_dict[k]["path_break_rate_H1"] * 100 for k in eps_keys]
    ax.plot(sw_eps, br_eps, "o-", color=C_VERM, linewidth=1.8, markersize=5.0, label="CAT-Mesh DualACI (sweep eps)")
    eps_offs = {"1.20": (-16, -15), "0.60": (8, 12), "0.45": (6, -15), "0.30": (-12, -15), "0.20": (-16, -15)}
    for k, x, yv in zip(eps_keys, sw_eps, br_eps):
        if k not in eps_offs:
            continue
        dx, dy = eps_offs[k]
        ax.annotate(f"eps={k}", (x, yv), xytext=(dx, dy), textcoords="offset points", fontsize=6.0, color=C_VERM)

    lam_dict = s32["sensitivity_lambda"]
    lam_keys = sorted(lam_dict.keys(), key=lambda z: float(z))
    sw_lam = [lam_dict[k]["route_switch_rate"] * 100 for k in lam_keys]
    br_lam = [lam_dict[k]["path_break_rate_H1"] * 100 for k in lam_keys]
    ax.plot(sw_lam, br_lam, "s--", color=C_TEAL, linewidth=1.5, markersize=4.5, label="CAT-Mesh DualACI (sweep lam)")
    ax.annotate("lam=2.0", (sw_lam[-1], br_lam[-1]), xytext=(-36, -9), textcoords="offset points", fontsize=6.2, color=C_TEAL, fontweight="bold")

    # Overlay competing baselines with zero-overlap callout geometry
    b_pts = [
        ("Recorded BMX6", "Recorded_BMX6", C_GRAY, "D", (6, -4), False),
        ("BMX6+Hyst", "BMX6_Metric_Hysteresis", C_BLUE, "^", (6, 3), False),
        ("Local-DQN", "Adapted_Local_DQN", C_PURPLE, "X", (-62, 6), False),
        ("RNN-GAN CC", "Adapted_RNN_GAN_CC", C_ORANGE, "v", (-18, 30), True),
        ("CAT-Mesh CorrRisk", "CAT_Mesh_CorrRisk_CSPP", "#006B4E", "*", (52, 30), True),
    ]
    for lbl, k, col, mk, offs, arr in b_pts:
        d = s32["policies_all_pairs"][k]["regimes"]["overall"]
        sz = 105 if mk == "*" else 50
        ax.scatter(d["route_switch_rate"] * 100, d["path_break_rate_H1"] * 100, c=col, marker=mk, s=sz, edgecolor="#222", linewidth=0.5, zorder=6)
        ap = dict(arrowstyle="-", color="#666", lw=0.6) if arr else None
        ax.annotate(lbl, (d["route_switch_rate"] * 100, d["path_break_rate_H1"] * 100), xytext=offs, textcoords="offset points",
                    fontsize=6.1, fontweight="bold" if "CorrRisk" in lbl else "normal", color="#222", arrowprops=ap)

    ax.set_xlim(1.8, 7.6)
    ax.set_ylim(2.14, 3.48)
    ax.set_xlabel("Route Switching Rate (%) — Lower is Better")
    ax.set_ylabel("Next-Step Path Breakage (%) — Lower is Better")
    ax.set_title("(b) Reliability vs. Churn Pareto", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3)

    # --- Panel (c): Event-A & Event-B Breakage + Decision Latency ---
    ax = axes[2]
    sel = [
        ("Shortest_Hop", "Shortest-Hop"),
        ("Recorded_BMX6", "Recorded BMX6"),
        ("Adapted_Local_DQN", "Local-DQN"),
        ("BMX6_Metric_Hysteresis", "BMX6+Hyst"),
        ("Adapted_RNN_GAN_CC", "RNN-GAN"),
        ("CAT_Mesh_DualACI_CSPP", "CAT-Mesh DualACI"),
    ]
    x = np.arange(len(sel))
    w = 0.35
    ea = [s32["policies_all_pairs"][k]["regimes"]["event_A_apr09"]["path_break_rate_H1"] * 100 for k, _ in sel]
    eb = [s32["policies_all_pairs"][k]["regimes"]["event_B_apr14"]["path_break_rate_H1"] * 100 for k, _ in sel]
    ax.bar(x - w / 2, ea, width=w, color=C_SKY, edgecolor="#333", linewidth=0.45, label="Event A (Secondary Outage)")
    ax.bar(x + w / 2, eb, width=w, color=C_VERM, edgecolor="#333", linewidth=0.45, label="Event B (Major Outage)")
    for i, (va, vb) in enumerate(zip(ea, eb)):
        ax.text(i + w / 2 + 0.04, vb + 0.10, f"{vb:.2f}%", ha="center", va="bottom", fontsize=5.9,
                fontweight="bold" if i == 5 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in sel], rotation=32, ha="right", rotation_mode="anchor", fontsize=6.6)
    ax.set_ylim(0, 6.9)
    ax.set_ylabel("Outage Path Breakage Rate (%)")
    ax.set_title("(c) Outage Breakage (Events A & B)", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
    ax.text(0.97, 0.77, "Decision Latency:\nCAT-Mesh CSPP: 0.038 ms\nLocal-DQN: 0.488 ms\n(12.8x faster)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF5", ec=C_LGRAY))

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_offline_routing_pareto")


# ==============================================================================
# FIGURE 5: Tier B SimPy Packet & Queue Simulation (360 Runs)
# ==============================================================================
def make_fig5_simpy_simulation(s33):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))

    pols = [
        ("Recorded_BMX6", "Rec. BMX6", C_LGRAY),
        ("Shortest_Hop", "Shortest-Hop", C_SKY),
        ("BMX6_Metric_Hysteresis", "BMX6+Hyst", C_BLUE),
        ("Adapted_RNN_GAN_CC", "RNN-GAN", C_ORANGE),
        ("Adapted_Local_DQN", "Local-DQN", C_PURPLE),
        ("Adapted_CBAR", "CBAR", "#B8860B"),
        ("CAT_Mesh_DualACI_CSPP", "CAT-Mesh DualACI", C_TEAL),
        ("CAT_Mesh_CongAware_CSPP", "CAT-Mesh CongAware", C_VERM),
    ]

    # --- Panel (a): Event B High Load PDR & P95 Delay ---
    ax = axes[0]
    eb_hi = s33["by_window_and_load"]["event_B_win"]["high"]
    x = np.arange(len(pols))
    pdrs = [eb_hi[k]["pdr_mean"] for k, _, _ in pols]
    pdr_sd = [eb_hi[k]["pdr_std"] for k, _, _ in pols]
    cols = [c for _, _, c in pols]
    ax.bar(x, pdrs, yerr=pdr_sd, capsize=2.5, color=cols, edgecolor="#333", linewidth=0.5, width=0.60)
    for i, v in enumerate(pdrs):
        fmt_s = f"{v:.4f}" if i in (1, len(pols) - 1) else f"{v:.3f}"
        ax.text(i, v + 0.0045, fmt_s, ha="center", va="bottom", fontsize=5.7,
                fontweight="bold" if i == len(pols) - 1 else "normal",
                color=C_VERM if i == len(pols) - 1 else "#222",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85), zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in pols], rotation=35, ha="right", rotation_mode="anchor", fontsize=6.4)
    ax.set_ylim(0.24, 0.500)
    ax.set_ylabel("Packet Delivery Ratio (PDR)")
    ax.set_title("(a) Event B High Load: PDR & P95 Delay", pad=8)

    # Overlay P95 delay on cleanly separated vertical band
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    p95s = [eb_hi[k]["delay_p95_ms_mean"] for k, _, _ in pols]
    l_p95 = ax2.plot(x, p95s, "ko--", linewidth=1.2, markersize=4.0, label="P95 Delay (right axis)")
    ax2.set_ylabel("P95 End-to-End Delay (ms)", color="#222222")
    ax2.set_ylim(120, 435)
    ax2.grid(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.1)
    ax2.annotate("258.8 ms (#1 lowest)", (len(pols) - 1, p95s[-1]), xytext=(-108, -38),
                 textcoords="offset points", fontsize=6.1, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_NAVY, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))

    # --- Panel (b): Overall High-Load Drop Cause Decomposition & Churn ---
    ax = axes[1]
    ov_hi = s33["overall_by_load"]["high"]
    lk_d = [ov_hi[k]["drop_rate_link_break_mean"] * 100 for k, _, _ in pols]
    cg_d = [ov_hi[k]["drop_rate_congestion_mean"] * 100 for k, _, _ in pols]
    sw_r = [ov_hi[k]["switch_rate_mean"] * 100 for k, _, _ in pols]

    ax.bar(x, lk_d, color=C_NAVY, edgecolor="#333", linewidth=0.4, width=0.58, label="Link-Break Drop (%)")
    ax.bar(x, cg_d, bottom=lk_d, color=C_ORANGE, edgecolor="#333", linewidth=0.4, width=0.58, alpha=0.85, label="Congestion Drop (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in pols], rotation=35, ha="right", rotation_mode="anchor", fontsize=6.4)
    ax.set_ylabel("Packet Loss Rate (%)")
    ax.set_ylim(0, 30.0)
    ax.set_title("(b) Overall High: Loss Cause & Churn", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)

    ax_sw = ax.twinx()
    ax_sw.spines["right"].set_visible(True)
    ax_sw.spines["top"].set_visible(False)
    ax_sw.plot(x, sw_r, "D-", color=C_VERM, linewidth=1.3, markersize=4.2, label="Switch Rate (%)")
    ax_sw.set_ylabel("Route Switching Rate (%)", color=C_VERM)
    ax_sw.tick_params(axis="y", colors=C_VERM)
    ax_sw.set_ylim(0, 22.5)
    ax_sw.grid(False)
    ax_sw.annotate("CBAR\n16.9%", (5, sw_r[5]), xytext=(-34, 4), textcoords="offset points", fontsize=6.1, color=C_VERM, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax_sw.annotate("Ours\n5.4%", (7, sw_r[7]), xytext=(-14, 34), textcoords="offset points", fontsize=6.1, color=C_VERM, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_VERM, alpha=0.94),
                   arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8))

    # --- Panel (c): Event B Throughput & P95 Delay Scaling Across Loads ---
    ax = axes[2]
    loads = ["low", "medium", "high"]
    load_x = np.array([25, 65, 115])
    track_pols = [
        ("CAT_Mesh_CongAware_CSPP", "CAT-Mesh CongAware (Ours)", C_VERM, "o-", 2.0),
        ("Adapted_CBAR", "CBAR", "#B8860B", "s--", 1.4),
        ("Adapted_Local_DQN", "Local-DQN", C_PURPLE, "^-.", 1.3),
        ("Adapted_RNN_GAN_CC", "RNN-GAN CC", C_ORANGE, "v:", 1.4),
        ("Shortest_Hop", "Shortest-Hop", C_SKY, "D--", 1.3),
        ("Recorded_BMX6", "Recorded BMX6", C_GRAY, "x:", 1.2),
    ]
    for k, lbl, col, fmt, lw in track_pols:
        ys = [s33["by_window_and_load"]["event_B_win"][ld][k]["delay_p95_ms_mean"] for ld in loads]
        ax.plot(load_x, ys, fmt, color=col, linewidth=lw, markersize=4.8, label=lbl)
    ax.set_xticks(load_x)
    ax.set_xticklabels(["Low\n(25 pps)", "Medium\n(65 pps)", "High\n(115 pps)"])
    ax.set_xlabel("Offered Traffic Load per Flow")
    ax.set_ylabel("Event B P95 Delay (ms) — Lower is Better")
    ax.set_ylim(0, 445)
    ax.set_title("(c) Event B Tail-Delay Scaling", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    fig.tight_layout(w_pad=1.7)
    save_fig(fig, "fig5_simpy_packet_simulation")


# ==============================================================================
# FIGURE 6: OpenMesh External 3-Band & Link-Held-Out Validation
# ==============================================================================
def make_fig6_openmesh(s34):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0))

    bands = ["sub10GHz", "10_40GHz", "gt40GHz"]
    b_labels = ["<10 GHz\n(59 links)", "10–40 GHz\n(8 links)", ">40 GHz\n(36 links)"]
    x = np.arange(len(bands))

    # --- Panel (a): Per-Band PR-AUC (H=15 min, >=5 dB Drop) ---
    ax = axes[0]
    w = 0.25
    m_pers = [s34["chrono_by_band_drop5_H15"][b]["persistence"]["pr_auc"] for b in bands]
    m_lgb  = [s34["chrono_by_band_drop5_H15"][b]["lightgbm"]["pr_auc"] for b in bands]
    m_cat  = [s34["chrono_by_band_drop5_H15"][b]["cat_mesh"]["pr_auc"] for b in bands]

    ax.bar(x - w, m_pers, width=w, color=C_LGRAY, edgecolor="#333", linewidth=0.45, label="Persistence")
    ax.bar(x,     m_lgb,  width=w, color=C_SKY,   edgecolor="#333", linewidth=0.45, label="LightGBM")
    ax.bar(x + w, m_cat,  width=w, color=C_VERM,  edgecolor="#333", linewidth=0.45, label="CAT-Mesh (Ours)")
    for i, v in enumerate(m_cat):
        ax.text(i + w, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_VERM)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0.72, 1.080)
    ax.set_ylabel("Test PR-AUC (>= 5 dB Drop, H=15 min)")
    ax.set_title("(a) Multi-Band Signal-Drop Prediction", pad=8)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=6.0, columnspacing=0.6, handlelength=1.1)
    ax.text(0.03, 0.04, "Overall ECE:\nPersistence: 0.0148\nLightGBM: 0.0047\nCAT-Mesh: 0.0022 (#1)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF5", ec=C_LGRAY))

    # --- Panel (b): Chronological Calibration Under 3x Seasonal Shift (alpha=0.02) ---
    ax = axes[1]
    cal = s34["chrono_calibration"]["alpha_0.02"]["bounds"]
    w = 0.25
    c_stat = [cal["static_cp_het"][b]["emp_cov"] for b in bands]
    c_glob = [cal["global_online_aci"][b]["emp_cov"] for b in bands]
    c_band = [cal["band_stratified_aci"][b]["emp_cov"] for b in bands]

    ax.axhline(0.9800, color=C_NAVY, linestyle="--", linewidth=1.1, label="Target Coverage (0.980)", zorder=2)
    ax.bar(x - w, c_stat, width=w, color=C_GRAY,   edgecolor="#333", linewidth=0.45, label="Static CP (Het)")
    ax.bar(x,     c_glob, width=w, color=C_ORANGE, edgecolor="#333", linewidth=0.45, label="Global Online ACI")
    ax.bar(x + w, c_band, width=w, color=C_TEAL,   edgecolor="#333", linewidth=0.45, label="Band-Stratified ACI")
    for i in range(len(bands)):
        # Keep inside-bar labels safely away from the 0.9800 horizontal dashed line
        y_stat = 0.9765 if abs(c_stat[i] - 0.9800) < 0.006 else c_stat[i] - 0.0025
        y_glob = 0.9765 if abs(c_glob[i] - 0.9800) < 0.007 else c_glob[i] - 0.0025
        ax.text(i - w, y_stat, f"{c_stat[i]:.3f}", ha="center", va="top", fontsize=5.5, color="white", fontweight="bold", zorder=4)
        ax.text(i,     y_glob, f"{c_glob[i]:.3f}", ha="center", va="top", fontsize=5.5, color="#222", fontweight="bold", zorder=4)
        ax.text(i + w + 0.03, c_band[i] + 0.0016, f"{c_band[i]:.4f}", ha="center", va="bottom", fontsize=5.8, color="#006B4E", fontweight="bold", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels)
    ax.set_ylim(0.935, 1.012)
    ax.set_ylabel("Empirical Coverage (alpha = 0.02)")
    ax.set_title("(b) Chronological Calibration (3x Shift)", pad=8)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.2)

    # --- Panel (c): Link-Held-Out (20% Unseen Sublinks) Coverage & HC-Fail ---
    ax = axes[2]
    lh = s34["link_heldout"]["calibration_alpha_0.02"]["bounds"]
    slices = ["overall", "sub10GHz", "10_40GHz", "gt40GHz"]
    s_labels = ["Overall", "<10 GHz", "10–40 GHz", ">40 GHz"]
    x4 = np.arange(len(slices))
    w4 = 0.26
    lh_stat = [lh["static_cp_het"][s]["emp_cov"] for s in slices]
    lh_glob = [lh["global_online_aci"][s]["emp_cov"] for s in slices]
    lh_band = [lh["band_stratified_aci"][s]["emp_cov"] for s in slices]

    ax.axhline(0.9800, color=C_NAVY, linestyle="--", linewidth=1.1, label="Target (0.980)", zorder=2)
    ax.bar(x4 - w4, lh_stat, width=w4, color=C_GRAY,   edgecolor="#333", linewidth=0.45, label="Static CP (Het)")
    ax.bar(x4,      lh_glob, width=w4, color=C_ORANGE, edgecolor="#333", linewidth=0.45, label="Global Online ACI")
    ax.bar(x4 + w4, lh_band, width=w4, color=C_TEAL,   edgecolor="#333", linewidth=0.45, label="Band-Stratified ACI")
    for i in range(len(slices)):
        ax.text(i + w4, lh_band[i] + 0.0012, f"{lh_band[i]:.3f}", ha="center", va="bottom", fontsize=5.9, color="#006B4E", fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(s_labels, fontsize=7.0)
    ax.set_ylim(0.942, 1.012)
    ax.set_ylabel("Empirical Coverage on Unseen Links")
    ax.set_title("(c) Link-Held-Out (21 Unseen Links)", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.1)
    ax.text(0.03, 0.04, "Overall HC-Fail (<0.15):\nStatic CP: 10.00%\nGlobal ACI: 6.38%\nBand ACI: 5.43% (-45.7%)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F0FAF6", ec=C_TEAL))

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig6_openmesh_multiband_validation")


def main():
    s31  = load_json("stage3_1_summary.json")
    s31c = load_json("stage3_1c_summary.json")
    s31d = load_json("stage3_1d_summary.json")
    s32  = load_json("stage3_2_summary.json")
    s33  = load_json("stage3_3_summary.json")
    s34  = load_json("stage3_4_summary.json")
    curves = load_json("stage4_plot_curves.json")

    make_fig1_architecture()
    make_fig2_prediction_benchmark(s31, s31c, s31d, curves)
    make_fig3_calibration_and_aci(s31, s31c, s31d, curves)
    make_fig4_offline_routing(s32)
    make_fig5_simpy_simulation(s33)
    make_fig6_openmesh(s34)
    print("All 6 publication-grade figures generated successfully.")


if __name__ == "__main__":
    main()
