"""Generate two publication-grade end-to-end Input -> Schema -> Graph -> Prolog diagrams:
  1. paper/figures/fig_diag1_trains_end_to_end.pdf  (Michalski East-West Trains worked example)
  2. paper/figures/fig_diag2_real_gocam_end_to_end.pdf (Real Human GO-CAM biological pipeline)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "figure.dpi": 220,
    }
)


def _box(ax, x, y, w, h, title="", fc="#f8fafc", ec="#334155", lw=1.3, title_fc="#1e293b", title_color="white"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(rect)
    if title:
        th = 0.068
        hdr = patches.FancyBboxPatch(
            (x, y + h - th), w, th, boxstyle="round,pad=0.012,rounding_size=0.016",
            facecolor=title_fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - th / 2, title,
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=title_color, zorder=4
        )


def _draw_train(ax, x0, y0, cars, label, label_color):
    """Draw a clean visual Michalski train (locomotive + stylized cars with roofs, wheels, loads)."""
    ax.text(x0, y0 + 0.125, label, fontsize=8.0, fontweight="bold", color=label_color, ha="left", va="bottom", zorder=5)
    # Track
    ax.plot([x0, x0 + 0.36], [y0 - 0.008, y0 - 0.008], color="#64748b", lw=1.2, zorder=3)
    # Locomotive (right-facing or left-facing schematic on left)
    loco = patches.Rectangle((x0 + 0.005, y0 + 0.015), 0.055, 0.055, fc="#334155", ec="#0f172a", lw=1.0, zorder=4)
    ax.add_patch(loco)
    chimney = patches.Rectangle((x0 + 0.012, y0 + 0.070), 0.012, 0.025, fc="#475569", ec="#0f172a", lw=0.9, zorder=4)
    ax.add_patch(chimney)
    cab = patches.Rectangle((x0 + 0.036, y0 + 0.070), 0.024, 0.024, fc="#475569", ec="#0f172a", lw=0.9, zorder=4)
    ax.add_patch(cab)
    for wx in (x0 + 0.018, x0 + 0.046):
        ax.add_patch(patches.Circle((wx, y0 + 0.008), 0.011, fc="#1e293b", ec="#0f172a", zorder=5))

    cx = x0 + 0.072
    for car in cars:
        cw = 0.075 if car["len"] == "short" else 0.115
        ch = 0.052
        # Coupling bar
        ax.plot([cx - 0.012, cx], [y0 + 0.032, y0 + 0.032], color="#334155", lw=1.4, zorder=3)
        # Car body
        fc_car = "#dbeafe" if car.get("highlight") else "#f1f5f9"
        ec_car = "#1d4ed8" if car.get("highlight") else "#475569"
        lw_car = 1.8 if car.get("highlight") else 1.0
        ax.add_patch(patches.Rectangle((cx, y0 + 0.015), cw, ch, fc=fc_car, ec=ec_car, lw=lw_car, zorder=4))
        # Roof
        if car["roof"] == "flat":
            ax.plot([cx - 0.004, cx + cw + 0.004], [y0 + 0.015 + ch, y0 + 0.015 + ch], color=ec_car, lw=2.6, zorder=5)
        elif car["roof"] == "peaked":
            ax.plot([cx, cx + cw / 2, cx + cw], [y0 + 0.015 + ch, y0 + 0.015 + ch + 0.024, y0 + 0.015 + ch], color=ec_car, lw=1.8, zorder=5)
        # Load shape
        lx, ly = cx + cw / 2, y0 + 0.041
        if car["load"] == "triangle":
            tri = patches.Polygon([[lx - 0.013, ly - 0.011], [lx + 0.013, ly - 0.011], [lx, ly + 0.014]],
                                  fc="#ef4444" if car.get("highlight") else "#94a3b8", ec="#1e293b", lw=0.8, zorder=6)
            ax.add_patch(tri)
        elif car["load"] == "circle":
            ax.add_patch(patches.Circle((lx, ly), 0.012, fc="#f59e0b", ec="#1e293b", lw=0.8, zorder=6))
        elif car["load"] == "rect":
            ax.add_patch(patches.Rectangle((lx - 0.013, ly - 0.009), 0.026, 0.018, fc="#10b981", ec="#1e293b", lw=0.8, zorder=6))
        # Wheels
        n_w = car.get("wheels", 2)
        wxs = np.linspace(cx + 0.015, cx + cw - 0.015, n_w)
        for wx in wxs:
            ax.add_patch(patches.Circle((wx, y0 + 0.008), 0.010, fc="#334155", ec="#0f172a", zorder=5))
        # Car ID caption
        ax.text(cx + cw / 2, y0 - 0.027, car["id"], ha="center", va="top", fontsize=7.0, color=ec_car, fontweight="bold" if car.get("highlight") else "normal", zorder=5)
        cx += cw + 0.016


def plot_trains_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Main Banner Title
    ax.text(
        0.5, 0.975,
        "End-to-End Pipeline on Michalski's Trains: Relational Input  ->  Typed Entity Graph  ->  Executable Prolog Rule",
        ha="center", va="top", fontsize=11.5, fontweight="bold", color="#0f172a"
    )

    # ---- STAGE 1: Visual Trains Input + Multi-Table Database (Left) ----
    _box(ax, 0.015, 0.04, 0.39, 0.88, "1. Relational Input (Trains + Cars Tables)", fc="#f8fafc", ec="#334155", title_fc="#1e3a8a")

    # Visual Eastbound & Westbound trains
    _draw_train(
        ax, 0.032, 0.675,
        [
            {"id": "c1 (witness)", "len": "short", "roof": "flat", "load": "triangle", "wheels": 2, "highlight": True},
            {"id": "c2", "len": "long", "roof": "open", "load": "circle", "wheels": 3},
        ],
        label="Train t1 (Eastbound, y = 1): short flat-roof car w/ triangle",
        label_color="#1d4ed8",
    )
    _draw_train(
        ax, 0.032, 0.455,
        [
            {"id": "c3", "len": "long", "roof": "flat", "load": "circle", "wheels": 3},
            {"id": "c4", "len": "short", "roof": "open", "load": "triangle", "wheels": 2},
        ],
        label="Train t2 (Westbound, y = 0): same bag, split across c3 & c4",
        label_color="#b91c1c",
    )

    # Relational Tables
    tbl1 = (
        "Table: trains (PK: train_id)\n"
        "train_id | direction (y)\n"
        "---------+--------------\n"
        "  t1     | east  (y = 1)\n"
        "  t2     | west  (y = 0)"
    )
    tbl2 = (
        "Table: cars (PK: car_id, FK -> trains.train_id)\n"
        "car_id | train_id | len   | roof | load     | whl\n"
        "-------+----------+-------+------+----------+----\n"
        "  c1*  |   t1     | short | flat | triangle |  2\n"
        "  c2   |   t1     | long  | open | circle   |  3\n"
        "  c3   |   t2     | long  | flat | circle   |  3\n"
        "  c4   |   t2     | short | open | triangle |  2"
    )
    ax.text(0.032, 0.365, tbl1, family="monospace", fontsize=6.9, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94a3b8", lw=0.9), zorder=4)
    ax.text(0.032, 0.220, tbl2, family="monospace", fontsize=6.7, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94a3b8", lw=0.9), zorder=4)

    # Arrow 1 -> 2
    ax.annotate("", xy=(0.435, 0.52), xytext=(0.408, 0.52),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#1e3a8a", lw=2.0), zorder=6)

    # ---- STAGE 2: Entity-Indexed Typed Schema Graph (Middle) ----
    _box(ax, 0.438, 0.04, 0.275, 0.88, "2. Entity-Indexed Typed Graph G(t1)", fc="#f0fdf4", ec="#15803d", title_fc="#166534")

    # Root target node
    root_pos = (0.575, 0.78)
    ax.add_patch(patches.FancyBboxPatch((0.525, 0.752), 0.10, 0.056, boxstyle="round,pad=0.008",
                                        fc="#1e293b", ec="#0f172a", lw=1.2, zorder=5))
    ax.text(0.575, 0.78, "Target: t1", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)

    # Car c1 witness cluster box
    ax.add_patch(patches.FancyBboxPatch((0.454, 0.375), 0.242, 0.285, boxstyle="round,pad=0.008",
                                        fc="#dbeafe", ec="#2563eb", lw=1.5, ls="-", zorder=3))
    ax.text(0.575, 0.642, "Entity c1 (Witness Car)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1d4ed8", zorder=4)

    c1_nodes = [
        (0.515, 0.565, "len=short", "#ef4444"),
        (0.635, 0.565, "roof=flat", "#ef4444"),
        (0.515, 0.445, "load=triangle", "#ef4444"),
        (0.635, 0.445, "wheels=2", "#64748b"),
    ]
    # FK edges from t1 to c1 tokens
    for nx, ny, lbl, col in c1_nodes:
        ax.annotate("", xy=(nx, ny + 0.025), xytext=(0.575, 0.752),
                    arrowprops=dict(arrowstyle="-|>", color="#16a34a", lw=1.0, alpha=0.75), zorder=4)
    # SameEntity edges inside c1
    for i in range(len(c1_nodes)):
        for j in range(i + 1, len(c1_nodes)):
            ax.plot([c1_nodes[i][0], c1_nodes[j][0]], [c1_nodes[i][1], c1_nodes[j][1]],
                    color="#2563eb", ls="--", lw=1.0, alpha=0.65, zorder=4)
    for nx, ny, lbl, col in c1_nodes:
        ax.add_patch(patches.FancyBboxPatch((nx - 0.052, ny - 0.022), 0.104, 0.044, boxstyle="round,pad=0.005",
                                            fc="white", ec=col, lw=1.6 if col == "#ef4444" else 1.0, zorder=5))
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold" if col == "#ef4444" else "normal", color="#0f172a", zorder=6)

    # Car c2 non-witness box
    ax.add_patch(patches.FancyBboxPatch((0.454, 0.165), 0.242, 0.145, boxstyle="round,pad=0.008",
                                        fc="#f1f5f9", ec="#94a3b8", lw=1.1, zorder=3))
    ax.text(0.575, 0.292, "Entity c2 (Non-Witness Car)", ha="center", va="center", fontsize=7.4, color="#475569", zorder=4)
    for nx, lbl in ((0.500, "len=long"), (0.575, "roof=open"), (0.650, "load=circle")):
        ax.add_patch(patches.FancyBboxPatch((nx - 0.036, 0.195), 0.072, 0.044, boxstyle="round,pad=0.004",
                                            fc="white", ec="#94a3b8", lw=0.9, zorder=5))
        ax.text(nx, 0.217, lbl, ha="center", va="center", fontsize=6.4, color="#475569", zorder=6)

    # Edge Legend inside panel 2
    ax.plot([0.458, 0.488], [0.115, 0.115], color="#16a34a", lw=1.8, zorder=5)
    ax.text(0.494, 0.115, "FK edge (has_cars)", fontsize=6.9, va="center", color="#166534", zorder=5)
    ax.plot([0.458, 0.488], [0.078, 0.078], color="#2563eb", ls="--", lw=1.5, zorder=5)
    ax.text(0.494, 0.078, "SameEntity binding (shared var C1)", fontsize=6.9, va="center", color="#1d4ed8", zorder=5)

    # Arrow 2 -> 3
    ax.annotate("", xy=(0.742, 0.52), xytext=(0.715, 0.52),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#166534", lw=2.0), zorder=6)

    # ---- STAGE 3: RGCNConv + LOO Occlusion -> Verbatim Prolog Output (Right) ----
    _box(ax, 0.745, 0.04, 0.240, 0.88, "3. GNN + Occlusion -> Prolog Output", fc="#fff7ed", ec="#c2410c", title_fc="#9a3412")

    # Pipeline blocks
    steps = [
        (0.755, "L-Layer RGCNConv\nTyped bottom-up T_P propagation", "#ffedd5", "#ea580c"),
        (0.615, "global_max_pool\nExistential quantifier (exists C1)", "#ffedd5", "#ea580c"),
        (0.460, "LOO Token Occlusion\ndrop(v) = logit(G) - logit(G \\ {v})", "#fef3c7", "#d97706"),
    ]
    for sy, stxt, sfc, sec in steps:
        ax.add_patch(patches.FancyBboxPatch((0.760, sy), 0.210, 0.092, boxstyle="round,pad=0.008",
                                            fc=sfc, ec=sec, lw=1.2, zorder=4))
        ax.text(0.865, sy + 0.046, stxt, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#431407", zorder=5)

    ax.annotate("", xy=(0.865, 0.710), xytext=(0.865, 0.753), arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4), zorder=6)
    ax.annotate("", xy=(0.865, 0.555), xytext=(0.865, 0.613), arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4), zorder=6)
    ax.annotate("", xy=(0.865, 0.427), xytext=(0.865, 0.458), arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4), zorder=6)
    ax.annotate("", xy=(0.865, 0.275), xytext=(0.865, 0.305), arrowprops=dict(arrowstyle="-|>", color="#c2410c", lw=1.4), zorder=6)

    # Mini occlusion bar chart inside box
    ax.text(0.763, 0.415, "Witness drops on t1:", fontsize=6.9, fontweight="bold", color="#7c2d12", zorder=5)
    bars = [("short", 0.92, "#dc2626"), ("flat", 0.88, "#dc2626"), ("triangle", 0.85, "#dc2626"), ("long (c2)", 0.04, "#94a3b8")]
    for bi, (blbl, bval, bcol) in enumerate(bars):
        by = 0.388 - bi * 0.024
        ax.text(0.763, by, blbl, fontsize=6.4, va="center", color="#1e293b", zorder=5)
        ax.add_patch(patches.Rectangle((0.822, by - 0.008), 0.135 * bval, 0.015, fc=bcol, ec="none", zorder=5))

    # Executable Prolog Output Box
    prolog_txt = (
        "Extracted Executable Prolog:\n"
        "subgroup_1(X) :-\n"
        "  has_cars(X, C1),\n"
        "  cars_len(C1, short),\n"
        "  cars_roof(C1, flat),\n"
        "  cars_load(C1, triangle).\n\n"
        "t1 -> TRUE  (C1 = c1)\n"
        "t2 -> FALSE (no single C1)"
    )
    ax.text(
        0.760, 0.270, prolog_txt, family="monospace", fontsize=6.6, va="top", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", fc="white", ec="#c2410c", lw=1.5), zorder=5
    )

    out = FIGS / "fig_diag1_trains_end_to_end.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_real_gocam_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 6.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.978,
        "Real Human GO-CAMs (1,520 Models): Biological Causal Input  ->  3-Table Leak-Free Schema  ->  Extracted Prolog Hypotheses",
        ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0f172a"
    )

    # ---- PANEL 1: Biological GO-CAM Causal Models (Left) ----
    _box(ax, 0.015, 0.04, 0.325, 0.885, "1. Production Human GO-CAM Input", fc="#f8fafc", ec="#334155", title_fc="#0f766e")

    # Top biological motif: ALL-up Multi-Subunit Protein Complex Hub
    ax.add_patch(patches.FancyBboxPatch((0.028, 0.495), 0.298, 0.345, boxstyle="round,pad=0.008",
                                        fc="#eff6ff", ec="#1d4ed8", lw=1.4, zorder=3))
    ax.text(0.177, 0.820, "ALL-up Motif: Protein-Complex Causal Hub", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#1e3a8a", zorder=4)
    ax.text(0.177, 0.790, "e.g. BCR (CD79A/B), 26S Proteasome (PSMA6/C5), NUP50/88",
            ha="center", va="center", fontsize=6.4, color="#334155", zorder=4)

    # Multi-subunit complex visual
    ax.add_patch(patches.Ellipse((0.105, 0.675), 0.125, 0.115, fc="#bfdbfe", ec="#1d4ed8", lw=1.6, zorder=4))
    ax.add_patch(patches.Circle((0.082, 0.685), 0.024, fc="#2563eb", ec="white", lw=0.9, zorder=5))
    ax.add_patch(patches.Circle((0.125, 0.685), 0.024, fc="#2563eb", ec="white", lw=0.9, zorder=5))
    ax.add_patch(patches.Circle((0.104, 0.648), 0.022, fc="#3b82f6", ec="white", lw=0.9, zorder=5))
    ax.text(0.082, 0.685, "CD79A", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold", zorder=6)
    ax.text(0.125, 0.685, "CD79B", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold", zorder=6)
    ax.text(0.104, 0.648, "Sub.", ha="center", va="center", fontsize=5.2, color="white", zorder=6)
    ax.text(0.105, 0.598, "enablement =\nprotein_complex", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1e40af", zorder=5)

    # Outgoing causal arrows
    ax.annotate("", xy=(0.228, 0.715), xytext=(0.168, 0.690),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25", color="#15803d", lw=1.8), zorder=5)
    ax.annotate("", xy=(0.228, 0.635), xytext=(0.168, 0.660),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25", color="#15803d", lw=1.8), zorder=5)
    ax.text(0.197, 0.730, "RO:0002629", fontsize=5.8, color="#166534", ha="center", zorder=5)
    ax.text(0.197, 0.602, "n_out >= 1", fontsize=6.2, fontweight="bold", color="#166534", ha="center", zorder=5)
    for py, plbl in ((0.715, "Kinase\nActivity"), (0.635, "Signal\nTarget")):
        ax.add_patch(patches.FancyBboxPatch((0.230, py - 0.026), 0.084, 0.052, boxstyle="round,pad=0.005",
                                            fc="#dcfce7", ec="#15803d", lw=1.0, zorder=5))
        ax.text(0.272, py, plbl, ha="center", va="center", fontsize=6.3, color="#14532d", zorder=6)
    ax.text(0.177, 0.515, "Distinct from flat GO bags: binds complex enablement + causal degree",
            ha="center", va="center", fontsize=6.2, style="italic", color="#1e3a8a", zorder=5)

    # Bottom biological motif: AML-up Monomeric Upstream Activator
    ax.add_patch(patches.FancyBboxPatch((0.028, 0.070), 0.298, 0.375, boxstyle="round,pad=0.008",
                                        fc="#fef2f2", ec="#b91c1c", lw=1.4, zorder=3))
    ax.text(0.177, 0.422, "AML-up Motif: Repeated Upstream Activator", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#991b1b", zorder=4)
    ax.text(0.177, 0.392, "e.g. TGFB1, SQSTM1 (p62), ICAM3, CCL5 across >=2 models",
            ha="center", va="center", fontsize=6.4, color="#334155", zorder=4)

    for my, mlbl in ((0.295, "Model A\n(Cytokine)"), (0.165, "Model B\n(Inflamm.)")):
        ax.add_patch(patches.Circle((0.090, my), 0.032, fc="#ef4444", ec="#7f1d1d", lw=1.2, zorder=5))
        ax.text(0.090, my, "TGFB1", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", zorder=6)
        ax.annotate("", xy=(0.195, my), xytext=(0.124, my),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25", color="#b91c1c", lw=1.6), zorder=5)
        ax.text(0.159, my + 0.024, "direct_pos_reg", fontsize=5.6, color="#991b1b", ha="center", zorder=5)
        ax.add_patch(patches.FancyBboxPatch((0.198, my - 0.028), 0.112, 0.056, boxstyle="round,pad=0.005",
                                            fc="#fee2e2", ec="#b91c1c", lw=1.0, zorder=5))
        ax.text(0.254, my, f"{mlbl}\nPM Partner", ha="center", va="center", fontsize=6.0, color="#7f1d1d", zorder=6)
    ax.text(0.177, 0.092, "Monomeric gene_product initiators (n_in=0, partner_cc=PM)",
            ha="center", va="center", fontsize=6.3, style="italic", color="#991b1b", zorder=5)

    # Arrow 1 -> 2
    ax.annotate("", xy=(0.365, 0.50), xytext=(0.342, 0.50),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#0f766e", lw=2.0), zorder=6)

    # ---- PANEL 2: Leak-Free 3-Table Relational Schema (Middle) ----
    _box(ax, 0.368, 0.04, 0.312, 0.885, "2. Leak-Free 3-Table Relational Schema", fc="#f0fdfa", ec="#0d9488", title_fc="#115e59")

    t_genes = (
        "Table 1: genes (Target Table, N = 1,551)\n"
        "gene_id | symbol | y_ALL | y_AML\n"
        "--------+--------+-------+------\n"
        "  g104  | CD79A  |   1   |   0\n"
        "  g812  | PSMA6  |   1   |   0\n"
        "  g901  | TGFB1  |   0   |   1"
    )
    t_acts = (
        "Table 2: gocam_activities (FK -> genes)\n"
        "aid  | sym   | enablement      | role         | out | in\n"
        "-----+-------+-----------------+--------------+-----+---\n"
        "a1   | CD79A | protein_complex | causal_hub   |  2  | 1\n"
        "a2   | PSMA6 | protein_complex | causal_hub   |  1  | 1\n"
        "a3   | TGFB1 | gene_product    | upstream_act |  1  | 0\n"
        "a4   | TGFB1 | gene_product    | upstream_act |  2  | 0"
    )
    t_edges = (
        "Table 3: gocam_causal_edges (FK -> activities)\n"
        "eid | aid | dir      | relation       | partner_cc\n"
        "----+-----+----------+----------------+-----------\n"
        "e1  | a1  | outgoing | direct_pos_reg | plasma_mem\n"
        "e2  | a3  | outgoing | direct_pos_reg | plasma_mem\n"
        "(Strictly ontological partner cols: 0 expression leak)"
    )

    ax.text(0.380, 0.830, t_genes, family="monospace", fontsize=6.4, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#0d9488", lw=1.0), zorder=4)
    ax.annotate("", xy=(0.524, 0.628), xytext=(0.524, 0.668),
                arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.6), zorder=5)
    ax.text(0.532, 0.648, "1-to-many FK", fontsize=6.4, color="#115e59", va="center", zorder=5)

    ax.text(0.380, 0.625, t_acts, family="monospace", fontsize=6.0, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#0d9488", lw=1.0), zorder=4)
    ax.annotate("", xy=(0.524, 0.365), xytext=(0.524, 0.405),
                arrowprops=dict(arrowstyle="-|>", color="#0f766e", lw=1.6), zorder=5)
    ax.text(0.532, 0.385, "1-to-many FK", fontsize=6.4, color="#115e59", va="center", zorder=5)

    ax.text(0.380, 0.360, t_edges, family="monospace", fontsize=6.1, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#0d9488", lw=1.0), zorder=4)

    ax.text(
        0.524, 0.115,
        "Evaluated under Model-Grouped 5-Fold CV,\nFull-Pipeline DFD Permutation (B=200),\nNuclear-Lumen & Annotation-Density Controls",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#115e59",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ccfbf1", ec="#0d9488", lw=1.0), zorder=4
    )

    # Arrow 2 -> 3
    ax.annotate("", xy=(0.705, 0.50), xytext=(0.682, 0.50),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color="#0f766e", lw=2.0), zorder=6)

    # ---- PANEL 3: Verbatim Extracted GO-CAM Prolog Rules (Right) ----
    _box(ax, 0.708, 0.04, 0.278, 0.885, "3. Extracted GO-CAM Prolog Rules", fc="#fffbeb", ec="#b45309", title_fc="#92400e")

    r1 = (
        "Rule 1 (ALL-up — Conditional AVG):\n"
        "subgroup_all(X) :-\n"
        "  findall(V, (\n"
        "    has_gocam_activities(X, G1),\n"
        "    enablement(G1, protein_complex),\n"
        "    n_out_edges(G1, V)\n"
        "  ), L),\n"
        "  avg_list(L, Avg), Avg >= 1.00.\n"
        "Cov: 116 genes | Prec: 53.4% vs 29.5%\n"
        "Matched: CD79A/B, PSMA6/C5, NFYA/C,\n"
        "         NUP50/88/133, CUL4B"
    )
    r2 = (
        "Rule 2 (ALL-up — 2-Hop Existential):\n"
        "subgroup_all_hub(X) :-\n"
        "  has_gocam_activities(X, G1),\n"
        "  causal_role(G1, causal_hub),\n"
        "  has_gocam_causal_edges(G1, E1),\n"
        "  direction(E1, incoming_from_reg).\n"
        "Matched: CD19, MAP3K7, CXCR4, CREB1"
    )
    r3 = (
        "Rule 3 (AML-up — Conditional COUNT):\n"
        "subgroup_aml(X) :-\n"
        "  aggregate_all(count, (\n"
        "    has_gocam_activities(X, G1),\n"
        "    causal_role(G1, upstream_activator)\n"
        "  ), C), C >= 2.\n"
        "Matched: TGFB1, SQSTM1, ICAM3, CCL5"
    )

    ax.text(0.720, 0.835, r1, family="monospace", fontsize=6.1, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1d4ed8", lw=1.3), zorder=4)
    ax.text(0.720, 0.500, r2, family="monospace", fontsize=6.1, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#0d9488", lw=1.2), zorder=4)
    ax.text(0.720, 0.275, r3, family="monospace", fontsize=6.1, va="top", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b91c1c", lw=1.3), zorder=4)

    out = FIGS / "fig_diag2_real_gocam_end_to_end.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_trains_diagram()
    plot_real_gocam_diagram()
