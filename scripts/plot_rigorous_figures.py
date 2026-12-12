#!/usr/bin/env python3
"""Generate all 7 publication-quality, all-algorithm figures from results/rigorous/exp1..exp10.json.

Every panel compares ALL applicable algorithms (official upstream implementations + RelSQ-Trf +
RelSQ-GNN + RelSQ-GNN Boosted List + neurosymbolic baselines NLM/dILP/Syflow + SEGS/Hedwig),
uses sample SD (ddof=1) error bars, visually separates Hard Extracted Symbolic Rules from
Black-Box Classifier References, and uses true OS peak RSS (ru_maxrss) for memory plots.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_sqrt")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "relsq": "#1b6ca8",
    "relsq_hyb": "#0d47a1",
    "relsq_gnn": "#00897b",
    "relsq_boost": "#004d40",
    "relsq_mdl": "#2e7d32",
    "relsq_soft": "#4fc3f7",
    "rgcn": "#8e24aa",
    "nlm": "#ab47bc",
    "dilp": "#ff7043",
    "syflow": "#fdd835",
    "segs": "#1e88e5",
    "hedwig": "#7cb342",
    "propstar": "#ce93d8",
    "dssd": "#d81b60",
    "ssdpp": "#5d4037",
    "w1_ssdpp": "#9e9e9e",
    "w2_tf": "#f4b400",
    "word_n3": "#e53935",
    "relaggs": "#26a69a",
    "cond_agg": "#fb8c00",
    "rsd": "#6d4c41",
    "popper": "#37474f",
    "metagol": "#b71c1c",
    "null": "#78909c",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.1,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.0,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _merge_scaling(exp6: Dict[str, Any], exp10: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for axis in ("distractors", "dataset_size", "rows_per_entity", "rule_budget"):
        rows6 = exp6[axis]
        rows10 = exp10[axis]
        out_rows = []
        for r6, r10 in zip(rows6, rows10):
            r = dict(r6)
            for k, v in r10.items():
                if k not in r:
                    r[k] = v
            out_rows.append(r)
        merged[axis] = out_rows
    return merged


def plot_fig1_distractors(sc: Dict[str, Any], out_dir: Path) -> None:
    rows = sc["distractors"]
    cs = [r["n_distractors"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # (a) Feature / Token Vocabulary Dim
    ax = axes[0]
    ax.plot(cs, [r["word_n3"]["feature_dim"] for r in rows], "-^", color=COLORS["word_n3"], label="Wordification (n=3)")
    ax.plot(cs, [r["cross2_dssd"]["feature_dim"] for r in rows], "-s", color=COLORS["dssd"], label="Cross2 -> DSSD / SSD++")
    ax.plot(cs, [r["cond_agg"]["feature_dim"] for r in rows], "--P", color=COLORS["cond_agg"], label="Cond-Agg -> DSSD")
    ax.plot(cs, [r["relaggs"]["feature_dim"] for r in rows], "-p", color=COLORS["relaggs"], label="RELAGGS")
    ax.plot(cs, [r["relsq"]["feature_dim"] for r in rows], "-o", color=COLORS["relsq"], lw=2.3, label="RelSQ / RelSQ-GNN / NLM / dILP")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Feature / Token Vocabulary Size (log)")
    ax.set_title("(a) Vocabulary & Feature Dimensionality")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    specs = [
        ("relsq_gnn", "RelSQ-GNN (Ours)", "-H", COLORS["relsq_gnn"], 2.3),
        ("relsq", "RelSQ-Trf (Ours)", "-o", COLORS["relsq"], 2.1),
        ("pyg_rgcn", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.8),
        ("official_nlm", "Official NLM (BB)", "--^", COLORS["nlm"], 1.7),
        ("dilp", "dILP (Rule)", "-.v", COLORS["dilp"], 1.6),
        ("official_syflow", "Official Syflow", ":s", COLORS["syflow"], 1.7),
        ("word_n3", "Wordification (n=3)", "-^", COLORS["word_n3"], 1.6),
        ("cross2_dssd", "Cross2 -> DSSD", "-s", COLORS["dssd"], 1.5),
        ("cross2_ssdpp", "Cross2 -> SSD++", "--d", COLORS["ssdpp"], 1.5),
        ("official_popper", "Popper 5.0 (--noisy)", "-.x", COLORS["popper"], 1.5),
        ("official_metagol", "Metagol (0% noise)", "-*", COLORS["metagol"], 1.5),
        ("relaggs", "RELAGGS", "-p", COLORS["relaggs"], 1.4),
    ]

    # (b) True OS Peak RSS (MB)
    ax = axes[1]
    for m, lbl, sty, col, lw in specs:
        ax.plot(cs, [r[m]["peak_rss_mb"] for r in rows], sty, color=col, lw=lw, label=lbl)
    ax.set_ylim(0, 2200)
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(b) True OS Peak Memory vs. Distractors")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.4)

    # (c) Wall-Clock Runtime (log)
    ax = axes[2]
    for m, lbl, sty, col, lw in specs:
        ax.plot(cs, [max(0.05, r[m]["time_sec"]) for r in rows], sty, color=col, lw=lw, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 130)
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(c) Runtime vs. Distractors (All 12 Methods)")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_true_rss_distractors.png", dpi=220)
    fig.savefig(out_dir / "fig1_true_rss_distractors.pdf")
    plt.close(fig)


def plot_fig2_size_and_fanout(sc: Dict[str, Any], out_dir: Path) -> None:
    n_rows = sc["dataset_size"]
    ns = [r["n_entities"] for r in n_rows]
    m_rows = sc["rows_per_entity"]
    ms = [r["rows_per_entity"] for r in m_rows]

    specs = [
        ("relsq_gnn", "RelSQ-GNN (Ours)", "-H", COLORS["relsq_gnn"], 2.3),
        ("relsq", "RelSQ-Trf (Ours)", "-o", COLORS["relsq"], 2.1),
        ("pyg_rgcn", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.8),
        ("official_nlm", "Official NLM (BB)", "--^", COLORS["nlm"], 1.7),
        ("dilp", "dILP (Rule)", "-.v", COLORS["dilp"], 1.6),
        ("official_syflow", "Official Syflow", ":s", COLORS["syflow"], 1.7),
        ("official_metagol", "Metagol (15s cap)", "-*", COLORS["metagol"], 1.5),
        ("official_popper", "Popper 5.0 (--noisy)", "-.x", COLORS["popper"], 1.5),
        ("cross2_dssd", "Cross2 -> DSSD", "-s", COLORS["dssd"], 1.5),
        ("cross2_ssdpp", "Cross2 -> SSD++", "--d", COLORS["ssdpp"], 1.5),
        ("relaggs", "RELAGGS", "-p", COLORS["relaggs"], 1.4),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))

    # (a) Runtime vs N
    ax = axes[0, 0]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ns, [max(0.05, r[m]["time_sec"]) for r in n_rows], sty, color=col, lw=lw, label=lbl)
    for r in n_rows:
        if r["official_metagol"].get("status") != "ok":
            ax.plot(r["n_entities"], r["official_metagol"]["time_sec"], "X", color="#b71c1c", markersize=8, zorder=6)
    ax.annotate("Metagol 15s\ntimeout", xy=(5000, 15.0), xytext=(5500, 2.2), fontsize=7.3, color="#b71c1c",
                arrowprops={"arrowstyle": "->", "color": "#b71c1c", "lw": 0.9})
    ax.set_yscale("log")
    ax.set_ylim(0.005, 320)
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(a) Runtime Scaling vs. Dataset Size N (3-Table d=2)")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.6)

    # (b) True OS Peak RSS vs N
    ax = axes[0, 1]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ns, [r[m]["peak_rss_mb"] for r in n_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_ylim(200, 3100)
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(b) True OS Peak Memory vs. Dataset Size N")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.6)

    # (c) Runtime vs Rows-per-Entity M
    ax = axes[1, 0]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ms, [max(0.05, r[m]["time_sec"]) for r in m_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 240)
    ax.set_xlabel("Child Rows per Target Entity (M)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(c) Runtime vs. Fan-Out M (RelSQ-Trf O(M²) vs. RelSQ-GNN O(M))")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.6)

    # (d) True OS Peak RSS vs Rows-per-Entity M
    ax = axes[1, 1]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ms, [r[m]["peak_rss_mb"] for r in m_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_ylim(200, 2500)
    ax.set_xlabel("Child Rows per Target Entity (M)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(d) True OS Peak Memory vs. Fan-Out M")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_true_rss_size_and_fanout.png", dpi=220)
    fig.savefig(out_dir / "fig2_true_rss_size_and_fanout.pdf")
    plt.close(fig)


def plot_fig3_coref3way_and_aggregates(exp1: Dict[str, Any], exp2: Dict[str, Any], exp7: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.0), gridspec_kw={"width_ratios": [1.28, 1.0]})

    # Panel (a): Exp 1 + Exp 7 — Shortcut-Free 3-Way Co-Reference (10 seeds, ALL methods!)
    s1 = exp1["summary"]
    s7 = exp7["summary"]
    items1 = [
        ("Cross2->DSSD\n(Rule)", s1["cross2_dssd_hard"], COLORS["dssd"], False),
        ("Cross2->SSD++\n(Rule)", s1["cross2_ssdpp_hard"], COLORS["ssdpp"], False),
        ("RSD d=3\n(Rule)", s1["rsd_d3_hard"], COLORS["rsd"], False),
        ("Popper 5.0\n(Rule)", s1["official_popper_hard"], COLORS["popper"], False),
        ("Metagol\n(Rule)", s1["official_metagol_hard"], COLORS["metagol"], False),
        ("dILP\n(Hard Rule)", s7["dilp_hard"], COLORS["dilp"], False),
        ("RelSQ-Trf Ent\n(Hard Rule)", s1["relsq_entmax_hard"], COLORS["relsq"], False),
        ("RelSQ-Trf SM\n(Hard Rule)", s1["relsq_softmax_hard"], "#29b6f6", False),
        ("RelSQ-GNN\n(Hard, 10/10)", s7["relsq_gnn_hard"], COLORS["relsq_gnn"], False),
        ("Cross3->DSSD\n(6k d Ref.)", s1["cross3_dssd_hard"], COLORS["word_n3"], False),
        ("Official NLM\n(Soft BB)", s7["official_nlm_bb"], COLORS["nlm"], True),
        ("PyG R-GCN\n(Soft BB)", s1["pyg_rgcn_blackbox"], COLORS["rgcn"], True),
        ("PropStar\n(Soft BB)", s1["propstar_blackbox"], COLORS["propstar"], True),
    ]
    x1 = np.arange(len(items1))
    for i, (lbl, st, col, is_bb) in enumerate(items1):
        ax1.bar(
            i,
            st["mean"],
            yerr=st["sd"],
            capsize=2.2,
            color=col,
            hatch="///" if is_bb else "",
            edgecolor="#111111" if ("RelSQ-GNN" in lbl or is_bb) else "none",
            linewidth=0.9 if "RelSQ-GNN" in lbl else 0.7,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
        )
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.axhline(0.1875, color="#555555", ls=":", lw=1.0)
    ax1.axvline(9.5, color="#666666", ls="--", lw=1.0)
    ax1.text(4.5, 0.207, "Hard Symbolic Rule Methods", ha="center", fontsize=8.4, fontweight="bold")
    ax1.text(11.0, 0.207, "Black-Box Ref.", ha="center", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([it[0] for it in items1], rotation=36, ha="right", fontsize=7.3)
    ax1.set_ylim(-0.025, 0.228)
    ax1.set_ylabel("Test WRAcc (Mean ± Sample SD, 10 seeds)")
    ax1.set_title("(a) Shortcut-Free 3-Way Co-Reference: RelSQ-GNN Solves 10/10 Seeds")

    # Panel (b): Exp 2 — Fair Variable-Cardinality Aggregates (10 seeds, ddof=1)
    agg_methods = [
        ("word_n2_tf_hard", "W2-TF -> DSSD (Rule)", COLORS["w2_tf"], False),
        ("relaggs_hard", "RELAGGS (Rule)", COLORS["relaggs"], False),
        ("cond_agg_hard", "Cond-Agg -> DSSD (Rule)", COLORS["cond_agg"], False),
        ("official_popper_hard", "Popper 5.0 (Rule)", COLORS["popper"], False),
        ("relsq_ex_hard", "RelSQ-Ex (Hard Rule)", "#64b5f6", False),
        ("relsq_hybrid_hard", "RelSQ-Hyb (Hard Prolog)", COLORS["relsq_hyb"], False),
        ("relsq_hybrid_soft", "RelSQ-Hyb (Soft BB)", COLORS["relsq_soft"], True),
        ("pyg_rgcn_blackbox", "PyG R-GCN (Soft BB)", COLORS["rgcn"], True),
    ]
    tasks = [("agg_count_var", "Variable-Cardinality COUNT\n(orders: U[5,15]/acct)"), ("agg_avg", "Conditional AVG\n(wire amount avg)")]
    x2 = np.arange(len(tasks))
    w2 = 0.095
    for i, (mkey, lbl, col, is_bb) in enumerate(agg_methods):
        means = [exp2[tk]["summary"][mkey]["mean"] for tk, _ in tasks]
        sds = [exp2[tk]["summary"][mkey]["sd"] for tk, _ in tasks]
        off = (i - (len(agg_methods) - 1) / 2.0) * w2
        ax2.bar(
            x2 + off,
            means,
            width=w2,
            yerr=sds,
            capsize=2.0,
            color=col,
            hatch="///" if is_bb else "",
            edgecolor="#222222" if ("RelSQ-Hyb (Hard" in lbl or is_bb) else "none",
            linewidth=0.75,
            label=lbl,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )
    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.axhline(0.1875, color="#555555", ls=":", lw=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in tasks])
    ax2.set_ylim(-0.02, 0.245)
    ax2.set_ylabel("Test WRAcc (Mean ± Sample SD, 10 seeds)")
    ax2.set_title("(b) Variable-Cardinality Complex Aggregates (Parity Baselines)", pad=52)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_aggregates_and_3way.png", dpi=220)
    fig.savefig(out_dir / "fig3_aggregates_and_3way.pdf")
    plt.close(fig)


def plot_fig4_noise_and_prob_crossover(exp3: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    nr = exp3["noise_regimes"]
    regimes = [
        ("noise_0pct", "0% Noise"),
        ("noise_5pct", "5% Noise"),
        ("noise_15pct", "15% Noise"),
        ("noise_25pct", "25% Noise"),
        ("prob_45_vs_10_n1500", "Prob. Lift\n(45% vs 10%)"),
    ]
    m_specs = [
        ("metagol_hard", "Metagol (Rule)", COLORS["metagol"], False),
        ("popper_hard", "Popper 5.0 (Rule)", COLORS["popper"], False),
        ("w1_ssdpp_hard", "W1->SSD++ (Rule)", COLORS["w1_ssdpp"], False),
        ("x2_dssd_hard", "Cross2->DSSD (Rule)", COLORS["dssd"], False),
        ("x2_ssdpp_hard", "Cross2->SSD++ (Rule)", COLORS["ssdpp"], False),
        ("relsq_hard", "RelSQ-Trf (Hard Prolog)", COLORS["relsq"], False),
        ("rgcn_blackbox", "PyG R-GCN (BB)", COLORS["rgcn"], True),
    ]
    xr = np.arange(len(regimes))
    wr = 0.115
    for i, (mkey, lbl, col, is_bb) in enumerate(m_specs):
        means = [nr[rk]["summary"][mkey]["mean"] for rk, _ in regimes]
        sds = [nr[rk]["summary"][mkey]["sd"] for rk, _ in regimes]
        off = (i - (len(m_specs) - 1) / 2.0) * wr
        ax1.bar(
            xr + off,
            means,
            width=wr,
            yerr=sds,
            capsize=1.8,
            color=col,
            hatch="///" if is_bb else "",
            edgecolor="#222222" if (mkey == "relsq_hard" or is_bb) else "none",
            linewidth=0.75,
            label=lbl,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
        )
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.axvline(3.5, color="#777777", ls="--", lw=1.0)
    ax1.set_xticks(xr)
    ax1.set_xticklabels([lbl for _, lbl in regimes])
    ax1.set_ylim(-0.01, 0.23)
    ax1.set_ylabel("Test WRAcc (Mean ± Sample SD, 10 seeds)")
    ax1.set_title("(a) Label Noise & Probabilistic Risk Cohort (N=1,500, 3-Table d=2)", pad=34)
    ax1.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.0)

    px = exp3["prob_n_crossover"]
    ns = [500, 1500, 5000, 10000]
    curves = [
        ("relsq_hard", "RelSQ-Trf (Hard Prolog)", "-o", COLORS["relsq"], 2.3),
        ("relsq_soft", "RelSQ-Trf (Soft BB)", "--o", COLORS["relsq_soft"], 1.7),
        ("rgcn_blackbox", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.8),
        ("popper_hard", "Popper 5.0 (--noisy, Rule)", "-.x", COLORS["popper"], 1.8),
        ("x2_ssdpp_hard", "Cross2 -> Official SSD++", "--s", COLORS["ssdpp"], 1.7),
    ]
    ax2.axhline(0.0656, color="#444444", ls=":", lw=1.2, label="Theoretical WRAcc Ceiling (0.066)")
    for mkey, lbl, sty, col, lw in curves:
        ys = [px[str(nv)]["summary"][mkey]["mean"] for nv in ns]
        es = [px[str(nv)]["summary"][mkey]["sd"] for nv in ns]
        ax2.errorbar(ns, ys, yerr=es, fmt=sty, color=col, lw=lw, capsize=3, label=lbl)
    ax2.set_xscale("log")
    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(nv) for nv in ns])
    ax2.set_ylim(-0.025, 0.105)
    ax2.set_xlabel("Dataset Size N (log scale)")
    ax2.set_ylabel("Test WRAcc (Mean ± Sample SD, 5 seeds)")
    ax2.set_title("(b) Probabilistic SD (45% vs 10%) Sample-Complexity Crossover", pad=48)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_noise_and_prob_crossover.png", dpi=220)
    fig.savefig(out_dir / "fig4_noise_and_prob_crossover.pdf")
    plt.close(fig)


def plot_fig5_real_and_relbench(exp4: Dict[str, Any], exp9: Dict[str, Any], out_dir: Path) -> None:
    multi_ds = [
        ("trains", "Trains\n(Puzzle)"),
        ("zendo2_noisy", "Zendo2-10%\n(Puzzle)"),
        ("mutagenesis_42", "Mutag-42\n(Multi)"),
        ("mutagenesis_188", "Mutag-188\n(Multi)"),
        ("carcinogenesis", "Carcinog.\n(Multi)"),
        ("imdb_top", "IMDb Top\n(Multi)"),
        ("rel_f1_drivers", "RelBench F1\nDrivers (857)"),
        ("rel_f1_dnf", "RelBench F1\nDNF (4000)"),
    ]
    single_ds = [
        ("breast_cancer", "Breast Ca.\n(569)"),
        ("tic_tac_toe", "Tic-Tac-Toe\n(958)"),
        ("mushroom", "Mushroom\n(8124)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.5), gridspec_kw={"width_ratios": [2.45, 1.0]})

    # Panel (a): Multi-table datasets — Solid bars = ALL Hard Rule learners; markers = Black-Box Ref!
    rule_methods_multi = [
        ("exp4", "dssd_top1_hard", "Cross2->DSSD (Top1)", COLORS["dssd"]),
        ("exp4", "ssdpp_union_hard", "Cross2->SSD++ (List)", COLORS["ssdpp"]),
        ("exp4", "relaggs_hard", "RELAGGS", COLORS["relaggs"]),
        ("exp4", "popper_hard", "Popper 5.0 (ILP)", COLORS["popper"]),
        ("exp9", "syflow_top1_hard", "Official Syflow", COLORS["syflow"]),
        ("exp9", "dilp_hard", "dILP (Hard Prolog)", COLORS["dilp"]),
        ("exp4", "relsq_hyb_hard", "RelSQ-Trf (Hard)", COLORS["relsq_hyb"]),
        ("exp9", "relsq_gnn_1rule_hard", "RelSQ-GNN (Hard)", COLORS["relsq_gnn"]),
    ]
    x1 = np.arange(len(multi_ds))
    w1 = 0.098
    for i, (src, mkey, lbl, col) in enumerate(rule_methods_multi):
        means, sds = [], []
        for dsk, _ in multi_ds:
            s = exp4[dsk]["summary"] if src == "exp4" else exp9[dsk]["summary"]
            if mkey in s:
                means.append(s[mkey]["mean"])
                sds.append(s[mkey]["sd"])
            else:
                means.append(np.nan)
                sds.append(0.0)
        off = (i - (len(rule_methods_multi) - 1) / 2.0) * w1
        ax1.bar(
            x1 + off,
            means,
            width=w1,
            yerr=sds,
            capsize=1.4,
            color=col,
            edgecolor="#111111" if mkey == "relsq_gnn_1rule_hard" else "none",
            linewidth=0.85 if mkey == "relsq_gnn_1rule_hard" else 0.0,
            label=lbl,
            error_kw={"elinewidth": 0.7, "ecolor": "#444444"},
        )

    # Black-Box Classifier Reference markers
    ax1.scatter(x1 - 0.16, [exp4[d]["summary"]["rgcn_bb"]["mean"] for d, _ in multi_ds],
                marker="D", s=30, color=COLORS["rgcn"], edgecolor="white", lw=0.6, zorder=7, label="PyG R-GCN (BB Ref)")
    nlm_xs, nlm_ys = [], []
    for idx_d, (d, _) in enumerate(multi_ds):
        if "nlm_bb" in exp9[d]["summary"]:
            nlm_xs.append(idx_d)
            nlm_ys.append(exp9[d]["summary"]["nlm_bb"]["mean"])
    ax1.scatter(nlm_xs, nlm_ys, marker="s", s=28, color=COLORS["nlm"], edgecolor="white", lw=0.6, zorder=7, label="Official NLM (BB Ref)")
    ax1.scatter(x1 + 0.16, [exp9[d]["summary"]["relsq_gnn_soft_bb"]["mean"] for d, _ in multi_ds],
                marker="*", s=54, color="#00acc1", edgecolor="#111111", lw=0.5, zorder=7, label="RelSQ-GNN Soft (BB Ref)")

    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in multi_ds], fontsize=8.0)
    ax1.set_ylabel("Test WRAcc (Mean ± Sample SD, 5-Fold CV)")
    ax1.set_title("(a) Multi-Table & RelBench F1 Benchmarks (Bars = Hard Rules; Markers = Black-Box Ref.)", pad=48)
    ax1.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.8)

    # Panel (b): Single-table benchmarks — 1-Rule vs Boosted Multi-Rule vs SSD++ vs Syflow vs Black-Box!
    rule_methods_single = [
        ("exp4", "dssd_top1_hard", "DSSD (Top1)", COLORS["dssd"]),
        ("exp4", "ssdpp_union_hard", "SSD++ (Rule List)", COLORS["ssdpp"]),
        ("exp9", "syflow_union_hard", "Syflow (3-Rule)", COLORS["syflow"]),
        ("exp9", "relsq_gnn_1rule_hard", "RelSQ-GNN (1-Rule)", COLORS["relsq_gnn"]),
        ("exp9", "relsq_gnn_boost_union", "RelSQ-GNN (Boost)", COLORS["relsq_boost"]),
    ]
    x2 = np.arange(len(single_ds))
    w2 = 0.15
    for i, (src, mkey, lbl, col) in enumerate(rule_methods_single):
        means = [(exp4 if src == "exp4" else exp9)[d]["summary"][mkey]["mean"] for d, _ in single_ds]
        sds = [(exp4 if src == "exp4" else exp9)[d]["summary"][mkey]["sd"] for d, _ in single_ds]
        off = (i - 2.0) * w2
        ax2.bar(
            x2 + off,
            means,
            width=w2,
            yerr=sds,
            capsize=1.8,
            color=col,
            edgecolor="#111111" if "Boost" in lbl else "none",
            linewidth=0.8 if "Boost" in lbl else 0.0,
            label=lbl,
            error_kw={"elinewidth": 0.8, "ecolor": "#444444"},
        )
    ax2.scatter(x2 - 0.12, [exp4[d]["summary"]["rgcn_bb"]["mean"] for d, _ in single_ds],
                marker="D", s=34, color=COLORS["rgcn"], edgecolor="white", lw=0.6, zorder=7, label="PyG R-GCN (BB)")
    ax2.scatter(x2 + 0.12, [exp4[d]["summary"]["relsq_ex_soft_bb"]["mean"] for d, _ in single_ds],
                marker="*", s=56, color="#00acc1", edgecolor="#111111", lw=0.5, zorder=7, label="RelSQ Soft (BB)")

    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in single_ds], fontsize=8.3)
    ax2.set_ylim(0.0, 0.285)
    ax2.set_title("(b) Single-Table SD: 1-Rule vs. Boosted vs. BB", pad=56)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_real_and_relbench_hard_vs_bb.png", dpi=220)
    fig.savefig(out_dir / "fig5_real_and_relbench_hard_vs_bb.pdf")
    plt.close(fig)


def plot_fig6_windsor_dfd_and_mdl(exp5: Dict[str, Any], sc: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # (a) Windsor Housing Correlation EMM vs DFD Random-Subgroup Null Baseline
    dirs = [("abs", "Two-Sided (|r_in - r_out|)"), ("lower", "Weakened (r_out - r_in)"), ("higher", "Strengthened (r_in - r_out)")]
    xd = np.arange(len(dirs))
    wd = 0.17
    emms = [
        ("dfd_null_mean", "DFD Null Mean (Random)", COLORS["null"], False),
        ("word_n2", "Wordification (n=2)", COLORS["w2_tf"], False),
        ("relsq_hard", "RelSQ (Hard Prolog Rule)", COLORS["relsq"], False),
        ("relsq_soft", "RelSQ (Soft Network)", COLORS["relsq_soft"], True),
    ]
    for i, (mkey, lbl, col, is_bb) in enumerate(emms):
        means = [exp5[dk]["summary"][mkey]["mean"] for dk, _ in dirs]
        sds = [exp5[dk]["summary"][mkey]["sd"] for dk, _ in dirs]
        off = (i - 1.5) * wd
        ax1.bar(
            xd + off,
            means,
            width=wd,
            yerr=sds,
            capsize=2.2,
            color=col,
            hatch="///" if is_bb else "",
            edgecolor="#222222" if ("RelSQ" in lbl) else "none",
            linewidth=0.75,
            label=lbl,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
        )
    for j, (dk, _) in enumerate(dirs):
        p95 = exp5[dk]["summary"]["dfd_null_p95"]["mean"]
        ax1.hlines(p95, j - 0.38, j + 0.38, colors="#b71c1c", linestyles="--", lw=1.4,
                   label="DFD 95th Percentile (Null Threshold)" if j == 0 else None)
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(xd)
    ax1.set_xticklabels([lbl for _, lbl in dirs])
    ax1.set_ylabel("Test EMM Score (Mean ± Sample SD, 5-Fold CV)")
    ax1.set_title("(a) Windsor Housing EMM vs. DFD Randomization Null (p > 0.08)", pad=46)
    ax1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.0)

    # (b) Rule Budget K_max on Planted K*=2 (ALL Methods including RelSQ-GNN + Boosted MDL!)
    k_rows = sc["rule_budget"]
    ks = [r["k_budget"] for r in k_rows]
    ax2.axhline(2, color="#222222", ls=":", lw=1.5, label="True Planted K* = 2")
    ax2.plot(ks, [r["cross2_dssd"]["k_found"] + 0.08 for r in k_rows], "-^", color=COLORS["dssd"], label="Cross2 -> Official DSSD (No MDL)")
    ax2.plot(ks, [r["relsq_fixed_k"]["k_found"] - 0.08 for r in k_rows], "--s", color=COLORS["word_n3"], label="Fixed-K RelSQ-Trf (No MDL)")
    ax2.plot(ks, [r["cross2_ssdpp"]["k_found"] for r in k_rows], "--d", color=COLORS["ssdpp"], label="Cross2 -> Official SSD++ (List)")
    ax2.plot(ks, [r["relsq_gnn_boost_mdl"]["k_found"] for r in k_rows], "-H", color=COLORS["relsq_gnn"], lw=2.5, markersize=6.5, label="RelSQ-GNN + Boosted MDL (Exact K*=2!)")
    ax2.plot(ks, [r["relsq_mdl"]["k_found"] for r in k_rows], "-o", color=COLORS["relsq"], lw=1.8, label="RelSQ-Trf + MDL (Conservative)")
    ax2.plot(ks, [r["w1_ssdpp"]["k_found"] for r in k_rows], ":x", color=COLORS["w1_ssdpp"], lw=1.8, label="W1 -> Official SSD++ (Lost Co-Ref)")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.35, 5.6)
    ax2.set_xlabel("Rule Search Budget (K_max)")
    ax2.set_ylabel("Discovered Rules (K_hat)")
    ax2.set_title("(b) Rule-Budget Control on Planted K*=2 (All Methods)", pad=52)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.7)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_windsor_emm_dfd_and_mdl.png", dpi=220)
    fig.savefig(out_dir / "fig6_windsor_emm_dfd_and_mdl.pdf")
    plt.close(fig)


def plot_fig7_segs_genomics(exp8: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 4.9))

    methods = [
        ("segs_hard", "SEGS\n(2008)", COLORS["segs"], False),
        ("hedwig_hard", "Official\nHedwig", COLORS["hedwig"], False),
        ("cross2_dssd_hard", "Cross2->\nDSSD", COLORS["dssd"], False),
        ("cross2_ssdpp_hard", "Cross2->\nSSD++", COLORS["ssdpp"], False),
        ("popper_hard", "Popper\n5.0", COLORS["popper"], False),
        ("syflow_hard", "Official\nSyflow", COLORS["syflow"], False),
        ("dilp_hard", "dILP\n(Hard)", COLORS["dilp"], False),
        ("relsq_trf_hard", "RelSQ-Trf\n(Hard)", COLORS["relsq"], False),
        ("relsq_gnn_hard", "RelSQ-GNN\n(Hard)", COLORS["relsq_gnn"], False),
        ("nlm_bb", "Official\nNLM (BB)", COLORS["nlm"], True),
        ("rgcn_bb", "PyG\nR-GCN (BB)", COLORS["rgcn"], True),
    ]

    for ax, tkey, title in [
        (ax1, "segs_ontology_intersect", "(a) SEGS Task A: GO is_a Ancestor ∩ KEGG Pathway (Ontology Intersect)"),
        (ax2, "segs_ppi_relational", "(b) SEGS Task B: Multi-Hop PPI Co-Reference + Partner Count >= 2"),
    ]:
        s = exp8[tkey]["summary"]
        xs = np.arange(len(methods))
        for i, (mkey, lbl, col, is_bb) in enumerate(methods):
            st = s[mkey]
            ax.bar(
                i,
                st["mean"],
                yerr=st["sd"],
                capsize=2.2,
                color=col,
                hatch="///" if is_bb else "",
                edgecolor="#111111" if ("RelSQ-GNN" in lbl or is_bb) else "none",
                linewidth=0.9 if "RelSQ-GNN" in lbl else 0.7,
                error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
            )
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.axvline(8.5, color="#666666", ls="--", lw=1.0)
        ymax = 0.165 if tkey == "segs_ppi_relational" else 0.118
        ax.set_ylim(-0.022, ymax)
        ax.text(4.0, ymax * 0.90, "Hard Symbolic / Ontology Rules", ha="center", fontsize=8.3, fontweight="bold")
        ax.text(9.5, ymax * 0.90, "Black-Box", ha="center", fontsize=8.3, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([m[1] for m in methods], rotation=30, ha="right", fontsize=7.6)
        ax.set_ylabel("Test WRAcc (Mean ± Sample SD, 10 seeds)")
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_segs_genomics_benchmark.png", dpi=220)
    fig.savefig(out_dir / "fig7_segs_genomics_benchmark.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("results/rigorous"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/rigorous/figures"))
    args = parser.parse_args()

    _setup_rc()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exp1 = json.loads((args.in_dir / "exp1_coref_3way.json").read_text())
    exp2 = json.loads((args.in_dir / "exp2_aggregates_fair.json").read_text())
    exp3 = json.loads((args.in_dir / "exp3_prob_sd_and_noise.json").read_text())
    exp4 = json.loads((args.in_dir / "exp4_real_and_relbench.json").read_text())
    exp5 = json.loads((args.in_dir / "exp5_windsor_emm_dfd.json").read_text())
    exp6 = json.loads((args.in_dir / "exp6_true_rss_scaling.json").read_text())
    exp7 = json.loads((args.in_dir / "exp7_relsq_gnn_neurosym_coref3.json").read_text())
    exp8 = json.loads((args.in_dir / "exp8_segs_genomics.json").read_text())
    exp9 = json.loads((args.in_dir / "exp9_relsq_gnn_and_neurosym_real.json").read_text())
    exp10 = json.loads((args.in_dir / "exp10_relsq_gnn_neurosym_scaling.json").read_text())

    sc = _merge_scaling(exp6, exp10)

    plot_fig1_distractors(sc, args.out_dir)
    plot_fig2_size_and_fanout(sc, args.out_dir)
    plot_fig3_coref3way_and_aggregates(exp1, exp2, exp7, args.out_dir)
    plot_fig4_noise_and_prob_crossover(exp3, args.out_dir)
    plot_fig5_real_and_relbench(exp4, exp9, args.out_dir)
    plot_fig6_windsor_dfd_and_mdl(exp5, sc, args.out_dir)
    plot_fig7_segs_genomics(exp8, args.out_dir)
    print(f"Saved ALL 7 updated all-algorithm figures to {args.out_dir}")


if __name__ == "__main__":
    main()
