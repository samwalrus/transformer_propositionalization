#!/usr/bin/env python3
"""Generate all 6 publication-quality, all-algorithm figures from results/rigorous/*.json.

Every panel compares ALL applicable algorithms (official upstream implementations + RelSQ),
uses sample SD (ddof=1) error bars, separates Hard Extracted Symbolic Rules from Black-Box
Classifier References visually, and uses true OS peak RSS (ru_maxrss) for memory plots.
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
    "relsq_mdl": "#0f9d58",
    "relsq_soft": "#4fc3f7",
    "rgcn": "#8e24aa",
    "propstar": "#ba68c8",
    "dssd": "#d81b60",
    "ssdpp": "#5d4037",
    "w1_ssdpp": "#9e9e9e",
    "w2_tf": "#f4b400",
    "word_n3": "#e53935",
    "relaggs": "#00897b",
    "cond_agg": "#fb8c00",
    "rsd": "#6d4c41",
    "popper": "#37474f",
    "metagol": "#b71c1c",
    "null": "#78909c",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.4,
            "axes.labelsize": 9.4,
            "legend.fontsize": 7.5,
            "lines.linewidth": 1.85,
            "lines.markersize": 5.2,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_fig1_distractors(exp6: Dict[str, Any], out_dir: Path) -> None:
    rows = exp6["distractors"]
    cs = [r["n_distractors"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2))

    # (a) Feature / Token Vocabulary Dim
    ax = axes[0]
    ax.plot(cs, [r["word_n3"]["feature_dim"] for r in rows], "-^", color=COLORS["word_n3"], label="Wordification (n=3)")
    ax.plot(cs, [r["cross2_dssd"]["feature_dim"] for r in rows], "-s", color=COLORS["dssd"], label="Cross2 -> DSSD / SSD++")
    ax.plot(cs, [r["cond_agg"]["feature_dim"] for r in rows], "--P", color=COLORS["cond_agg"], label="Cond-Agg -> DSSD")
    ax.plot(cs, [r["relaggs"]["feature_dim"] for r in rows], "-p", color=COLORS["relaggs"], label="RELAGGS")
    ax.plot(cs, [r["relsq"]["feature_dim"] for r in rows], "-o", color=COLORS["relsq"], lw=2.3, label="RelSQ / R-GCN / PropStar Vocab")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Feature / Token Vocabulary Size (log)")
    ax.set_title("(a) Vocabulary & Feature Dimensionality")
    ax.legend(frameon=False, loc="upper left")

    # (b) True OS Peak RSS (MB) — ALL 10 algorithms!
    ax = axes[1]
    rss_specs = [
        ("relsq", "RelSQ (Ours)", "-o", COLORS["relsq"], 2.3),
        ("pyg_rgcn", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.9),
        ("word_n3", "Wordification (n=3)", "-^", COLORS["word_n3"], 1.8),
        ("cross2_dssd", "Cross2 -> DSSD", "-s", COLORS["dssd"], 1.6),
        ("cross2_ssdpp", "Cross2 -> SSD++", "--d", COLORS["ssdpp"], 1.6),
        ("cond_agg", "Cond-Agg -> DSSD", ":P", COLORS["cond_agg"], 1.6),
        ("relaggs", "RELAGGS", "-p", COLORS["relaggs"], 1.6),
        ("official_popper", "Popper 5.0 (--noisy)", "-.x", COLORS["popper"], 1.6),
        ("official_metagol", "Metagol (0% noise)", "-*", COLORS["metagol"], 1.6),
        ("propstar", "PropStar (BB)", "--v", COLORS["propstar"], 1.5),
    ]
    for m, lbl, sty, col, lw in rss_specs:
        ax.plot(cs, [r[m]["peak_rss_mb"] for r in rows], sty, color=col, lw=lw, label=lbl)
    ax.set_ylim(0, 1480)
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(b) True OS Peak Memory vs. Distractors")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.9)

    # (c) Wall-Clock Runtime (log) — ALL 10 algorithms!
    ax = axes[2]
    for m, lbl, sty, col, lw in rss_specs:
        ax.plot(cs, [max(0.05, r[m]["time_sec"]) for r in rows], sty, color=col, lw=lw, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.006, 95)
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(c) Runtime vs. Distractors (All Methods)")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_true_rss_distractors.png", dpi=220)
    fig.savefig(out_dir / "fig1_true_rss_distractors.pdf")
    plt.close(fig)


def plot_fig2_size_and_fanout(exp6: Dict[str, Any], out_dir: Path) -> None:
    n_rows = exp6["dataset_size"]
    ns = [r["n_entities"] for r in n_rows]
    m_rows = exp6["rows_per_entity"]
    ms = [r["rows_per_entity"] for r in m_rows]

    specs = [
        ("relsq", "RelSQ (Ours)", "-o", COLORS["relsq"], 2.3),
        ("pyg_rgcn", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.9),
        ("official_metagol", "Metagol (0% noise, 15s cap)", "-*", COLORS["metagol"], 1.7),
        ("official_popper", "Popper 5.0 (--noisy)", "-.x", COLORS["popper"], 1.6),
        ("cross2_dssd", "Cross2 -> DSSD", "-s", COLORS["dssd"], 1.6),
        ("cross2_ssdpp", "Cross2 -> SSD++", "--d", COLORS["ssdpp"], 1.6),
        ("cond_agg", "Cond-Agg -> DSSD", ":P", COLORS["cond_agg"], 1.6),
        ("relaggs", "RELAGGS", "-p", COLORS["relaggs"], 1.6),
        ("propstar", "PropStar (BB)", "--v", COLORS["propstar"], 1.5),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8))

    # (a) Runtime vs N
    ax = axes[0, 0]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ns, [max(0.05, r[m]["time_sec"]) for r in n_rows], sty, color=col, lw=lw, label=lbl)
    for r in n_rows:
        if r["official_metagol"].get("status") != "ok":
            ax.plot(r["n_entities"], r["official_metagol"]["time_sec"], "X", color="#b71c1c", markersize=8, zorder=6)
    ax.annotate("Metagol 15s\ntimeout", xy=(5000, 15.0), xytext=(5600, 3.2), fontsize=7.5, color="#b71c1c",
                arrowprops={"arrowstyle": "->", "color": "#b71c1c", "lw": 0.9})
    ax.set_yscale("log")
    ax.set_ylim(0.006, 220)
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(a) Runtime Scaling vs. Dataset Size N (3-Table d=2)")
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=7.1)

    # (b) True OS Peak RSS vs N
    ax = axes[0, 1]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ns, [r[m]["peak_rss_mb"] for r in n_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(b) True OS Peak Memory vs. Dataset Size N")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.1)

    # (c) Runtime vs Rows-per-Entity M (O(M^2) vs O(M)!)
    ax = axes[1, 0]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ms, [max(0.05, r[m]["time_sec"]) for r in m_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.04, 180)
    ax.set_xlabel("Child Rows per Target Entity (M)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(c) Runtime vs. Rows-per-Entity M (Attention O(M²) vs. R-GCN O(M))")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.1)

    # (d) True OS Peak RSS vs Rows-per-Entity M
    ax = axes[1, 1]
    for m, lbl, sty, col, lw in specs:
        ax.plot(ms, [r[m]["peak_rss_mb"] for r in m_rows], sty, color=col, lw=lw, label=lbl)
    ax.set_xlabel("Child Rows per Target Entity (M)")
    ax.set_ylabel("True OS Peak RSS (MB)")
    ax.set_title("(d) True OS Peak Memory vs. Rows-per-Entity M")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.1)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_true_rss_size_and_fanout.png", dpi=220)
    fig.savefig(out_dir / "fig2_true_rss_size_and_fanout.pdf")
    plt.close(fig)


def plot_fig3_coref3way_and_aggregates(exp1: Dict[str, Any], exp2: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Exp 1 — True 3-Way Hard-Negative Co-Reference (10 seeds, ddof=1)
    s1 = exp1["summary"]
    items1 = [
        ("Cross2->DSSD\n(Rule)", s1["cross2_dssd_hard"], COLORS["dssd"], False),
        ("Cross2->SSD++\n(Rule)", s1["cross2_ssdpp_hard"], COLORS["ssdpp"], False),
        ("Cross3->DSSD\n(Rule, 6k d)", s1["cross3_dssd_hard"], COLORS["word_n3"], False),
        ("RSD d=3\n(Rule)", s1["rsd_d3_hard"], COLORS["rsd"], False),
        ("Popper 5.0\n(Rule)", s1["official_popper_hard"], COLORS["popper"], False),
        ("Metagol\n(Rule)", s1["official_metagol_hard"], COLORS["metagol"], False),
        ("RelSQ-Ent\n(Hard Rule)", s1["relsq_entmax_hard"], COLORS["relsq"], False),
        ("RelSQ-SM\n(Hard Rule)", s1["relsq_softmax_hard"], "#29b6f6", False),
        ("RelSQ-Ent\n(Soft BB)", s1["relsq_entmax_soft"], COLORS["relsq_soft"], True),
        ("PyG R-GCN\n(Soft BB)", s1["pyg_rgcn_blackbox"], COLORS["rgcn"], True),
        ("PropStar\n(Soft BB)", s1["propstar_blackbox"], COLORS["propstar"], True),
    ]
    x1 = np.arange(len(items1))
    for i, (lbl, st, col, is_bb) in enumerate(items1):
        ax1.bar(
            i,
            st["mean"],
            yerr=st["sd"],
            capsize=2.5,
            color=col,
            hatch="///" if is_bb else "",
            edgecolor="#222222" if ("RelSQ" in lbl or is_bb) else "none",
            linewidth=0.7,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.axhline(0.1875, color="#555555", ls=":", lw=1.0)
    ax1.axvline(7.5, color="#666666", ls="--", lw=1.0)
    ax1.text(3.5, 0.205, "Symbolic Rule Methods", ha="center", fontsize=8.5, fontweight="bold")
    ax1.text(9.0, 0.205, "Black-Box Ref.", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([it[0] for it in items1], rotation=35, ha="right", fontsize=7.6)
    ax1.set_ylim(-0.025, 0.225)
    ax1.set_ylabel("Test WRAcc (Mean ± Sample SD, 10 seeds)")
    ax1.set_title("(a) Shortcut-Free 3-Way Co-Reference (n=2 Provably Fails)")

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
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_aggregates_and_3way.png", dpi=220)
    fig.savefig(out_dir / "fig3_aggregates_and_3way.pdf")
    plt.close(fig)


def plot_fig4_noise_and_prob_crossover(exp3: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Noise sweep + Prob 45% vs 10% at N=1500 (10 seeds, ddof=1)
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
        ("relsq_hard", "RelSQ (Hard Prolog)", COLORS["relsq"], False),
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
    ax1.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2)

    # Panel (b): Probabilistic SD (45% vs 10%) Sample-Complexity Crossover across N!
    px = exp3["prob_n_crossover"]
    ns = [500, 1500, 5000, 10000]
    curves = [
        ("relsq_hard", "RelSQ (Hard Prolog Rule)", "-o", COLORS["relsq"], 2.3),
        ("relsq_soft", "RelSQ (Soft Network BB)", "--o", COLORS["relsq_soft"], 1.7),
        ("rgcn_blackbox", "PyG R-GCN (BB)", "-D", COLORS["rgcn"], 1.8),
        ("popper_hard", "Popper 5.0 (--noisy, Rule)", "-.x", COLORS["popper"], 1.8),
        ("x2_ssdpp_hard", "Cross2 -> Official SSD++ (Rule)", "--s", COLORS["ssdpp"], 1.7),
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
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_noise_and_prob_crossover.png", dpi=220)
    fig.savefig(out_dir / "fig4_noise_and_prob_crossover.pdf")
    plt.close(fig)


def plot_fig5_real_and_relbench(exp4: Dict[str, Any], out_dir: Path) -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [2.4, 1.0]})

    # Panel (a): Multi-table datasets — Solid bars = Hard Extracted Rules, Overlaid markers = Black-Box Ref!
    rule_methods_multi = [
        ("dssd_top1_hard", "Cross2->DSSD (Top1)", COLORS["dssd"]),
        ("ssdpp_union_hard", "Cross2->SSD++ (List)", COLORS["ssdpp"]),
        ("relaggs_hard", "RELAGGS", COLORS["relaggs"]),
        ("cond_agg_hard", "Cond-Agg->DSSD", COLORS["cond_agg"]),
        ("popper_hard", "Popper 5.0 (ILP)", COLORS["popper"]),
        ("relsq_ex_hard", "RelSQ-Ex (Hard Rule)", "#64b5f6"),
        ("relsq_hyb_hard", "RelSQ-Hyb (Hard Prolog)", COLORS["relsq_hyb"]),
    ]
    x1 = np.arange(len(multi_ds))
    w1 = 0.112
    for i, (mkey, lbl, col) in enumerate(rule_methods_multi):
        means, sds = [], []
        for dsk, _ in multi_ds:
            s = exp4[dsk]["summary"]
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
            capsize=1.6,
            color=col,
            edgecolor="#111111" if mkey == "relsq_hyb_hard" else "none",
            linewidth=0.85 if mkey == "relsq_hyb_hard" else 0.0,
            label=lbl,
            error_kw={"elinewidth": 0.75, "ecolor": "#444444"},
        )

    # Overlay Black-Box Classifier Reference markers cleanly (never confused with rule bars!)
    ax1.scatter(x1 - 0.15, [exp4[d]["summary"]["rgcn_bb"]["mean"] for d, _ in multi_ds],
                marker="D", s=34, color=COLORS["rgcn"], edgecolor="white", lw=0.6, zorder=7, label="PyG R-GCN (Black-Box Ref)")
    ax1.scatter(x1 + 0.15, [exp4[d]["summary"]["relsq_hyb_soft_bb"]["mean"] for d, _ in multi_ds],
                marker="*", s=58, color="#00acc1", edgecolor="#111111", lw=0.5, zorder=7, label="RelSQ-Hyb Soft (Black-Box Ref)")

    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in multi_ds], fontsize=8.1)
    ax1.set_ylabel("Test WRAcc (Mean ± Sample SD, 5-Fold CV)")
    ax1.set_title("(a) Multi-Table Relational & RelBench F1 Benchmarks (Bars = Hard Rules; Markers = Black-Box Ref.)", pad=40)
    ax1.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2)

    # Panel (b): Single-table benchmarks — Clearly showing Hard Rules vs Black-Box Classifiers!
    rule_methods_single = [
        ("dssd_top1_hard", "DSSD (Top1 Rule)", COLORS["dssd"]),
        ("ssdpp_union_hard", "SSD++ (Rule List)", COLORS["ssdpp"]),
        ("relsq_ex_hard", "RelSQ (Hard 1-Rule)", COLORS["relsq"]),
    ]
    x2 = np.arange(len(single_ds))
    w2 = 0.22
    for i, (mkey, lbl, col) in enumerate(rule_methods_single):
        means = [exp4[d]["summary"][mkey]["mean"] for d, _ in single_ds]
        sds = [exp4[d]["summary"][mkey]["sd"] for d, _ in single_ds]
        off = (i - 1.0) * w2
        ax2.bar(
            x2 + off,
            means,
            width=w2,
            yerr=sds,
            capsize=2.0,
            color=col,
            edgecolor="#111111" if mkey == "relsq_ex_hard" else "none",
            linewidth=0.85 if mkey == "relsq_ex_hard" else 0.0,
            label=lbl,
            error_kw={"elinewidth": 0.85, "ecolor": "#444444"},
        )
    ax2.scatter(x2 - 0.14, [exp4[d]["summary"]["rgcn_bb"]["mean"] for d, _ in single_ds],
                marker="D", s=38, color=COLORS["rgcn"], edgecolor="white", lw=0.6, zorder=7, label="PyG R-GCN (BB)")
    ax2.scatter(x2, [exp4[d]["summary"]["propstar_bb"]["mean"] for d, _ in single_ds],
                marker="^", s=42, color=COLORS["propstar"], edgecolor="#222222", lw=0.5, zorder=7, label="PropStar (BB)")
    ax2.scatter(x2 + 0.14, [exp4[d]["summary"]["relsq_ex_soft_bb"]["mean"] for d, _ in single_ds],
                marker="*", s=64, color="#00acc1", edgecolor="#111111", lw=0.5, zorder=7, label="RelSQ Soft (BB)")

    ax2.axhline(0.0, color="#333333", lw=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in single_ds], fontsize=8.4)
    ax2.set_ylim(0.0, 0.285)
    ax2.set_title("(b) Single-Table SD: Hard Rules vs. Black-Box Ceiling", pad=40)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.1)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_real_and_relbench_hard_vs_bb.png", dpi=220)
    fig.savefig(out_dir / "fig5_real_and_relbench_hard_vs_bb.pdf")
    plt.close(fig)


def plot_fig6_windsor_dfd_and_mdl(exp5: Dict[str, Any], exp6: Dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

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
    # Mark DFD 95th percentile threshold per direction!
    for j, (dk, _) in enumerate(dirs):
        p95 = exp5[dk]["summary"]["dfd_null_p95"]["mean"]
        ax1.hlines(p95, j - 0.38, j + 0.38, colors="#b71c1c", linestyles="--", lw=1.4,
                   label="DFD 95th Percentile (Null Threshold)" if j == 0 else None)
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_xticks(xd)
    ax1.set_xticklabels([lbl for _, lbl in dirs])
    ax1.set_ylabel("Test EMM Score (Mean ± Sample SD, 5-Fold CV)")
    ax1.set_title("(a) Windsor Housing EMM vs. DFD Randomization Null (p > 0.08)", pad=46)
    ax1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.2)

    # (b) Rule Budget K_max on Planted K*=2 (Exp 6 Axis 4)
    k_rows = exp6["rule_budget"]
    ks = [r["k_budget"] for r in k_rows]
    ax2.axhline(2, color="#333333", ls=":", lw=1.4, label="True Planted K* = 2")
    ax2.plot(ks, [r["cross2_dssd"]["k_found"] + 0.08 for r in k_rows], "-^", color=COLORS["dssd"], label="Cross2 -> Official DSSD (No MDL)")
    ax2.plot(ks, [r["relsq_fixed_k"]["k_found"] - 0.08 for r in k_rows], "--s", color=COLORS["word_n3"], label="Fixed-K RelSQ (No MDL)")
    ax2.plot(ks, [r["cross2_ssdpp"]["k_found"] for r in k_rows], "--d", color=COLORS["ssdpp"], label="Cross2 -> Official RuleList SSD++")
    ax2.plot(ks, [r["relsq_mdl"]["k_found"] for r in k_rows], "-o", color=COLORS["relsq_mdl"], lw=2.3, label="RelSQ + MDL Stopping (Ours)")
    ax2.plot(ks, [r["w1_ssdpp"]["k_found"] for r in k_rows], ":x", color=COLORS["w1_ssdpp"], lw=2.0, label="W1 -> Official SSD++ (Lost Co-Ref)")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.35, 5.6)
    ax2.set_xlabel("Rule Search Budget (K_max)")
    ax2.set_ylabel("Discovered Rules (K_hat)")
    ax2.set_title("(b) Rule-Budget Control on Planted K*=2 (All Methods)", pad=46)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.1)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_windsor_emm_dfd_and_mdl.png", dpi=220)
    fig.savefig(out_dir / "fig6_windsor_emm_dfd_and_mdl.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("results/rigorous"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/rigorous/figures"))
    args = parser.parse_args()

    _setup_rc()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exp6 = json.loads((args.in_dir / "exp6_true_rss_scaling.json").read_text())
    exp2 = json.loads((args.in_dir / "exp2_aggregates_fair.json").read_text())
    exp3 = json.loads((args.in_dir / "exp3_prob_sd_and_noise.json").read_text())
    exp4 = json.loads((args.in_dir / "exp4_real_and_relbench.json").read_text())
    exp5 = json.loads((args.in_dir / "exp5_windsor_emm_dfd.json").read_text())

    plot_fig1_distractors(exp6, args.out_dir)
    plot_fig2_size_and_fanout(exp6, args.out_dir)
    plot_fig4_noise_and_prob_crossover(exp3, args.out_dir)
    plot_fig5_real_and_relbench(exp4, args.out_dir)
    plot_fig6_windsor_dfd_and_mdl(exp5, exp6, args.out_dir)

    exp1_p = args.in_dir / "exp1_coref_3way.json"
    if exp1_p.exists():
        exp1 = json.loads(exp1_p.read_text())
        plot_fig3_coref3way_and_aggregates(exp1, exp2, args.out_dir)
        print(f"Saved ALL 6 rigorous all-algorithm figures to {args.out_dir}")
    else:
        print(f"Saved 5 figures (waiting for exp1_coref_3way.json for fig3) to {args.out_dir}")


if __name__ == "__main__":
    main()
