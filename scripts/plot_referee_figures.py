"""Generate museum-grade conference & monograph figures for Suite B2, C, and D."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rigorous"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 200,
    }
)


def plot_fig_c2_high_c_and_aggregates() -> None:
    b2 = json.load(open(RES / "exp12_suite_B2.json"))
    sc = json.load(open(RES / "exp12_suite_C.json"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

    # Panel (a): High-C 3-way Peak OS RSS (MB)
    rows = b2["high_c_3way"]
    cs = [r["C"] for r in rows]
    rss_c3 = [r["cross3_dssd"]["peak_rss_mb"] for r in rows]
    rss_gnn = [r["relsq_gnn"]["peak_rss_mb"] for r in rows]
    t_c3 = [r["cross3_dssd"]["time_sec"] for r in rows]
    t_gnn = [r["relsq_gnn"]["time_sec"] for r in rows]
    feat_c3 = [r["cross3_dssd"].get("n_features", 0) for r in rows]

    ax = axes[0]
    ax.plot(cs, rss_c3, "o-", color="#d95f02", lw=2.2, ms=6.5, label="Cross3 -> DSSD (OS RSS)")
    ax.plot(cs, rss_gnn, "s-", color="#1b9e77", lw=2.2, ms=6.5, label="RelSQ-GNN (OS RSS)")
    for c, r3, f3 in zip(cs, rss_c3, feat_c3):
        if f3:
            lbl = f"{f3/1000:.0f}k (cap)" if f3 >= 10000 else f"{f3:,}"
            dx = 8 if c == 2 else 0
            ax.annotate(lbl, (c, r3), textcoords="offset points", xytext=(dx, 8), ha="center", fontsize=7.5, color="#a64400")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Isolated-Subprocess Peak OS RSS (MB)")
    ax.set_title("(a) 3-Table Parity: Peak RAM vs. Width C")
    ax.set_xticks(cs)
    ax.set_xlim(0.5, 25.5)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel (b): High-C 3-way Wall-Clock Time (s)
    ax = axes[1]
    ax.plot(cs, t_c3, "o-", color="#d95f02", lw=2.2, ms=6.5, label="Cross3 -> DSSD (Time)")
    ax.plot(cs, t_gnn, "s-", color="#1b9e77", lw=2.2, ms=6.5, label="RelSQ-GNN (Time)")
    for c, r3 in zip(cs, rows):
        st = r3["cross3_dssd"].get("status")
        if st == "timeout":
            ax.annotate("TIMEOUT", (c, r3["cross3_dssd"]["time_sec"]), textcoords="offset points", xytext=(-4, -13), ha="center", fontsize=7.5, fontweight="bold", color="#b2182b")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Uncontended CPU Wall-Clock Time (s)")
    ax.set_title("(b) 3-Table Parity: Runtime vs. Width C")
    ax.set_xticks(cs)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel (c): Exp 3 (Suite C) Variable-Card COUNT vs COUNT-Unsolvable Continuous AVG
    ax = axes[2]
    methods = [
        ("word_n2_tf_dssd", "Word-n2 TF\n-> DSSD", "#7570b3"),
        ("relaggs_dssd", "RELAGGS\n(Uncond.)", "#e7298a"),
        ("cond_agg_dssd", "Cond-Agg\n-> DSSD", "#66a61e"),
        ("relsq_gnn_hard", "RelSQ-GNN\n(Hard Prolog)", "#1b9e77"),
        ("relsq_gnn_soft", "RelSQ-GNN\n(Cat. Soft BB)", "#666666"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    cnt_m = [sc["agg_var_count"][k]["mean"] for k, _, _ in methods]
    cnt_s = [sc["agg_var_count"][k]["sd"] for k, _, _ in methods]
    avg_m = [sc["agg_true_avg"][k]["mean"] for k, _, _ in methods]
    avg_s = [sc["agg_true_avg"][k]["sd"] for k, _, _ in methods]

    ax.bar(x - w / 2, cnt_m, w, yerr=cnt_s, capsize=3, color="#377eb8", edgecolor="#222", lw=0.6, label="Var.-Card. COUNT")
    ax.bar(x + w / 2, avg_m, w, yerr=avg_s, capsize=3, color="#ff7f00", edgecolor="#222", lw=0.6, label="COUNT-Unsolvable AVG")
    ax.axhline(0.1875, ls="--", color="#444", lw=1.0, label="Ceiling (0.1875)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=8.0)
    ax.set_ylabel("Test WRAcc (10 seeds, Mean ± SD)")
    ax.set_ylim(-0.015, 0.258)
    ax.set_title("(c) Filtered COUNT vs. Continuous AVG")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.6, ncol=1)

    fig.tight_layout()
    out = FIGS / "fig_c2_high_c_crossover_and_aggregates.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig_c3_noise_and_prob_parity() -> None:
    sd = json.load(open(RES / "exp12_suite_D.json"))
    e3a_old = json.load(open(RES / "exp3_prob_sd_and_noise.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel (a): Exp 3a Noise (0..25%) + Prob (45 vs 10%) at N=1,500
    ax = axes[0]
    regimes = ["noise_0", "noise_5", "noise_15", "noise_25", "prob_45_10"]
    old_map = {
        "noise_0": "noise_0pct",
        "noise_5": "noise_5pct",
        "noise_15": "noise_15pct",
        "noise_25": "noise_25pct",
        "prob_45_10": "prob_45_vs_10_n1500",
    }
    xlabels = ["0% Noise", "5% Noise", "15% Noise", "25% Noise", "Prob.\n(45 vs 10%)"]
    x = np.arange(len(regimes))

    # Cross2->DSSD from exp3_prob_sd_and_noise.json (same generator & seeds 42..51)
    dssd_m, dssd_s = [], []
    for r in regimes:
        cand = e3a_old["noise_regimes"][old_map[r]]["summary"]["x2_dssd_hard"]
        dssd_m.append(cand["mean"])
        dssd_s.append(cand["sd"])

    gnn_m = [sd["exp3a_noise"][r]["relsq_gnn_hard"]["mean"] for r in regimes]
    gnn_s = [sd["exp3a_noise"][r]["relsq_gnn_hard"]["sd"] for r in regimes]
    ssd_m = [sd["exp3a_noise"][r]["ssdpp_abs"]["mean"] for r in regimes]
    ssd_s = [sd["exp3a_noise"][r]["ssdpp_abs"]["sd"] for r in regimes]
    pop_m = [sd["exp3a_noise"][r]["popper_60s"]["mean"] for r in regimes]
    pop_s = [sd["exp3a_noise"][r]["popper_60s"]["sd"] for r in regimes]

    ax.errorbar(x, dssd_m, yerr=dssd_s, fmt="o-", color="#d95f02", lw=2.0, capsize=3, label="Cross2 -> DSSD")
    ax.errorbar(x, ssd_m, yerr=ssd_s, fmt="^-", color="#7570b3", lw=2.0, capsize=3, label="Cross2 -> SSD++ (abs)")
    ax.errorbar(x, pop_m, yerr=pop_s, fmt="D--", color="#e7298a", lw=1.8, capsize=3, label="Popper 5.0 (60s)")
    ax.errorbar(x, gnn_m, yerr=gnn_s, fmt="s-", color="#1b9e77", lw=2.3, capsize=3, label="RelSQ-GNN (Hard Prolog)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Test WRAcc (Mean ± Sample SD)")
    ax.set_title("(a) Label Noise & Probabilistic Shift (N = 1,500)")
    ax.set_ylim(-0.005, 0.205)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel (b): Exp 3b Probabilistic 45% vs 10% across N in {500, 1500, 5000, 10000}
    ax = axes[1]
    ns = ["500", "1500", "5000", "10000"]
    n_pos = np.arange(len(ns))
    series = [
        ("cross2_dssd", "Cross2 -> DSSD", "o-", "#d95f02"),
        ("ssdpp_abs", "Cross2 -> SSD++ (abs, min_sup)", "^-", "#7570b3"),
        ("ssdpp_norm", "Cross2 -> SSD++ (norm, min_sup)", "v:", "#984ea3"),
        ("popper_60s", "Popper 5.0 (60s, max 600)", "D--", "#e7298a"),
        ("relsq_gnn_hard", "RelSQ-GNN (Hard Prolog)", "s-", "#1b9e77"),
    ]
    for key, lbl, fmt, col in series:
        ms = [sd["exp3b_prob_N"][n][key]["mean"] for n in ns]
        sds = [sd["exp3b_prob_N"][n][key]["sd"] for n in ns]
        ax.errorbar(n_pos, ms, yerr=sds, fmt=fmt, color=col, lw=2.0, capsize=3, label=lbl)
    ax.axhline(0.0656, ls="--", color="#444", lw=1.0, label="Theoretical Ceiling (0.0656)")
    ax.set_xticks(n_pos)
    ax.set_xticklabels(["500", "1,500", "5,000", "10,000"])
    ax.set_xlabel("Dataset Size N (Probabilistic Cohort: 45% vs. 10%)")
    ax.set_ylabel("Test WRAcc (5 seeds, Mean ± Sample SD)")
    ax.set_title("(b) Probabilistic SD Sample-Complexity Parity")
    ax.set_ylim(-0.018, 0.112)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)

    fig.tight_layout()
    out = FIGS / "fig_c3_noise_and_prob_parity.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    if (RES / "exp12_suite_B2.json").exists() and (RES / "exp12_suite_C.json").exists():
        plot_fig_c2_high_c_and_aggregates()
    if (RES / "exp12_suite_D.json").exists():
        plot_fig_c3_noise_and_prob_parity()
