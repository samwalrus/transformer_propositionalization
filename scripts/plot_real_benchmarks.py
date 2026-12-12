#!/usr/bin/env python3
"""Plot comprehensive real-benchmark WRAcc (fig4) and noise/probabilistic ILP vs. SD comparison (fig5).

Combines results from:
  - results/sweep_fast/         (PropStar, SQRT Existential)
  - results/extended_results.json (RELAGGS, RSD/TreeLiker, SQRT-Hybrid)
  - results/sd_ilp_comparison.json (Prop->DSSD, Prop->SSD++, Popper-Noisy, Real Metagol, Noise & Prob Lift)
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_sqrt")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MULTI_TABLE_DATASETS = [
    ("trains", "Trains\n(ILP)"),
    ("mutagenesis_188", "Mutag-188\n(ILP)"),
    ("carcinogenesis", "Carcinog.\n(ILP)"),
    ("imdb_top", "IMDb Top\n(RDM)"),
    ("zendo2_noisy", "Zendo2-10%\n(Popper)"),
]

TABULAR_DATASETS = [
    ("breast_cancer", "Breast Ca.\n(SSD++)"),
    ("tic_tac_toe", "Tic-Tac-Toe\n(DSSD)"),
    ("mushroom", "Mushroom\n(SSD++)"),
]


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std())


def make_real_and_noise_figures(
    sweep_dir: Path,
    extended_path: Path,
    sd_ilp_path: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.8,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # 1. Load sweep_fast classic_cv (PropStar + SQRT Existential)
    classic: Dict[tuple[str, str], List[float]] = defaultdict(list)
    for p in sorted(sweep_dir.glob("task_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["spec"]["group"] == "classic_cv":
            ds = r["spec"]["dataset"]
            for mname, mdict in r["result"].items():
                classic[(ds, mname)].append(float(mdict["test_wracc"]))

    # 2. Load extended_results.json (RELAGGS, RSD/TreeLiker, SQRT-Hybrid)
    ext = json.loads(extended_path.read_text(encoding="utf-8"))
    ext_real = ext["exp_b_aggregates"]["real_multi_table"]

    # 3. Load sd_ilp_comparison.json (Prop->DSSD, Prop->SSD++, Popper-Noisy, Metagol, Exp 1)
    sd_ilp = json.loads(sd_ilp_path.read_text(encoding="utf-8"))
    sd_real = sd_ilp["exp3_real_datasets"]

    colors = {
        "dssd": "#d81b60",
        "ssdpp": "#5d4037",
        "relaggs": "#00897b",
        "rsd": "#e65100",
        "popper": "#455a64",
        "propstar": "#7b1fa2",
        "sqrt": "#1b6ca8",
        "metagol": "#c62828",
        "w1_ssdpp": "#9e9e9e",
    }

    # ------------------------------------------------------------------
    # Figure 4: Real Benchmarks WRAcc — All Tested Methods (2 Panels)
    # ------------------------------------------------------------------
    fig, (ax_rel, ax_tab) = plt.subplots(
        1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )

    # Panel (a): Multi-table relational datasets (7 methods)
    rel_methods = [
        ("dssd", "Cross2 -> DSSD (Union)", colors["dssd"]),
        ("ssdpp", "Cross2 -> SSD++ (Union)", colors["ssdpp"]),
        ("relaggs", "RELAGGS", colors["relaggs"]),
        ("rsd", "RSD / TreeLiker", colors["rsd"]),
        ("popper", "Popper-Noisy", colors["popper"]),
        ("propstar", "PropStar (BoW)", colors["propstar"]),
        ("sqrt_hyb", "SQRT-Hybrid (Ours)", colors["sqrt"]),
    ]

    x_rel = np.arange(len(MULTI_TABLE_DATASETS))
    w_rel = 0.115
    for i, (mkey, label, col) in enumerate(rel_methods):
        means, stds = [], []
        for ds_key, _ in MULTI_TABLE_DATASETS:
            if mkey == "dssd":
                vals = [f["dssd"]["set_union_wracc"] for f in sd_real[ds_key]]
            elif mkey == "ssdpp":
                vals = [f["ssdpp"]["set_union_wracc"] for f in sd_real[ds_key]]
            elif mkey == "popper":
                vals = [f["noisy_popper"]["test_wracc"] for f in sd_real[ds_key]]
            elif mkey == "relaggs":
                vals = [f["relaggs"]["test_wracc"] for f in ext_real[ds_key]]
            elif mkey == "rsd":
                vals = [f["rsd_treeliker"]["test_wracc"] for f in ext_real[ds_key]]
            elif mkey == "propstar":
                vals = classic[(ds_key, "propstar_bow")]
            elif mkey == "sqrt_hyb":
                vals = [f["sqrt_hybrid"]["test_wracc"] for f in ext_real[ds_key]]
            else:
                vals = [0.0]
            mu, sd = _mean_std(vals)
            means.append(mu)
            stds.append(sd)
        off = (i - (len(rel_methods) - 1) / 2.0) * w_rel
        ax_rel.bar(
            x_rel + off,
            means,
            width=w_rel,
            yerr=stds,
            capsize=1.8,
            color=col,
            edgecolor="#222222" if mkey == "sqrt_hyb" else "none",
            linewidth=0.8 if mkey == "sqrt_hyb" else 0.0,
            label=label,
            error_kw={"elinewidth": 0.85, "ecolor": "#444444"},
        )

    ax_rel.axhline(0.0, color="#333333", linewidth=0.8)
    ax_rel.set_xticks(x_rel)
    ax_rel.set_xticklabels([lbl for _, lbl in MULTI_TABLE_DATASETS])
    ax_rel.set_ylabel("Test WRAcc (Mean ± SD, 5-fold CV)")
    ax_rel.set_title("(a) Multi-Table Relational Benchmarks (5-Fold CV)", pad=36)
    ax_rel.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    # Panel (b): Single-table SSD++/DSSD datasets (5 methods)
    tab_methods = [
        ("dssd", "Direct -> DSSD (U)", colors["dssd"]),
        ("ssdpp", "Direct -> SSD++ (U)", colors["ssdpp"]),
        ("popper", "Popper-Noisy", colors["popper"]),
        ("propstar", "PropStar (BoW)", colors["propstar"]),
        ("sqrt", "SQRT (Ours)", colors["sqrt"]),
    ]
    x_tab = np.arange(len(TABULAR_DATASETS))
    w_tab = 0.155
    for i, (mkey, label, col) in enumerate(tab_methods):
        means, stds = [], []
        for ds_key, _ in TABULAR_DATASETS:
            if mkey == "dssd":
                vals = [f["dssd"]["set_union_wracc"] for f in sd_real[ds_key]]
            elif mkey == "ssdpp":
                vals = [f["ssdpp"]["set_union_wracc"] for f in sd_real[ds_key]]
            elif mkey == "popper":
                vals = [f["noisy_popper"]["test_wracc"] for f in sd_real[ds_key]]
            elif mkey == "propstar":
                vals = classic[(ds_key, "propstar_bow")]
            elif mkey == "sqrt":
                vals = classic[(ds_key, "sqrt_full")]
            else:
                vals = [0.0]
            mu, sd = _mean_std(vals)
            means.append(mu)
            stds.append(sd)
        off = (i - (len(tab_methods) - 1) / 2.0) * w_tab
        ax_tab.bar(
            x_tab + off,
            means,
            width=w_tab,
            yerr=stds,
            capsize=2.0,
            color=col,
            edgecolor="#222222" if mkey == "sqrt" else "none",
            linewidth=0.8 if mkey == "sqrt" else 0.0,
            label=label,
            error_kw={"elinewidth": 0.9, "ecolor": "#444444"},
        )

    ax_tab.axhline(0.0, color="#333333", linewidth=0.8)
    ax_tab.set_xticks(x_tab)
    ax_tab.set_xticklabels([lbl for _, lbl in TABULAR_DATASETS])
    ax_tab.set_ylim(0.0, 0.285)
    ax_tab.set_title("(b) Propositional SSD++ / DSSD Benchmarks", pad=36)
    ax_tab.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_real_benchmarks_wracc.png", dpi=220)
    fig.savefig(out_dir / "fig4_real_benchmarks_wracc.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Noise Sensitivity & Probabilistic Risk Cohort (Metagol, Popper, SSD++, SQRT)
    # ------------------------------------------------------------------
    exp1 = sd_ilp["exp1_noise_and_prob"]
    regimes = [
        ("noise_0pct", "0% Noise"),
        ("noise_5pct", "5% Noise"),
        ("noise_15pct", "15% Noise"),
        ("noise_25pct", "25% Noise"),
        ("prob_45_vs_10", "Prob. Lift\n(45% vs 10%)"),
    ]
    n_methods = [
        ("metagol", "Real Metagol (SWI-Prolog)", colors["metagol"], lambda r: r["metagol"]["test_wracc"]),
        ("popper", "Popper-Noisy (TP+TN)", colors["popper"], lambda r: r["noisy_popper"]["test_wracc"]),
        ("w1_ssdpp", "W1 -> SSD++ (46d)", colors["w1_ssdpp"], lambda r: r["word1_ssdpp"]["top1_test_wracc"]),
        ("x2_ssdpp", "Cross2 -> SSD++ (991d)", colors["ssdpp"], lambda r: r["cross2_ssdpp"]["top1_test_wracc"]),
        ("sqrt", "SQRT End-to-End (46d, Ours)", colors["sqrt"], lambda r: r["sqrt"]["test_wracc"]),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    xr = np.arange(len(regimes))
    wr = 0.155
    for i, (mkey, label, col, fn) in enumerate(n_methods):
        means, stds = [], []
        for rkey, _ in regimes:
            vals = [float(fn(run)) for run in exp1[rkey]]
            mu, sd = _mean_std(vals)
            means.append(mu)
            stds.append(sd)
        off = (i - (len(n_methods) - 1) / 2.0) * wr
        ax.bar(
            xr + off,
            means,
            width=wr,
            yerr=stds,
            capsize=2.2,
            color=col,
            edgecolor="#222222" if mkey == "sqrt" else "none",
            linewidth=0.8 if mkey == "sqrt" else 0.0,
            label=label,
            error_kw={"elinewidth": 0.9, "ecolor": "#444444"},
        )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.annotate("Exact ILP collapses\nat >=5% noise", xy=(1 - 2 * wr, 0.006), xytext=(0.48, 0.205),
                arrowprops={"arrowstyle": "->", "color": colors["metagol"], "lw": 1.1},
                fontsize=8.0, color=colors["metagol"], fontweight="bold")
    ax.annotate("Classif. ILP fails\nwhen P(y=1|S*) < 0.5", xy=(4 - wr, 0.012), xytext=(3.60, 0.135),
                arrowprops={"arrowstyle": "->", "color": colors["popper"], "lw": 1.1},
                fontsize=8.0, color=colors["popper"], fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylabel("Test WRAcc (Mean ± SD, 3 seeds)")
    ax.set_ylim(-0.01, 0.245)
    ax.set_title("ILP (Metagol & Noisy Popper) vs. Two-Stage SSD++ vs. SQRT Under Noise & Probabilistic Lift", pad=24)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_noise_and_prob_ilp.png", dpi=220)
    fig.savefig(out_dir / "fig5_noise_and_prob_ilp.pdf")
    plt.close(fig)

    print(f"Saved updated fig4 and new fig5 (PNG + PDF) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("results/sweep_fast"))
    parser.add_argument("--extended", type=Path, default=Path("results/extended_results.json"))
    parser.add_argument("--sd-ilp", type=Path, default=Path("results/sd_ilp_comparison.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    make_real_and_noise_figures(args.sweep_dir, args.extended, args.sd_ilp, args.out_dir)


if __name__ == "__main__":
    main()
