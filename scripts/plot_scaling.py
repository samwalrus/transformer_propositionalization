#!/usr/bin/env python3
"""Generate publication-quality comparative scaling figures (PNG + PDF) from scaling_benchmark.json.

Includes the full suite of compared methods:
  Wordification (n=1, n=3), Cross-Table Wordification -> DSSD / SSD++,
  RELAGGS, RSD/TreeLiker, Noisy Popper-ILP, Real SWI-Prolog Metagol,
  PropStar (BoW), and SQRT (+ MDL Stopping).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_sqrt")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_scaling_figures(data_path: Path, out_dir: Path) -> None:
    data = json.loads(data_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.6,
            "lines.linewidth": 1.9,
            "lines.markersize": 5.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = {
        "sqrt": "#1b6ca8",
        "sqrt_mdl": "#0f9d58",
        "word_n1": "#9e9e9e",
        "word_n2": "#f4b400",
        "word_n3": "#db4437",
        "propstar": "#7b1fa2",
        "relaggs": "#00897b",
        "rsd_treeliker": "#e65100",
        "cross2_dssd": "#d81b60",
        "cross2_ssdpp": "#5d4037",
        "popper": "#455a64",
        "metagol": "#c62828",
    }

    # ------------------------------------------------------------------
    # Figure 1: Combinatorial Feature, Memory & Runtime Scaling vs. Distractors C
    # ------------------------------------------------------------------
    dist = data["distractors"]
    cs = [r["n_distractors"] for r in dist]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))

    # 1a. Feature Dimensionality (log scale)
    ax = axes[0]
    w3_dims = [r["word_n3"]["feature_dim"] for r in dist]
    ax.plot(cs, w3_dims, "-^", color=colors["word_n3"], label="Wordification (n=3)")
    for c_val, r in zip(cs, dist):
        if r["word_n3"].get("capped"):
            ax.annotate(
                "capped\n250k",
                (c_val, r["word_n3"]["feature_dim"]),
                textcoords="offset points",
                xytext=(-22, -24),
                fontsize=7.2,
                color=colors["word_n3"],
            )
            break
    if "rsd_treeliker" in dist[0]:
        ax.plot(
            cs,
            [r["rsd_treeliker"]["feature_dim"] for r in dist],
            "-s",
            color=colors["rsd_treeliker"],
            label="Cross2 / RSD-TreeLiker",
        )
    else:
        ax.plot(cs, [r["word_n2"]["feature_dim"] for r in dist], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    if "relaggs" in dist[0]:
        ax.plot(cs, [r["relaggs"]["feature_dim"] for r in dist], "-p", color=colors["relaggs"], label="RELAGGS (Uncond.)")
    ax.plot(cs, [r["word_n1"]["feature_dim"] for r in dist], "--d", color=colors["word_n1"], label="Wordification (n=1)")
    ax.plot(cs, [r["sqrt"]["feature_dim"] for r in dist], "-o", color=colors["sqrt"], linewidth=2.3, label="SQRT Atomic Vocab (Ours)")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Feature / Token Vocabulary Size (log)")
    ax.set_title("(a) Combinatorial Feature Blowup")
    ax.legend(frameon=False, loc="upper left")

    # 1b. Peak RAM vs Distractors (log scale)
    ax = axes[1]
    ax.plot(cs, [r["word_n3"]["peak_mb"] for r in dist], "-^", color=colors["word_n3"], label="Wordification (n=3)")
    if "cross2_ssdpp" in dist[0]:
        ax.plot(cs, [r["cross2_ssdpp"]["peak_mb"] for r in dist], "-s", color=colors["cross2_ssdpp"], label="Cross2 -> SSD++")
    if "rsd_treeliker" in dist[0]:
        ax.plot(cs, [r["rsd_treeliker"]["peak_mb"] for r in dist], "--P", color=colors["rsd_treeliker"], label="RSD / TreeLiker")
    if "noisy_popper" in dist[0]:
        ax.plot(cs, [r["noisy_popper"]["peak_mb"] for r in dist], ":x", color=colors["popper"], label="Popper-Noisy")
    if "relaggs" in dist[0]:
        ax.plot(cs, [r["relaggs"]["peak_mb"] for r in dist], "-p", color=colors["relaggs"], label="RELAGGS")
    ax.plot(cs, [r["propstar"]["peak_mb"] for r in dist], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.plot(cs, [r["sqrt"]["peak_mb"] for r in dist], "-o", color=colors["sqrt"], linewidth=2.3, label="SQRT (Ours)")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Peak Python Memory (MB, log)")
    ax.set_title("(b) Peak Memory vs. Distractors")
    ax.legend(frameon=False, loc="upper left", ncol=2)

    # 1c. Runtime vs Distractors (log scale so all methods are clearly visible)
    ax = axes[2]
    ax.plot(cs, [r["word_n3"]["time_sec"] for r in dist], "-^", color=colors["word_n3"], label="Wordification (n=3)")
    ax.plot(cs, [r["sqrt"]["time_sec"] for r in dist], "-o", color=colors["sqrt"], linewidth=2.3, label="SQRT (Ours)")
    if "cross2_ssdpp" in dist[0]:
        ax.plot(cs, [r["cross2_ssdpp"]["time_sec"] for r in dist], "-s", color=colors["cross2_ssdpp"], label="Cross2 -> SSD++")
    if "rsd_treeliker" in dist[0]:
        ax.plot(cs, [r["rsd_treeliker"]["time_sec"] for r in dist], "--P", color=colors["rsd_treeliker"], label="RSD / TreeLiker")
    if "noisy_popper" in dist[0]:
        ax.plot(cs, [r["noisy_popper"]["time_sec"] for r in dist], ":x", color=colors["popper"], label="Popper-Noisy")
    if "relaggs" in dist[0]:
        ax.plot(cs, [r["relaggs"]["time_sec"] for r in dist], "-p", color=colors["relaggs"], label="RELAGGS")
    if "metagol" in dist[0]:
        ax.plot(cs, [r["metagol"]["time_sec"] for r in dist], "-*", color=colors["metagol"], markersize=7, label="Metagol (0% noise)")
    ax.plot(cs, [r["propstar"]["time_sec"] for r in dist], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.set_yscale("log")
    ax.set_ylim(0.015, 70)
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(c) Runtime vs. Distractors")
    ax.legend(frameon=False, loc="lower right", ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_distractor_scaling.png", dpi=220)
    fig.savefig(out_dir / "fig1_distractor_scaling.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Dataset Size N Scaling & Rule Budget K (MDL Stopping)
    # ------------------------------------------------------------------
    n_rows = data["dataset_size"]
    ns = [r["n_entities"] for r in n_rows]
    k_rows = data["rule_budget"]
    ks = [r["k_budget"] for r in k_rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2))

    # 2a. Runtime vs Dataset Size N (log scale so Metagol, SQRT, DSSD/SSD++, Popper, RELAGGS are all distinct)
    ax = axes[0]
    ax.plot(ns, [r["sqrt"]["time_sec"] for r in n_rows], "-o", color=colors["sqrt"], linewidth=2.3, label="SQRT (Ours)")
    if "metagol" in n_rows[0]:
        mg_t = [r["metagol"]["time_sec"] for r in n_rows]
        ax.plot(ns, mg_t, "-*", color=colors["metagol"], markersize=7.5, label="Metagol (0% noise, 15s cap)")
        for nv, r in zip(ns, n_rows):
            if r["metagol"].get("status") != "ok":
                ax.plot(nv, r["metagol"]["time_sec"], "X", color="#b71c1c", markersize=8.5, zorder=6)
                ax.annotate(
                    "timeout",
                    (nv, r["metagol"]["time_sec"]),
                    textcoords="offset points",
                    xytext=(-16, 6),
                    fontsize=7.2,
                    color="#b71c1c",
                )
    ax.plot(ns, [r["propstar"]["time_sec"] for r in n_rows], "--v", color=colors["propstar"], label="PropStar (BoW)")
    if "cross2_dssd" in n_rows[0]:
        ax.plot(ns, [r["cross2_dssd"]["time_sec"] for r in n_rows], "-s", color=colors["cross2_dssd"], label="Cross2 -> DSSD")
    if "cross2_ssdpp" in n_rows[0]:
        ax.plot(ns, [r["cross2_ssdpp"]["time_sec"] for r in n_rows], "--d", color=colors["cross2_ssdpp"], label="Cross2 -> SSD++")
    if "rsd_treeliker" in n_rows[0]:
        ax.plot(ns, [r["rsd_treeliker"]["time_sec"] for r in n_rows], ":P", color=colors["rsd_treeliker"], label="RSD / TreeLiker")
    if "noisy_popper" in n_rows[0]:
        ax.plot(ns, [r["noisy_popper"]["time_sec"] for r in n_rows], "-.x", color=colors["popper"], label="Popper-Noisy")
    if "relaggs" in n_rows[0]:
        ax.plot(ns, [r["relaggs"]["time_sec"] for r in n_rows], "-p", color=colors["relaggs"], label="RELAGGS")
    ax.set_yscale("log")
    ax.set_ylim(0.035, 180)
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Wall-Clock Time (seconds, log)")
    ax.set_title("(a) Runtime Scaling vs. Dataset Size")
    ax.legend(frameon=False, loc="lower right", ncol=2)

    # 2b. Peak Memory vs Dataset Size N
    ax = axes[1]
    if "cross2_dssd" in n_rows[0]:
        ax.plot(ns, [r["cross2_dssd"]["peak_mb"] for r in n_rows], "-s", color=colors["cross2_dssd"], label="Cross2 -> DSSD / SSD++")
    if "rsd_treeliker" in n_rows[0]:
        ax.plot(ns, [r["rsd_treeliker"]["peak_mb"] for r in n_rows], "--P", color=colors["rsd_treeliker"], label="RSD / TreeLiker")
    if "noisy_popper" in n_rows[0]:
        ax.plot(ns, [r["noisy_popper"]["peak_mb"] for r in n_rows], ":x", color=colors["popper"], label="Popper-Noisy")
    ax.plot(ns, [r["word_n2"]["peak_mb"] for r in n_rows], "-^", color=colors["word_n2"], label="Wordification (n=2)")
    if "relaggs" in n_rows[0]:
        ax.plot(ns, [r["relaggs"]["peak_mb"] for r in n_rows], "-p", color=colors["relaggs"], label="RELAGGS")
    ax.plot(ns, [r["propstar"]["peak_mb"] for r in n_rows], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.plot(ns, [r["sqrt"]["peak_mb"] for r in n_rows], "-o", color=colors["sqrt"], linewidth=2.3, label="SQRT (Ours)")
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Peak Python Memory (MB)")
    ax.set_title("(b) Peak Memory vs. Dataset Size")
    ax.legend(frameon=False, loc="upper left")

    # 2c. Rule Budget K_max: Discovered Rules K_hat (Planted K*=2)
    ax = axes[2]
    ax.axhline(2, color="#333333", linestyle=":", linewidth=1.4, label="True Planted K* = 2")
    if "cross2_dssd" in k_rows[0]:
        ax.plot(
            ks,
            [r["cross2_dssd"]["k_found"] + 0.12 for r in k_rows],
            "-^",
            color=colors["cross2_dssd"],
            label="Cross2 -> DSSD (No MDL)",
        )
    ax.plot(
        ks,
        [r["sqrt_fixed_k"]["k_found"] - 0.10 for r in k_rows],
        "--s",
        color=colors["word_n3"],
        label="Fixed-K SQRT (No MDL)",
    )
    if "cross2_ssdpp" in k_rows[0]:
        ax.plot(
            ks,
            [r["cross2_ssdpp"]["k_found"] + 0.08 for r in k_rows],
            "--d",
            color=colors["cross2_ssdpp"],
            label="Cross2 -> SSD++ (MDL)",
        )
    ax.plot(
        ks,
        [r["sqrt_mdl"]["k_found"] - 0.04 for r in k_rows],
        "-o",
        color=colors["sqrt_mdl"],
        linewidth=2.3,
        label="SQRT + MDL Stopping (Ours)",
    )
    if "w1_ssdpp" in k_rows[0]:
        ax.plot(
            ks,
            [r["w1_ssdpp"]["k_found"] for r in k_rows],
            ":x",
            color=colors["word_n1"],
            linewidth=2.0,
            label="W1 -> SSD++ (Lost Co-Ref)",
        )
    ax.set_xticks(ks)
    ax.set_ylim(-0.35, max(ks) + 0.6)
    ax.set_xlabel("Rule Search Budget (K_max)")
    ax.set_ylabel("Discovered Rules (K_hat)")
    ax.set_title("(c) Pattern-Explosion Control (Planted K*=2)")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_size_and_rules_scaling.png", dpi=220)
    fig.savefig(out_dir / "fig2_size_and_rules_scaling.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Runtime vs Rule Budget K_max (Fixed K vs MDL Early Stop)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    ax.plot(
        ks,
        [r["sqrt_fixed_k"]["time_sec"] for r in k_rows],
        "--s",
        color=colors["word_n3"],
        label="Fixed-K SQRT (No MDL)",
    )
    ax.plot(
        ks,
        [r["sqrt_mdl"]["time_sec"] for r in k_rows],
        "-o",
        color=colors["sqrt_mdl"],
        linewidth=2.3,
        label="SQRT + MDL Stopping (Ours)",
    )
    if "cross2_dssd" in k_rows[0]:
        ax.plot(ks, [r["cross2_dssd"]["time_sec"] for r in k_rows], "-^", color=colors["cross2_dssd"], label="Cross2 -> DSSD")
    if "cross2_ssdpp" in k_rows[0]:
        ax.plot(ks, [r["cross2_ssdpp"]["time_sec"] for r in k_rows], "--d", color=colors["cross2_ssdpp"], label="Cross2 -> SSD++")
    ax.axvline(2, color="#333333", linestyle=":", linewidth=1.2, label="True K* = 2")
    ax.set_xticks(ks)
    ax.set_xlabel("Rule Search Budget (K_max)")
    ax.set_ylabel("Wall-Clock Time (seconds)")
    ax.set_title("Runtime Savings from MDL Early Stopping (Planted K*=2)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_mdl_runtime_scaling.png", dpi=220)
    fig.savefig(out_dir / "fig3_mdl_runtime_scaling.pdf")
    plt.close(fig)

    print(f"Saved 3 updated scaling figures (PNG + PDF) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/scaling_benchmark.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    make_scaling_figures(args.input, args.out_dir)


if __name__ == "__main__":
    main()
