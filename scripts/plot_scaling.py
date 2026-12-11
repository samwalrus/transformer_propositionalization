#!/usr/bin/env python3
"""Generate publication-quality comparative scaling figures (PNG + PDF) from scaling_benchmark.json."""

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
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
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
    }

    # ------------------------------------------------------------------
    # Figure 1: Combinatorial Feature & Memory Explosion vs. Distractors C
    # ------------------------------------------------------------------
    dist = data["distractors"]
    cs = [r["n_distractors"] for r in dist]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # 1a. Feature Dimensionality (log scale)
    ax = axes[0]
    w3_dims = [r["word_n3"]["feature_dim"] for r in dist]
    ax.plot(cs, w3_dims, "-^", color=colors["word_n3"], label="Wordification (n=3)")
    for c_val, r in zip(cs, dist):
        if r["word_n3"].get("capped"):
            ax.annotate("capped\n250k", (c_val, r["word_n3"]["feature_dim"]), textcoords="offset points", xytext=(-18, -22), fontsize=7.5, color=colors["word_n3"])
            break
    ax.plot(cs, [r["word_n2"]["feature_dim"] for r in dist], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    ax.plot(cs, [r["word_n1"]["feature_dim"] for r in dist], "--d", color=colors["word_n1"], label="Wordification (n=1)")
    ax.plot(cs, [r["sqrt"]["feature_dim"] for r in dist], "-o", color=colors["sqrt"], label="SQRT Atomic Vocab (Ours)")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Feature / Token Vocabulary Size (log)")
    ax.set_title("(a) Combinatorial Feature Blowup")
    ax.legend(frameon=False)

    # 1b. Peak RAM vs Distractors
    ax = axes[1]
    ax.plot(cs, [r["word_n3"]["peak_mb"] for r in dist], "-^", color=colors["word_n3"], label="Wordification (n=3)")
    ax.plot(cs, [r["word_n2"]["peak_mb"] for r in dist], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    ax.plot(cs, [r["sqrt"]["peak_mb"] for r in dist], "-o", color=colors["sqrt"], label="SQRT (Ours)")
    ax.plot(cs, [r["propstar"]["peak_mb"] for r in dist], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.set_yscale("log")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Peak Python Memory (MB, log)")
    ax.set_title("(b) Peak Memory vs. Distractors")
    ax.legend(frameon=False, loc="center right")

    # 1c. Runtime vs Distractors
    ax = axes[2]
    ax.plot(cs, [r["word_n3"]["time_sec"] for r in dist], "-^", color=colors["word_n3"], label="Wordification (n=3)")
    ax.plot(cs, [r["word_n2"]["time_sec"] for r in dist], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    ax.plot(cs, [r["propstar"]["time_sec"] for r in dist], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.plot(cs, [r["sqrt"]["time_sec"] for r in dist], "-o", color=colors["sqrt"], label="SQRT (Ours)")
    ax.set_xlabel("Distractor Attributes per Table (C)")
    ax.set_ylabel("Wall-Clock Time (seconds)")
    ax.set_title("(c) Runtime vs. Distractors")
    ax.legend(frameon=False)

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

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # 2a. Runtime vs Dataset Size N
    ax = axes[0]
    ax.plot(ns, [r["word_n1"]["time_sec"] for r in n_rows], "--d", color=colors["word_n1"], label="Wordification (n=1)")
    ax.plot(ns, [r["word_n2"]["time_sec"] for r in n_rows], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    ax.plot(ns, [r["propstar"]["time_sec"] for r in n_rows], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.plot(ns, [r["sqrt"]["time_sec"] for r in n_rows], "-o", color=colors["sqrt"], label="SQRT (Ours)")
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Wall-Clock Time (seconds)")
    ax.set_title("(a) Runtime Scaling vs. Dataset Size")
    ax.legend(frameon=False)

    # 2b. Peak Memory vs Dataset Size N
    ax = axes[1]
    ax.plot(ns, [r["word_n1"]["peak_mb"] for r in n_rows], "--d", color=colors["word_n1"], label="Wordification (n=1)")
    ax.plot(ns, [r["word_n2"]["peak_mb"] for r in n_rows], "-s", color=colors["word_n2"], label="Wordification (n=2)")
    ax.plot(ns, [r["propstar"]["peak_mb"] for r in n_rows], "--v", color=colors["propstar"], label="PropStar (BoW)")
    ax.plot(ns, [r["sqrt"]["peak_mb"] for r in n_rows], "-o", color=colors["sqrt"], label="SQRT (Ours)")
    ax.set_xlabel("Number of Target Entities (N)")
    ax.set_ylabel("Peak Python Memory (MB)")
    ax.set_title("(b) Peak Memory vs. Dataset Size")
    ax.legend(frameon=False)

    # 2c. Rule Budget K_max: Discovered Rules K_hat (Planted K*=2)
    ax = axes[2]
    ax.axhline(2, color="#333333", linestyle=":", linewidth=1.4, label="True Planted K* = 2")
    if "word_n2_covering" in k_rows[0]:
        ax.plot(
            ks,
            [r["word_n2_covering"]["k_found"] + 0.08 for r in k_rows],
            ":^",
            color=colors["word_n2"],
            markersize=7,
            label="Wordification (n=2) Covering",
        )
    ax.plot(
        ks,
        [r["sqrt_fixed_k"]["k_found"] - 0.08 for r in k_rows],
        "--s",
        color=colors["word_n3"],
        label="Fixed-K SQRT (No MDL)",
    )
    ax.plot(
        ks,
        [r["sqrt_mdl"]["k_found"] for r in k_rows],
        "-o",
        color=colors["sqrt_mdl"],
        label="SQRT + MDL Stopping (Ours)",
    )
    ax.set_xticks(ks)
    ax.set_ylim(-0.2, max(ks) + 0.5)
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
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    if "word_n2_covering" in k_rows[0]:
        ax.plot(
            ks,
            [r["word_n2_covering"]["time_sec"] for r in k_rows],
            ":^",
            color=colors["word_n2"],
            label="Wordification (n=2) Covering",
        )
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
        label="SQRT + MDL Stopping (Ours)",
    )
    ax.axvline(2, color="#333333", linestyle=":", linewidth=1.2, label="True K* = 2")
    ax.set_xticks(ks)
    ax.set_xlabel("Rule Search Budget (K_max)")
    ax.set_ylabel("Wall-Clock Time (seconds)")
    ax.set_title("Runtime Savings from MDL Early Stopping")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_mdl_runtime_scaling.png", dpi=220)
    fig.savefig(out_dir / "fig3_mdl_runtime_scaling.pdf")
    plt.close(fig)

    print(f"Saved 3 publication-ready scaling figures (PNG + PDF) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/scaling_benchmark.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    make_scaling_figures(args.input, args.out_dir)


if __name__ == "__main__":
    main()
