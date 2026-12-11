#!/usr/bin/env python3
"""Plot comparative WRAcc and AUROC across all 9 real benchmarks (Wordification, PropStar, SQRT)."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_sqrt")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASET_ORDER = [
    ("trains", "Trains\n(ILP)"),
    ("mutagenesis_42", "Mutag-42\n(ILP)"),
    ("mutagenesis_188", "Mutag-188\n(ILP)"),
    ("carcinogenesis", "Carcinog.\n(ILP)"),
    ("imdb_top", "IMDb Top\n(RDM)"),
    ("zendo2_noisy", "Zendo2-10%\n(Popper)"),
    ("breast_cancer", "Breast Ca.\n(SSD++)"),
    ("tic_tac_toe", "Tic-Tac-Toe\n(DSSD)"),
    ("mushroom", "Mushroom\n(SSD++)"),
]


def make_real_benchmark_figure(sweep_dir: Path, out_dir: Path) -> None:
    files = sorted(sweep_dir.glob("task_*.json"))
    if not files:
        raise SystemExit(f"No task_*.json found in {sweep_dir}")

    classic: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for p in files:
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["spec"]["group"] == "classic_cv":
            ds = r["spec"]["dataset"]
            for mname, mdict in r["result"].items():
                classic[(ds, mname)].append(mdict)

    present = [(k, lbl) for k, lbl in DATASET_ORDER if classic[(k, "sqrt_full")]]
    if not present:
        raise SystemExit("No classic_cv records found.")

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    methods = [
        ("wordification_n1", "Wordification (n=1)", "#9e9e9e"),
        ("wordification_n2", "Wordification (n=2)", "#f4b400"),
        ("propstar_bow", "PropStar (BoW)", "#7b1fa2"),
        ("sqrt_full", "SQRT (Ours)", "#1b6ca8"),
    ]

    x = np.arange(len(present))
    width = 0.20

    fig, ax = plt.subplots(figsize=(12.2, 4.3))
    for i, (mkey, label, color) in enumerate(methods):
        means = []
        stds = []
        for ds_key, _ in present:
            vals = [m["test_wracc"] for m in classic[(ds_key, mkey)]]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        offset = (i - 1.5) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            color=color,
            label=label,
            error_kw={"elinewidth": 1.0, "ecolor": "#444444"},
        )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylabel("Test WRAcc (Mean ± SD across CV folds)")
    ax.set_title("Subgroup Quality (WRAcc) Across 9 Relational, Popper & SSD++/DSSD Benchmarks", pad=24)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_real_benchmarks_wracc.png", dpi=220)
    fig.savefig(out_dir / "fig4_real_benchmarks_wracc.pdf")
    plt.close(fig)
    print(f"Saved real-benchmark comparison figure to {out_dir / 'fig4_real_benchmarks_wracc.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("results/sweep_fast"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    make_real_benchmark_figure(args.sweep_dir, args.out_dir)


if __name__ == "__main__":
    main()
