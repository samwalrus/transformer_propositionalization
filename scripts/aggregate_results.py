#!/usr/bin/env python3
"""Aggregate completed Slurm sweep JSON files into Mean ± SD Markdown and LaTeX tables."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _fmt(vals: List[float], prec: int = 3) -> str:
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=np.float64)
    return f"{arr.mean():.{prec}f} ± {arr.std():.{prec}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("results/sweep"))
    parser.add_argument("--out-md", type=Path, default=Path("results/paper_tables.md"))
    args = parser.parse_args()

    files = sorted(args.sweep_dir.glob("task_*.json"))
    if not files:
        raise SystemExit(f"No task_*.json files found in {args.sweep_dir}")

    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    print(f"Loaded {len(records)} completed sweep tasks from {args.sweep_dir}")

    lines: List[str] = [f"# ECML PKDD Multi-Seed & Ablation Summary ({len(records)} tasks)\n"]

    # ------------------------------------------------------------------
    # Table 1: Co-Reference Binding & 2^L Depth Horizon
    # ------------------------------------------------------------------
    coref_base: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    coref_depth: Dict[tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)

    for r in records:
        spec = r["spec"]
        if spec["group"] == "coref_baselines":
            d = spec["depth"]
            for entry in r["result"]["per_seed"]:
                for mname in ("wordification_n1", "wordification_n2", "propstar_bow"):
                    coref_base[d][mname].append(entry[mname])
        elif spec["group"] == "coref_sqrt_depth":
            coref_depth[(spec["depth"], spec["n_layers"])].append(r["result"]["metrics"])

    if coref_base or coref_depth:
        lines.append("## Table 1: Co-Reference Binding & $2^L$ Depth Horizon (Mean ± SD)\n")
        lines.append("| Method | Depth 1 WRAcc (Hard / Rule F1) | Depth 2 WRAcc (Hard / Rule F1) | Depth 3 WRAcc (Hard / Rule F1) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for mname, label in [
            ("wordification_n1", "Wordification (n=1) + BeamSD"),
            ("wordification_n2", "Wordification (n=2) + BeamSD"),
            ("propstar_bow", "PropStar (BoW Embeddings)"),
        ]:
            row = [label]
            for d in (1, 2, 3):
                ms = coref_base[d][mname]
                if not ms:
                    row.append("—")
                elif mname == "propstar_bow":
                    row.append(f"{_fmt([m['test_wracc'] for m in ms])} (AUC {_fmt([m['test_auroc'] for m in ms])})")
                else:
                    row.append(f"{_fmt([m['test_wracc'] for m in ms])} (F1 {_fmt([m.get('rule_f1', 0.0) for m in ms], 2)})")
            lines.append("| " + " | ".join(row) + " |")
        for n_l in (1, 2, 3, 4):
            row = [f"**SQRT (Full, L={n_l})**"]
            for d in (1, 2, 3):
                ms = coref_depth[(d, n_l)]
                if not ms:
                    row.append("—")
                else:
                    row.append(
                        f"{_fmt([m['test_wracc'] for m in ms])} "
                        f"(H {_fmt([m['test_hard_rule_wracc'] for m in ms])} / F1 {_fmt([m.get('rule_f1', 0.0) for m in ms], 2)})"
                    )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # Table 3: Architectural Ablations (d=2, d=3)
    # ------------------------------------------------------------------
    abl: Dict[tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        spec = r["spec"]
        if spec["group"] == "coref_ablation":
            abl[(spec["depth"], spec["variant"])].append(r["result"]["metrics"])
        elif spec["group"] == "coref_sqrt_depth":
            if (spec["depth"] == 2 and spec["n_layers"] == 2) or (spec["depth"] == 3 and spec["n_layers"] == 3):
                abl[(spec["depth"], "full")].append(r["result"]["metrics"])

    if abl:
        lines.append("## Table 3: Architectural Ablations on Multi-Hop Co-Reference (Mean ± SD)\n")
        lines.append("| Variant | d=2 Soft WRAcc | d=2 Hard WRAcc | d=2 Rule F1 | d=3 Soft WRAcc | d=3 Hard WRAcc | d=3 Rule F1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for vkey, label in [
            ("full", "**Full SQRT (Strict Schema + Entmax)**"),
            ("soft_edge_bias", "w/ Soft Edge Bias (Unmasked)"),
            ("no_edge_bias", "w/o Schema Edge Bias (Pure Set)"),
            ("softmax", "w/ Dense Softmax Pooling"),
            ("sparsemax", "w/ Sparsemax (alpha=2.0)"),
        ]:
            cells = [label]
            for d in (2, 3):
                ms = abl[(d, vkey)]
                cells.append(_fmt([m["test_wracc"] for m in ms]))
                cells.append(_fmt([m["test_hard_rule_wracc"] for m in ms]))
                cells.append(_fmt([m.get("rule_f1", 0.0) for m in ms], 2))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # Table 2: Classic Relational Benchmarks (CV)
    # ------------------------------------------------------------------
    classic: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["spec"]["group"] == "classic_cv":
            ds_name = r["spec"]["dataset"]
            for mname, mdict in r["result"].items():
                classic[(ds_name, mname)].append(mdict)

    if classic:
        lines.append("## Table 2: Real Benchmarks — Relational, Popper & SSD++/DSSD (Cross-Validation)\n")
        lines.append("| Dataset | Folds | W(n=1) WRAcc | W(n=2) WRAcc | PropStar WRAcc (AUC) | SQRT (no bias) WRAcc | **SQRT (Full) WRAcc (AUC / Hard)** |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        all_real_order = (
            "trains",
            "mutagenesis_42",
            "mutagenesis_188",
            "carcinogenesis",
            "imdb_top",
            "zendo2_noisy",
            "breast_cancer",
            "tic_tac_toe",
            "mushroom",
        )
        for ds_name in all_real_order:
            if not classic[(ds_name, "sqrt_full")]:
                continue
            w1 = classic[(ds_name, "wordification_n1")]
            w2 = classic[(ds_name, "wordification_n2")]
            ps = classic[(ds_name, "propstar_bow")]
            nb = classic[(ds_name, "sqrt_no_edge_bias")]
            sf = classic[(ds_name, "sqrt_full")]
            lines.append(
                f"| **{ds_name}** | {len(sf)} | {_fmt([m['test_wracc'] for m in w1])} | {_fmt([m['test_wracc'] for m in w2])} | "
                f"{_fmt([m['test_wracc'] for m in ps])} ({_fmt([m['test_auroc'] for m in ps])}) | "
                f"{_fmt([m['test_wracc'] for m in nb])} | "
                f"**{_fmt([m['test_wracc'] for m in sf])}** ({_fmt([m['test_auroc'] for m in sf])} / H {_fmt([m['test_hard_rule_wracc'] for m in sf])}) |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 2b: Real-Dataset MDL Subgroup Set Discovery (Discovered K_hat)
    # ------------------------------------------------------------------
    real_mdl = {
        r["spec"]["dataset"]: r["result"]["sqrt_mdl_set"]
        for r in records
        if r["spec"]["group"] == "real_mdl_set"
    }
    if real_mdl:
        lines.append("## Table 2b: Real-Dataset MDL Subgroup Set Discovery ($K_{\\max}=5$)\n")
        lines.append("| Dataset | Discovered $\\hat{K}$ | Hard Union WRAcc | Test MDL Gain (bits) | Top Extracted Rule |")
        lines.append("| :--- | :---: | :---: | :---: | :--- |")
        for ds_name in (
            "trains",
            "mutagenesis_188",
            "carcinogenesis",
            "imdb_top",
            "zendo2_noisy",
            "breast_cancer",
            "tic_tac_toe",
            "mushroom",
        ):
            m = real_mdl.get(ds_name)
            if not m:
                continue
            top_rule = m["all_subgroups"][0].get("clause", "<EMPTY>") if m.get("all_subgroups") else "<EMPTY>"
            if len(top_rule) > 85:
                top_rule = top_rule[:82] + "..."
            lines.append(
                f"| **{ds_name}** | {m['num_subgroups_found']} | {m['set_hard_union_wracc']:.3f} | "
                f"{m['test_mdl_compression_gain_bits']:+.1f} | `{top_rule}` |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Table 4: Scientific Language Bias (Zoo, Actionable Pareto, Perturbation EMM)
    # ------------------------------------------------------------------
    zoo_runs = [r["result"] for r in records if r["spec"]["group"] == "crosscutting_zoo"]
    if zoo_runs:
        lines.append("## Table 4a: Cross-Cutting Zoo (Nuisance-Orthogonal Characterization)\n")
        lines.append("| Method | Jaccard(S*) | Max NMI(Z) | Resid WRAcc | Rule F1 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for key, label in [
            ("wordification_raw", "Wordification (n=2, Unconditioned)"),
            ("wordification_resid", "Wordification (n=2, Residualized)"),
            ("sqrt_unconditioned", "SQRT (Unconditioned)"),
            ("sqrt_deconfounded", "**SQRT (Deconfounded + Orth)**"),
        ]:
            ms = [z[key] for z in zoo_runs]
            lines.append(
                f"| {label} | {_fmt([m.get('test_jaccard_S_star', 0.0) for m in ms])} | "
                f"{_fmt([m.get('test_max_nuisance_nmi', 0.0) for m in ms])} | "
                f"{_fmt([m.get('test_resid_wracc', m.get('test_wracc', 0.0)) for m in ms])} | "
                f"{_fmt([m.get('rule_f1', 0.0) for m in ms], 2)} |"
            )
        lines.append("")

    act_runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["spec"]["group"] == "actionable_pareto":
            act_runs[r["spec"]["regime"]].append(r["result"])
    if act_runs:
        lines.append("## Table 4b: Actionable vs. Passenger (Soft Language Bias Pareto Sweep)\n")
        lines.append("| Regime | Method / Cost Weight | Test WRAcc | Mean Rollout Cost | Rule F1 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: |")
        for reg in ("aligned", "surprise"):
            runs = act_runs[reg]
            if not runs:
                continue
            hi = [x["hard_ilp_filter"] for x in runs]
            lines.append(
                f"| {reg} | Hard ILP Filter | {_fmt([m['test_wracc'] for m in hi])} | — | {_fmt([m.get('rule_f1', 0.0) for m in hi], 2)} |"
            )
            for cw_key in sorted(runs[0]["sqrt_by_cost_weight"].keys()):
                ms = [x["sqrt_by_cost_weight"][cw_key] for x in runs]
                lines.append(
                    f"| {reg} | SQRT ({cw_key}) | {_fmt([m['test_wracc'] for m in ms])} | "
                    f"{_fmt([m['mean_rollout_cost'] for m in ms])} | {_fmt([m.get('rule_f1', 0.0) for m in ms], 2)} |"
                )
        lines.append("")

    emm_runs = [r["result"]["sqrt_emm"] for r in records if r["spec"]["group"] == "perturbation_emm"]
    if emm_runs:
        lines.append("## Table 4c: Perturbation EMM (Heterogeneous Causal Response)\n")
        lines.append(
            f"- **Jaccard(S*):** {_fmt([m['test_jaccard_S_star'] for m in emm_runs])}\n"
            f"- **AUROC(S*):** {_fmt([m['test_auroc_S_star'] for m in emm_runs])}\n"
            f"- **Slope Diff ($\\Delta\\hat\\beta$, true 2.0):** {_fmt([m['test_slope_diff'] for m in emm_runs])}\n"
            f"- **Rule F1:** {_fmt([m.get('rule_f1', 0.0) for m in emm_runs], 2)}\n"
        )

    # ------------------------------------------------------------------
    # Table 5: MDL Robustness (Planted K* in {0, 1, 2, 3})
    # ------------------------------------------------------------------
    mdl_by_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["spec"]["group"] == "mdl_robustness":
            mdl_by_k[r["spec"]["k_true"]].append(r["result"]["sqrt_mdl"])
    if mdl_by_k:
        lines.append("## Table 5: Planted-$K^*$ MDL Robustness ($K_{\\max} = 5$, Mean ± SD)\n")
        lines.append("| True $K^*$ | Discovered $\\hat{K}$ | Hard Union WRAcc | Test MDL Gain (bits) | RuleSet Precision | RuleSet Recall | RuleSet F1 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k in (0, 1, 2, 3):
            ms = mdl_by_k[k]
            if not ms:
                continue
            lines.append(
                f"| **{k}** | {_fmt([m['num_subgroups_found'] for m in ms], 2)} | "
                f"{_fmt([m['set_hard_union_wracc'] for m in ms])} | "
                f"{_fmt([m['test_mdl_compression_gain_bits'] for m in ms], 1)} | "
                f"{_fmt([m['rule_set_precision'] for m in ms], 2)} | "
                f"{_fmt([m['rule_set_recall'] for m in ms], 2)} | "
                f"{_fmt([m['rule_set_f1'] for m in ms], 2)} |"
            )
        lines.append("")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote aggregated paper tables to {args.out_md}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
