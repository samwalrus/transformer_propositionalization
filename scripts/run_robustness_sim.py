#!/usr/bin/env python3
"""Planted-K* Robustness Simulation: testing MDL stopping vs. pattern explosion (K* in {0, 1, 2, 3})."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

from scripts.run_experiments import make_splits
from sqrt_sd.data.synthetic import generate_planted_k_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_dssd_subgroup_set


def _rule_set_recovery(
    discovered_witem_lists: List[List[str]],
    planted_rules: List[List[str]],
) -> Dict[str, float]:
    """Exact rule-set recovery Precision, Recall, and F1 against planted ground-truth rules."""
    planted_sets: List[Set[str]] = [set(r) for r in planted_rules]
    disc_sets: List[Set[str]] = [set(r) for r in discovered_witem_lists]

    if not planted_sets and not disc_sets:
        return {"rule_set_precision": 1.0, "rule_set_recall": 1.0, "rule_set_f1": 1.0}
    if not disc_sets:
        return {"rule_set_precision": 1.0 if not planted_sets else 0.0, "rule_set_recall": 0.0, "rule_set_f1": 0.0}
    if not planted_sets:
        return {"rule_set_precision": 0.0, "rule_set_recall": 1.0, "rule_set_f1": 0.0}

    matched_planted = set()
    correct_disc = 0
    for ds in disc_sets:
        found = False
        for p_idx, ps in enumerate(planted_sets):
            if ds == ps:
                found = True
                matched_planted.add(p_idx)
                break
        if found:
            correct_disc += 1

    prec = correct_disc / len(disc_sets)
    rec = len(matched_planted) / len(planted_sets)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "rule_set_precision": round(prec, 3),
        "rule_set_recall": round(rec, 3),
        "rule_set_f1": round(f1, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-max", type=int, default=5, help="Maximum rule budget K_max.")
    parser.add_argument("--n-entities", type=int, default=2500)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/robustness_mdl_sim.json"))
    args = parser.parse_args()

    results: Dict[str, object] = {}
    print(f"\n================ PLANTED-K* ROBUSTNESS SIMULATION (N={args.n_entities}, K_max={args.k_max}) ================")

    for k_true in (0, 1, 2, 3):
        ds = generate_planted_k_benchmark(
            k_true=k_true,
            n_entities=args.n_entities,
            label_noise=0.02,
            seed=args.seed + k_true,
        )
        ser = serialize_relational_dataset(ds, max_hops=2)
        tr, va, te = make_splits(ser.y, seed=args.seed + k_true)
        planted = ds.schema.ground_truth["planted_rules"]

        # Run SQRT + DSSD with MDL Stopping (budget K_max)
        res_mdl = train_dssd_subgroup_set(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=2,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=True,
            ),
            TrainConfig(
                objective="wracc",
                epochs=args.epochs,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.05,
                entropy_weight=0.002,
                sparse_warmup_epochs=10,
                seed=args.seed + k_true,
            ),
            tr,
            va,
            te,
            num_subgroups=args.k_max,
            overlap_gamma=0.0,
            desc_div_weight=0.02,
            cover_by="hard_rule",
            use_mdl_stopping=True,
            mdl_min_gain_bits=5.0,
        )
        m = res_mdl["metrics"]
        disc_witems = [sg["witems"] for sg in m["all_subgroups"]]
        rec = _rule_set_recovery(disc_witems, planted)
        m.update(rec)
        m["k_true"] = k_true

        print(
            f"\n[K* = {k_true}] Discovered K_hat = {m['num_subgroups_found']}/{args.k_max} "
            f"| Hard Union WRAcc = {m['set_hard_union_wracc']:.3f} "
            f"| MDL Gain = {m['test_mdl_compression_gain_bits']:.1f} bits "
            f"| RuleSet F1 = {rec['rule_set_f1']:.2f} "
            f"| Stop: {m['stop_reason']}"
        )
        for sg in m["all_subgroups"]:
            print(
                f"  Rule {sg['slot']+1} (+{sg['mdl_gain_train_bits']:.1f}b train / +{sg['mdl_gain_val_bits']:.1f}b val): "
                f"hard_WRAcc={sg['hard_wracc']:.3f} | {sg['clause']}"
            )
        results[f"k_true_{k_true}"] = m

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved robustness simulation results to {args.output}")


if __name__ == "__main__":
    main()
