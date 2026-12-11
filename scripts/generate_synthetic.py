#!/usr/bin/env python3
"""Generate all four synthetic relational subgroup discovery benchmarks and serialized witem caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import (
    generate_actionable_vs_passenger,
    generate_coreference_benchmark,
    generate_crosscutting_zoo,
    generate_perturbation_emm,
)
from sqrt_sd.data.witemizer import serialize_relational_dataset, wordification_feature_matrix


def build_benchmark_suite(seed: int = 42, n_entities: int = 2000) -> List[RelationalDataset]:
    """Instantiate the full synthetic benchmark suite."""
    return [
        # Simulation 3: Co-Reference Binding at depths d = 1, 2, 3
        generate_coreference_benchmark(depth=1, n_entities=n_entities, seed=seed),
        generate_coreference_benchmark(depth=2, n_entities=n_entities, seed=seed + 1),
        generate_coreference_benchmark(depth=3, n_entities=n_entities, seed=seed + 2),
        # Simulation 1: Cross-Cutting Zoo (nuisance-orthogonal)
        generate_crosscutting_zoo(n_entities=max(n_entities, 2500), seed=seed + 3),
        # Simulation 2: Actionable vs. Passenger (Regime A aligned & Regime B surprise)
        generate_actionable_vs_passenger(regime="aligned", n_entities=n_entities, seed=seed + 4),
        generate_actionable_vs_passenger(regime="surprise", n_entities=n_entities, seed=seed + 5),
        # Simulation 4: Perturbation EMM (heterogeneous causal slope)
        generate_perturbation_emm(n_entities=max(n_entities, 2500), seed=seed + 6),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated"),
        help="Root directory for generated relational datasets and serialized witem caches.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--n-entities", type=int, default=2000, help="Base number of target entities.")
    parser.add_argument("--max-hops", type=int, default=3, help="Max foreign-key BFS hops for serialization.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = build_benchmark_suite(seed=args.seed, n_entities=args.n_entities)

    manifest: List[Dict[str, object]] = []
    for ds in datasets:
        name = ds.schema.name
        ds_dir = args.output_dir / name
        ds.save(ds_dir)

        serialized = serialize_relational_dataset(ds, max_hops=args.max_hops)
        serialized.save(ds_dir / "serialized")

        # Also record classic Wordification vocabulary explosion (n=1 vs n=2) for reference
        _, vocab_n1 = wordification_feature_matrix(ds, word_att_length=1, max_hops=args.max_hops)
        _, vocab_n2 = wordification_feature_matrix(ds, word_att_length=2, max_hops=args.max_hops)

        entry = {
            "name": name,
            "task_type": ds.schema.task_type,
            "n_entities": int(len(serialized.lengths)),
            "n_tables": len(ds.tables),
            "atomic_vocab_size": len(serialized.vocab) - 1,  # excluding <PAD>
            "wordification_n1_dim": len(vocab_n1),
            "wordification_n2_dim": len(vocab_n2),
            "mean_witems_per_entity": round(float(serialized.lengths.mean()), 2),
            "max_witems_per_entity": int(serialized.lengths.max()),
            "subgroup_prevalence": round(float(serialized.subgroup_mask.mean()), 4)
            if serialized.subgroup_mask is not None
            else None,
            "rule": ds.schema.ground_truth.get("rule", ""),
        }
        manifest.append(entry)
        print(
            f"[OK] {name:<18} | N={entry['n_entities']:<4} | "
            f"tables={entry['n_tables']} | atomic_V={entry['atomic_vocab_size']:<3} | "
            f"word_n2_V={entry['wordification_n2_dim']:<4} | "
            f"witems/ent={entry['mean_witems_per_entity']:<5} | "
            f"prev={entry['subgroup_prevalence']}"
        )

    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nSaved {len(manifest)} benchmarks and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
