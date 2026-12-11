#!/usr/bin/env python3
"""Download, convert, serialize, and summarize the classic relational ILP benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from sqrt_sd.data.classic import (
    ALL_REAL_DATASETS,
    CLASSIC_DATASETS,
    prepare_classic_dataset,
    prepare_extra_dataset,
)
from sqrt_sd.data.witemizer import serialize_relational_dataset, wordification_feature_matrix
from sqrt_sd.metrics.subgroup import fit_l2_logistic_cv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(ALL_REAL_DATASETS),
        choices=list(ALL_REAL_DATASETS),
        help="Real/classic datasets to prepare.",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/classic"))
    parser.add_argument("--extra-raw-dir", type=Path, default=Path("data/raw/extra"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/classic"))
    parser.add_argument("--n-bins", type=int, default=4, help="Quantile bins for numeric attributes.")
    parser.add_argument("--max-hops", type=int, default=3, help="Max FK BFS hops for serialization.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download raw files into --raw-dir without serializing.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []

    for name in args.datasets:
        if name in CLASSIC_DATASETS:
            ds = prepare_classic_dataset(
                name=name,
                raw_dir=args.raw_dir,
                n_bins=args.n_bins,
                force_download=args.force_download,
            )
        else:
            ds = prepare_extra_dataset(
                name=name,
                raw_dir=args.extra_raw_dir,
                n_bins=args.n_bins,
                force_download=args.force_download,
            )
        if args.download_only:
            print(f"[DOWNLOADED] {name} -> {args.raw_dir / name}")
            continue
        ds_dir = args.output_dir / name
        ds.save(ds_dir)

        ser = serialize_relational_dataset(ds, max_hops=args.max_hops)
        ser.save(ds_dir / "serialized")

        # Baseline diagnostic: unigram Wordification (n=1) vs compound (n=2)
        X_n1, vocab_n1 = wordification_feature_matrix(ds, word_att_length=1, max_hops=args.max_hops)
        X_n2, vocab_n2 = wordification_feature_matrix(ds, word_att_length=2, max_hops=args.max_hops)
        n_folds = min(5, int(min(ser.y.sum(), (1 - ser.y).sum())))
        cv_n1 = fit_l2_logistic_cv(X_n1, ser.y, n_folds=max(2, n_folds), l2_reg=1.0, seed=42)
        cv_n2 = fit_l2_logistic_cv(X_n2, ser.y, n_folds=max(2, n_folds), l2_reg=1.0, seed=42)

        entry = {
            "name": name,
            "n_entities": int(len(ser.lengths)),
            "pos_rate": round(float(ser.y.mean()), 4),
            "n_tables": len(ds.tables),
            "atomic_vocab_size": len(ser.vocab) - 1,
            "wordification_n1_dim": len(vocab_n1),
            "wordification_n2_dim": len(vocab_n2),
            "mean_witems_per_entity": round(float(ser.lengths.mean()), 2),
            "max_witems_per_entity": int(ser.lengths.max()),
            "word_n1_logreg_auroc": round(cv_n1["cv_auroc"], 4),
            "word_n1_logreg_wracc": round(cv_n1["cv_wracc"], 4),
            "word_n2_logreg_auroc": round(cv_n2["cv_auroc"], 4),
            "word_n2_logreg_wracc": round(cv_n2["cv_wracc"], 4),
            "source": ds.schema.ground_truth.get("source", ""),
        }
        manifest.append(entry)
        print(
            f"[OK] {name:<16} | N={entry['n_entities']:<4} (pos={entry['pos_rate']:.2f}) | "
            f"tables={entry['n_tables']} | atomic_V={entry['atomic_vocab_size']:<3} | "
            f"n2_V={entry['wordification_n2_dim']:<4} | "
            f"witems/ent={entry['mean_witems_per_entity']:<6} (max={entry['max_witems_per_entity']:<3}) | "
            f"LogReg(n=1) AUC={entry['word_n1_logreg_auroc']:.3f} | "
            f"LogReg(n=2) AUC={entry['word_n2_logreg_auroc']:.3f}"
        )

    if args.download_only:
        return
    manifest_path = args.output_dir / "manifest.json"
    merged: Dict[str, Dict[str, object]] = {}
    if manifest_path.exists():
        for existing in json.loads(manifest_path.read_text(encoding="utf-8")):
            merged[str(existing["name"])] = existing
    for entry in manifest:
        merged[str(entry["name"])] = entry
    ordered = [merged[k] for k in ALL_REAL_DATASETS if k in merged] + [
        v for k, v in merged.items() if k not in ALL_REAL_DATASETS
    ]
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(ordered, fh, indent=2)
    print(f"\nSaved {len(manifest)} benchmarks ({len(ordered)} total in manifest) to {manifest_path}")


if __name__ == "__main__":
    main()
