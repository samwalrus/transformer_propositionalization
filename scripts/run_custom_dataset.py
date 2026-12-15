#!/usr/bin/env python3
"""Run RelSQ-Transformer, RelSQ-GNN, or Row-Entity GNN on your own multi-table CSV dataset.

Expected directory layout:
    my_dataset/
    ├── schema.json          # Declares target_table, target_column, tables, and foreign_keys
    └── tables/
        ├── patients.csv     # Target table (must contain primary_key + target_column in {0, 1})
        └── lab_visits.csv   # Child table(s) linked via foreign_keys

Example:
    python scripts/run_custom_dataset.py \\
        --data-dir examples/toy_relational \\
        --encoder transformer \\
        --layers 2 \\
        --epochs 60 \\
        --output-rules /tmp/discovered_rules.pl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.relsq_gnn import train_relsq_gnn_single_slot
from sqrt_sd.models.row_entity_gnn import serialize_row_entity_dataset, train_row_entity_relsq_gnn
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, select_device, train_and_evaluate_sqrt


def _make_splits(y: np.ndarray, test_frac: float, val_frac: float, seed: int):
    idx_all = np.arange(len(y))
    y_int = y.astype(int)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trval_idx, test_idx = next(sss1.split(idx_all, y_int))
    rel_val = val_frac / max(1e-6, 1.0 - test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_sub, va_sub = next(sss2.split(trval_idx, y_int[trval_idx]))
    return trval_idx[tr_sub], trval_idx[va_sub], test_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RelSQ (Transformer / R-GCN / Row-Entity GNN) on custom CSV tables.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with schema.json and tables/*.csv")
    parser.add_argument(
        "--encoder",
        choices=["transformer", "rgcn", "row_gnn"],
        default="transformer",
        help="Neural relational encoder: transformer (RelSQ-Transformer), rgcn (RelSQ-GNN), or row_gnn (Row-Entity GNN)",
    )
    parser.add_argument("--layers", type=int, default=2, help="Number of relational message-passing / attention layers")
    parser.add_argument("--d-model", type=int, default=64, help="Hidden embedding dimension")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--pooling", choices=["existential", "hybrid", "mean", "sum"], default="existential")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, or cuda")
    parser.add_argument("--test-frac", type=float, default=0.25, help="Held-out test fraction")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction (checkpointing & rule pruning)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-rules", type=Path, default=None, help="Optional path to save extracted Prolog rule(s)")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON metrics")
    args = parser.parse_args()

    print(f"Loading relational dataset from {args.data_dir} ...", flush=True)
    dataset = RelationalDataset.load(args.data_dir)
    n_rows = len(dataset.tables[dataset.schema.target_table])
    print(
        f"  Schema '{dataset.schema.name}': {len(dataset.schema.tables)} tables, "
        f"{len(dataset.schema.foreign_keys)} foreign keys, {n_rows} target entities.",
        flush=True,
    )

    if args.encoder == "row_gnn":
        row_ser = serialize_row_entity_dataset(dataset)
        train_idx, val_idx, test_idx = _make_splits(row_ser.y, args.test_frac, args.val_frac, args.seed)
        res = train_row_entity_relsq_gnn(
            dataset=dataset,
            row_ser=row_ser,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            d_model=args.d_model,
            n_layers=args.layers,
            pooling_agg=args.pooling if args.pooling in ("existential", "hybrid") else "existential",
            epochs=args.epochs,
            seed=args.seed,
        )
        prolog_rule = str(res.get("prolog", ""))
        summary = {
            "encoder": "row_gnn",
            "dataset": dataset.schema.name,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "soft_test_wracc": round(float(res.get("soft_test_wracc", 0.0)), 4),
            "hard_test_wracc": round(float(res.get("hard_test_wracc", 0.0)), 4),
            "hard_test_coverage": round(float(res.get("hard_test_coverage", 0.0)), 4),
            "hard_test_fidelity": round(float(res.get("soft_hard_fidelity", 0.0)), 4),
            "prolog": prolog_rule,
        }
    else:
        ser = serialize_relational_dataset(dataset)
        train_idx, val_idx, test_idx = _make_splits(ser.y, args.test_frac, args.val_frac, args.seed)
        dev = select_device(args.device)
        print(
            f"  Serialized atomic witems: vocab={len(ser.vocab)}, max_tokens/entity={ser.token_ids.shape[1]}, "
            f"split={len(train_idx)}/{len(val_idx)}/{len(test_idx)}, device={dev}",
            flush=True,
        )

        if args.encoder == "transformer":
            mcfg = SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=args.d_model,
                n_heads=4,
                n_layers=args.layers,
                d_ff=2 * args.d_model,
                num_subgroups=1,
                pooling_attn="entmax15",
                pooling_agg=args.pooling,
                use_edge_bias=True,
                strict_schema_mask=True,
            )
            tcfg = TrainConfig(
                objective="wracc",
                epochs=args.epochs,
                seed=args.seed,
                device=str(dev),
            )
            res = train_and_evaluate_sqrt(
                dataset=ser,
                model_cfg=mcfg,
                train_cfg=tcfg,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                prune_rules=True,
            )
            m = res["metrics"]
            prolog_rule = str(m.get("extracted_clause") or m.get("extracted_rule") or "")
            summary = {
                "encoder": "transformer",
                "dataset": dataset.schema.name,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(test_idx)),
                "soft_test_wracc": round(float(m.get("test_wracc", 0.0)), 4),
                "hard_test_wracc": round(float(m.get("test_hard_rule_wracc", 0.0)), 4),
                "hard_test_coverage": round(float(m.get("test_hard_rule_coverage", 0.0)), 4),
                "hard_test_fidelity": round(float(m.get("test_soft_hard_fidelity", 0.0)), 4),
                "prolog": prolog_rule,
            }
        else:
            res = train_relsq_gnn_single_slot(
                dataset=dataset,
                serialized=ser,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                d_model=args.d_model,
                n_layers=args.layers,
                pooling_agg=args.pooling if args.pooling in ("existential", "hybrid") else "existential",
                readout="max",
                epochs=args.epochs,
                seed=args.seed,
                device_str=str(dev),
            )
            prolog_rule = str(res.get("prolog", ""))
            summary = {
                "encoder": "rgcn",
                "dataset": dataset.schema.name,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(test_idx)),
                "soft_test_wracc": round(float(res.get("soft_test_wracc", 0.0)), 4),
                "hard_test_wracc": round(float(res.get("hard_test_wracc", 0.0)), 4),
                "hard_test_coverage": round(float(res.get("hard_test_coverage", 0.0)), 4),
                "hard_test_fidelity": round(float(res.get("soft_hard_fidelity", 0.0)), 4),
                "prolog": prolog_rule,
            }

    print("\n=== Discovered Subgroup & Held-Out Evaluation ===")
    print(f"  Encoder:             {summary['encoder']}")
    print(f"  Soft Test WRAcc:     {summary['soft_test_wracc']:+.4f}")
    print(f"  Hard Rule WRAcc:     {summary['hard_test_wracc']:+.4f}")
    print(f"  Hard Rule Coverage:  {100.0 * summary['hard_test_coverage']:.1f}%")
    print(f"  Rule-to-Net Fidelity:{100.0 * summary['hard_test_fidelity']:.1f}%")
    print(f"  Executable Prolog:\n    {summary['prolog'] or '(abstained: no positive-gain rule on validation split)'}")

    if args.output_rules is not None:
        args.output_rules.parent.mkdir(parents=True, exist_ok=True)
        args.output_rules.write_text(f"% Discovered by RelSQ ({summary['encoder']}) on {summary['dataset']}\n{summary['prolog']}\n", encoding="utf-8")
        print(f"\nSaved Prolog rule to {args.output_rules}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved metrics JSON to {args.output_json}")


if __name__ == "__main__":
    main()
