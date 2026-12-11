#!/usr/bin/env python3
"""Demonstrate DSSD joint set discovery (overlap_gamma in {0.0, 0.5, 1.0}) and variable-bound rule extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from scripts.run_experiments import make_splits
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import generate_multisubtype_benchmark
from sqrt_sd.data.witemizer import SerializedDataset, serialize_relational_dataset
from sqrt_sd.metrics.subgroup import jaccard_index
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt, train_dssd_subgroup_set


def run_multisubtype_sweep(seed: int = 42) -> Dict[str, object]:
    print("\n================ 1. MULTI-SUBTYPE DSSD SWEEP (K=2) ================")
    ds = generate_multisubtype_benchmark(n_entities=2000, seed=seed)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr, va, te = make_splits(ser.y, seed=seed)

    df_t = ds.tables["target"]
    in_a_te = df_t["in_subtype_a"].to_numpy(dtype=bool)[te]
    in_b_te = df_t["in_subtype_b"].to_numpy(dtype=bool)[te]

    out: Dict[str, object] = {}
    for gamma in (0.0, 0.5, 1.0):
        desc_w = 0.05 if gamma < 1.0 else 0.0
        res = train_dssd_subgroup_set(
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
                epochs=45,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.05,
                entropy_weight=0.01,
                seed=seed,
            ),
            tr,
            va,
            te,
            num_subgroups=2,
            overlap_gamma=gamma,
            desc_div_weight=desc_w,
        )
        m = res["metrics"]
        sm = res["soft_masks"]

        print(
            f"\n--- overlap_gamma = {gamma} | Union Cov={m['set_union_coverage']:.3f} | "
            f"Union WRAcc={m['set_union_wracc']:.3f} | Hard Union WRAcc={m['set_hard_union_wracc']:.3f} | "
            f"Pairwise Jaccard={m['set_mean_pairwise_jaccard']:.3f} ---"
        )
        for sg in m["all_subgroups"]:
            k = sg["slot"]
            ja = jaccard_index(sm[:, k], in_a_te)
            jb = jaccard_index(sm[:, k], in_b_te)
            sg["jaccard_A"] = round(ja, 3)
            sg["jaccard_B"] = round(jb, 3)
            print(
                f"  Slot {k+1}: soft_WRAcc={sg['soft_wracc']:.3f} (cov={sg['soft_coverage']:.2f}) | "
                f"hard_WRAcc={sg['hard_wracc']:.3f} (fid={sg['soft_hard_fidelity']:.2f}) | "
                f"Jacc(A)={ja:.2f}, Jacc(B)={jb:.2f}"
            )
            print(f"          Clause: {sg['clause']}")
        out[f"gamma_{gamma}"] = m
    return out


def run_trains_and_mutag_dssd(classic_dir: Path, seed: int = 42) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name, k_slots, epochs in (("trains", 3, 55), ("mutagenesis_188", 3, 40)):
        ds_path = classic_dir / name
        if not ds_path.exists():
            continue
        print(f"\n================ 2. {name.upper()} DSSD (K={k_slots}) ================")
        ser = SerializedDataset.load(ds_path / "serialized")
        if name == "trains":
            tr = va = te = np.arange(len(ser.y))
            bs = 20
        else:
            tr, va, te = make_splits(ser.y, seed=seed)
            bs = 32

        out[name] = {}
        for gamma in (0.0, 0.5, 1.0):
            desc_w = 0.08 if gamma < 1.0 else 0.0
            res = train_dssd_subgroup_set(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    pooling_attn="entmax15",
                    use_edge_bias=True,
                ),
                TrainConfig(
                    objective="wracc",
                    epochs=epochs,
                    batch_size=bs,
                    lr=3e-3,
                    bce_weight=0.05,
                    entropy_weight=0.015,
                    seed=seed,
                ),
                tr,
                va,
                te,
                num_subgroups=k_slots,
                overlap_gamma=gamma,
                desc_div_weight=desc_w,
            )
            m = res["metrics"]
            print(
                f"\n--- {name} | gamma={gamma} | Union Cov={m['set_union_coverage']:.2f} | "
                f"Union WRAcc={m['set_union_wracc']:.3f} | Hard Union WRAcc={m['set_hard_union_wracc']:.3f} | "
                f"Pairwise Jacc={m['set_mean_pairwise_jaccard']:.3f} ---"
            )
            for sg in m["all_subgroups"]:
                print(
                    f"  Slot {sg['slot']+1}: soft={sg['soft_count']}/{len(te)} ({sg['soft_pos_count']} pos, "
                    f"WRAcc={sg['soft_wracc']:.3f}) | hard={sg['hard_count']}/{len(te)} "
                    f"(WRAcc={sg['hard_wracc']:.3f}, fid={sg['soft_hard_fidelity']:.2f})"
                )
                print(f"          Clause: {sg['clause']}")
            out[name][f"gamma_{gamma}"] = m
    return out


def run_coreference_clause_check(synth_dir: Path, seed: int = 42) -> Dict[str, object]:
    print("\n================ 3. VARIABLE-BOUND CHAIN RECONSTRUCTION (d=1, 2, 3) ================")
    out: Dict[str, object] = {}
    for d in (1, 2, 3):
        name = f"coreference_d{d}"
        ds = RelationalDataset.load(synth_dir / name)
        ser = SerializedDataset.load(synth_dir / name / "serialized")
        tr, va, te = make_splits(ser.y, seed=seed + d)
        res = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=2 if d <= 2 else 3,
                d_ff=128,
                num_subgroups=1,
                pooling_attn="entmax15",
                use_edge_bias=True,
            ),
            TrainConfig(
                objective="wracc",
                epochs=45,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.1,
                seed=seed + d,
            ),
            tr,
            va,
            te,
            true_witems=ds.schema.ground_truth["true_witems"],
        )
        m = res["metrics"]
        print(
            f"[{name}] Soft WRAcc={m['test_wracc']:.3f} | Hard Rule WRAcc={m['test_hard_rule_wracc']:.3f} | "
            f"Fidelity={m['test_soft_hard_fidelity']:.3f} | RuleF1={m['rule_f1']:.2f}"
        )
        print(f"         Reconstructed Clause: {m['extracted_clause']}")
        out[name] = m
    return out


def main() -> None:
    results = {
        "multisubtype": run_multisubtype_sweep(seed=42),
        "classic_dssd": run_trains_and_mutag_dssd(Path("data/classic"), seed=42),
        "coreference_clauses": run_coreference_clause_check(Path("data/generated"), seed=42),
    }
    out_path = Path("results/dssd_and_clauses.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved DSSD & variable-bound clause results to {out_path}")


if __name__ == "__main__":
    main()
