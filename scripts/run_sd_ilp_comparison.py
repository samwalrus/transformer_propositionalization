#!/usr/bin/env python3
"""Head-to-head comparison against explicit two-stage Prop->DSSD, Prop->SSD++, Real Metagol, and Noisy Popper-ILP."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from scripts.run_experiments import make_splits
from scripts.run_robustness_sim import _rule_set_recovery
from sqrt_sd.baselines.sd_and_ilp import (
    run_metagol_ilp,
    run_noisy_popper_ilp,
    run_prop_then_dssd,
    run_prop_then_ssdpp,
)
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import generate_coreference_benchmark, generate_planted_k_benchmark
from sqrt_sd.data.witemizer import SerializedDataset, serialize_relational_dataset
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt


def _ms(vals: List[float], prec: int = 3) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    return f"{arr.mean():.{prec}f} ± {arr.std():.{prec}f}"


def exp1_noise_and_probabilistic_sd(seeds: List[int]) -> Dict[str, Any]:
    """Exp 1: Noise sensitivity (0%, 5%, 15%, 25% flip noise) + Probabilistic Risk Cohort (45% vs 10%)."""
    print("\n=== EXP 1: Real Metagol & Noisy Popper-ILP vs. Prop->DSSD/SSD++ vs. SQRT (d=2, 3 tables) ===", flush=True)
    regimes = [
        ("noise_0pct", 0.0, False),
        ("noise_5pct", 0.05, False),
        ("noise_15pct", 0.15, False),
        ("noise_25pct", 0.25, False),
        ("prob_45_vs_10", 0.0, True),  # Classic subgroup discovery: P(y=1|S*)=0.45 vs P(y=1|~S*)=0.10!
    ]
    out: Dict[str, Any] = {}

    for rname, noise_p, is_prob in regimes:
        runs: List[Dict[str, Any]] = []
        for seed in seeds:
            ds = generate_coreference_benchmark(depth=2, n_entities=1500, n_distractor_attrs=4, seed=seed + 700)
            rng = np.random.default_rng(seed + 900)
            tdf = ds.tables[ds.schema.target_table].copy()
            s_true = tdf["is_subgroup"].to_numpy(dtype=bool)
            if is_prob:
                probs = np.where(s_true, 0.45, 0.10)
                tdf["y"] = (rng.random(len(tdf)) < probs).astype(np.int64)
            elif noise_p > 0.0:
                y_clean = tdf["y"].to_numpy(dtype=np.int64)
                flips = rng.random(len(y_clean)) < noise_p
                tdf["y"] = np.where(flips, 1 - y_clean, y_clean)
            ds = RelationalDataset(schema=ds.schema, tables={**ds.tables, ds.schema.target_table: tdf})
            ser = serialize_relational_dataset(ds, max_hops=3)
            tr, va, te = make_splits(ser.y, seed=seed + 700)

            mg = run_metagol_ilp(ds, tr, te, max_clauses=4, max_train_examples=80, timeout_sec=8, seed=seed)
            pp = run_noisy_popper_ilp(ds, tr, te, max_hops=2)
            w1_ssd = run_prop_then_ssdpp(ds, tr, te, prop_method="word_n1", k_max=3)
            xt_dssd = run_prop_then_dssd(ds, tr, te, prop_method="word_cross_n2", num_subgroups=3)
            xt_ssd = run_prop_then_ssdpp(ds, tr, te, prop_method="word_cross_n2", k_max=3)
            sq = train_and_evaluate_sqrt(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=64,
                    n_heads=4,
                    n_layers=3,
                    d_ff=128,
                    pooling_attn="entmax15",
                    strict_schema_mask=True,
                ),
                TrainConfig(
                    objective="wracc",
                    epochs=60,
                    batch_size=256,
                    lr=3e-3,
                    bce_weight=0.20,
                    entropy_weight=0.002,
                    sparse_warmup_epochs=10,
                    num_restarts=2,
                    seed=seed,
                ),
                tr,
                va,
                te,
                true_witems=ds.schema.ground_truth["true_witems"],
            )["metrics"]

            runs.append(
                {
                    "seed": seed,
                    "metagol": mg,
                    "noisy_popper": pp,
                    "word1_ssdpp": w1_ssd,
                    "cross2_dssd": xt_dssd,
                    "cross2_ssdpp": xt_ssd,
                    "sqrt": sq,
                }
            )
        out[rname] = runs
        mg_ok = sum(1 for r in runs if r["metagol"]["status"] == "ok")
        print(
            f"  {rname:<14} | Metagol={_ms([r['metagol']['test_wracc'] for r in runs])} ({mg_ok}/3 ok) | "
            f"Popper-Noisy={_ms([r['noisy_popper']['test_wracc'] for r in runs])} | "
            f"W1->SSD++={_ms([r['word1_ssdpp']['top1_test_wracc'] for r in runs])} | "
            f"Cross2->SSD++={_ms([r['cross2_ssdpp']['top1_test_wracc'] for r in runs])} | "
            f"SQRT={_ms([r['sqrt']['test_wracc'] for r in runs])} "
            f"(H {_ms([r['sqrt']['test_hard_rule_wracc'] for r in runs])})",
            flush=True,
        )
        if rname == "noise_0pct" and runs[0]["metagol"]["program"]:
            print(f"    Real Metagol learned (0% noise): {runs[0]['metagol']['program']}", flush=True)
    return out


def exp2_planted_k_prop_dssd_ssdpp(seeds: List[int]) -> Dict[str, Any]:
    """Exp 2: Explicit Prop->DSSD vs. Prop->SSD++ on Planted-K* (K* in 0..3, K_max=5)."""
    print("\n=== EXP 2: Explicit Prop->DSSD (K=5) vs. Prop->SSD++ on Planted-K* (K_max=5) ===", flush=True)
    out: Dict[str, Any] = {}
    for k_true in (0, 1, 2, 3):
        runs = []
        for seed in seeds:
            ds = generate_planted_k_benchmark(k_true=k_true, n_entities=2500, label_noise=0.02, seed=seed + 400 + k_true)
            ser = serialize_relational_dataset(ds, max_hops=2)
            tr, va, te = make_splits(ser.y, seed=seed + 400 + k_true)
            planted = ds.schema.ground_truth["planted_rules"]

            w1_ssd = run_prop_then_ssdpp(ds, tr, te, prop_method="word_n1", k_max=5)
            xt_dssd = run_prop_then_dssd(ds, tr, te, prop_method="word_cross_n2", num_subgroups=5, overlap_gamma=0.0)
            xt_ssd = run_prop_then_ssdpp(ds, tr, te, prop_method="word_cross_n2", k_max=5)

            for d_obj in (w1_ssd, xt_dssd, xt_ssd):
                d_obj.update(_rule_set_recovery(d_obj["rule_atomics"], planted))
            runs.append({"seed": seed, "word1_ssdpp": w1_ssd, "cross2_dssd": xt_dssd, "cross2_ssdpp": xt_ssd})
        out[f"k{k_true}"] = runs
        print(
            f"  K*={k_true} | W1->SSD++: K_hat={_ms([r['word1_ssdpp']['num_subgroups_found'] for r in runs], 2)} "
            f"(F1 {_ms([r['word1_ssdpp']['rule_set_f1'] for r in runs], 2)}) | "
            f"Cross2->DSSD(K=5): K_hat={_ms([r['cross2_dssd']['num_subgroups_found'] for r in runs], 2)} "
            f"(F1 {_ms([r['cross2_dssd']['rule_set_f1'] for r in runs], 2)}) | "
            f"Cross2->SSD++: K_hat={_ms([r['cross2_ssdpp']['num_subgroups_found'] for r in runs], 2)} "
            f"(F1 {_ms([r['cross2_ssdpp']['rule_set_f1'] for r in runs], 2)}, dim={runs[0]['cross2_ssdpp']['prop_feature_dim']})",
            flush=True,
        )
    return out


def exp3_real_datasets_dssd_ssdpp_ilp() -> Dict[str, Any]:
    """Exp 3: Explicit Prop->DSSD, Prop->SSD++, Real Metagol, and Noisy Popper-ILP on real datasets (5-fold CV)."""
    print("\n=== EXP 3: Real Datasets — Explicit Prop->DSSD, Prop->SSD++, Metagol, Noisy Popper-ILP (5-fold CV) ===", flush=True)
    classic_dir = Path("data/classic")
    specs = [
        ("trains", "word_cross_n2", True),
        ("mutagenesis_188", "word_cross_n2", False),
        ("carcinogenesis", "word_cross_n2", False),
        ("imdb_top", "word_cross_n2", False),
        ("zendo2_noisy", "word_cross_n2", True),
        ("breast_cancer", "direct", False),
        ("tic_tac_toe", "direct", False),
        ("mushroom", "direct", False),
    ]
    out: Dict[str, Any] = {}

    for ds_name, p_method, run_mg in specs:
        ds = RelationalDataset.load(classic_dir / ds_name)
        ser = SerializedDataset.load(classic_dir / ds_name / "serialized")
        rng = np.random.default_rng(42)
        folds = np.zeros(len(ser.y), dtype=np.int64)
        for cls in (0, 1):
            idx = np.where(ser.y == cls)[0]
            rng.shuffle(idx)
            for k, i in enumerate(idx):
                folds[i] = k % 5

        fold_rows = []
        for fold in range(5):
            te = np.where(folds == fold)[0]
            rest = np.where(folds != fold)[0]

            dssd = run_prop_then_dssd(ds, rest, te, prop_method=p_method, num_subgroups=5, overlap_gamma=0.5)
            ssdpp = run_prop_then_ssdpp(ds, rest, te, prop_method=p_method, k_max=5)
            pp = run_noisy_popper_ilp(ds, rest, te, max_hops=(1 if p_method == "direct" else 2))
            mg = (
                run_metagol_ilp(ds, rest, te, max_clauses=5, max_train_examples=120, timeout_sec=10, seed=42 + fold)
                if run_mg
                else None
            )
            fold_rows.append({"fold": fold, "dssd": dssd, "ssdpp": ssdpp, "noisy_popper": pp, "metagol": mg})

        out[ds_name] = fold_rows
        mg_str = ""
        if run_mg:
            ok_c = sum(1 for r in fold_rows if r["metagol"]["status"] == "ok")
            mg_str = f" | Metagol={_ms([r['metagol']['test_wracc'] for r in fold_rows])} ({ok_c}/5 ok)"
        print(
            f"  {ds_name:<16} ({p_method:<13}, dim={fold_rows[0]['ssdpp']['prop_feature_dim']:<5}) | "
            f"DSSD Top1={_ms([r['dssd']['top1_test_wracc'] for r in fold_rows])} (Union {_ms([r['dssd']['set_union_wracc'] for r in fold_rows])}) | "
            f"SSD++ Union={_ms([r['ssdpp']['set_union_wracc'] for r in fold_rows])} (K_hat={_ms([r['ssdpp']['num_subgroups_found'] for r in fold_rows], 1)}) | "
            f"Popper-Noisy={_ms([r['noisy_popper']['test_wracc'] for r in fold_rows])}{mg_str}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/sd_ilp_comparison.json"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    seeds = [42, 43, 44]
    t0 = time.perf_counter()
    res = {
        "exp1_noise_and_prob": exp1_noise_and_probabilistic_sd(seeds),
        "exp2_planted_k": exp2_planted_k_prop_dssd_ssdpp(seeds),
        "exp3_real_datasets": exp3_real_datasets_dssd_ssdpp_ilp(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved SD & ILP comparison results to {args.output} in {(time.perf_counter() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
