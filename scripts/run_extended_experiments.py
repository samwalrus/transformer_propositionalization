#!/usr/bin/env python3
"""Extended experiments: Cross-Table Wordification, RELAGGS, RSD/TreeLiker, Complex Aggregates, and Correlation EMM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from scripts.run_experiments import make_splits
from sqrt_sd.baselines.methods import (
    run_relaggs_baseline,
    run_rsd_treeliker_baseline,
    run_wordification_beam_sd,
    run_wordification_corr_emm_baseline,
)
from sqrt_sd.data.classic.extra_loaders import load_windsor_housing_emm
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import (
    generate_aggregate_avg_benchmark,
    generate_aggregate_count_benchmark,
    generate_coreference_benchmark,
    generate_correlation_emm_benchmark,
)
from sqrt_sd.data.witemizer import (
    SerializedDataset,
    serialize_relational_dataset,
    wordification_feature_matrix,
)
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt


def _mean_sd(vals: List[float], prec: int = 3) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    return f"{arr.mean():.{prec}f} ± {arr.std():.{prec}f}"


def exp_cross_table_and_baselines(seeds: List[int]) -> Dict[str, Any]:
    """Experiment A: Cross-Table Wordification, RELAGGS, and RSD/TreeLiker on 2, 3, and 4 tables."""
    print("\n=== EXP A: Expanded Propositionalization Baselines (2, 3, 4 tables) ===", flush=True)
    out: Dict[str, Any] = {"by_depth": {}, "cross_table_scaling": []}

    for d in (1, 2, 3):
        per_seed = []
        for seed in seeds:
            ds = generate_coreference_benchmark(depth=d, n_entities=2000, seed=seed + 10 * d)
            ser = serialize_relational_dataset(ds, max_hops=3)
            tr, va, te = make_splits(ser.y, seed=seed + 10 * d)

            t0 = time.perf_counter()
            w_xt2 = run_wordification_beam_sd(
                ds, tr, te, word_att_length=2, cross_table=True, max_features=80_000
            )
            w_xt2["time_sec"] = round(time.perf_counter() - t0, 3)

            t0 = time.perf_counter()
            rel = run_relaggs_baseline(ds, tr, te)
            rel["time_sec"] = round(time.perf_counter() - t0, 3)

            t0 = time.perf_counter()
            rsd = run_rsd_treeliker_baseline(ds, tr, te, max_hops=min(d + 1, 2))
            rsd["time_sec"] = round(time.perf_counter() - t0, 3)

            per_seed.append(
                {
                    "seed": seed,
                    "word_cross_n2": w_xt2,
                    "relaggs": rel,
                    "rsd_treeliker": rsd,
                }
            )
        out["by_depth"][f"d{d}"] = per_seed
        print(
            f"  d={d} ({d+1} tables) | "
            f"Cross-Word(n=2): {_mean_sd([x['word_cross_n2']['test_wracc'] for x in per_seed])} "
            f"(dim={per_seed[0]['word_cross_n2']['feature_dim']}) | "
            f"RELAGGS: {_mean_sd([x['relaggs']['test_wracc'] for x in per_seed])} "
            f"(dim={per_seed[0]['relaggs']['feature_dim']}) | "
            f"RSD/TreeLiker: {_mean_sd([x['rsd_treeliker']['test_wracc'] for x in per_seed])} "
            f"(pruned={per_seed[0]['rsd_treeliker']['pruned_feature_dim']})",
            flush=True,
        )

    # Cross-table Wordification scaling vs. table width C AND table count (2, 3, 4 tables)
    print("\n--- Cross-Table Wordification Feature Explosion vs. C and #Tables ---", flush=True)
    for d in (1, 2, 3):
        for c_dist in (2, 4, 8, 12):
            ds = generate_coreference_benchmark(
                depth=d, n_entities=300, n_children=3, n_distractor_attrs=c_dist, seed=42
            )
            ser = serialize_relational_dataset(ds, max_hops=3)
            t0 = time.perf_counter()
            _, v_xt2 = wordification_feature_matrix(
                ds, word_att_length=2, max_hops=3, cross_table=True, max_features=150_000
            )
            dt2 = time.perf_counter() - t0
            t0 = time.perf_counter()
            _, v_xt3 = wordification_feature_matrix(
                ds, word_att_length=3, max_hops=3, cross_table=True, max_features=150_000
            )
            dt3 = time.perf_counter() - t0
            rec = {
                "n_tables": d + 1,
                "n_distractors": c_dist,
                "sqrt_atomic_vocab": len(ser.vocab) - 1,
                "word_cross_n2_dim": len(v_xt2),
                "word_cross_n2_sec": round(dt2, 3),
                "word_cross_n3_dim": len(v_xt3),
                "word_cross_n3_capped": len(v_xt3) >= 150_000,
                "word_cross_n3_sec": round(dt3, 3),
                "sample_cross_witem": next((w for w in v_xt2 if "__FK__" in w), ""),
            }
            out["cross_table_scaling"].append(rec)
            print(
                f"  Tables={d+1}, C={c_dist:<2} | SQRT_V={rec['sqrt_atomic_vocab']:<3} | "
                f"Cross-Word(n=2)={rec['word_cross_n2_dim']:<6} | "
                f"Cross-Word(n=3)={rec['word_cross_n3_dim']:<7}{'*' if rec['word_cross_n3_capped'] else ''}",
                flush=True,
            )
    return out


def exp_complex_aggregates(seeds: List[int]) -> Dict[str, Any]:
    """Experiment B: Complex Aggregates (COUNT >= 3 and Conditional AVG) — synthetic + real datasets."""
    print("\n=== EXP B1: Synthetic Complex-Aggregate Benchmarks (COUNT & Conditional AVG) ===", flush=True)
    out: Dict[str, Any] = {"synthetic": {}, "real_multi_table": {}}

    for task_name, gen_fn in [
        ("agg_count", generate_aggregate_count_benchmark),
        ("agg_avg", generate_aggregate_avg_benchmark),
    ]:
        runs: List[Dict[str, Any]] = []
        for seed in seeds:
            ds = gen_fn(n_entities=2000, seed=seed + 500)
            ser = serialize_relational_dataset(ds, max_hops=2)
            tr, va, te = make_splits(ser.y, seed=seed + 500)

            w2 = run_wordification_beam_sd(ds, tr, te, word_att_length=2, cross_table=True)
            rel = run_relaggs_baseline(ds, tr, te)
            rsd = run_rsd_treeliker_baseline(ds, tr, te, max_hops=2)

            sq_res: Dict[str, Any] = {}
            for agg_mode in ("existential", "mean", "sum", "hybrid"):
                m = train_and_evaluate_sqrt(
                    ser,
                    SQRTConfig(
                        vocab_size=len(ser.vocab),
                        num_tables=len(ser.table_vocab),
                        d_model=64,
                        n_heads=4,
                        n_layers=2,
                        d_ff=128,
                        pooling_attn="entmax15",
                        pooling_agg=agg_mode,
                        strict_schema_mask=True,
                    ),
                    TrainConfig(
                        objective="wracc",
                        epochs=50,
                        batch_size=128,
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
                )["metrics"]
                sq_res[f"sqrt_{agg_mode}"] = m

            runs.append(
                {
                    "seed": seed,
                    "word_cross_n2": w2,
                    "relaggs": rel,
                    "rsd_treeliker": rsd,
                    **sq_res,
                }
            )

        out["synthetic"][task_name] = runs
        print(f"  [{task_name}] (3 seeds Mean ± SD Test WRAcc / AUROC):", flush=True)
        for key in ("word_cross_n2", "relaggs", "rsd_treeliker", "sqrt_existential", "sqrt_mean", "sqrt_sum", "sqrt_hybrid"):
            wr = _mean_sd([r[key]["test_wracc"] for r in runs])
            au = _mean_sd([r[key]["test_auroc"] for r in runs])
            extra = ""
            if key == "sqrt_hybrid" and "agg_weights" in runs[0][key]:
                aw = {
                    k: round(float(np.mean([r[key]["agg_weights"][k] for r in runs])), 2)
                    for k in ("existential", "mean", "sum")
                }
                extra = f" | mix={aw}"
            print(f"    {key:<18}: WRAcc={wr} | AUROC={au}{extra}", flush=True)

    # B2: Real multi-table datasets comparing RELAGGS, RSD/TreeLiker, Cross-Word, SQRT(Ex) vs SQRT(Hybrid)
    print("\n=== EXP B2: Expanded Baselines & Hybrid Aggregates on Real Multi-Table Datasets (5-fold CV) ===", flush=True)
    classic_dir = Path("data/classic")
    for ds_name in ("trains", "mutagenesis_42", "mutagenesis_188", "carcinogenesis", "imdb_top", "zendo2_noisy"):
        ds = RelationalDataset.load(classic_dir / ds_name)
        ser = SerializedDataset.load(classic_dir / ds_name / "serialized")
        rng = np.random.default_rng(42)
        n_folds = 5
        folds = np.zeros(len(ser.y), dtype=np.int64)
        for cls in (0, 1):
            idx = np.where(ser.y == cls)[0]
            rng.shuffle(idx)
            for k, i in enumerate(idx):
                folds[i] = k % n_folds

        fold_rows = []
        for fold in range(n_folds):
            te = np.where(folds == fold)[0]
            rest = np.where(folds != fold)[0]
            va = np.where(folds == (fold + 1) % n_folds)[0]
            tr = np.where((folds != fold) & (folds != (fold + 1) % n_folds))[0]
            if len(tr) < 4:
                tr, va = rest, te

            w_xt = run_wordification_beam_sd(ds, rest, te, word_att_length=2, cross_table=True, max_features=50_000)
            rel = run_relaggs_baseline(ds, rest, te)
            rsd = run_rsd_treeliker_baseline(ds, rest, te, max_hops=2)
            sq_hyb = train_and_evaluate_sqrt(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    pooling_attn="entmax15",
                    pooling_agg="hybrid",
                    strict_schema_mask=True,
                    dropout=0.15,
                ),
                TrainConfig(
                    objective="wracc",
                    epochs=50,
                    batch_size=32,
                    lr=2.5e-3,
                    bce_weight=0.15,
                    entropy_weight=0.002,
                    sparse_warmup_epochs=10,
                    seed=42 + fold,
                ),
                tr,
                va,
                te,
            )["metrics"]
            fold_rows.append(
                {
                    "fold": fold,
                    "word_cross_n2": w_xt,
                    "relaggs": rel,
                    "rsd_treeliker": rsd,
                    "sqrt_hybrid": sq_hyb,
                }
            )
        out["real_multi_table"][ds_name] = fold_rows
        print(
            f"  {ds_name:<16} | Cross-W2={_mean_sd([r['word_cross_n2']['test_wracc'] for r in fold_rows])} | "
            f"RELAGGS={_mean_sd([r['relaggs']['test_wracc'] for r in fold_rows])} | "
            f"RSD/TreeLiker={_mean_sd([r['rsd_treeliker']['test_wracc'] for r in fold_rows])} | "
            f"SQRT-Hybrid={_mean_sd([r['sqrt_hybrid']['test_wracc'] for r in fold_rows])} "
            f"(AUC {_mean_sd([r['sqrt_hybrid']['test_auroc'] for r in fold_rows])})",
            flush=True,
        )
    return out


def exp_correlation_emm(seeds: List[int]) -> Dict[str, Any]:
    """Experiment C: Correlation EMM (Duivesteijn et al., 2016) — Synthetic Relational + Windsor Housing."""
    print("\n=== EXP C1: Synthetic Relational Correlation-EMM (patients -> biomarkers) ===", flush=True)
    out: Dict[str, Any] = {"synthetic_corr_emm": [], "windsor_housing_emm": {}}

    for seed in seeds:
        ds = generate_correlation_emm_benchmark(n_entities=2500, rho_in=0.88, rho_out=0.0, seed=seed + 600)
        ser = serialize_relational_dataset(ds, max_hops=2)
        tr, va, te = make_splits(ser.subgroup_mask.astype(int), seed=seed + 600)
        tw = ds.schema.ground_truth["true_witems"]

        w1 = run_wordification_corr_emm_baseline(ds, tr, te, word_att_length=1, direction="higher")
        w2 = run_wordification_corr_emm_baseline(ds, tr, te, word_att_length=2, direction="higher")
        sq = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=2,
                d_ff=128,
                pooling_attn="entmax15",
                strict_schema_mask=True,
            ),
            TrainConfig(
                objective="corr_emm",
                emm_direction="higher",
                epochs=50,
                batch_size=256,
                lr=3e-3,
                entropy_weight=0.002,
                sparse_warmup_epochs=10,
                num_restarts=2,
                seed=seed,
            ),
            tr,
            va,
            te,
            true_witems=tw,
        )["metrics"]
        out["synthetic_corr_emm"].append({"seed": seed, "word_n1": w1, "word_n2": w2, "sqrt_corr_emm": sq})

    for key in ("word_n1", "word_n2", "sqrt_corr_emm"):
        ms = [r[key] for r in out["synthetic_corr_emm"]]
        print(
            f"  {key:<15} | Jaccard={_mean_sd([m['test_jaccard_S_star'] for m in ms])} | "
            f"r_in={_mean_sd([m['test_corr_in'] for m in ms])} vs r_out={_mean_sd([m['test_corr_out'] for m in ms])} | "
            f"EMM={_mean_sd([m['test_corr_emm_score'] for m in ms])} | F1={_mean_sd([m.get('rule_f1', 0.0) for m in ms], 2)}",
            flush=True,
        )

    print("\n=== EXP C2: Real Windsor Housing Correlation-EMM (price vs lotsize, N=546, 5-fold CV) ===", flush=True)
    ds_h = load_windsor_housing_emm(Path("data/raw/extra"))
    ser_h = serialize_relational_dataset(ds_h, max_hops=1)
    n_h = len(ser_h.y)

    for direction in ("abs", "lower", "higher"):
        rng = np.random.default_rng(42)
        perm = rng.permutation(n_h)
        folds = np.zeros(n_h, dtype=np.int64)
        for k, idx in enumerate(perm):
            folds[idx] = k % 5

        fold_rows = []
        for fold in range(5):
            te = np.where(folds == fold)[0]
            rest = np.where(folds != fold)[0]
            va = np.where(folds == (fold + 1) % 5)[0]
            tr = np.where((folds != fold) & (folds != (fold + 1) % 5))[0]

            w1 = run_wordification_corr_emm_baseline(ds_h, rest, te, word_att_length=1, direction=direction)
            w2 = run_wordification_corr_emm_baseline(ds_h, rest, te, word_att_length=2, direction=direction)
            sq = train_and_evaluate_sqrt(
                ser_h,
                SQRTConfig(
                    vocab_size=len(ser_h.vocab),
                    num_tables=len(ser_h.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    pooling_attn="entmax15",
                    strict_schema_mask=True,
                    dropout=0.15,
                ),
                TrainConfig(
                    objective="corr_emm",
                    emm_direction=direction,
                    epochs=60,
                    batch_size=128,
                    lr=3e-3,
                    entropy_weight=0.002,
                    sparse_warmup_epochs=10,
                    num_restarts=2,
                    seed=42 + fold,
                ),
                tr,
                va,
                te,
            )["metrics"]
            fold_rows.append({"fold": fold, "word_n1": w1, "word_n2": w2, "sqrt_corr_emm": sq})

        out["windsor_housing_emm"][direction] = fold_rows
        print(
            f"  Windsor ({direction:<6}) | "
            f"W1 EMM={_mean_sd([r['word_n1']['test_corr_emm_score'] for r in fold_rows])} "
            f"(r_in={_mean_sd([r['word_n1']['test_corr_in'] for r in fold_rows])}, "
            f"r_out={_mean_sd([r['word_n1']['test_corr_out'] for r in fold_rows])}) | "
            f"W2 EMM={_mean_sd([r['word_n2']['test_corr_emm_score'] for r in fold_rows])} | "
            f"SQRT EMM={_mean_sd([r['sqrt_corr_emm']['test_corr_emm_score'] for r in fold_rows])} "
            f"(r_in={_mean_sd([r['sqrt_corr_emm']['test_corr_in'] for r in fold_rows])}, "
            f"r_out={_mean_sd([r['sqrt_corr_emm']['test_corr_out'] for r in fold_rows])})",
            flush=True,
        )
        print(f"    Sample SQRT rule ({direction}): {fold_rows[0]['sqrt_corr_emm']['extracted_clause']}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/extended_results.json"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    seeds = [42, 43, 44]
    t0 = time.perf_counter()
    results = {
        "exp_a_baselines": exp_cross_table_and_baselines(seeds),
        "exp_b_aggregates": exp_complex_aggregates(seeds),
        "exp_c_correlation_emm": exp_correlation_emm(seeds),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved extended experiment results to {args.output} in {(time.perf_counter() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
