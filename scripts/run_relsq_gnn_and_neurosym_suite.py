#!/usr/bin/env python3
"""Comprehensive Comparative Suite for:
  - Exp 7: RelSQ-GNN + Official Google NLM + dILP on Shortcut-Free 3-Way Co-Ref (10 seeds)
  - Exp 8: SEGS Genomics Benchmarks (Task A Ontology Intersection & Task B Multi-Hop PPI
           Co-Ref + Conditional Partner Count, 10 seeds, ALL 10 methods including SEGS 2008,
           Official Hedwig 0.3.1, Official Syflow, Official NLM, dILP, Popper 5.0, DSSD, SSD++,
           RelSQ-Transformer, and RelSQ-GNN Hybrid)
  - Exp 9: RelSQ-GNN (1-Rule + Boosted Multi-Rule MDL List) + Official Syflow + Official NLM +
           dILP across ALL 11 real/RelBench/puzzle/single-table datasets (exact same 5-fold CV
           splits as exp4_real_and_relbench.json!)
  - Exp 10: Isolated-subprocess OS peak RSS (ru_maxrss) & wall-clock scaling for RelSQ-GNN,
           Official NLM, dILP, and Official Syflow across Distractors C, Size N, Fan-Out M,
           and Planted K*=2 Rule Budget (merging directly with exp6_true_rss_scaling.json!)

All summary statistics use unbiased sample standard deviation (ddof=1) and two-sided paired tests.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from sqrt_sd.baselines.neurosymbolic_baselines import (
    run_dilp_baseline,
    run_official_nlm_baseline,
    run_official_syflow_baseline,
)
from sqrt_sd.baselines.official_baselines import (
    run_official_popper,
    run_official_pysubgroup,
    run_official_ssdpp,
    run_pyg_rgcn_baseline,
)
from sqrt_sd.baselines.segs_hedwig import run_official_hedwig_baseline, run_segs_baseline
from sqrt_sd.data.relbench_f1 import load_rel_f1_dnf, load_rel_f1_drivers
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.segs_genomics import (
    generate_segs_ontology_benchmark,
    generate_segs_ppi_relational_benchmark,
)
from sqrt_sd.data.synthetic.coreference import (
    generate_coref_3way_benchmark,
    generate_coreference_benchmark,
)
from sqrt_sd.data.synthetic.robustness import generate_planted_k_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.aggregate_rule_extraction import extract_and_evaluate_hard_rule
from sqrt_sd.models.relsq_gnn import (
    train_relsq_gnn_boosted_list,
    train_relsq_gnn_single_slot,
)
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, predict_sqrt, train_and_evaluate_sqrt


def _stat(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "n": int(len(arr)),
    }


def _paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = aa - bb
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0}
    pt = float(stats.ttest_rel(aa, bb).pvalue)
    try:
        pw = float(stats.wilcoxon(diff).pvalue)
    except Exception:
        pw = 1.0
    return {"mean_diff": round(float(diff.mean()), 4), "p_ttest": round(pt, 5), "p_wilcoxon": round(pw, 5)}


def _run_relsq_transformer_helper(
    ds: RelationalDataset,
    ser: Any,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    *,
    d_model: int = 48,
    n_layers: int = 2,
    pooling_agg: str = "hybrid",
    epochs: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    m_cfg = SQRTConfig(
        vocab_size=len(ser.vocab),
        num_tables=max(1, len(ser.table_vocab)),
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        d_ff=2 * d_model,
        num_subgroups=1,
        dropout=0.1,
        pooling_attn="entmax15",
        pooling_agg=pooling_agg,
        use_edge_bias=True,
        strict_schema_mask=True,
    )
    t_cfg = TrainConfig(
        epochs=epochs,
        batch_size=64,
        lr=3e-3,
        weight_decay=1e-2,
        seed=seed,
        device="cpu",
    )
    t0 = time.perf_counter()
    res = train_and_evaluate_sqrt(ser, m_cfg, t_cfg, tr, va, te)
    model = res["model"]
    tr_out = predict_sqrt(model, ser, tr, batch_size=64, device="cpu", compute_rollout=True)
    te_out = predict_sqrt(model, ser, te, batch_size=64, device="cpu", compute_rollout=True)
    best_slot = int(res["metrics"].get("best_slot", 0))
    base_rule = res["rules"][best_slot] if res.get("rules") and best_slot < len(res["rules"]) else None
    hard = extract_and_evaluate_hard_rule(
        ds,
        ser,
        tr,
        te,
        tr_out,
        te_out,
        base_rule=base_rule,
        slot=best_slot,
        allow_aggregates=(pooling_agg == "hybrid"),
    )
    return {
        "time_sec": round(time.perf_counter() - t0, 3),
        "soft_test_wracc": float(res["metrics"].get("test_wracc", 0.0)),
        "hard_test_wracc": float(hard.test_wracc),
        "hard_test_coverage": float(hard.test_coverage),
        "soft_hard_fidelity": float(hard.soft_hard_fidelity),
        "prolog": hard.prolog,
    }


# ============================================================================
# EXP 7: RelSQ-GNN + Official NLM + dILP on Shortcut-Free 3-Way Co-Ref (10 seeds)
# ============================================================================

def run_exp7_coref3(out_dir: Path, n_seeds: int = 10) -> None:
    print("\n================ EXP 7: RelSQ-GNN + NLM + dILP on 3-Way Co-Ref (10 seeds) ================", flush=True)
    runs = []
    for i in range(n_seeds):
        seed = 42 + i
        ds = generate_coref_3way_benchmark(n_entities=1200, n_distractor_attrs=2, seed=seed)
        ser = serialize_relational_dataset(ds, max_hops=3)
        y = ser.y.astype(int)
        # Stratified 70/10/20 split matching exp1_coref_3way.json!
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        tr_va, te = next(skf.split(np.zeros(len(y)), y))
        cut = int(0.85 * len(tr_va))
        tr, va = tr_va[:cut], tr_va[cut:]

        r_gnn = train_relsq_gnn_single_slot(
            ds, ser, tr, va, te, d_model=48, n_layers=3, pooling_agg="existential", epochs=45, seed=seed
        )
        r_nlm = run_official_nlm_baseline(ser, tr, va, te, depth=3, hidden_dim=12, epochs=35, seed=seed)
        r_dilp = run_dilp_baseline(ser, tr, va, te, n_steps=3, n_invented=6, epochs=45, seed=seed)

        # Strip non-serializable fields from r_gnn
        gnn_clean = {k: v for k, v in r_gnn.items() if k not in ("test_mask", "train_mask", "base_clause", "hard_rule")}
        runs.append({"seed": seed, "relsq_gnn": gnn_clean, "official_nlm": r_nlm, "dilp": r_dilp})
        print(
            f"  seed {seed}: RelSQ-GNN hard={gnn_clean['hard_test_wracc']:.4f} (soft={gnn_clean['soft_test_wracc']:.4f}, fid={gnn_clean['soft_hard_fidelity']:.2f}) | "
            f"NLM={r_nlm['test_wracc']:.4f} | dILP hard={r_dilp['hard_test_wracc']:.4f}",
            flush=True,
        )

    summary = {
        "relsq_gnn_hard": _stat([r["relsq_gnn"]["hard_test_wracc"] for r in runs]),
        "relsq_gnn_soft": _stat([r["relsq_gnn"]["soft_test_wracc"] for r in runs]),
        "relsq_gnn_fidelity": _stat([r["relsq_gnn"]["soft_hard_fidelity"] for r in runs]),
        "relsq_gnn_solved_count": int(sum(r["relsq_gnn"]["hard_test_wracc"] >= 0.15 for r in runs)),
        "official_nlm_bb": _stat([r["official_nlm"]["test_wracc"] for r in runs]),
        "dilp_hard": _stat([r["dilp"]["hard_test_wracc"] for r in runs]),
        "dilp_soft": _stat([r["dilp"]["soft_test_wracc"] for r in runs]),
    }

    # Paired test against existing exp1_coref_3way.json RelSQ-Transformer if present
    exp1_p = out_dir / "exp1_coref_3way.json"
    if exp1_p.exists():
        e1 = json.loads(exp1_p.read_text())
        if len(e1["runs"]) == len(runs):
            gnn_h = [r["relsq_gnn"]["hard_test_wracc"] for r in runs]
            trf_h = [r["relsq_entmax"]["hard_test_wracc"] for r in e1["runs"]]
            x2_h = [r["cross2_dssd"]["top1_test_wracc"] for r in e1["runs"]]
            summary["paired_gnn_vs_transformer"] = _paired(gnn_h, trf_h)
            summary["paired_gnn_vs_cross2"] = _paired(gnn_h, x2_h)

    out = {"summary": summary, "runs": runs}
    (out_dir / "exp7_relsq_gnn_neurosym_coref3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  EXP 7 Summary:", json.dumps(summary, indent=2), flush=True)


# ============================================================================
# EXP 8: SEGS Genomics Benchmark (Task A Ontology & Task B Multi-Hop PPI, 10 seeds)
# ============================================================================

def run_exp8_segs_genomics(out_dir: Path, n_seeds: int = 10) -> None:
    print("\n================ EXP 8: SEGS Genomics Benchmarks (10 seeds each) ================", flush=True)
    tasks = [
        ("segs_ontology_intersect", generate_segs_ontology_benchmark),
        ("segs_ppi_relational", generate_segs_ppi_relational_benchmark),
    ]
    all_out: Dict[str, Any] = {}

    for tname, gen_fn in tasks:
        print(f"\n--- [{tname}] ---", flush=True)
        runs = []
        for i in range(n_seeds):
            seed = 42 + i
            ds = gen_fn(n_genes=1000, seed=seed)
            ser = serialize_relational_dataset(ds, max_hops=2)
            y = ser.y.astype(int)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            tr_va, te = next(skf.split(np.zeros(len(y)), y))
            cut = int(0.85 * len(tr_va))
            tr, va = tr_va[:cut], tr_va[cut:]

            r_segs = run_segs_baseline(ds, tr_va, te)
            r_hed = run_official_hedwig_baseline(ds, tr_va, te)
            r_dssd = run_official_pysubgroup(ds, tr_va, te, prop_method="word_cross_n2", num_subgroups=3)
            r_ssdpp = run_official_ssdpp(ds, tr_va, te, prop_method="word_cross_n2", max_rules=4)
            r_pop = run_official_popper(ds, tr_va, te, timeout_sec=12, noisy=True, max_train_examples=350, seed=seed)
            r_syf = run_official_syflow_baseline(ds, tr_va, te, prop_method="word_cross_n2", n_subgroups=1, epochs=80, max_features=64, seed=seed)
            r_dilp = run_dilp_baseline(ser, tr, va, te, n_steps=2, n_invented=6, epochs=40, seed=seed)
            r_nlm = run_official_nlm_baseline(ser, tr, va, te, depth=2, hidden_dim=12, epochs=35, seed=seed)
            r_rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=48, num_layers=2, epochs=35, seed=seed)
            r_trf = _run_relsq_transformer_helper(ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid", epochs=35, seed=seed)
            r_gnn = train_relsq_gnn_single_slot(ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid", epochs=40, seed=seed)
            gnn_clean = {k: v for k, v in r_gnn.items() if k not in ("test_mask", "train_mask", "base_clause", "hard_rule")}

            runs.append(
                {
                    "seed": seed,
                    "segs": r_segs,
                    "hedwig": r_hed,
                    "cross2_dssd": r_dssd,
                    "cross2_ssdpp": r_ssdpp,
                    "popper": r_pop,
                    "syflow": r_syf,
                    "dilp": r_dilp,
                    "nlm": r_nlm,
                    "rgcn": r_rgcn,
                    "relsq_trf": r_trf,
                    "relsq_gnn": gnn_clean,
                }
            )
            print(
                f"  seed {seed}: SEGS={r_segs['top1_test_wracc']:.3f} | Hedwig={r_hed['top1_test_wracc']:.3f} | "
                f"DSSD={r_dssd['top1_test_wracc']:.3f} | Popper={r_pop['test_wracc']:.3f} | "
                f"Syflow={r_syf['top1_test_wracc']:.3f} | dILP={r_dilp['hard_test_wracc']:.3f} | "
                f"Trf={r_trf['hard_test_wracc']:.3f} | GNN={gnn_clean['hard_test_wracc']:.3f}",
                flush=True,
            )

        summary = {
            "segs_hard": _stat([r["segs"]["top1_test_wracc"] for r in runs]),
            "hedwig_hard": _stat([r["hedwig"]["top1_test_wracc"] for r in runs]),
            "cross2_dssd_hard": _stat([r["cross2_dssd"]["top1_test_wracc"] for r in runs]),
            "cross2_ssdpp_hard": _stat([r["cross2_ssdpp"]["set_union_wracc"] for r in runs]),
            "popper_hard": _stat([r["popper"]["test_wracc"] for r in runs]),
            "syflow_hard": _stat([r["syflow"]["top1_test_wracc"] for r in runs]),
            "dilp_hard": _stat([r["dilp"]["hard_test_wracc"] for r in runs]),
            "relsq_trf_hard": _stat([r["relsq_trf"]["hard_test_wracc"] for r in runs]),
            "relsq_gnn_hard": _stat([r["relsq_gnn"]["hard_test_wracc"] for r in runs]),
            "relsq_gnn_fidelity": _stat([r["relsq_gnn"]["soft_hard_fidelity"] for r in runs]),
            "relsq_gnn_soft_bb": _stat([r["relsq_gnn"]["soft_test_wracc"] for r in runs]),
            "nlm_bb": _stat([r["nlm"]["test_wracc"] for r in runs]),
            "rgcn_bb": _stat([r["rgcn"]["test_wracc"] for r in runs]),
            "paired_gnn_vs_segs": _paired(
                [r["relsq_gnn"]["hard_test_wracc"] for r in runs],
                [r["segs"]["top1_test_wracc"] for r in runs],
            ),
            "paired_gnn_vs_hedwig": _paired(
                [r["relsq_gnn"]["hard_test_wracc"] for r in runs],
                [r["hedwig"]["top1_test_wracc"] for r in runs],
            ),
            "example_segs_rule": runs[0]["segs"]["rule"],
            "example_hedwig_rule": runs[0]["hedwig"]["rule"],
            "example_relsq_gnn_prolog": runs[0]["relsq_gnn"]["prolog"],
        }
        all_out[tname] = {"summary": summary, "runs": runs}
        print(f"  [{tname}] Summary:", json.dumps(summary, indent=2), flush=True)

    (out_dir / "exp8_segs_genomics.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")


# ============================================================================
# EXP 9: RelSQ-GNN (1-Rule + Boosted Multi-Rule List) + Syflow + NLM + dILP on ALL 11 Real Datasets
# ============================================================================

def run_exp9_real_and_boosted(out_dir: Path, classic_dir: Path) -> None:
    print("\n================ EXP 9: RelSQ-GNN + Boosted List + Syflow/NLM/dILP on ALL 11 Real Datasets ================", flush=True)
    specs = [
        ("trains", "puzzle", lambda: RelationalDataset.load(classic_dir / "trains"), "word_cross_n2", True, True),
        ("zendo2_noisy", "puzzle", lambda: RelationalDataset.load(classic_dir / "zendo2_noisy"), "word_cross_n2", True, True),
        ("mutagenesis_42", "real_multi", lambda: RelationalDataset.load(classic_dir / "mutagenesis_42"), "word_cross_n2", True, True),
        ("mutagenesis_188", "real_multi", lambda: RelationalDataset.load(classic_dir / "mutagenesis_188"), "word_cross_n2", True, True),
        ("carcinogenesis", "real_multi", lambda: RelationalDataset.load(classic_dir / "carcinogenesis"), "word_cross_n2", True, True),
        ("imdb_top", "real_multi", lambda: RelationalDataset.load(classic_dir / "imdb_top"), "word_cross_n2", True, True),
        ("rel_f1_drivers", "real_large_multi", lambda: load_rel_f1_drivers(), "word_cross_n2", True, False),
        ("rel_f1_dnf", "real_large_multi", lambda: load_rel_f1_dnf(max_entities=4000), "word_cross_n2", True, False),
        ("breast_cancer", "real_single", lambda: RelationalDataset.load(classic_dir / "breast_cancer"), "direct", False, False),
        ("tic_tac_toe", "real_single", lambda: RelationalDataset.load(classic_dir / "tic_tac_toe"), "direct", False, False),
        ("mushroom", "real_single", lambda: RelationalDataset.load(classic_dir / "mushroom"), "direct", False, False),
    ]

    all_out: Dict[str, Any] = {}
    for dname, cat, loader, prop_m, is_multi, run_nlm_dilp in specs:
        print(f"\n--- [{dname}] ({cat}) ---", flush=True)
        ds = loader()
        ser = serialize_relational_dataset(ds, max_hops=2 if is_multi else 1)
        y = ser.y.astype(int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = []

        for f_i, (tr_va, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            cut = max(4, int(0.85 * len(tr_va)))
            tr, va = tr_va[:cut], tr_va[cut:]
            if len(np.unique(y[va])) < 2:
                va = tr_va

            # 1. RelSQ-GNN Single-Rule (Hybrid on multi-table, Existential on single-table)
            r_gnn = train_relsq_gnn_single_slot(
                ds,
                ser,
                tr,
                va,
                te,
                d_model=48,
                n_layers=2,
                pooling_agg="hybrid" if is_multi else "existential",
                epochs=40 if len(y) < 3000 else 25,
                seed=42 + f_i,
            )
            gnn_clean = {k: v for k, v in r_gnn.items() if k not in ("test_mask", "train_mask", "base_clause", "hard_rule")}

            # 2. RelSQ-GNN Boosted Multi-Rule MDL List (k_max=6 on single/large, 4 on classic)
            k_cap = 6 if (not is_multi or len(y) >= 800) else 4
            r_boost = train_relsq_gnn_boosted_list(
                ds,
                ser,
                tr,
                va,
                te,
                k_max=k_cap,
                d_model=40,
                n_layers=2,
                pooling_agg="hybrid" if is_multi else "existential",
                epochs=32 if len(y) < 3000 else 20,
                min_uncovered=max(6, int(0.03 * len(tr))),
                min_rule_support=max(3, int(0.015 * len(tr))),
                use_mdl_stopping=True,
                seed=42 + f_i,
            )

            # 3. Official Syflow (And_Finder)
            r_syf = run_official_syflow_baseline(
                ds, tr_va, te, prop_method=prop_m, n_subgroups=3 if not is_multi else 1, epochs=80, max_features=64, seed=42 + f_i
            )

            # 4. Official Google NLM & dILP (on multi-table datasets where E <= 32 is tractable)
            r_nlm = None
            r_dilp = None
            if run_nlm_dilp:
                r_nlm = run_official_nlm_baseline(ser, tr, va, te, depth=2, hidden_dim=12, max_entities=24, epochs=30, seed=42 + f_i)
                r_dilp = run_dilp_baseline(ser, tr, va, te, n_steps=2, n_invented=5, max_entities=24, epochs=35, seed=42 + f_i)

            folds.append(
                {
                    "fold": f_i,
                    "relsq_gnn_1rule": gnn_clean,
                    "relsq_gnn_boost": r_boost,
                    "syflow": r_syf,
                    "nlm": r_nlm,
                    "dilp": r_dilp,
                }
            )

        summary: Dict[str, Any] = {
            "category": cat,
            "n_entities": int(len(y)),
            "relsq_gnn_1rule_hard": _stat([f["relsq_gnn_1rule"]["hard_test_wracc"] for f in folds]),
            "relsq_gnn_1rule_cov": _stat([f["relsq_gnn_1rule"]["hard_test_coverage"] for f in folds]),
            "relsq_gnn_1rule_fid": _stat([f["relsq_gnn_1rule"]["soft_hard_fidelity"] for f in folds]),
            "relsq_gnn_soft_bb": _stat([f["relsq_gnn_1rule"]["soft_test_wracc"] for f in folds]),
            "relsq_gnn_boost_union": _stat([f["relsq_gnn_boost"]["list_union_test_wracc"] for f in folds]),
            "relsq_gnn_boost_k": _stat([f["relsq_gnn_boost"]["k_found"] for f in folds]),
            "syflow_top1_hard": _stat([f["syflow"]["top1_test_wracc"] for f in folds]),
            "syflow_union_hard": _stat([f["syflow"]["set_union_wracc"] for f in folds]),
            "example_gnn_1rule": folds[0]["relsq_gnn_1rule"]["prolog"],
            "example_gnn_boost_list": folds[0]["relsq_gnn_boost"]["prolog_list"],
        }
        if run_nlm_dilp:
            summary["nlm_bb"] = _stat([f["nlm"]["test_wracc"] for f in folds])
            summary["dilp_hard"] = _stat([f["dilp"]["hard_test_wracc"] for f in folds])
            summary["dilp_soft_bb"] = _stat([f["dilp"]["soft_test_wracc"] for f in folds])

        all_out[dname] = {"summary": summary, "folds": folds}
        (out_dir / "exp9_relsq_gnn_and_neurosym_real.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")
        print(
            f"  [{dname}] GNN-1Rule={summary['relsq_gnn_1rule_hard']['mean']:.4f} | "
            f"GNN-Boost={summary['relsq_gnn_boost_union']['mean']:.4f} (k={summary['relsq_gnn_boost_k']['mean']:.1f}) | "
            f"Syflow={summary['syflow_top1_hard']['mean']:.4f} (u={summary['syflow_union_hard']['mean']:.4f})"
            + (f" | NLM={summary['nlm_bb']['mean']:.4f} | dILP={summary['dilp_hard']['mean']:.4f}" if run_nlm_dilp else ""),
            flush=True,
        )

    (out_dir / "exp9_relsq_gnn_and_neurosym_real.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")


# ============================================================================
# EXP 10: Isolated-Subprocess True OS Peak RSS (ru_maxrss) for RelSQ-GNN, NLM, dILP, Syflow
# ============================================================================

def _run_worker(axis: str, param: int, method: str) -> Dict[str, Any]:
    """Run one isolated benchmark measurement in a fresh subprocess to measure exact ru_maxrss."""
    t0 = time.perf_counter()
    res: Dict[str, Any] = {"method": method, "axis": axis, "param": param}

    if axis == "distractors":
        ds = generate_coreference_benchmark(depth=2, n_entities=1200, n_children=4, n_distractor_attrs=param, seed=42)
        ser = serialize_relational_dataset(ds, max_hops=2)
    elif axis == "dataset_size":
        ds = generate_coreference_benchmark(depth=2, n_entities=param, n_children=4, n_distractor_attrs=8, seed=42)
        ser = serialize_relational_dataset(ds, max_hops=2)
    elif axis == "rows_per_entity":
        ds = generate_coreference_benchmark(depth=2, n_entities=1000, n_children=param, n_distractor_attrs=4, seed=42)
        ser = serialize_relational_dataset(ds, max_hops=2)
    elif axis == "rule_budget":
        ds = generate_planted_k_benchmark(k_true=2, n_entities=1200, seed=42)
        ser = serialize_relational_dataset(ds, max_hops=2)
    else:
        raise ValueError(axis)

    n = len(ser.y)
    tr = np.arange(int(0.7 * n), dtype=np.int64)
    va = np.arange(int(0.7 * n), int(0.8 * n), dtype=np.int64)
    te = np.arange(int(0.8 * n), n, dtype=np.int64)
    tr_va = np.concatenate([tr, va])

    if method == "relsq_gnn":
        out = train_relsq_gnn_single_slot(ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid", epochs=30, seed=42)
        res["feature_dim"] = len(ser.vocab) - 1
        res["hard_wracc"] = out["hard_test_wracc"]
    elif method == "relsq_gnn_boost_mdl":
        out = train_relsq_gnn_boosted_list(ds, ser, tr, va, te, k_max=param, d_model=40, n_layers=2, pooling_agg="existential", epochs=30, use_mdl_stopping=True, seed=42)
        res["k_found"] = out["k_found"]
        res["union_wracc"] = out["list_union_test_wracc"]
    elif method == "official_nlm":
        max_e = max(24, param * 2 + 4) if axis == "rows_per_entity" else 24
        out = run_official_nlm_baseline(ser, tr, va, te, depth=2, hidden_dim=12, max_entities=min(max_e, 48), epochs=25, seed=42)
        res["feature_dim"] = len(ser.vocab) - 1
        res["wracc"] = out["test_wracc"]
    elif method == "dilp":
        max_e = max(24, param * 2 + 4) if axis == "rows_per_entity" else 24
        out = run_dilp_baseline(ser, tr, va, te, n_steps=2, n_invented=5, max_entities=min(max_e, 48), epochs=30, seed=42)
        res["feature_dim"] = len(ser.vocab) - 1
        res["hard_wracc"] = out["hard_test_wracc"]
    elif method == "official_syflow":
        out = run_official_syflow_baseline(ds, tr_va, te, prop_method="word_cross_n2", n_subgroups=1, epochs=60, max_features=64, seed=42)
        res["feature_dim"] = out["feature_dim"]
        res["wracc"] = out["top1_test_wracc"]

    res["time_sec"] = round(time.perf_counter() - t0, 3)
    # macOS ru_maxrss is in bytes; Linux is in kilobytes
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["peak_rss_mb"] = round(rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0, 2)
    return res


def run_exp10_true_rss_scaling(out_dir: Path) -> None:
    print("\n================ EXP 10: True OS Peak RSS Scaling for RelSQ-GNN, NLM, dILP, Syflow ================", flush=True)
    script = Path(__file__).resolve()

    def _spawn(axis: str, param: int, method: str) -> Dict[str, Any]:
        cmd = [sys.executable, str(script), "--worker", "--axis", axis, "--param", str(param), "--method", method]
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        for ln in cp.stdout.splitlines():
            if ln.startswith("__JSON__"):
                return json.loads(ln[len("__JSON__") :])
        raise RuntimeError(f"Worker failed ({axis}, {param}, {method}): {cp.stderr[-400:]}")

    out: Dict[str, Any] = {"distractors": [], "dataset_size": [], "rows_per_entity": [], "rule_budget": []}

    for c in [2, 4, 8, 16, 24]:
        row: Dict[str, Any] = {"n_distractors": c}
        for m in ["relsq_gnn", "official_nlm", "dilp", "official_syflow"]:
            row[m] = _spawn("distractors", c, m)
        out["distractors"].append(row)
        print(f"  C={c:2d}: GNN={row['relsq_gnn']['time_sec']:.1f}s/{row['relsq_gnn']['peak_rss_mb']:.0f}MB | NLM={row['official_nlm']['time_sec']:.1f}s/{row['official_nlm']['peak_rss_mb']:.0f}MB | dILP={row['dilp']['time_sec']:.1f}s/{row['dilp']['peak_rss_mb']:.0f}MB | Syf={row['official_syflow']['time_sec']:.1f}s/{row['official_syflow']['peak_rss_mb']:.0f}MB", flush=True)

    for n_val in [500, 1000, 2500, 5000, 10000]:
        row = {"n_entities": n_val}
        for m in ["relsq_gnn", "official_nlm", "dilp", "official_syflow"]:
            row[m] = _spawn("dataset_size", n_val, m)
        out["dataset_size"].append(row)
        print(f"  N={n_val:5d}: GNN={row['relsq_gnn']['time_sec']:.1f}s/{row['relsq_gnn']['peak_rss_mb']:.0f}MB | NLM={row['official_nlm']['time_sec']:.1f}s/{row['official_nlm']['peak_rss_mb']:.0f}MB | dILP={row['dilp']['time_sec']:.1f}s/{row['dilp']['peak_rss_mb']:.0f}MB | Syf={row['official_syflow']['time_sec']:.1f}s/{row['official_syflow']['peak_rss_mb']:.0f}MB", flush=True)

    for m_val in [2, 4, 8, 16, 32]:
        row = {"rows_per_entity": m_val}
        for m in ["relsq_gnn", "official_nlm", "dilp", "official_syflow"]:
            row[m] = _spawn("rows_per_entity", m_val, m)
        out["rows_per_entity"].append(row)
        print(f"  M={m_val:2d}: GNN={row['relsq_gnn']['time_sec']:.1f}s/{row['relsq_gnn']['peak_rss_mb']:.0f}MB | NLM={row['official_nlm']['time_sec']:.1f}s/{row['official_nlm']['peak_rss_mb']:.0f}MB | dILP={row['dilp']['time_sec']:.1f}s/{row['dilp']['peak_rss_mb']:.0f}MB | Syf={row['official_syflow']['time_sec']:.1f}s/{row['official_syflow']['peak_rss_mb']:.0f}MB", flush=True)

    for k_b in [1, 2, 3, 4, 5]:
        row = {"k_budget": k_b, "relsq_gnn_boost_mdl": _spawn("rule_budget", k_b, "relsq_gnn_boost_mdl")}
        out["rule_budget"].append(row)
        print(f"  K_max={k_b}: GNN-Boost-MDL k_found={row['relsq_gnn_boost_mdl']['k_found']} (w={row['relsq_gnn_boost_mdl']['union_wracc']:.3f}, t={row['relsq_gnn_boost_mdl']['time_sec']:.1f}s)", flush=True)

    (out_dir / "exp10_relsq_gnn_neurosym_scaling.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results/rigorous"))
    parser.add_argument("--classic-dir", type=Path, default=Path("data/classic"))
    parser.add_argument("--only", type=str, default="all", choices=("all", "exp7", "exp8", "exp9", "exp10"))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--axis", type=str, default="")
    parser.add_argument("--param", type=int, default=0)
    parser.add_argument("--method", type=str, default="")
    args = parser.parse_args()

    if args.worker:
        res = _run_worker(args.axis, args.param, args.method)
        print("__JSON__" + json.dumps(res), flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "exp7"):
        run_exp7_coref3(args.out_dir)
    if args.only in ("all", "exp8"):
        run_exp8_segs_genomics(args.out_dir)
    if args.only in ("all", "exp9"):
        run_exp9_real_and_boosted(args.out_dir, args.classic_dir)
    if args.only in ("all", "exp10"):
        run_exp10_true_rss_scaling(args.out_dir)


if __name__ == "__main__":
    main()
