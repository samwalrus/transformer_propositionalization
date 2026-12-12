#!/usr/bin/env python3
"""Rigorous experimental suite addressing all methodological, statistical, and baseline-parity checks.

Key principles:
  - Uses OFFICIAL upstream implementations wherever available:
      * Official Popper 5.0 (Clingo + SWI-Prolog + Janus + MaxSynth `--noisy`)
      * Official Metagol (SWI-Prolog + metagol.pl)
      * Official SSD++ (Hugo Proença's RuleList SubgroupListCategorical)
      * Official DSSD & Correlation EMM (pysubgroup 2.0)
      * Official PyTorch Geometric R-GCN (black-box reference)
      * Count/TF-aware Wordification (Perovšek et al., 2015) & Conditional-Aggregate Tree
  - ALWAYS evaluates RelSQ & RelSQ-Hybrid on ACTUAL EXTRACTED HARD PROLOG RULES (existential
    or conditional COUNT/AVG) out-of-sample, keeping Soft neural scores strictly in a separate
    Black-Box Classifier Reference section alongside PyG R-GCN and PropStar.
  - Reports SAMPLE SD (ddof=1), 10 seeds on synthetic suites, paired Wilcoxon / paired t-test
    p-values, and Duivesteijn & Knobbe (ICDM 2011) DFD randomization null baseline on EMM.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scripts.run_experiments import make_splits
from sqrt_sd.baselines.methods import (
    run_propstar_bow_baseline,
    run_relaggs_baseline,
    run_rsd_treeliker_baseline,
    run_wordification_corr_emm_baseline,
)
from sqrt_sd.baselines.official_baselines import (
    run_official_popper,
    run_official_pysubgroup,
    run_official_ssdpp,
    run_pyg_rgcn_baseline,
)
from sqrt_sd.baselines.sd_and_ilp import run_metagol_ilp
from sqrt_sd.data.classic.extra_loaders import load_windsor_housing_emm
from sqrt_sd.data.relbench_f1 import load_rel_f1_dnf, load_rel_f1_drivers
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import (
    generate_aggregate_avg_benchmark,
    generate_aggregate_count_benchmark,
    generate_coreference_benchmark,
)
from sqrt_sd.data.synthetic.coreference import generate_coref_3way_benchmark
from sqrt_sd.data.witemizer import SerializedDataset, serialize_relational_dataset
from sqrt_sd.metrics.subgroup import auroc, wracc


def corr_emm_quality(y1: np.ndarray, y2: np.ndarray, mask: np.ndarray, direction: str = "abs") -> Dict[str, float]:
    m = np.asarray(mask, dtype=bool)
    n_in, n_out = int(m.sum()), int((~m).sum())
    if n_in < 5 or n_out < 5:
        return {"emm_quality": 0.0, "r_in": 0.0, "r_out": 0.0}
    r_in = float(np.corrcoef(y1[m], y2[m])[0, 1]) if np.std(y1[m]) > 1e-9 and np.std(y2[m]) > 1e-9 else 0.0
    r_out = float(np.corrcoef(y1[~m], y2[~m])[0, 1]) if np.std(y1[~m]) > 1e-9 and np.std(y2[~m]) > 1e-9 else 0.0
    if np.isnan(r_in) or np.isnan(r_out):
        return {"emm_quality": 0.0, "r_in": 0.0, "r_out": 0.0}
    p = n_in / float(len(m))
    diff = r_in - r_out
    val = diff if direction == "higher" else (-diff if direction == "lower" else abs(diff))
    return {"emm_quality": float(p * (1.0 - p) * val), "r_in": r_in, "r_out": r_out}
from sqrt_sd.models.aggregate_rule_extraction import extract_and_evaluate_hard_rule
from sqrt_sd.models.rule_extraction import evaluate_relational_clause
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel
from sqrt_sd.train import TrainConfig, predict_sqrt, train_and_evaluate_sqrt


def sample_stats(vals: List[float]) -> Dict[str, float]:
    """Sample mean & sample SD (ddof=1) + 95% t-interval half-width."""
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mu = float(a.mean()) if n > 0 else 0.0
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": round(mu, 4), "sd": round(sd, 4), "ci95": round(ci95, 4), "n": n}


def paired_test(a: List[float], b: List[float]) -> Dict[str, float]:
    """Paired two-sided t-test and Wilcoxon signed-rank test."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return {"mean_diff": float(diff.mean()) if len(diff) else 0.0, "p_ttest": 1.0, "p_wilcoxon": 1.0}
    _, p_t = stats.ttest_rel(xa, xb)
    try:
        _, p_w = stats.wilcoxon(xa, xb)
    except Exception:
        p_w = 1.0
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "p_ttest": round(float(p_t), 5),
        "p_wilcoxon": round(float(p_w), 5),
    }


def _train_relsq_with_hard_rule(
    ds: RelationalDataset,
    ser: SerializedDataset,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    n_layers: int = 2,
    d_model: int = 48,
    pooling_agg: str = "existential",
    pooling_attn: str = "entmax15",
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 2e-3,
    dropout: float = 0.1,
    bce_weight: float = 0.15,
    num_restarts: int = 2,
    allow_aggregates: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train RelSQ and extract + evaluate an ACTUAL hard Prolog rule (existential or aggregate)."""
    t0 = time.perf_counter()
    m_cfg = SQRTConfig(
        vocab_size=len(ser.vocab),
        num_tables=len(ser.table_vocab),
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        d_ff=d_model * 2,
        dropout=dropout,
        pooling_attn=pooling_attn,
        pooling_agg=pooling_agg,
        strict_schema_mask=True,
    )
    t_cfg = TrainConfig(
        objective="wracc",
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        bce_weight=bce_weight,
        entropy_weight=0.002,
        sparse_warmup_epochs=min(10, epochs // 4),
        num_restarts=num_restarts,
        seed=seed,
    )
    res = train_and_evaluate_sqrt(
        ser,
        m_cfg,
        t_cfg,
        tr,
        va,
        te,
        true_witems=ds.schema.ground_truth.get("true_witems"),
    )
    model: SQRTModel = res["model"]
    tr_out = predict_sqrt(model, ser, tr)
    te_out = predict_sqrt(model, ser, te)
    best_slot = int(res["metrics"].get("best_slot", 0))
    base_rule = res["rules"][best_slot] if res.get("rules") and best_slot < len(res["rules"]) else None
    hard = extract_and_evaluate_hard_rule(
        dataset=ds,
        serialized=ser,
        train_idx=tr,
        test_idx=te,
        tr_out=tr_out,
        te_out=te_out,
        base_rule=base_rule,
        slot=best_slot,
        head_name="subgroup_1",
        allow_aggregates=allow_aggregates,
    )
    elapsed = float(time.perf_counter() - t0)
    return {
        "time_sec": round(elapsed, 3),
        "soft_test_wracc": round(float(res["metrics"]["test_wracc"]), 4),
        "soft_test_auroc": round(float(res["metrics"]["test_auroc"]), 4),
        "hard_test_wracc": round(float(hard.test_wracc), 4),
        "hard_test_coverage": round(float(hard.test_coverage), 4),
        "soft_hard_fidelity": round(float(hard.soft_hard_fidelity), 4),
        "rule_type": hard.rule_type,
        "rule_len": int(hard.rule_len),
        "prolog": hard.prolog,
        "rule_f1": round(float(res["metrics"].get("rule_f1", 0.0)), 4),
        "witems": hard.witems,
    }


# ============================================================================
# EXP 1: True 3-Way Hard-Negative 4-Table Co-Reference (10 seeds, ddof=1)
# ============================================================================


def exp1_coref_3way(out_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    print(f"\n=== EXP 1: True 3-Way Hard-Negative Co-Ref (n=2 provably fails; {len(seeds)} seeds) ===", flush=True)
    runs = []
    for i, seed in enumerate(seeds):
        ds = generate_coref_3way_benchmark(n_entities=2000, n_distractor_attrs=2, seed=seed + 100)
        ser = serialize_relational_dataset(ds, max_hops=4)
        tr, va, te = make_splits(ser.y, seed=seed + 100)

        x2_dssd = run_official_pysubgroup(ds, tr, te, prop_method="word_cross_n2", depth=2, num_subgroups=3, max_hops=4)
        x2_ssd = run_official_ssdpp(ds, tr, te, prop_method="word_cross_n2", max_depth=2, max_hops=4)
        x3_dssd = run_official_pysubgroup(ds, tr, te, prop_method="word_cross_n3", depth=1, num_subgroups=1, max_hops=4)
        rsd_d3 = run_rsd_treeliker_baseline(ds, tr, te, max_hops=3)  # Depth-matched!
        # Run Official Metagol & Popper on first 5 seeds to keep total wall time reasonable while still solid
        popper = run_official_popper(ds, tr, te, noisy=True, timeout_sec=15, max_train_examples=250, max_body=6, max_vars=4, max_clauses=1, seed=seed)
        metagol = run_metagol_ilp(ds, tr, te, max_clauses=5, max_train_examples=80, timeout_sec=12, seed=seed)
        relsq_l3 = _train_relsq_with_hard_rule(ds, ser, tr, va, te, n_layers=3, d_model=48, pooling_attn="entmax15", epochs=55, batch_size=256, num_restarts=2, seed=seed)
        relsq_l3_sm = _train_relsq_with_hard_rule(ds, ser, tr, va, te, n_layers=3, d_model=48, pooling_attn="softmax", epochs=55, batch_size=256, num_restarts=2, seed=seed)
        rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=48, num_layers=3, epochs=35, seed=seed)
        propstar = run_propstar_bow_baseline(ser, tr, va, te, epochs=30, seed=seed)

        runs.append(
            {
                "seed": seed,
                "cross2_dssd": x2_dssd,
                "cross2_ssdpp": x2_ssd,
                "cross3_dssd": x3_dssd,
                "rsd_d3": rsd_d3,
                "official_popper": popper,
                "official_metagol": metagol,
                "relsq_entmax": relsq_l3,
                "relsq_softmax": relsq_l3_sm,
                "pyg_rgcn": rgcn,
                "propstar": propstar,
            }
        )
        print(
            f"  seed {seed} ({i+1}/{len(seeds)}) | X2->DSSD={x2_dssd['top1_test_wracc']:.3f} ({x2_dssd['prop_feature_dim']}d) | "
            f"X3->DSSD={x3_dssd['top1_test_wracc']:.3f} ({x3_dssd['prop_feature_dim']}d) | "
            f"Popper={popper['test_wracc']:.3f} | Metagol={metagol['test_wracc']:.3f} | "
            f"RelSQ(Hard)={relsq_l3['hard_test_wracc']:.3f} (Soft {relsq_l3['soft_test_wracc']:.3f}) | "
            f"RelSQ-SM(Hard)={relsq_l3_sm['hard_test_wracc']:.3f} | R-GCN={rgcn['test_wracc']:.3f}",
            flush=True,
        )

    summary = {
        "cross2_dssd_hard": sample_stats([r["cross2_dssd"]["top1_test_wracc"] for r in runs]),
        "cross2_ssdpp_hard": sample_stats([r["cross2_ssdpp"]["top1_test_wracc"] for r in runs]),
        "cross3_dssd_hard": sample_stats([r["cross3_dssd"]["top1_test_wracc"] for r in runs]),
        "rsd_d3_hard": sample_stats([r["rsd_d3"]["test_wracc"] for r in runs]),
        "official_popper_hard": sample_stats([r["official_popper"]["test_wracc"] for r in runs]),
        "official_metagol_hard": sample_stats([r["official_metagol"]["test_wracc"] for r in runs]),
        "relsq_entmax_hard": sample_stats([r["relsq_entmax"]["hard_test_wracc"] for r in runs]),
        "relsq_entmax_soft": sample_stats([r["relsq_entmax"]["soft_test_wracc"] for r in runs]),
        "relsq_softmax_hard": sample_stats([r["relsq_softmax"]["hard_test_wracc"] for r in runs]),
        "relsq_softmax_soft": sample_stats([r["relsq_softmax"]["soft_test_wracc"] for r in runs]),
        "pyg_rgcn_blackbox": sample_stats([r["pyg_rgcn"]["test_wracc"] for r in runs]),
        "propstar_blackbox": sample_stats([r["propstar"]["test_wracc"] for r in runs]),
        "paired_relsq_vs_cross2": paired_test(
            [r["relsq_entmax"]["hard_test_wracc"] for r in runs],
            [r["cross2_dssd"]["top1_test_wracc"] for r in runs],
        ),
        "paired_entmax_vs_softmax": paired_test(
            [r["relsq_entmax"]["hard_test_wracc"] for r in runs],
            [r["relsq_softmax"]["hard_test_wracc"] for r in runs],
        ),
        "feature_dims": {
            "atomic": len(serialize_relational_dataset(generate_coref_3way_benchmark(n_entities=100, n_distractor_attrs=2, seed=1), max_hops=4).vocab) - 1,
            "cross2": runs[0]["cross2_dssd"]["prop_feature_dim"],
            "cross3": runs[0]["cross3_dssd"]["prop_feature_dim"],
        },
    }
    out = {"summary": summary, "runs": runs}
    (out_dir / "exp1_coref_3way.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  EXP 1 Summary:", json.dumps(summary, indent=2), flush=True)
    return out


# ============================================================================
# EXP 2: Fair Variable-Cardinality Aggregates (10 seeds, TF-aware Wordification & Hard Aggregate Prolog Rules)
# ============================================================================


def exp2_aggregates_fair(out_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    print(f"\n=== EXP 2: Variable-Cardinality Aggregates (TF-Word, Cond-Agg, Hard Aggregate Prolog Rules; {len(seeds)} seeds) ===", flush=True)
    all_out: Dict[str, Any] = {}
    for bname, gen_fn in [
        ("agg_count_var", lambda s: generate_aggregate_count_benchmark(n_entities=1600, variable_cardinality=True, seed=s)),
        ("agg_avg", lambda s: generate_aggregate_avg_benchmark(n_entities=1600, seed=s)),
    ]:
        runs = []
        for i, seed in enumerate(seeds):
            ds = gen_fn(seed + 200)
            ser = serialize_relational_dataset(ds, max_hops=2)
            tr, va, te = make_splits(ser.y, seed=seed + 200)

            w2_tf = run_official_pysubgroup(ds, tr, te, prop_method="word_n2_tf", depth=1, num_subgroups=1, max_hops=2)
            relaggs = run_relaggs_baseline(ds, tr, te, max_hops=2)
            cond_agg = run_official_pysubgroup(ds, tr, te, prop_method="cond_agg", depth=1, num_subgroups=1, max_hops=2)
            popper = run_official_popper(ds, tr, te, noisy=True, timeout_sec=10, max_train_examples=200, max_body=4, max_vars=3, max_clauses=1, seed=seed)
            relsq_ex = _train_relsq_with_hard_rule(ds, ser, tr, va, te, n_layers=2, d_model=48, pooling_agg="existential", epochs=45, batch_size=256, num_restarts=1, allow_aggregates=False, seed=seed)
            relsq_hyb = _train_relsq_with_hard_rule(ds, ser, tr, va, te, n_layers=2, d_model=48, pooling_agg="hybrid", epochs=45, batch_size=256, num_restarts=2, allow_aggregates=True, seed=seed)
            rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=48, num_layers=2, epochs=30, seed=seed)

            runs.append(
                {
                    "seed": seed,
                    "word_n2_tf_dssd": w2_tf,
                    "relaggs": relaggs,
                    "cond_agg_dssd": cond_agg,
                    "official_popper": popper,
                    "relsq_ex": relsq_ex,
                    "relsq_hybrid": relsq_hyb,
                    "pyg_rgcn": rgcn,
                }
            )
            if i == 0:
                print(f"  [{bname}] Example Hard Aggregate Prolog Rule: {relsq_hyb['prolog']}", flush=True)

        summary = {
            "word_n2_tf_hard": sample_stats([r["word_n2_tf_dssd"]["top1_test_wracc"] for r in runs]),
            "relaggs_hard": sample_stats([r["relaggs"]["test_wracc"] for r in runs]),
            "cond_agg_hard": sample_stats([r["cond_agg_dssd"]["top1_test_wracc"] for r in runs]),
            "official_popper_hard": sample_stats([r["official_popper"]["test_wracc"] for r in runs]),
            "relsq_ex_hard": sample_stats([r["relsq_ex"]["hard_test_wracc"] for r in runs]),
            "relsq_ex_soft": sample_stats([r["relsq_ex"]["soft_test_wracc"] for r in runs]),
            "relsq_hybrid_hard": sample_stats([r["relsq_hybrid"]["hard_test_wracc"] for r in runs]),
            "relsq_hybrid_soft": sample_stats([r["relsq_hybrid"]["soft_test_wracc"] for r in runs]),
            "relsq_hybrid_fidelity": sample_stats([r["relsq_hybrid"]["soft_hard_fidelity"] for r in runs]),
            "pyg_rgcn_blackbox": sample_stats([r["pyg_rgcn"]["test_wracc"] for r in runs]),
            "example_prolog": runs[0]["relsq_hybrid"]["prolog"],
        }
        all_out[bname] = {"summary": summary, "runs": runs}
        print(
            f"  {bname:<14} | W2-TF={summary['word_n2_tf_hard']['mean']:.3f}±{summary['word_n2_tf_hard']['sd']:.3f} | "
            f"RELAGGS={summary['relaggs_hard']['mean']:.3f} | Cond-Agg={summary['cond_agg_hard']['mean']:.3f} | "
            f"Popper={summary['official_popper_hard']['mean']:.3f} | "
            f"RelSQ-Ex(Hard/Soft)={summary['relsq_ex_hard']['mean']:.3f}/{summary['relsq_ex_soft']['mean']:.3f} | "
            f"RelSQ-Hyb(Hard/Soft)={summary['relsq_hybrid_hard']['mean']:.3f}/{summary['relsq_hybrid_soft']['mean']:.3f} | "
            f"R-GCN={summary['pyg_rgcn_blackbox']['mean']:.3f}",
            flush=True,
        )

    (out_dir / "exp2_aggregates_fair.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    return all_out


# ============================================================================
# EXP 3: Probabilistic SD (45% vs 10%) Sample-Complexity Crossover & Noise (10 seeds, ddof=1)
# ============================================================================


def exp3_prob_sd_and_noise(out_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    print(f"\n=== EXP 3: Official Popper 5.0 / Metagol / SSD++ / DSSD vs. RelSQ (Noise & Prob. Lift Sample Complexity) ===", flush=True)
    out: Dict[str, Any] = {"noise_regimes": {}, "prob_n_crossover": {}}

    # Part A: Noise sweep (0%, 5%, 15%, 25%) + Prob (45% vs 10%) at N=1500 (10 seeds)
    regimes = [
        ("noise_0pct", 0.0, False, 1500),
        ("noise_5pct", 0.05, False, 1500),
        ("noise_15pct", 0.15, False, 1500),
        ("noise_25pct", 0.25, False, 1500),
        ("prob_45_vs_10_n1500", 0.0, True, 1500),
    ]
    for rname, noise_p, is_prob, n_ent in regimes:
        runs = []
        for seed in seeds:
            ds = generate_coreference_benchmark(depth=2, n_entities=n_ent, n_distractor_attrs=4, seed=seed + 700)
            rng = np.random.default_rng(seed + 900)
            tdf = ds.tables[ds.schema.target_table].copy()
            s_true = tdf["is_subgroup"].to_numpy(dtype=bool)
            if is_prob:
                tdf["y"] = (rng.random(len(tdf)) < np.where(s_true, 0.45, 0.10)).astype(np.int64)
            elif noise_p > 0.0:
                y_cl = tdf["y"].to_numpy(dtype=np.int64)
                fl = rng.random(len(y_cl)) < noise_p
                tdf["y"] = np.where(fl, 1 - y_cl, y_cl)
            ds = RelationalDataset(schema=ds.schema, tables={**ds.tables, ds.schema.target_table: tdf})
            ser = serialize_relational_dataset(ds, max_hops=3)
            tr, va, te = make_splits(ser.y, seed=seed + 700)

            mg = run_metagol_ilp(ds, tr, te, max_clauses=4, max_train_examples=80, timeout_sec=8, seed=seed)
            pp = run_official_popper(ds, tr, te, noisy=True, timeout_sec=15, max_train_examples=300, max_body=5, max_vars=4, max_clauses=1, seed=seed)
            w1_ssd = run_official_ssdpp(ds, tr, te, prop_method="word_n1_tf", max_depth=2, max_hops=3)
            x2_dssd = run_official_pysubgroup(ds, tr, te, prop_method="word_cross_n2", depth=1, num_subgroups=3, max_hops=3)
            x2_ssd = run_official_ssdpp(ds, tr, te, prop_method="word_cross_n2", max_depth=2, max_hops=3)
            # Compact regularized RelSQ (d=32, L=2, dropout=0.15, wd=1e-2) to combat low-SNR overfitting
            relsq = _train_relsq_with_hard_rule(
                ds, ser, tr, va, te, n_layers=2, d_model=32, dropout=0.15, weight_decay=1e-2,
                epochs=60, batch_size=256, lr=4e-3, bce_weight=0.20, num_restarts=3, seed=seed
            )
            rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=32, num_layers=2, epochs=35, seed=seed)

            runs.append(
                {
                    "seed": seed,
                    "metagol": mg,
                    "popper": pp,
                    "w1_ssdpp": w1_ssd,
                    "x2_dssd": x2_dssd,
                    "x2_ssdpp": x2_ssd,
                    "relsq": relsq,
                    "rgcn": rgcn,
                }
            )
        summary = {
            "metagol_hard": sample_stats([r["metagol"]["test_wracc"] for r in runs]),
            "metagol_ok_rate": round(float(np.mean([r["metagol"]["status"] == "ok" for r in runs])), 3),
            "popper_hard": sample_stats([r["popper"]["test_wracc"] for r in runs]),
            "w1_ssdpp_hard": sample_stats([r["w1_ssdpp"]["top1_test_wracc"] for r in runs]),
            "x2_dssd_hard": sample_stats([r["x2_dssd"]["top1_test_wracc"] for r in runs]),
            "x2_ssdpp_hard": sample_stats([r["x2_ssdpp"]["top1_test_wracc"] for r in runs]),
            "relsq_hard": sample_stats([r["relsq"]["hard_test_wracc"] for r in runs]),
            "relsq_soft": sample_stats([r["relsq"]["soft_test_wracc"] for r in runs]),
            "rgcn_blackbox": sample_stats([r["rgcn"]["test_wracc"] for r in runs]),
        }
        out["noise_regimes"][rname] = {"summary": summary, "runs": runs}
        print(
            f"  {rname:<20} | Metagol={summary['metagol_hard']['mean']:.3f} | "
            f"Popper5={summary['popper_hard']['mean']:.3f}±{summary['popper_hard']['sd']:.3f} | "
            f"W1->SSD++={summary['w1_ssdpp_hard']['mean']:.3f} | "
            f"X2->SSD++={summary['x2_ssdpp_hard']['mean']:.3f}±{summary['x2_ssdpp_hard']['sd']:.3f} | "
            f"RelSQ(Hard/Soft)={summary['relsq_hard']['mean']:.3f}±{summary['relsq_hard']['sd']:.3f}/"
            f"{summary['relsq_soft']['mean']:.3f} | R-GCN={summary['rgcn_blackbox']['mean']:.3f}",
            flush=True,
        )

    # Part B: Honest Sample-Complexity Crossover Curve for Probabilistic SD (45% vs 10%) across N!
    for n_ent in (500, 1500, 5000, 10000):
        runs_n = []
        for seed in seeds[:5]:
            ds = generate_coreference_benchmark(depth=2, n_entities=n_ent, n_distractor_attrs=4, seed=seed + 700)
            rng = np.random.default_rng(seed + 900)
            tdf = ds.tables[ds.schema.target_table].copy()
            s_true = tdf["is_subgroup"].to_numpy(dtype=bool)
            tdf["y"] = (rng.random(len(tdf)) < np.where(s_true, 0.45, 0.10)).astype(np.int64)
            ds = RelationalDataset(schema=ds.schema, tables={**ds.tables, ds.schema.target_table: tdf})
            ser = serialize_relational_dataset(ds, max_hops=3)
            tr, va, te = make_splits(ser.y, seed=seed + 700)

            x2_ssd = run_official_ssdpp(ds, tr, te, prop_method="word_cross_n2", max_depth=2, max_hops=3)
            pp = run_official_popper(ds, tr, te, noisy=True, timeout_sec=15, max_train_examples=min(400, len(tr)), max_body=5, max_vars=4, max_clauses=1, seed=seed)
            relsq = _train_relsq_with_hard_rule(
                ds, ser, tr, va, te, n_layers=2, d_model=32, dropout=0.15, weight_decay=1e-2,
                epochs=55, batch_size=256, lr=4e-3, bce_weight=0.20, num_restarts=2, seed=seed
            )
            rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=32, num_layers=2, epochs=30, seed=seed)
            runs_n.append({"seed": seed, "x2_ssdpp": x2_ssd, "popper": pp, "relsq": relsq, "rgcn": rgcn})
        s_n = {
            "x2_ssdpp_hard": sample_stats([r["x2_ssdpp"]["top1_test_wracc"] for r in runs_n]),
            "popper_hard": sample_stats([r["popper"]["test_wracc"] for r in runs_n]),
            "relsq_hard": sample_stats([r["relsq"]["hard_test_wracc"] for r in runs_n]),
            "relsq_soft": sample_stats([r["relsq"]["soft_test_wracc"] for r in runs_n]),
            "rgcn_blackbox": sample_stats([r["rgcn"]["test_wracc"] for r in runs_n]),
        }
        out["prob_n_crossover"][str(n_ent)] = {"summary": s_n, "runs": runs_n}
        print(
            f"  Prob(45% vs 10%) N={n_ent:<5} | Popper5={s_n['popper_hard']['mean']:.3f} | "
            f"X2->SSD++={s_n['x2_ssdpp_hard']['mean']:.3f}±{s_n['x2_ssdpp_hard']['sd']:.3f} | "
            f"RelSQ(Hard/Soft)={s_n['relsq_hard']['mean']:.3f}±{s_n['relsq_hard']['sd']:.3f}/{s_n['relsq_soft']['mean']:.3f} | "
            f"R-GCN={s_n['rgcn_blackbox']['mean']:.3f}",
            flush=True,
        )

    (out_dir / "exp3_prob_sd_and_noise.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ============================================================================
# EXP 4: Real & RelBench Databases — STRICT Hard-Rule Evaluation vs Black-Box Reference (5-fold CV)
# ============================================================================


def exp4_real_and_relbench(out_dir: Path) -> Dict[str, Any]:
    print("\n=== EXP 4: Real Multi-Table, Large RelBench rel-f1, Puzzles & Single-Table SD (Strict Hard Rules vs Black-Box Ref) ===", flush=True)
    classic_dir = Path("data/classic")
    specs = [
        # (name, category, loader_fn, prop_method, is_multitable, run_popper, run_metagol)
        ("trains", "puzzle", lambda: RelationalDataset.load(classic_dir / "trains"), "word_cross_n2", True, True, True),
        ("zendo2_noisy", "puzzle", lambda: RelationalDataset.load(classic_dir / "zendo2_noisy"), "word_cross_n2", True, True, True),
        ("mutagenesis_42", "real_multi", lambda: RelationalDataset.load(classic_dir / "mutagenesis_42"), "word_cross_n2", True, True, False),
        ("mutagenesis_188", "real_multi", lambda: RelationalDataset.load(classic_dir / "mutagenesis_188"), "word_cross_n2", True, True, False),
        ("carcinogenesis", "real_multi", lambda: RelationalDataset.load(classic_dir / "carcinogenesis"), "word_cross_n2", True, True, False),
        ("imdb_top", "real_multi", lambda: RelationalDataset.load(classic_dir / "imdb_top"), "word_cross_n2", True, True, False),
        ("rel_f1_drivers", "real_large_multi", lambda: load_rel_f1_drivers(max_results_per_driver=8), "word_cross_n2", True, True, False),
        ("rel_f1_dnf", "real_large_multi", lambda: load_rel_f1_dnf(max_entities=4000), "word_cross_n2", True, False, False),
        ("breast_cancer", "real_single", lambda: RelationalDataset.load(classic_dir / "breast_cancer"), "direct", False, False, False),
        ("tic_tac_toe", "real_single", lambda: RelationalDataset.load(classic_dir / "tic_tac_toe"), "direct", False, False, False),
        ("mushroom", "real_single", lambda: RelationalDataset.load(classic_dir / "mushroom"), "direct", False, False, False),
    ]

    out: Dict[str, Any] = {}
    for ds_name, cat, loader_fn, p_method, is_multi, run_pp, run_mg in specs:
        ds = loader_fn()
        ser_path = classic_dir / ds_name / "serialized"
        if ser_path.exists():
            ser = SerializedDataset.load(ser_path)
        else:
            ser = serialize_relational_dataset(ds, max_hops=3)

        rng = np.random.default_rng(42)
        folds = np.zeros(len(ser.y), dtype=np.int64)
        for cls in (0, 1):
            idx = np.where(ser.y == cls)[0]
            rng.shuffle(idx)
            for k, ii in enumerate(idx):
                folds[ii] = k % 5

        fold_rows = []
        for fold in range(5):
            te = np.where(folds == fold)[0]
            rest = np.where(folds != fold)[0]
            # 15% of rest as val for neural models
            rng_f = np.random.default_rng(100 + fold)
            perm_r = rng_f.permutation(rest)
            n_va = max(4, int(0.15 * len(rest)))
            va, tr = perm_r[:n_va], perm_r[n_va:]

            dssd = run_official_pysubgroup(ds, rest, te, prop_method=p_method, depth=2, num_subgroups=5, overlap_gamma=0.5, max_hops=3)
            ssdpp = run_official_ssdpp(ds, rest, te, prop_method=p_method, max_depth=3, max_rules=5, max_hops=3)
            relaggs = run_relaggs_baseline(ds, rest, te, max_hops=3) if is_multi else None
            cond_agg = run_official_pysubgroup(ds, rest, te, prop_method="cond_agg", depth=1, num_subgroups=3, max_hops=2) if is_multi else None
            popper = run_official_popper(ds, rest, te, noisy=True, timeout_sec=15, max_train_examples=250, max_body=4, max_vars=3, max_clauses=2, seed=42 + fold) if run_pp else None
            metagol = run_metagol_ilp(ds, rest, te, max_clauses=5, max_train_examples=120, timeout_sec=10, seed=42 + fold) if run_mg else None

            # RelSQ Existential & Hybrid (BOTH evaluated strictly on extracted HARD Prolog rules + Soft reference!)
            relsq_ex = _train_relsq_with_hard_rule(
                ds, ser, tr, va, te, n_layers=2, d_model=48, pooling_agg="existential",
                epochs=45, batch_size=128 if len(tr) < 1500 else 256, num_restarts=2, allow_aggregates=False, seed=42 + fold
            )
            relsq_hyb = (
                _train_relsq_with_hard_rule(
                    ds, ser, tr, va, te, n_layers=2, d_model=48, pooling_agg="hybrid",
                    epochs=45, batch_size=128 if len(tr) < 1500 else 256, num_restarts=2, allow_aggregates=True, seed=42 + fold
                )
                if is_multi
                else None
            )

            # Black-Box Classifier Reference (strictly separated from rule scores!)
            rgcn = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=48, num_layers=2, epochs=30, seed=42 + fold)
            propstar = run_propstar_bow_baseline(ser, tr, va, te, epochs=30, seed=42 + fold)

            fold_rows.append(
                {
                    "fold": fold,
                    "dssd": dssd,
                    "ssdpp": ssdpp,
                    "relaggs": relaggs,
                    "cond_agg": cond_agg,
                    "popper": popper,
                    "metagol": metagol,
                    "relsq_ex": relsq_ex,
                    "relsq_hyb": relsq_hyb,
                    "rgcn": rgcn,
                    "propstar": propstar,
                }
            )

        summary: Dict[str, Any] = {
            "category": cat,
            "n_entities": int(len(ser.y)),
            "pos_rate": round(float(ser.y.mean()), 3),
            "wracc_ceiling": round(float(ser.y.mean() * (1.0 - ser.y.mean())), 4),
            "atomic_vocab": int(len(ser.vocab) - 1),
            "stage1_prop": p_method,
            "stage1_dim": int(fold_rows[0]["dssd"]["prop_feature_dim"]),
            # --- SYMBOLIC RULE SCORES (STRICTLY HARD RULES!) ---
            "dssd_top1_hard": sample_stats([r["dssd"]["top1_test_wracc"] for r in fold_rows]),
            "dssd_union_hard": sample_stats([r["dssd"]["set_union_wracc"] for r in fold_rows]),
            "ssdpp_top1_hard": sample_stats([r["ssdpp"]["top1_test_wracc"] for r in fold_rows]),
            "ssdpp_union_hard": sample_stats([r["ssdpp"]["set_union_wracc"] for r in fold_rows]),
            "ssdpp_k_found": sample_stats([r["ssdpp"]["num_subgroups_found"] for r in fold_rows]),
            "relsq_ex_hard": sample_stats([r["relsq_ex"]["hard_test_wracc"] for r in fold_rows]),
            "relsq_ex_cov": sample_stats([r["relsq_ex"]["hard_test_coverage"] for r in fold_rows]),
            "relsq_ex_fidelity": sample_stats([r["relsq_ex"]["soft_hard_fidelity"] for r in fold_rows]),
            "example_relsq_ex_prolog": fold_rows[0]["relsq_ex"]["prolog"],
            # --- BLACK-BOX CLASSIFIER REFERENCE ---
            "relsq_ex_soft_bb": sample_stats([r["relsq_ex"]["soft_test_wracc"] for r in fold_rows]),
            "rgcn_bb": sample_stats([r["rgcn"]["test_wracc"] for r in fold_rows]),
            "propstar_bb": sample_stats([r["propstar"]["test_wracc"] for r in fold_rows]),
        }
        if is_multi:
            summary["relaggs_hard"] = sample_stats([r["relaggs"]["test_wracc"] for r in fold_rows])
            summary["cond_agg_hard"] = sample_stats([r["cond_agg"]["top1_test_wracc"] for r in fold_rows])
            summary["relsq_hyb_hard"] = sample_stats([r["relsq_hyb"]["hard_test_wracc"] for r in fold_rows])
            summary["relsq_hyb_cov"] = sample_stats([r["relsq_hyb"]["hard_test_coverage"] for r in fold_rows])
            summary["relsq_hyb_fidelity"] = sample_stats([r["relsq_hyb"]["soft_hard_fidelity"] for r in fold_rows])
            summary["relsq_hyb_soft_bb"] = sample_stats([r["relsq_hyb"]["soft_test_wracc"] for r in fold_rows])
            summary["example_relsq_hyb_prolog"] = fold_rows[0]["relsq_hyb"]["prolog"]
        if run_pp:
            summary["popper_hard"] = sample_stats([r["popper"]["test_wracc"] for r in fold_rows])
            summary["example_popper_prolog"] = next((r["popper"]["program"] for r in fold_rows if r["popper"]["program"]), "")
        if run_mg:
            summary["metagol_hard"] = sample_stats([r["metagol"]["test_wracc"] for r in fold_rows])
            summary["metagol_ok_folds"] = sum(1 for r in fold_rows if r["metagol"]["status"] == "ok")

        out[ds_name] = {"summary": summary, "folds": fold_rows}
        hyb_str = (
            f" | RelSQ-Hyb(Hard/Soft)={summary['relsq_hyb_hard']['mean']:.3f}±{summary['relsq_hyb_hard']['sd']:.3f}/"
            f"{summary['relsq_hyb_soft_bb']['mean']:.3f}"
            if is_multi
            else ""
        )
        print(
            f"  {ds_name:<16} (N={summary['n_entities']:<4}, dim={summary['stage1_dim']:<4}) | "
            f"DSSD(T1/U)={summary['dssd_top1_hard']['mean']:.3f}/{summary['dssd_union_hard']['mean']:.3f} | "
            f"SSD++(U)={summary['ssdpp_union_hard']['mean']:.3f} | "
            f"RelSQ-Ex(Hard/Soft)={summary['relsq_ex_hard']['mean']:.3f}±{summary['relsq_ex_hard']['sd']:.3f}/"
            f"{summary['relsq_ex_soft_bb']['mean']:.3f}{hyb_str} | "
            f"BB R-GCN={summary['rgcn_bb']['mean']:.3f}, PropStar={summary['propstar_bb']['mean']:.3f}",
            flush=True,
        )
        print(f"    Rule: {summary.get('example_relsq_hyb_prolog', summary['example_relsq_ex_prolog'])}", flush=True)

    (out_dir / "exp4_real_and_relbench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ============================================================================
# EXP 5: Windsor Housing Correlation EMM + Official pysubgroup EMM + DFD Null Baseline + Paired Tests
# ============================================================================


def exp5_windsor_emm_dfd(out_dir: Path) -> Dict[str, Any]:
    print("\n=== EXP 5: Windsor Housing Correlation EMM + Official pysubgroup EMM + DFD Random Null (5-fold CV) ===", flush=True)
    import pysubgroup as ps

    ds = load_windsor_housing_emm(Path("data/raw/extra"))
    ser = serialize_relational_dataset(ds, max_hops=1)
    hdf = ds.tables[ds.schema.target_table].copy().reset_index(drop=True)
    y1_all = hdf[ds.schema.target_column].to_numpy(dtype=np.float64)
    y2_all = hdf[ds.schema.treatment_column].to_numpy(dtype=np.float64)
    n = len(y1_all)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, dtype=np.int64)
    for k, i in enumerate(perm):
        folds[i] = k % 5

    feat_cols = list(ds.schema.tables[ds.schema.target_table].feature_columns)

    out: Dict[str, Any] = {}
    for direction in ("abs", "lower", "higher"):
        fold_rows = []
        for fold in range(5):
            te = np.where(folds == fold)[0]
            rest = np.where(folds != fold)[0]
            rng_f = np.random.default_rng(42 + fold)
            p_r = rng_f.permutation(rest)
            n_va = max(15, int(0.15 * len(rest)))
            va, tr = p_r[:n_va], p_r[n_va:]

            # 1. Wordification (n=1, n=2) + EMM
            w1 = run_wordification_corr_emm_baseline(ds, rest, te, word_att_length=1, direction=direction)
            w2 = run_wordification_corr_emm_baseline(ds, rest, te, word_att_length=2, direction=direction)

            # 2. Official pysubgroup 2.0 Correlation EMM (CorrelationTarget + CorrelationDifferenceQF)
            df_tr_ps = hdf.iloc[rest][feat_cols].astype(str).copy().reset_index(drop=True)
            df_tr_ps["__y1__"] = y1_all[rest]
            df_tr_ps["__y2__"] = y2_all[rest]
            df_te_ps = hdf.iloc[te][feat_cols].astype(str).copy().reset_index(drop=True)
            conds = []
            for c in feat_cols:
                for v in sorted(df_tr_ps[c].unique()):
                    conds.append(ps.Condition(c, "eq", v))
            ctarget = ps.CorrelationTarget().fit(df_tr_ps, "__y1__", "__y2__")
            qf = ps.CorrelationDifferenceQF()
            ctask = ps.SubgroupDiscoveryTask(df_tr_ps, ctarget, conds, qf=qf, result_set_size=5, depth=2)
            cres = ps.BeamSearch(beam_width=10).execute(ctask)
            # Pick best rule matching requested direction on train
            ps_te_mask = np.zeros(len(te), dtype=bool)
            ps_rule_str = "<EMPTY>"
            best_ps_tr = -1e9
            for _, rule in cres:
                rconds = getattr(rule, "conditions", [])
                if not rconds:
                    continue
                m_tr = np.ones(len(rest), dtype=bool)
                m_te = np.ones(len(te), dtype=bool)
                for rc in rconds:
                    m_tr &= df_tr_ps[rc.feature].to_numpy() == rc.value
                    m_te &= df_te_ps[rc.feature].to_numpy() == rc.value
                if m_tr.sum() < 15 or m_tr.sum() > len(rest) - 15:
                    continue
                q_tr = corr_emm_quality(y1_all[rest], y2_all[rest], m_tr.astype(np.float64), direction=direction)["emm_quality"]
                if q_tr > best_ps_tr:
                    best_ps_tr = q_tr
                    ps_te_mask = m_te
                    ps_rule_str = str(rule)
            ps_eval = corr_emm_quality(y1_all[te], y2_all[te], ps_te_mask.astype(np.float64), direction=direction)

            # 3. RelSQ Correlation EMM — evaluate BOTH Hard Extracted Rule AND Soft Membership!
            res_sq = train_and_evaluate_sqrt(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    pooling_attn="entmax15",
                    strict_schema_mask=True,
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
            )
            base_r = res_sq["rules"][0] if res_sq.get("rules") else None
            if base_r is not None and base_r.clause is not None:
                hard_te_mask = evaluate_relational_clause(
                    base_r.clause,
                    ser.vocab,
                    ser.token_ids[te],
                    ser.entity_ids[te],
                    ser.edge_matrix[te],
                    ser.attention_mask[te],
                )
                prolog_str = base_r.clause.format_prolog("subgroup_1")
            else:
                hard_te_mask = np.zeros(len(te), dtype=bool)
                prolog_str = "% <EMPTY>"
            sq_hard_eval = corr_emm_quality(y1_all[te], y2_all[te], hard_te_mask.astype(np.float64), direction=direction)
            sq_soft_eval = res_sq["metrics"]

            # 4. DFD Random-Subgroup Null Baseline (Duivesteijn & Knobbe, ICDM 2011):
            # Draw 200 random subgroups matched to RelSQ's test coverage on this fold!
            cov_k = max(12, min(len(te) - 12, int(round(hard_te_mask.mean() * len(te)))))
            null_scores = []
            rng_null = np.random.default_rng(1000 + fold)
            for _ in range(200):
                rm = np.zeros(len(te), dtype=np.float64)
                rm[rng_null.choice(len(te), size=cov_k, replace=False)] = 1.0
                null_scores.append(corr_emm_quality(y1_all[te], y2_all[te], rm, direction=direction)["emm_quality"])
            null_arr = np.asarray(null_scores)
            dfd_p_hard = float((1 + np.sum(null_arr >= sq_hard_eval["emm_quality"])) / (len(null_arr) + 1))
            dfd_p_soft = float((1 + np.sum(null_arr >= sq_soft_eval["test_corr_emm_score"])) / (len(null_arr) + 1))

            fold_rows.append(
                {
                    "fold": fold,
                    "word_n1": w1["test_corr_emm_score"],
                    "word_n2": w2["test_corr_emm_score"],
                    "pysubgroup_emm": ps_eval["emm_quality"],
                    "pysubgroup_rule": ps_rule_str,
                    "relsq_hard_emm": sq_hard_eval["emm_quality"],
                    "relsq_hard_r_in": sq_hard_eval["r_in"],
                    "relsq_hard_r_out": sq_hard_eval["r_out"],
                    "relsq_hard_cov": float(hard_te_mask.mean()),
                    "relsq_hard_prolog": prolog_str,
                    "relsq_soft_emm": float(sq_soft_eval["test_corr_emm_score"]),
                    "dfd_null_mean": float(null_arr.mean()),
                    "dfd_null_p95": float(np.quantile(null_arr, 0.95)),
                    "dfd_p_hard": round(dfd_p_hard, 4),
                    "dfd_p_soft": round(dfd_p_soft, 4),
                }
            )

        summary = {
            "word_n1": sample_stats([r["word_n1"] for r in fold_rows]),
            "word_n2": sample_stats([r["word_n2"] for r in fold_rows]),
            "pysubgroup_emm": sample_stats([r["pysubgroup_emm"] for r in fold_rows]),
            "relsq_hard": sample_stats([r["relsq_hard_emm"] for r in fold_rows]),
            "relsq_soft": sample_stats([r["relsq_soft_emm"] for r in fold_rows]),
            "dfd_null_mean": sample_stats([r["dfd_null_mean"] for r in fold_rows]),
            "dfd_null_p95": sample_stats([r["dfd_null_p95"] for r in fold_rows]),
            "paired_relsq_hard_vs_w2": paired_test([r["relsq_hard_emm"] for r in fold_rows], [r["word_n2"] for r in fold_rows]),
            "paired_relsq_hard_vs_null": paired_test([r["relsq_hard_emm"] for r in fold_rows], [r["dfd_null_mean"] for r in fold_rows]),
            "paired_relsq_soft_vs_null": paired_test([r["relsq_soft_emm"] for r in fold_rows], [r["dfd_null_mean"] for r in fold_rows]),
        }
        out[direction] = {"summary": summary, "folds": fold_rows}
        print(
            f"  Windsor ({direction:<6}) | Null(DFD)={summary['dfd_null_mean']['mean']:.3f} (p95 {summary['dfd_null_p95']['mean']:.3f}) | "
            f"W2={summary['word_n2']['mean']:.3f}±{summary['word_n2']['sd']:.3f} | "
            f"pysubgroup={summary['pysubgroup_emm']['mean']:.3f}±{summary['pysubgroup_emm']['sd']:.3f} | "
            f"RelSQ(Hard/Soft)={summary['relsq_hard']['mean']:.3f}±{summary['relsq_hard']['sd']:.3f}/"
            f"{summary['relsq_soft']['mean']:.3f}±{summary['relsq_soft']['sd']:.3f} "
            f"(p_vs_null={summary['paired_relsq_hard_vs_null']['p_ttest']:.3f})",
            flush=True,
        )

    (out_dir / "exp5_windsor_emm_dfd.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results/rigorous"))
    parser.add_argument("--exps", nargs="+", type=int, default=[1, 2, 3, 4, 5], choices=(1, 2, 3, 4, 5))
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(42, 42 + args.n_seeds))
    t0 = time.perf_counter()

    if 1 in args.exps:
        exp1_coref_3way(args.out_dir, seeds)
    if 2 in args.exps:
        exp2_aggregates_fair(args.out_dir, seeds)
    if 3 in args.exps:
        exp3_prob_sd_and_noise(args.out_dir, seeds)
    if 4 in args.exps:
        exp4_real_and_relbench(args.out_dir)
    if 5 in args.exps:
        exp5_windsor_emm_dfd(args.out_dir)

    print(f"\nCompleted selected rigorous experiments {args.exps} in {(time.perf_counter() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
