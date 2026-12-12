#!/usr/bin/env python3
"""Comparative scaling benchmark: runtime, peak RAM, and feature/parameter count vs. C, N, and K.

Compares:
  - Wordification (n=1) + BeamSD
  - Wordification (n=2) + BeamSD
  - Wordification (n=3) + BeamSD (capped at 200k features to prevent OOM)
  - PropStar (BoW Embeddings)
  - SQRT (Ours, strict schema + monotone witness pooling)
  - SQRT + MDL Stopping (for rule-budget K scaling)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from scripts.run_experiments import make_splits
from sqrt_sd.baselines.methods import (
    run_propstar_bow_baseline,
    run_relaggs_baseline,
    run_rsd_treeliker_baseline,
    run_wordification_beam_sd,
)
from sqrt_sd.baselines.sd_and_ilp import (
    run_metagol_ilp,
    run_noisy_popper_ilp,
    run_prop_then_dssd,
    run_prop_then_ssdpp,
)
from sqrt_sd.data.synthetic import generate_coreference_benchmark, generate_planted_k_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset, wordification_feature_matrix
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt, train_dssd_subgroup_set


def _measure(fn: Callable[[], Any]) -> Tuple[Any, float, float]:
    """Run `fn()` and return `(result, elapsed_sec, peak_mb)` using `tracemalloc`."""
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, float(elapsed), float(peak_bytes / (1024.0 * 1024.0))


def benchmark_distractors(seed: int = 42, epochs: int = 25) -> List[Dict[str, Any]]:
    """Axis 1: Distractor attributes C in {2, 4, 8, 16, 24} at N=1000 (combinatorial blowup test)."""
    print("\n=== SCALING AXIS 1: Distractor Attributes C (N=1000) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    for c_dist in (2, 4, 8, 16, 24):
        ds = generate_coreference_benchmark(
            depth=1, n_entities=1000, n_children=4, n_distractor_attrs=c_dist, seed=seed
        )
        ser = serialize_relational_dataset(ds, max_hops=2)
        tr, va, te = make_splits(ser.y, seed=seed)

        # Wordification n=1, n=2, n=3 feature construction + BeamSD timing/RAM
        entry: Dict[str, Any] = {"n_distractors": c_dist, "atomic_vocab": len(ser.vocab) - 1}
        for n_len in (1, 2, 3):
            if n_len == 3 and c_dist >= 16:
                # Measure feature explosion directly without dense toarray() OOM
                (_, vocab), dt, mb = _measure(
                    lambda nl=n_len: wordification_feature_matrix(
                        ds, word_att_length=nl, max_hops=2, max_features=250_000
                    )
                )
                entry[f"word_n{n_len}"] = {
                    "time_sec": round(dt, 3),
                    "peak_mb": round(mb, 2),
                    "feature_dim": len(vocab),
                    "capped": len(vocab) >= 250_000,
                }
            else:
                m_w, dt, mb = _measure(
                    lambda nl=n_len: run_wordification_beam_sd(ds, tr, te, word_att_length=nl)
                )
                entry[f"word_n{n_len}"] = {
                    "time_sec": round(dt, 3),
                    "peak_mb": round(mb, 2),
                    "feature_dim": int(m_w["feature_dim"]),
                    "wracc": round(float(m_w["test_wracc"]), 4),
                    "capped": False,
                }

        # PropStar BoW
        m_ps, dt_ps, mb_ps = _measure(
            lambda: run_propstar_bow_baseline(ser, tr, va, te, epochs=epochs, seed=seed)
        )
        entry["propstar"] = {
            "time_sec": round(dt_ps, 3),
            "peak_mb": round(mb_ps, 2),
            "feature_dim": len(ser.vocab) - 1,
            "num_params": int(m_ps["num_params"]),
        }

        # SQRT (Ours)
        res_sq, dt_sq, mb_sq = _measure(
            lambda: train_and_evaluate_sqrt(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    strict_schema_mask=True,
                ),
                TrainConfig(
                    objective="wracc",
                    epochs=epochs,
                    batch_size=128,
                    lr=4e-3,
                    bce_weight=0.08,
                    entropy_weight=0.002,
                    sparse_warmup_epochs=6,
                    seed=seed,
                ),
                tr,
                va,
                te,
            )
        )
        entry["sqrt"] = {
            "time_sec": round(dt_sq, 3),
            "peak_mb": round(mb_sq, 2),
            "feature_dim": len(ser.vocab) - 1,
            "num_params": int(res_sq["metrics"]["num_params"]),
            "wracc": round(float(res_sq["metrics"]["test_wracc"]), 4),
        }

        rows.append(entry)
        print(
            f"  C={c_dist:<2} | V: SQRT={entry['sqrt']['feature_dim']:<3}, "
            f"W(n=2)={entry['word_n2']['feature_dim']:<5}, W(n=3)={entry['word_n3']['feature_dim']:<7} | "
            f"RAM(MB): SQRT={entry['sqrt']['peak_mb']:<5}, W(n=2)={entry['word_n2']['peak_mb']:<6}, "
            f"W(n=3)={entry['word_n3']['peak_mb']:<6} | "
            f"Time(s): SQRT={entry['sqrt']['time_sec']:<5}, W(n=2)={entry['word_n2']['time_sec']:<5}",
            flush=True,
        )
    return rows


def benchmark_dataset_size(seed: int = 42, epochs: int = 25) -> List[Dict[str, Any]]:
    """Axis 2: Dataset size N in {500, 1000, 2500, 5000, 10000} (runtime & memory scaling)."""
    print("\n=== SCALING AXIS 2: Dataset Size N (C=4) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    for n_ent in (500, 1000, 2500, 5000, 10000):
        ds = generate_coreference_benchmark(
            depth=2, n_entities=n_ent, n_children=4, n_distractor_attrs=4, seed=seed
        )
        ser, dt_ser, mb_ser = _measure(lambda: serialize_relational_dataset(ds, max_hops=3))
        tr, va, te = make_splits(ser.y, seed=seed)

        m_w1, dt_w1, mb_w1 = _measure(lambda: run_wordification_beam_sd(ds, tr, te, word_att_length=1))
        m_w2, dt_w2, mb_w2 = _measure(lambda: run_wordification_beam_sd(ds, tr, te, word_att_length=2))
        m_ps, dt_ps, mb_ps = _measure(
            lambda: run_propstar_bow_baseline(ser, tr, va, te, epochs=epochs, seed=seed)
        )
        res_sq, dt_sq, mb_sq = _measure(
            lambda: train_and_evaluate_sqrt(
                ser,
                SQRTConfig(
                    vocab_size=len(ser.vocab),
                    num_tables=len(ser.table_vocab),
                    d_model=48,
                    n_heads=4,
                    n_layers=2,
                    d_ff=96,
                    strict_schema_mask=True,
                ),
                TrainConfig(
                    objective="wracc",
                    epochs=epochs,
                    batch_size=128,
                    lr=4e-3,
                    bce_weight=0.08,
                    entropy_weight=0.002,
                    sparse_warmup_epochs=6,
                    seed=seed,
                ),
                tr,
                va,
                te,
            )
        )

        entry = {
            "n_entities": n_ent,
            "serialize_time_sec": round(dt_ser, 3),
            "serialize_peak_mb": round(mb_ser, 2),
            "word_n1": {"time_sec": round(dt_w1, 3), "peak_mb": round(mb_w1, 2)},
            "word_n2": {"time_sec": round(dt_w2, 3), "peak_mb": round(mb_w2, 2)},
            "propstar": {"time_sec": round(dt_ps, 3), "peak_mb": round(mb_ps, 2)},
            "sqrt": {
                "time_sec": round(dt_sq, 3),
                "peak_mb": round(mb_sq, 2),
                "wracc": round(float(res_sq["metrics"]["test_wracc"]), 4),
            },
        }
        rows.append(entry)
        print(
            f"  N={n_ent:<5} | Time(s): W(n=1)={dt_w1:5.2f}, W(n=2)={dt_w2:5.2f}, "
            f"PropStar={dt_ps:5.2f}, SQRT={dt_sq:5.2f} (WRAcc={entry['sqrt']['wracc']:.3f}) | "
            f"RAM(MB): W(n=2)={mb_w2:5.1f}, SQRT={mb_sq:5.1f}",
            flush=True,
        )
    return rows


def _run_wordification_sequential_covering(
    ds: Any,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k_budget: int,
    word_att_length: int = 2,
) -> Dict[str, Any]:
    """Sequential CN2-SD-style covering with Wordification(n=2) + BeamSD (no MDL stop)."""
    from sqrt_sd.metrics.subgroup import wracc as _wracc

    X_sparse, vocab = wordification_feature_matrix(ds, word_att_length=word_att_length, max_hops=2)
    X_bin = (X_sparse.toarray() > 0).astype(bool)
    y = ds.tables[ds.schema.target_table][ds.schema.target_column].to_numpy(dtype=np.float64)
    X_tr, y_tr = X_bin[train_idx], y[train_idx]
    X_te, y_te = X_bin[test_idx], y[test_idx]
    n_tr, n_feat = X_tr.shape

    weights = np.ones(n_tr, dtype=np.float64)
    rules: List[Tuple[int, ...]] = []
    union_te = np.zeros(len(test_idx), dtype=bool)

    for _ in range(k_budget):
        w_sum = weights.sum()
        if w_sum <= 1e-9:
            break
        y_bar_w = float((weights * y_tr).sum() / w_sum)
        wy = weights * (y_tr - y_bar_w)
        single_scores = (X_tr.astype(np.float64) * wy[:, None]).sum(axis=0) / w_sum
        top_cand = np.argsort(single_scores)[::-1][: min(48, n_feat)]

        beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(0.0, (), np.ones(n_tr, dtype=bool))]
        best: Tuple[float, Tuple[int, ...], np.ndarray] = (-1e9, (), np.zeros(n_tr, dtype=bool))
        for _depth in range(3):
            cands: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
            seen = set()
            for _, tup, mask in beam:
                for fidx in top_cand:
                    f_int = int(fidx)
                    if f_int in tup:
                        continue
                    ntup = tuple(sorted(tup + (f_int,)))
                    if ntup in seen:
                        continue
                    seen.add(ntup)
                    nmask = mask & X_tr[:, f_int]
                    if nmask.sum() < 5:
                        continue
                    sc = float(wy[nmask].sum() / w_sum)
                    cands.append((sc, ntup, nmask))
                    if sc > best[0]:
                        best = (sc, ntup, nmask)
            if not cands:
                break
            cands.sort(key=lambda t: t[0], reverse=True)
            beam = cands[:8]

        if not best[1]:
            break
        rules.append(best[1])
        # Exclusive covering (gamma=0) to match SQRT's setting
        weights = np.where(best[2] & (y_tr > 0.5), 0.0, weights)
        te_mask = np.all(X_te[:, list(best[1])], axis=1)
        union_te |= te_mask

    return {
        "k_found": len(rules),
        "hard_union_wracc": round(float(_wracc(y_te, union_te.astype(np.float64))), 4),
    }


def benchmark_rule_budget(seed: int = 42, epochs: int = 45) -> List[Dict[str, Any]]:
    """Axis 3: Rule budget K_max in {1, 2, 3, 4, 5} on Planted K*=2 (BeamSD vs Fixed-K vs MDL)."""
    print("\n=== SCALING AXIS 3: Rule Budget K_max on Planted K*=2 (N=2500) ===", flush=True)
    ds = generate_planted_k_benchmark(k_true=2, n_entities=2500, label_noise=0.02, seed=seed + 2)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr, va, te = make_splits(ser.y, seed=seed + 2)

    m_cfg = SQRTConfig(
        vocab_size=len(ser.vocab),
        num_tables=len(ser.table_vocab),
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        strict_schema_mask=True,
    )
    t_cfg = TrainConfig(
        objective="wracc",
        epochs=epochs,
        batch_size=128,
        lr=4e-3,
        bce_weight=0.05,
        entropy_weight=0.002,
        sparse_warmup_epochs=10,
        seed=seed,
    )

    # Run Fixed-K and MDL once up to K_max=5 and read exact cumulative per-round timings/counts
    res_fix, _, mb_fix = _measure(
        lambda: train_dssd_subgroup_set(
            ser,
            m_cfg,
            t_cfg,
            tr,
            va,
            te,
            num_subgroups=5,
            overlap_gamma=0.0,
            desc_div_weight=0.02,
            use_mdl_stopping=False,
        )
    )
    res_mdl, _, mb_mdl = _measure(
        lambda: train_dssd_subgroup_set(
            ser,
            m_cfg,
            t_cfg,
            tr,
            va,
            te,
            num_subgroups=5,
            overlap_gamma=0.0,
            desc_div_weight=0.02,
            use_mdl_stopping=True,
            mdl_min_gain_bits=5.0,
            mdl_restarts=2,
        )
    )

    fix_hist = res_fix["metrics"]["round_history"]
    mdl_hist = res_mdl["metrics"]["round_history"]

    rows: List[Dict[str, Any]] = []
    for k_budget in (1, 2, 3, 4, 5):
        res_w2, dt_w2, mb_w2 = _measure(
            lambda kb=k_budget: _run_wordification_sequential_covering(ds, tr, te, k_budget=kb, word_att_length=2)
        )
        # Fixed-K state at budget k_budget
        f_idx = min(k_budget, len(fix_hist)) - 1
        f_rec = fix_hist[f_idx]
        # MDL state at budget k_budget (if it stopped earlier, time & k_found stay flat!)
        m_idx = min(k_budget, len(mdl_hist)) - 1
        m_rec = mdl_hist[m_idx]
        m_acc_wraccs = [r["hard_union_wracc"] for r in mdl_hist[: m_idx + 1] if r.get("accepted")]
        m_wracc = m_acc_wraccs[-1] if m_acc_wraccs else 0.0

        entry = {
            "k_budget": k_budget,
            "k_true": 2,
            "word_n2_covering": {
                "time_sec": round(dt_w2, 2),
                "peak_mb": round(mb_w2, 2),
                "k_found": int(res_w2["k_found"]),
                "hard_union_wracc": float(res_w2["hard_union_wracc"]),
            },
            "sqrt_fixed_k": {
                "time_sec": float(f_rec["cum_time_sec"]),
                "peak_mb": round(mb_fix, 2),
                "k_found": int(f_rec["k_found_so_far"]),
                "hard_union_wracc": float(f_rec.get("hard_union_wracc", 0.0)),
            },
            "sqrt_mdl": {
                "time_sec": float(m_rec["cum_time_sec"]),
                "peak_mb": round(mb_mdl, 2),
                "k_found": int(m_rec["k_found_so_far"]),
                "hard_union_wracc": float(m_wracc),
                "mdl_gain_bits": float(res_mdl["metrics"]["test_mdl_compression_gain_bits"]),
            },
        }
        rows.append(entry)
        print(
            f"  K_max={k_budget} | W2-Cover: K_hat={entry['word_n2_covering']['k_found']}, "
            f"Time={dt_w2:4.1f}s | Fixed-K: K_hat={entry['sqrt_fixed_k']['k_found']}, "
            f"Time={entry['sqrt_fixed_k']['time_sec']:5.1f}s | MDL: K_hat={entry['sqrt_mdl']['k_found']}, "
            f"Time={entry['sqrt_mdl']['time_sec']:5.1f}s, HardWRAcc={entry['sqrt_mdl']['hard_union_wracc']:.3f}",
            flush=True,
        )
    return rows


def augment_extended_baselines(data: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Augment existing scaling_benchmark.json rows with RELAGGS, RSD/TreeLiker, DSSD, SSD++, Popper-Noisy, and Metagol."""
    # --- Axis 1: Distractor Attributes C (N=1000, d=1) ---
    print("\n=== AUGMENT AXIS 1: Distractor Attributes C (RELAGGS, RSD/TreeLiker, Cross2->SSD++, Popper, Metagol) ===", flush=True)
    for row in data.get("distractors", []):
        c_dist = int(row["n_distractors"])
        ds = generate_coreference_benchmark(
            depth=1, n_entities=1000, n_children=4, n_distractor_attrs=c_dist, seed=seed
        )
        ser = serialize_relational_dataset(ds, max_hops=2)
        tr, _, te = make_splits(ser.y, seed=seed)

        m_rel, dt_rel, mb_rel = _measure(lambda: run_relaggs_baseline(ds, tr, te, max_hops=2))
        row["relaggs"] = {
            "time_sec": round(dt_rel, 3),
            "peak_mb": round(mb_rel, 2),
            "feature_dim": int(m_rel["feature_dim"]),
            "wracc": round(float(m_rel["test_wracc"]), 4),
        }

        m_rsd, dt_rsd, mb_rsd = _measure(lambda: run_rsd_treeliker_baseline(ds, tr, te, max_hops=2))
        row["rsd_treeliker"] = {
            "time_sec": round(dt_rsd, 3),
            "peak_mb": round(mb_rsd, 2),
            "feature_dim": int(m_rsd["feature_dim"]),
            "wracc": round(float(m_rsd["test_wracc"]), 4),
        }

        m_ssd, dt_ssd, mb_ssd = _measure(
            lambda: run_prop_then_ssdpp(ds, tr, te, prop_method="word_cross_n2", k_max=3, max_hops=2)
        )
        row["cross2_ssdpp"] = {
            "time_sec": round(dt_ssd, 3),
            "peak_mb": round(mb_ssd, 2),
            "feature_dim": int(m_ssd["prop_feature_dim"]),
            "wracc": round(float(m_ssd["top1_test_wracc"]), 4),
        }

        m_pp, dt_pp, mb_pp = _measure(lambda: run_noisy_popper_ilp(ds, tr, te, max_hops=2))
        row["noisy_popper"] = {
            "time_sec": round(dt_pp, 3),
            "peak_mb": round(mb_pp, 2),
            "wracc": round(float(m_pp["test_wracc"]), 4),
        }

        # Real SWI-Prolog Metagol (subprocess; report wall-clock time & status)
        m_mg = run_metagol_ilp(ds, tr, te, max_clauses=3, max_train_examples=120, timeout_sec=15, seed=seed)
        row["metagol"] = {
            "time_sec": round(float(m_mg["time_sec"]), 3),
            "status": str(m_mg["status"]),
            "wracc": round(float(m_mg["test_wracc"]), 4),
        }
        print(
            f"  C={c_dist:<2} | RELAGGS={dt_rel:.2f}s ({row['relaggs']['feature_dim']}d) | "
            f"RSD/TreeL={dt_rsd:.2f}s ({row['rsd_treeliker']['feature_dim']}d) | "
            f"Cross2->SSD++={dt_ssd:.2f}s | Popper={dt_pp:.2f}s | "
            f"Metagol={row['metagol']['time_sec']:.2f}s ({row['metagol']['status']})",
            flush=True,
        )

    # --- Axis 2: Dataset Size N (C=4, 3-table d=2) ---
    print("\n=== AUGMENT AXIS 2: Dataset Size N (RELAGGS, RSD/TreeLiker, DSSD, SSD++, Popper, Metagol) ===", flush=True)
    for row in data.get("dataset_size", []):
        n_ent = int(row["n_entities"])
        ds = generate_coreference_benchmark(
            depth=2, n_entities=n_ent, n_children=4, n_distractor_attrs=4, seed=seed
        )
        ser = serialize_relational_dataset(ds, max_hops=3)
        tr, _, te = make_splits(ser.y, seed=seed)

        m_rel, dt_rel, mb_rel = _measure(lambda: run_relaggs_baseline(ds, tr, te, max_hops=3))
        row["relaggs"] = {"time_sec": round(dt_rel, 3), "peak_mb": round(mb_rel, 2)}

        m_rsd, dt_rsd, mb_rsd = _measure(lambda: run_rsd_treeliker_baseline(ds, tr, te, max_hops=2))
        row["rsd_treeliker"] = {"time_sec": round(dt_rsd, 3), "peak_mb": round(mb_rsd, 2)}

        m_dssd, dt_dssd, mb_dssd = _measure(
            lambda: run_prop_then_dssd(ds, tr, te, prop_method="word_cross_n2", num_subgroups=3, max_hops=3)
        )
        row["cross2_dssd"] = {"time_sec": round(dt_dssd, 3), "peak_mb": round(mb_dssd, 2)}

        m_ssd, dt_ssd, mb_ssd = _measure(
            lambda: run_prop_then_ssdpp(ds, tr, te, prop_method="word_cross_n2", k_max=3, max_hops=3)
        )
        row["cross2_ssdpp"] = {"time_sec": round(dt_ssd, 3), "peak_mb": round(mb_ssd, 2)}

        m_pp, dt_pp, mb_pp = _measure(lambda: run_noisy_popper_ilp(ds, tr, te, max_hops=2))
        row["noisy_popper"] = {"time_sec": round(dt_pp, 3), "peak_mb": round(mb_pp, 2)}

        # Real SWI-Prolog Metagol given full training split (capped at 15s timeout to show scaling/timeout)
        m_mg = run_metagol_ilp(
            ds, tr, te, max_clauses=4, max_train_examples=min(len(tr), 2000), timeout_sec=15, seed=seed
        )
        row["metagol"] = {
            "time_sec": round(float(m_mg["time_sec"]), 3),
            "status": str(m_mg["status"]),
            "wracc": round(float(m_mg["test_wracc"]), 4),
        }
        print(
            f"  N={n_ent:<5} | RELAGGS={dt_rel:5.2f}s ({mb_rel:5.1f}MB) | "
            f"RSD/TreeL={dt_rsd:5.2f}s ({mb_rsd:5.1f}MB) | Cross2->DSSD={dt_dssd:5.2f}s ({mb_dssd:5.1f}MB) | "
            f"Cross2->SSD++={dt_ssd:5.2f}s | Popper={dt_pp:5.2f}s | "
            f"Metagol={row['metagol']['time_sec']:5.2f}s ({row['metagol']['status']})",
            flush=True,
        )

    # --- Axis 3: Rule Budget K_max on Planted K*=2 (N=2500) ---
    print("\n=== AUGMENT AXIS 3: Rule Budget K_max (W1->SSD++, Cross2->DSSD, Cross2->SSD++) ===", flush=True)
    ds_k = generate_planted_k_benchmark(k_true=2, n_entities=2500, label_noise=0.02, seed=seed + 2)
    ser_k = serialize_relational_dataset(ds_k, max_hops=2)
    tr_k, _, te_k = make_splits(ser_k.y, seed=seed + 2)
    for row in data.get("rule_budget", []):
        kb = int(row["k_budget"])
        m_w1s, dt_w1s, mb_w1s = _measure(
            lambda k=kb: run_prop_then_ssdpp(ds_k, tr_k, te_k, prop_method="word_n1", k_max=k, max_hops=2)
        )
        m_x2d, dt_x2d, mb_x2d = _measure(
            lambda k=kb: run_prop_then_dssd(
                ds_k, tr_k, te_k, prop_method="word_cross_n2", num_subgroups=k, overlap_gamma=0.0, max_hops=2
            )
        )
        m_x2s, dt_x2s, mb_x2s = _measure(
            lambda k=kb: run_prop_then_ssdpp(ds_k, tr_k, te_k, prop_method="word_cross_n2", k_max=k, max_hops=2)
        )
        row["w1_ssdpp"] = {
            "time_sec": round(dt_w1s, 2),
            "peak_mb": round(mb_w1s, 2),
            "k_found": int(m_w1s["num_subgroups_found"]),
            "hard_union_wracc": round(float(m_w1s["set_union_wracc"]), 4),
        }
        row["cross2_dssd"] = {
            "time_sec": round(dt_x2d, 2),
            "peak_mb": round(mb_x2d, 2),
            "k_found": int(m_x2d["num_subgroups_found"]),
            "hard_union_wracc": round(float(m_x2d["set_union_wracc"]), 4),
        }
        row["cross2_ssdpp"] = {
            "time_sec": round(dt_x2s, 2),
            "peak_mb": round(mb_x2s, 2),
            "k_found": int(m_x2s["num_subgroups_found"]),
            "hard_union_wracc": round(float(m_x2s["set_union_wracc"]), 4),
        }
        print(
            f"  K_max={kb} | W1->SSD++: K_hat={row['w1_ssdpp']['k_found']} | "
            f"Cross2->DSSD: K_hat={row['cross2_dssd']['k_found']} ({dt_x2d:.2f}s) | "
            f"Cross2->SSD++: K_hat={row['cross2_ssdpp']['k_found']} ({dt_x2s:.2f}s)",
            flush=True,
        )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/scaling_benchmark.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--axes",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        choices=(1, 2, 3),
        help="Which scaling axes to run (merges into existing output JSON if present).",
    )
    parser.add_argument(
        "--augment-baselines",
        action="store_true",
        help="Augment existing scaling_benchmark.json with RELAGGS, RSD/TreeLiker, DSSD, SSD++, Popper, and Metagol.",
    )
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    # Warm up PyTorch, AdamW, and sklearn imports so the first timed call has no cold-start RAM/time spike
    from sqrt_sd.metrics.subgroup import auroc as _warm_auroc

    _warm_auroc(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    _lin = torch.nn.Linear(16, 1)
    _opt = torch.optim.AdamW(_lin.parameters(), lr=1e-3)
    _lin(torch.randn(8, 16)).sum().backward()
    _opt.step()
    del _lin, _opt

    out: Dict[str, Any] = {}
    if args.output.exists():
        out = json.loads(args.output.read_text(encoding="utf-8"))

    if args.augment_baselines:
        out = augment_extended_baselines(out, seed=args.seed)
    else:
        if 1 in args.axes:
            out["distractors"] = benchmark_distractors(seed=args.seed)
        if 2 in args.axes:
            out["dataset_size"] = benchmark_dataset_size(seed=args.seed)
        if 3 in args.axes:
            out["rule_budget"] = benchmark_rule_budget(seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved scaling benchmark data to {args.output}")


if __name__ == "__main__":
    main()
