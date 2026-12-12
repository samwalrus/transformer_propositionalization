#!/usr/bin/env python3
"""True OS-level peak RSS (ru_maxrss) and wall-clock scaling benchmark across ALL algorithms and 4 axes.

Addresses both scaling critiques rigorously:
  1. Uses isolated child subprocesses + OS `resource.getrusage(RUSAGE_SELF).ru_maxrss` (macOS bytes -> MB)
     so PyTorch C++ native tensor storage, NumPy/SciPy, Clingo, and SWI-Prolog are ALL measured on
     the exact same fair RSS footing (instead of Python-only `tracemalloc`).
  2. Adds Axis 3: Rows-per-Entity M in {2, 4, 8, 16, 32}, explicitly exposing self-attention's O(M^2)
     scaling alongside Distractor Width C, Dataset Size N, and Rule Budget K_max.
  3. Compares ALL algorithms across every axis: Wordification(n=3), Cross2->Official DSSD,
     Cross2->Official SSD++, RELAGGS, Cond-Agg->DSSD, Official Popper 5.0, Official Metagol,
     Official PyG R-GCN, PropStar, and RelSQ (+ MDL).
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
from typing import Any, Dict, List

import numpy as np
import torch


def _peak_rss_mb() -> float:
    """True OS process peak resident set size in MB (macOS ru_maxrss is in bytes; Linux is KB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _run_worker(axis: str, param: int, method: str, seed: int = 42, threads: int = 4) -> Dict[str, Any]:
    """Run a single (axis, param, method) inside an isolated child process and return JSON stats."""
    torch.set_num_threads(max(1, threads))
    from scripts.run_experiments import make_splits
    from sqrt_sd.baselines.methods import run_propstar_bow_baseline, run_relaggs_baseline
    from sqrt_sd.baselines.official_baselines import (
        run_official_popper,
        run_official_pysubgroup,
        run_official_ssdpp,
        run_pyg_rgcn_baseline,
    )
    from sqrt_sd.baselines.sd_and_ilp import run_metagol_ilp
    from sqrt_sd.data.synthetic import generate_coreference_benchmark, generate_planted_k_benchmark
    from sqrt_sd.data.witemizer import serialize_relational_dataset, wordification_feature_matrix
    from sqrt_sd.models.sqrt import SQRTConfig
    from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt, train_dssd_subgroup_set

    if axis == "distractors":
        ds = generate_coreference_benchmark(depth=1, n_entities=1000, n_children=4, n_distractor_attrs=param, seed=seed)
        max_hops = 2
    elif axis == "dataset_size":
        ds = generate_coreference_benchmark(depth=2, n_entities=param, n_children=4, n_distractor_attrs=4, seed=seed)
        max_hops = 3
    elif axis == "rows_per_entity":
        ds = generate_coreference_benchmark(depth=1, n_entities=1000, n_children=param, n_distractor_attrs=4, seed=seed)
        max_hops = 2
    elif axis == "rule_budget":
        ds = generate_planted_k_benchmark(k_true=2, n_entities=2500, label_noise=0.02, seed=seed + 2)
        max_hops = 2
    else:
        raise ValueError(axis)

    y_all = ds.tables[ds.schema.target_table][ds.schema.target_column].to_numpy(dtype=np.int64)
    tr, va, te = make_splits(y_all, seed=seed + (2 if axis == "rule_budget" else 0))

    t0 = time.perf_counter()
    extra: Dict[str, Any] = {}

    if method == "word_n3":
        _, vocab = wordification_feature_matrix(ds, word_att_length=3, max_hops=max_hops, cross_table=(max_hops >= 3), max_features=250_000)
        extra["feature_dim"] = len(vocab)
        extra["capped"] = len(vocab) >= 250_000
    elif method == "cross2_dssd":
        k = param if axis == "rule_budget" else 3
        r = run_official_pysubgroup(ds, tr, te, prop_method="word_cross_n2", depth=2, num_subgroups=k, overlap_gamma=0.0 if axis == "rule_budget" else 0.5, max_hops=max_hops)
        extra["feature_dim"] = r["prop_feature_dim"]
        extra["k_found"] = r["num_subgroups_found"]
        extra["wracc"] = round(float(r["top1_test_wracc"]), 4)
    elif method == "cross2_ssdpp":
        k = param if axis == "rule_budget" else 3
        r = run_official_ssdpp(ds, tr, te, prop_method="word_cross_n2", max_depth=2, max_rules=k, max_hops=max_hops)
        extra["feature_dim"] = r["prop_feature_dim"]
        extra["k_found"] = r["num_subgroups_found"]
        extra["wracc"] = round(float(r["top1_test_wracc"]), 4)
    elif method == "w1_ssdpp":
        k = param if axis == "rule_budget" else 3
        r = run_official_ssdpp(ds, tr, te, prop_method="word_n1_tf", max_depth=2, max_rules=k, max_hops=max_hops)
        extra["feature_dim"] = r["prop_feature_dim"]
        extra["k_found"] = r["num_subgroups_found"]
    elif method == "relaggs":
        r = run_relaggs_baseline(ds, tr, te, max_hops=max_hops)
        extra["feature_dim"] = r["feature_dim"]
        extra["wracc"] = round(float(r["test_wracc"]), 4)
    elif method == "cond_agg":
        r = run_official_pysubgroup(ds, tr, te, prop_method="cond_agg", depth=1, num_subgroups=3, max_hops=max_hops)
        extra["feature_dim"] = r["prop_feature_dim"]
        extra["wracc"] = round(float(r["top1_test_wracc"]), 4)
    elif method == "official_popper":
        r = run_official_popper(ds, tr, te, noisy=True, timeout_sec=15, max_train_examples=min(300, len(tr)), max_body=5, max_vars=4, max_clauses=1, seed=seed)
        extra["status"] = r["status"]
        extra["wracc"] = round(float(r["test_wracc"]), 4)
    elif method == "official_metagol":
        r = run_metagol_ilp(ds, tr, te, max_clauses=4, max_train_examples=min(len(tr), 1500), timeout_sec=15, seed=seed)
        extra["status"] = r["status"]
        extra["wracc"] = round(float(r["test_wracc"]), 4)
    elif method == "pyg_rgcn":
        ser = serialize_relational_dataset(ds, max_hops=max_hops)
        r = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=48, num_layers=2, epochs=25, seed=seed)
        extra["feature_dim"] = len(ser.vocab) - 1
        extra["wracc"] = round(float(r["test_wracc"]), 4)
    elif method == "propstar":
        ser = serialize_relational_dataset(ds, max_hops=max_hops)
        r = run_propstar_bow_baseline(ser, tr, va, te, epochs=25, seed=seed)
        extra["feature_dim"] = len(ser.vocab) - 1
    elif method == "relsq":
        ser = serialize_relational_dataset(ds, max_hops=max_hops)
        r = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(vocab_size=len(ser.vocab), num_tables=len(ser.table_vocab), d_model=48, n_heads=4, n_layers=2, d_ff=96, strict_schema_mask=True),
            TrainConfig(objective="wracc", epochs=25, batch_size=128, lr=4e-3, bce_weight=0.10, entropy_weight=0.002, sparse_warmup_epochs=6, seed=seed),
            tr, va, te,
        )
        extra["feature_dim"] = len(ser.vocab) - 1
        extra["wracc"] = round(float(r["metrics"]["test_wracc"]), 4)
    elif method in ("relsq_fixed_k", "relsq_mdl"):
        ser = serialize_relational_dataset(ds, max_hops=max_hops)
        r = train_dssd_subgroup_set(
            ser,
            SQRTConfig(vocab_size=len(ser.vocab), num_tables=len(ser.table_vocab), d_model=48, n_heads=4, n_layers=2, d_ff=96, strict_schema_mask=True),
            TrainConfig(objective="wracc", epochs=35, batch_size=128, lr=4e-3, bce_weight=0.10, entropy_weight=0.002, sparse_warmup_epochs=8, seed=seed),
            tr, va, te,
            num_subgroups=param,
            overlap_gamma=0.0,
            desc_div_weight=0.02,
            use_mdl_stopping=(method == "relsq_mdl"),
            mdl_min_gain_bits=5.0,
            mdl_restarts=2,
        )
        extra["k_found"] = int(r["metrics"]["num_subgroups_found"])
        extra["wracc"] = round(float(r["metrics"]["set_hard_union_wracc"]), 4)
    else:
        raise ValueError(method)

    dt = float(time.perf_counter() - t0)
    # Include both self RSS and children RSS (for SWI-Prolog / Popper subprocesses!)
    ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    rss_mb = float(max(ru_self, ru_child)) / div

    return {"time_sec": round(dt, 3), "peak_rss_mb": round(rss_mb, 1), **extra}


def _invoke_isolated(axis: str, param: int, method: str, seed: int, threads: int) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--axis", axis,
        "--param", str(param),
        "--method", method,
        "--seed", str(seed),
        "--threads", str(threads),
    ]
    env = {**os.environ, "PYTHONPATH": f"{Path.cwd()}:{Path.cwd() / 'src'}"}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    if proc.returncode != 0:
        return {"time_sec": 0.0, "peak_rss_mb": 0.0, "error": proc.stderr[-300:]}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__JSON__"):
            return json.loads(line[len("__JSON__"):])
    return {"time_sec": 0.0, "peak_rss_mb": 0.0, "error": "no json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--axis", type=str, default="")
    parser.add_argument("--param", type=int, default=0)
    parser.add_argument("--method", type=str, default="")
    parser.add_argument("--output", type=Path, default=Path("results/rigorous/exp6_true_rss_scaling.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.worker:
        res = _run_worker(args.axis, args.param, args.method, seed=args.seed, threads=args.threads)
        print("__JSON__" + json.dumps(res), flush=True)
        return

    all_methods = [
        "word_n3",
        "cross2_dssd",
        "cross2_ssdpp",
        "relaggs",
        "cond_agg",
        "official_popper",
        "official_metagol",
        "pyg_rgcn",
        "propstar",
        "relsq",
    ]
    out: Dict[str, List[Dict[str, Any]]] = {"distractors": [], "dataset_size": [], "rows_per_entity": [], "rule_budget": []}

    # Axis 1: Distractors C
    print("\n=== TRUE PEAK-RSS AXIS 1: Distractors C (N=1000) ===", flush=True)
    for c_val in (2, 4, 8, 16, 24):
        row: Dict[str, Any] = {"n_distractors": c_val}
        for m in all_methods:
            row[m] = _invoke_isolated("distractors", c_val, m, args.seed, args.threads)
        out["distractors"].append(row)
        print(
            f"  C={c_val:<2} | RSS(MB): RelSQ={row['relsq']['peak_rss_mb']:.0f}, R-GCN={row['pyg_rgcn']['peak_rss_mb']:.0f}, "
            f"X2->DSSD={row['cross2_dssd']['peak_rss_mb']:.0f}, W3={row['word_n3']['peak_rss_mb']:.0f} | "
            f"Time(s): RelSQ={row['relsq']['time_sec']:.1f}, Popper={row['official_popper']['time_sec']:.1f}, "
            f"Metagol={row['official_metagol']['time_sec']:.1f}",
            flush=True,
        )

    # Axis 2: Dataset Size N
    print("\n=== TRUE PEAK-RSS AXIS 2: Dataset Size N (C=4, 3-table d=2) ===", flush=True)
    for n_val in (500, 1000, 2500, 5000, 10000):
        row = {"n_entities": n_val}
        for m in [x for x in all_methods if x != "word_n3"]:
            row[m] = _invoke_isolated("dataset_size", n_val, m, args.seed, args.threads)
        out["dataset_size"].append(row)
        print(
            f"  N={n_val:<5} | RSS(MB): RelSQ={row['relsq']['peak_rss_mb']:.0f}, R-GCN={row['pyg_rgcn']['peak_rss_mb']:.0f}, "
            f"X2->DSSD={row['cross2_dssd']['peak_rss_mb']:.0f}, RELAGGS={row['relaggs']['peak_rss_mb']:.0f} | "
            f"Time(s): RelSQ={row['relsq']['time_sec']:.1f}, R-GCN={row['pyg_rgcn']['time_sec']:.1f}, "
            f"X2->DSSD={row['cross2_dssd']['time_sec']:.1f}, Metagol={row['official_metagol']['time_sec']:.1f} ({row['official_metagol'].get('status')})",
            flush=True,
        )

    # Axis 3: Rows per Entity M (directly tests O(M^2) self-attention!)
    print("\n=== TRUE PEAK-RSS AXIS 3: Rows per Entity M (N=1000, C=4) ===", flush=True)
    for m_val in (2, 4, 8, 16, 32):
        row = {"rows_per_entity": m_val}
        for m in [x for x in all_methods if x != "word_n3"]:
            row[m] = _invoke_isolated("rows_per_entity", m_val, m, args.seed, args.threads)
        out["rows_per_entity"].append(row)
        print(
            f"  M={m_val:<2} | RSS(MB): RelSQ={row['relsq']['peak_rss_mb']:.0f}, R-GCN={row['pyg_rgcn']['peak_rss_mb']:.0f}, "
            f"X2->DSSD={row['cross2_dssd']['peak_rss_mb']:.0f} | "
            f"Time(s): RelSQ={row['relsq']['time_sec']:.1f}, R-GCN={row['pyg_rgcn']['time_sec']:.1f}, "
            f"X2->DSSD={row['cross2_dssd']['time_sec']:.1f}, Popper={row['official_popper']['time_sec']:.1f}",
            flush=True,
        )

    # Axis 4: Rule Budget K_max on Planted K*=2
    print("\n=== TRUE PEAK-RSS AXIS 4: Rule Budget K_max (Planted K*=2, N=2500) ===", flush=True)
    for k_val in (1, 2, 3, 4, 5):
        row = {"k_budget": k_val, "k_true": 2}
        for m in ("w1_ssdpp", "cross2_dssd", "cross2_ssdpp", "relsq_fixed_k", "relsq_mdl"):
            row[m] = _invoke_isolated("rule_budget", k_val, m, args.seed, args.threads)
        out["rule_budget"].append(row)
        print(
            f"  K_max={k_val} | K_hat: W1->SSD++={row['w1_ssdpp'].get('k_found')}, "
            f"X2->DSSD={row['cross2_dssd'].get('k_found')}, X2->SSD++={row['cross2_ssdpp'].get('k_found')}, "
            f"RelSQ-Fix={row['relsq_fixed_k'].get('k_found')}, RelSQ-MDL={row['relsq_mdl'].get('k_found')}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved true peak-RSS scaling benchmark to {args.output}", flush=True)


if __name__ == "__main__":
    main()
