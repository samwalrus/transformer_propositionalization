#!/usr/bin/env python3
"""Self-contained Slurm array worker for the full ECML PKDD multi-seed & ablation suite.

Usage:
    python scripts/run_sweep_task.py --list
    python scripts/run_sweep_task.py --task-id 0 --output-dir results/sweep
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from scripts.run_experiments import make_splits
from scripts.run_robustness_sim import _rule_set_recovery
from sqrt_sd.baselines.methods import run_propstar_bow_baseline, run_wordification_beam_sd
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import (
    generate_actionable_vs_passenger,
    generate_coreference_benchmark,
    generate_crosscutting_zoo,
    generate_perturbation_emm,
    generate_planted_k_benchmark,
)
from sqrt_sd.data.witemizer import SerializedDataset, serialize_relational_dataset
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt, train_dssd_subgroup_set

SEEDS_FULL = [42, 43, 44, 45, 46]
SEEDS_FAST = [42, 43, 44]


def build_task_manifest(mode: str = "full") -> List[Dict[str, Any]]:
    """Deterministic manifest of all ECML PKDD paper experiments.

    `mode="full"`: 5 seeds on synthetic/ablations + 10-fold CV on larger real datasets (5-fold trains/imdb).
    `mode="fast"`: 3 seeds on synthetic/ablations + 5-fold CV on all 9 real datasets (~15-20 min on laptop).
    """
    seeds = SEEDS_FAST if mode == "fast" else SEEDS_FULL
    tasks: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Table 1: Co-Reference Binding (d=1, 2, 3) — Baselines (3 tasks)
    # ------------------------------------------------------------------
    for d in (1, 2, 3):
        tasks.append({"group": "coref_baselines", "depth": d, "seeds": seeds})

    # ------------------------------------------------------------------
    # 2. Table 1 & Depth Horizon (2^L): SQRT L in {1, 2, 3, 4} x d in {1, 2, 3}
    # ------------------------------------------------------------------
    for d in (1, 2, 3):
        for n_layers in (1, 2, 3, 4):
            for seed in seeds:
                tasks.append(
                    {
                        "group": "coref_sqrt_depth",
                        "depth": d,
                        "n_layers": n_layers,
                        "variant": f"sqrt_L{n_layers}",
                        "pooling_attn": "entmax15",
                        "use_edge_bias": True,
                        "strict_schema_mask": True,
                        "seed": seed,
                    }
                )

    # ------------------------------------------------------------------
    # 3. Table 3: Architectural Ablations on d=2, d=3
    #    (Full SQRT is already covered above by coref_sqrt_depth L=2/3)
    # ------------------------------------------------------------------
    ablation_specs = [
        ("soft_edge_bias", "entmax15", True, False),
        ("no_edge_bias", "entmax15", False, False),
        ("softmax", "softmax", True, True),
        ("sparsemax", "sparsemax", True, True),
    ]
    for d in (2, 3):
        for vname, pool_attn, use_bias, strict_mask in ablation_specs:
            for seed in seeds:
                tasks.append(
                    {
                        "group": "coref_ablation",
                        "depth": d,
                        "n_layers": 2 if d == 2 else 3,
                        "variant": vname,
                        "pooling_attn": pool_attn,
                        "use_edge_bias": use_bias,
                        "strict_schema_mask": strict_mask,
                        "seed": seed,
                    }
                )

    # ------------------------------------------------------------------
    # 4. Scientific Language Bias & EMM Suite
    # ------------------------------------------------------------------
    for seed in seeds:
        tasks.append({"group": "crosscutting_zoo", "seed": seed})

    for regime in ("aligned", "surprise"):
        for seed in seeds:
            tasks.append(
                {
                    "group": "actionable_pareto",
                    "regime": regime,
                    "cost_weights": [0.0, 0.015, 0.03, 0.06],
                    "seed": seed,
                }
            )

    for seed in seeds:
        tasks.append({"group": "perturbation_emm", "seed": seed})

    # ------------------------------------------------------------------
    # 5. MDL Robustness / Pattern-Explosion Control: K* in {0, 1, 2, 3}
    # ------------------------------------------------------------------
    for k_true in (0, 1, 2, 3):
        for seed in seeds:
            tasks.append(
                {
                    "group": "mdl_robustness",
                    "k_true": k_true,
                    "k_max": 5,
                    "seed": seed,
                }
            )

    # ------------------------------------------------------------------
    # 6. Table 2: Real Benchmarks — Classic Relational + Popper + SSD++/DSSD
    # ------------------------------------------------------------------
    std_folds = 5 if mode == "fast" else 10
    real_benchmarks = [
        ("trains", 5),
        ("mutagenesis_42", std_folds),
        ("mutagenesis_188", std_folds),
        ("carcinogenesis", std_folds),
        ("imdb_top", 5),
        ("zendo2_noisy", std_folds),
        ("breast_cancer", std_folds),
        ("tic_tac_toe", std_folds),
        ("mushroom", 5),  # N=8124; 5-fold gives ~1625 test rows/fold cleanly
    ]
    for ds_name, n_folds in real_benchmarks:
        for fold in range(n_folds):
            tasks.append(
                {
                    "group": "classic_cv",
                    "dataset": ds_name,
                    "n_folds": n_folds,
                    "fold": fold,
                    "seed": 42,
                }
            )

    # ------------------------------------------------------------------
    # 7. Real-Dataset MDL Subgroup Set Discovery (discovers K_hat on each real benchmark)
    # ------------------------------------------------------------------
    for ds_name in (
        "trains",
        "mutagenesis_188",
        "carcinogenesis",
        "imdb_top",
        "zendo2_noisy",
        "breast_cancer",
        "tic_tac_toe",
        "mushroom",
    ):
        tasks.append(
            {
                "group": "real_mdl_set",
                "dataset": ds_name,
                "k_max": 5,
                "seed": 42,
            }
        )

    for idx, t in enumerate(tasks):
        t["task_id"] = idx
    return tasks


def _run_coref_baselines(spec: Dict[str, Any]) -> Dict[str, Any]:
    d = spec["depth"]
    per_seed = []
    for seed in spec["seeds"]:
        ds = generate_coreference_benchmark(depth=d, n_entities=2000, seed=seed + 10 * d)
        ser = serialize_relational_dataset(ds, max_hops=3)
        tr, va, te = make_splits(ser.y, seed=seed + 10 * d)
        per_seed.append(
            {
                "seed": seed,
                "wordification_n1": run_wordification_beam_sd(ds, tr, te, word_att_length=1),
                "wordification_n2": run_wordification_beam_sd(ds, tr, te, word_att_length=2),
                "propstar_bow": run_propstar_bow_baseline(ser, tr, va, te, epochs=60, seed=seed),
            }
        )
    return {"per_seed": per_seed}


def _run_coref_sqrt(spec: Dict[str, Any], device: str) -> Dict[str, Any]:
    d = spec["depth"]
    seed = spec["seed"]
    ds = generate_coreference_benchmark(depth=d, n_entities=2000, seed=seed + 10 * d)
    ser = serialize_relational_dataset(ds, max_hops=3)
    tr, va, te = make_splits(ser.y, seed=seed + 10 * d)
    true_witems = ds.schema.ground_truth["true_witems"]

    res = train_and_evaluate_sqrt(
        ser,
        SQRTConfig(
            vocab_size=len(ser.vocab),
            num_tables=len(ser.table_vocab),
            d_model=64,
            n_heads=4,
            n_layers=spec["n_layers"],
            d_ff=128,
            pooling_attn=spec["pooling_attn"],
            use_edge_bias=spec["use_edge_bias"],
            strict_schema_mask=spec["strict_schema_mask"],
        ),
        TrainConfig(
            objective="wracc",
            epochs=50,
            batch_size=128,
            lr=3e-3,
            bce_weight=0.20,
            entropy_weight=0.002,
            sparse_warmup_epochs=12,
            num_restarts=2,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        true_witems=true_witems,
    )
    return {"metrics": res["metrics"]}


def _run_crosscutting(spec: Dict[str, Any], device: str) -> Dict[str, Any]:
    seed = spec["seed"]
    ds = generate_crosscutting_zoo(n_entities=2500, seed=seed + 100)
    ser = serialize_relational_dataset(ds, max_hops=3)
    tr, va, te = make_splits(ser.y, seed=seed + 100)
    true_witems = ds.schema.ground_truth["true_witems"]

    m_cfg = SQRTConfig(
        vocab_size=len(ser.vocab),
        num_tables=len(ser.table_vocab),
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        pooling_attn="entmax15",
        use_edge_bias=True,
        strict_schema_mask=True,
    )
    uncond = train_and_evaluate_sqrt(
        ser,
        m_cfg,
        TrainConfig(
            objective="wracc",
            epochs=50,
            batch_size=128,
            lr=4e-3,
            bce_weight=0.05,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        true_witems=true_witems,
    )["metrics"]

    deconf = train_and_evaluate_sqrt(
        ser,
        m_cfg,
        TrainConfig(
            objective="nuisance",
            epochs=50,
            batch_size=128,
            lr=3e-3,
            orth_weight=0.05,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            num_restarts=3,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        true_witems=true_witems,
    )["metrics"]

    w_raw = run_wordification_beam_sd(ds, tr, te, word_att_length=2, use_nuisance_residual=False)
    w_res = run_wordification_beam_sd(ds, tr, te, word_att_length=2, use_nuisance_residual=True)

    return {
        "wordification_raw": w_raw,
        "wordification_resid": w_res,
        "sqrt_unconditioned": uncond,
        "sqrt_deconfounded": deconf,
    }


def _run_actionable_pareto(spec: Dict[str, Any], device: str) -> Dict[str, Any]:
    regime = spec["regime"]
    seed = spec["seed"]
    ds = generate_actionable_vs_passenger(regime=regime, n_entities=2000, seed=seed + 200)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr, va, te = make_splits(ser.y, seed=seed + 200)
    true_witems = ds.schema.ground_truth["true_witems"]

    # Hard ILP Vocabulary Filter baseline (drops all high-cost > 1.0 markers)
    low_cost_witems = [
        w for w in ser.vocab[1:]
        if ds.schema.feature_costs.get(w, 1.0) <= 1.0
    ]
    hard_ilp = run_wordification_beam_sd(
        ds,
        tr,
        te,
        word_att_length=2,
        allowed_vocab_filter=low_cost_witems,
    )

    by_cw: Dict[str, Any] = {}
    for cw in spec["cost_weights"]:
        m = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=1,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=True,
                strict_schema_mask=True,
                use_input_gate=True,
            ),
            TrainConfig(
                objective="wracc",
                epochs=50,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.0,
                cost_weight=float(cw),
                entropy_weight=0.002,
                sparse_warmup_epochs=8,
                seed=seed,
                device=device,
            ),
            tr,
            va,
            te,
            true_witems=true_witems,
        )["metrics"]
        by_cw[f"cw_{cw}"] = m

    return {"hard_ilp_filter": hard_ilp, "sqrt_by_cost_weight": by_cw}


def _run_perturbation_emm(spec: Dict[str, Any], device: str) -> Dict[str, Any]:
    seed = spec["seed"]
    ds = generate_perturbation_emm(n_entities=2500, seed=seed + 300)
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr, va, te = make_splits(ser.subgroup_mask.astype(int), seed=seed + 300)
    true_witems = ds.schema.ground_truth["true_witems"]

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
            use_edge_bias=True,
            strict_schema_mask=True,
        ),
        TrainConfig(
            objective="emm",
            epochs=50,
            batch_size=256,
            lr=4e-3,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        true_witems=true_witems,
    )["metrics"]
    return {"sqrt_emm": m}


def _run_mdl_robustness(spec: Dict[str, Any], device: str) -> Dict[str, Any]:
    k_true = spec["k_true"]
    k_max = spec["k_max"]
    seed = spec["seed"]

    ds = generate_planted_k_benchmark(
        k_true=k_true,
        n_entities=2500,
        label_noise=0.02,
        seed=seed + 400 + k_true,
    )
    ser = serialize_relational_dataset(ds, max_hops=2)
    tr, va, te = make_splits(ser.y, seed=seed + 400 + k_true)
    planted = ds.schema.ground_truth["planted_rules"]

    res_mdl = train_dssd_subgroup_set(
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
            strict_schema_mask=True,
        ),
        TrainConfig(
            objective="wracc",
            epochs=45,
            batch_size=128,
            lr=3e-3,
            bce_weight=0.20,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        num_subgroups=k_max,
        overlap_gamma=0.0,
        desc_div_weight=0.02,
        cover_by="hard_rule",
        use_mdl_stopping=True,
        mdl_min_gain_bits=5.0,
        mdl_restarts=3,
    )
    m = res_mdl["metrics"]
    disc_witems = [sg["witems"] for sg in m["all_subgroups"]]
    m.update(_rule_set_recovery(disc_witems, planted))
    m["k_true"] = k_true
    return {"sqrt_mdl": m}


def _run_classic_cv_fold(spec: Dict[str, Any], classic_dir: Path, device: str) -> Dict[str, Any]:
    ds_name = spec["dataset"]
    n_folds = spec["n_folds"]
    fold = spec["fold"]
    seed = spec["seed"]

    ds_path = classic_dir / ds_name
    ds = RelationalDataset.load(ds_path)
    ser = SerializedDataset.load(ds_path / "serialized")

    rng = np.random.default_rng(seed)
    folds = np.zeros(len(ser.y), dtype=np.int64)
    for cls in (0, 1):
        idx = np.where(ser.y == cls)[0]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            folds[i] = k % n_folds

    te = np.where(folds == fold)[0]
    rest = np.where(folds != fold)[0]
    va_fold = (fold + 1) % n_folds
    va = np.where(folds == va_fold)[0]
    tr = np.where((folds != fold) & (folds != va_fold))[0]
    if len(tr) < 4:
        tr, va = rest, te

    n_ent = len(ser.y)
    batch_sz = 128 if n_ent >= 1500 else 32
    n_epochs = 40 if n_ent >= 1500 else 50

    w1 = run_wordification_beam_sd(ds, rest, te, word_att_length=1)
    w2 = run_wordification_beam_sd(ds, rest, te, word_att_length=2)
    ps = run_propstar_bow_baseline(ser, tr, va, te, epochs=n_epochs, seed=seed + fold)

    sqrt_full = train_and_evaluate_sqrt(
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
            strict_schema_mask=True,
            dropout=0.15,
        ),
        TrainConfig(
            objective="wracc",
            epochs=n_epochs,
            batch_size=batch_sz,
            lr=2.5e-3,
            bce_weight=0.15,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed + fold,
            device=device,
        ),
        tr,
        va,
        te,
    )["metrics"]

    sqrt_nobias = train_and_evaluate_sqrt(
        ser,
        SQRTConfig(
            vocab_size=len(ser.vocab),
            num_tables=len(ser.table_vocab),
            d_model=48,
            n_heads=4,
            n_layers=2,
            d_ff=96,
            pooling_attn="entmax15",
            use_edge_bias=False,
            strict_schema_mask=False,
            dropout=0.15,
        ),
        TrainConfig(
            objective="wracc",
            epochs=n_epochs,
            batch_size=batch_sz,
            lr=2.5e-3,
            bce_weight=0.15,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed + fold,
            device=device,
        ),
        tr,
        va,
        te,
    )["metrics"]

    return {
        "wordification_n1": w1,
        "wordification_n2": w2,
        "propstar_bow": ps,
        "sqrt_full": sqrt_full,
        "sqrt_no_edge_bias": sqrt_nobias,
    }


def _run_real_mdl_set(spec: Dict[str, Any], classic_dir: Path, device: str) -> Dict[str, Any]:
    """Run DSSD + MDL stopping on a real dataset (70/15/15 split) to measure compact rule-set size."""
    ds_name = spec["dataset"]
    seed = spec["seed"]
    k_max = spec["k_max"]
    ds_path = classic_dir / ds_name
    ser = SerializedDataset.load(ds_path / "serialized")
    tr, va, te = make_splits(ser.y, seed=seed)
    n_ent = len(ser.y)
    batch_sz = 128 if n_ent >= 1500 else 32
    n_epochs = 40 if n_ent >= 1500 else 50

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
            strict_schema_mask=True,
            dropout=0.15,
        ),
        TrainConfig(
            objective="wracc",
            epochs=n_epochs,
            batch_size=batch_sz,
            lr=2.5e-3,
            bce_weight=0.10,
            entropy_weight=0.002,
            sparse_warmup_epochs=10,
            seed=seed,
            device=device,
        ),
        tr,
        va,
        te,
        num_subgroups=k_max,
        overlap_gamma=0.25,
        desc_div_weight=0.02,
        cover_by="hard_rule",
        use_mdl_stopping=True,
        mdl_min_gain_bits=2.0,
        mdl_restarts=1,
    )
    return {"sqrt_mdl_set": res["metrics"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print manifest summary and exit.")
    parser.add_argument("--mode", type=str, default="full", choices=("full", "fast"))
    parser.add_argument("--task-id", type=int, default=None, help="Task index (defaults to $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/sweep"))
    parser.add_argument("--classic-dir", type=Path, default=Path("data/classic"))
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per task.")
    args = parser.parse_args()

    manifest = build_task_manifest(mode=args.mode)
    if args.list:
        counts: Dict[str, int] = {}
        for t in manifest:
            counts[t["group"]] = counts.get(t["group"], 0) + 1
        print(f"Total tasks ({args.mode}): {len(manifest)} (Slurm --array=0-{len(manifest) - 1})")
        for grp, cnt in counts.items():
            print(f"  {grp:<22}: {cnt} tasks")
        return

    task_id = args.task_id
    if task_id is None:
        env_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        if env_id is None:
            raise SystemExit("Provide --task-id or run inside a Slurm array job ($SLURM_ARRAY_TASK_ID).")
        task_id = int(env_id)

    if not (0 <= task_id < len(manifest)):
        raise SystemExit(f"task_id {task_id} out of range 0..{len(manifest) - 1}")

    torch.set_num_threads(max(1, args.threads))
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    spec = manifest[task_id]
    print(f"[Task {task_id:04d}/{len(manifest)-1}] group={spec['group']} device={dev} spec={spec}", flush=True)
    t0 = time.time()

    grp = spec["group"]
    if grp == "coref_baselines":
        payload = _run_coref_baselines(spec)
    elif grp in ("coref_sqrt_depth", "coref_ablation"):
        payload = _run_coref_sqrt(spec, device=dev)
    elif grp == "crosscutting_zoo":
        payload = _run_crosscutting(spec, device=dev)
    elif grp == "actionable_pareto":
        payload = _run_actionable_pareto(spec, device=dev)
    elif grp == "perturbation_emm":
        payload = _run_perturbation_emm(spec, device=dev)
    elif grp == "mdl_robustness":
        payload = _run_mdl_robustness(spec, device=dev)
    elif grp == "classic_cv":
        payload = _run_classic_cv_fold(spec, classic_dir=args.classic_dir, device=dev)
    elif grp == "real_mdl_set":
        payload = _run_real_mdl_set(spec, classic_dir=args.classic_dir, device=dev)
    else:
        raise ValueError(f"Unknown task group: {grp}")

    elapsed = round(time.time() - t0, 2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / f"task_{task_id:04d}.json"
    record = {
        "task_id": task_id,
        "spec": spec,
        "elapsed_sec": elapsed,
        "device": dev,
        "result": payload,
    }
    tmp_file = out_file.with_suffix(".json.tmp")
    with tmp_file.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    tmp_file.replace(out_file)
    print(f"[DONE Task {task_id:04d}] saved {out_file} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
