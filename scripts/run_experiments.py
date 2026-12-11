#!/usr/bin/env python3
"""Run pilot experiments comparing SQRT against Wordification, PropStar, and key ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sqrt_sd.baselines.methods import run_propstar_bow_baseline, run_wordification_beam_sd
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt


def make_splits(
    y: np.ndarray,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.25,
    stratify: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible train / val / test index splits."""
    rng = np.random.default_rng(seed)
    n = len(y)
    if stratify and len(np.unique(y)) == 2:
        tr, va, te = [], [], []
        for cls in (0, 1):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            n_te = max(1, int(round(len(idx) * test_frac)))
            n_va = max(1, int(round(len(idx) * val_frac)))
            te.extend(idx[:n_te].tolist())
            va.extend(idx[n_te : n_te + n_va].tolist())
            tr.extend(idx[n_te + n_va :].tolist())
        return np.array(tr), np.array(va), np.array(te)
    idx = rng.permutation(n)
    n_te = int(round(n * test_frac))
    n_va = int(round(n * val_frac))
    return idx[n_te + n_va :], idx[n_te : n_te + n_va], idx[:n_te]


def run_synthetic_suite(data_dir: Path, seed: int = 42, epochs: int = 70) -> Dict[str, object]:
    results: Dict[str, object] = {}

    # 1. Co-Reference Binding (depths 1, 2, 3) + Ablations (w/o edge bias, L=1)
    print("\n================ SIM 3: CO-REFERENCE BINDING ================")
    for d in (1, 2, 3):
        name = f"coreference_d{d}"
        ds = RelationalDataset.load(data_dir / name)
        ser = SerializedDataset.load(data_dir / name / "serialized")
        tr, va, te = make_splits(ser.y, seed=seed + d)
        true_witems = ds.schema.ground_truth["true_witems"]

        res_w1 = run_wordification_beam_sd(ds, tr, te, word_att_length=1)
        res_w2 = run_wordification_beam_sd(ds, tr, te, word_att_length=2)
        res_ps = run_propstar_bow_baseline(ser, tr, va, te, seed=seed + d)

        n_layers = 2 if d <= 2 else 3
        sqrt_full = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=n_layers,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=True,
            ),
            TrainConfig(objective="wracc", epochs=epochs, batch_size=128, lr=4e-3, bce_weight=0.1, seed=seed + d),
            tr,
            va,
            te,
            true_witems=true_witems,
        )["metrics"]

        sqrt_nobias = train_and_evaluate_sqrt(
            ser,
            SQRTConfig(
                vocab_size=len(ser.vocab),
                num_tables=len(ser.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=n_layers,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=False,
            ),
            TrainConfig(objective="wracc", epochs=epochs, batch_size=128, lr=4e-3, bce_weight=0.1, seed=seed + d),
            tr,
            va,
            te,
            true_witems=true_witems,
        )["metrics"]

        results[name] = {
            "wordification_n1": res_w1,
            "wordification_n2": res_w2,
            "propstar_bow": res_ps,
            "sqrt_full": sqrt_full,
            "sqrt_no_edge_bias": sqrt_nobias,
        }
        print(
            f"[{name}] W(n=1) WRAcc={res_w1['test_wracc']:.3f} | "
            f"W(n=2) WRAcc={res_w2['test_wracc']:.3f} (F1={res_w2['rule_f1']:.2f}) | "
            f"PropStar AUC={res_ps['test_auroc']:.3f} | "
            f"SQRT(no-bias) WRAcc={sqrt_nobias['test_wracc']:.3f} | "
            f"SQRT(Full, L={n_layers}) WRAcc={sqrt_full['test_wracc']:.3f} "
            f"AUC={sqrt_full['test_auroc']:.3f} Jacc={sqrt_full['test_jaccard_S_star']:.3f} "
            f"RuleF1={sqrt_full['rule_f1']:.2f} | Rule: {sqrt_full['extracted_rule']}"
        )

    # 2. Cross-Cutting Zoo (Unconditioned vs. Nuisance-Conditioned SQRT)
    print("\n================ SIM 1: CROSS-CUTTING ZOO ================")
    ds_zoo = RelationalDataset.load(data_dir / "crosscutting_zoo")
    ser_zoo = SerializedDataset.load(data_dir / "crosscutting_zoo" / "serialized")
    tr, va, te = make_splits(ser_zoo.y, seed=seed + 10)
    true_witems_zoo = ds_zoo.schema.ground_truth["true_witems"]

    zoo_uncond = train_and_evaluate_sqrt(
        ser_zoo,
        SQRTConfig(
            vocab_size=len(ser_zoo.vocab),
            num_tables=len(ser_zoo.table_vocab),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            pooling_attn="entmax15",
            use_edge_bias=True,
        ),
        TrainConfig(objective="wracc", epochs=epochs, batch_size=128, lr=4e-3, bce_weight=0.05, seed=seed + 10),
        tr,
        va,
        te,
        true_witems=true_witems_zoo,
    )["metrics"]

    zoo_deconf = train_and_evaluate_sqrt(
        ser_zoo,
        SQRTConfig(
            vocab_size=len(ser_zoo.vocab),
            num_tables=len(ser_zoo.table_vocab),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            pooling_attn="entmax15",
            use_edge_bias=True,
        ),
        TrainConfig(
            objective="nuisance",
            epochs=epochs,
            batch_size=128,
            lr=4e-3,
            orth_weight=0.08,
            entropy_weight=0.005,
            seed=seed + 10,
        ),
        tr,
        va,
        te,
        true_witems=true_witems_zoo,
    )["metrics"]

    results["crosscutting_zoo"] = {
        "sqrt_unconditioned": zoo_uncond,
        "sqrt_nuisance_conditioned": zoo_deconf,
    }
    print(
        f"[crosscutting_zoo] Uncond: Jacc(S*)={zoo_uncond['test_jaccard_S_star']:.3f}, "
        f"maxNMI(Z)={zoo_uncond['test_max_nuisance_nmi']:.3f}, Rule={zoo_uncond['extracted_rule']}"
    )
    print(
        f"[crosscutting_zoo] Deconf: Jacc(S*)={zoo_deconf['test_jaccard_S_star']:.3f}, "
        f"maxNMI(Z)={zoo_deconf['test_max_nuisance_nmi']:.3f}, "
        f"ResidWRAcc={zoo_deconf['test_resid_wracc']:.4f}, "
        f"RuleF1={zoo_deconf['rule_f1']:.2f}, Rule={zoo_deconf['extracted_rule']}"
    )

    # 3. Actionable vs. Passenger (Regime A aligned & Regime B surprise)
    print("\n================ SIM 2: ACTIONABLE VS PASSENGER ================")
    for regime in ("aligned", "surprise"):
        name = f"actionable_{regime}"
        ds_act = RelationalDataset.load(data_dir / name)
        ser_act = SerializedDataset.load(data_dir / name / "serialized")
        tr, va, te = make_splits(ser_act.y, seed=seed + 20)
        true_witems_act = ds_act.schema.ground_truth["true_witems"]

        # Unbiased SQRT (cost_weight=0)
        act_unbiased = train_and_evaluate_sqrt(
            ser_act,
            SQRTConfig(
                vocab_size=len(ser_act.vocab),
                num_tables=len(ser_act.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=1,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=True,
                use_input_gate=True,
            ),
            TrainConfig(
                objective="wracc",
                epochs=epochs,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.0,
                cost_weight=0.0,
                entropy_weight=0.01,
                seed=seed + 20,
            ),
            tr,
            va,
            te,
            true_witems=true_witems_act,
        )["metrics"]

        # Soft language-bias SQRT (cost_weight=0.03: beats small 0.012 passenger gap in aligned,
        # yet cleanly overridden by large 0.104 signal gap in surprise regime)
        act_soft = train_and_evaluate_sqrt(
            ser_act,
            SQRTConfig(
                vocab_size=len(ser_act.vocab),
                num_tables=len(ser_act.table_vocab),
                d_model=64,
                n_heads=4,
                n_layers=1,
                d_ff=128,
                pooling_attn="entmax15",
                use_edge_bias=True,
                use_input_gate=True,
            ),
            TrainConfig(
                objective="wracc",
                epochs=epochs,
                batch_size=128,
                lr=4e-3,
                bce_weight=0.0,
                cost_weight=0.03,
                entropy_weight=0.01,
                seed=seed + 20,
            ),
            tr,
            va,
            te,
            true_witems=true_witems_act,
        )["metrics"]

        # Hard ILP Vocabulary Filter baseline (drops all high-cost > 1.0 witems)
        low_cost_witems = [
            w for w in ser_act.vocab[1:]
            if ds_act.schema.feature_costs.get(w, 1.0) <= 1.0
        ]
        act_hard_ilp = run_wordification_beam_sd(
            ds_act,
            tr,
            te,
            word_att_length=2,
            allowed_vocab_filter=low_cost_witems,
        )

        results[name] = {
            "hard_ilp_filter": act_hard_ilp,
            "sqrt_unbiased": act_unbiased,
            "sqrt_soft_bias": act_soft,
        }
        print(
            f"[{name}] HardILP: WRAcc={act_hard_ilp['test_wracc']:.3f} F1={act_hard_ilp['rule_f1']:.2f} | "
            f"Unbiased: WRAcc={act_unbiased['test_wracc']:.3f} F1={act_unbiased['rule_f1']:.2f} "
            f"Rule={act_unbiased['extracted_rule']}"
        )
        print(
            f"[{name}] SoftBias: WRAcc={act_soft['test_wracc']:.3f} F1={act_soft['rule_f1']:.2f} "
            f"Cost={act_soft['mean_rollout_cost']:.3f} Rule={act_soft['extracted_rule']}"
        )

    # 4. Perturbation EMM (Heterogeneous Causal Slope)
    print("\n================ SIM 4: PERTURBATION EMM ================")
    ds_emm = RelationalDataset.load(data_dir / "perturbation_emm")
    ser_emm = SerializedDataset.load(data_dir / "perturbation_emm" / "serialized")
    tr, va, te = make_splits(ser_emm.subgroup_mask.astype(int), seed=seed + 30)
    true_witems_emm = ds_emm.schema.ground_truth["true_witems"]

    emm_sqrt = train_and_evaluate_sqrt(
        ser_emm,
        SQRTConfig(
            vocab_size=len(ser_emm.vocab),
            num_tables=len(ser_emm.table_vocab),
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            pooling_attn="entmax15",
            use_edge_bias=True,
        ),
        TrainConfig(objective="emm", epochs=epochs, batch_size=256, lr=4e-3, entropy_weight=0.01, seed=seed + 30),
        tr,
        va,
        te,
        true_witems=true_witems_emm,
    )["metrics"]

    results["perturbation_emm"] = {"sqrt_emm": emm_sqrt}
    print(
        f"[perturbation_emm] SQRT-EMM: Jacc(S*)={emm_sqrt['test_jaccard_S_star']:.3f} | "
        f"AUC(S*)={emm_sqrt['test_auroc_S_star']:.3f} | "
        f"Slope(in/out/diff)={emm_sqrt['test_slope_in']:.2f}/{emm_sqrt['test_slope_out']:.2f}/"
        f"{emm_sqrt['test_slope_diff']:.2f} | RuleF1={emm_sqrt['rule_f1']:.2f} | "
        f"Rule={emm_sqrt['extracted_rule']}"
    )

    return results


def run_classic_suite(classic_dir: Path, seed: int = 42, epochs: int = 80) -> Dict[str, object]:
    print("\n================ CLASSIC RELATIONAL BENCHMARKS ================")
    results: Dict[str, object] = {}
    for name in ("trains", "mutagenesis_42", "mutagenesis_188", "carcinogenesis"):
        ds_path = classic_dir / name
        if not ds_path.exists():
            continue
        ds = RelationalDataset.load(ds_path)
        ser = SerializedDataset.load(ds_path / "serialized")

        # 5-fold stratified CV (3-fold on tiny 20-row trains)
        n_folds = 3 if len(ser.y) <= 30 else 5
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(ser.y), dtype=np.int64)
        for cls in (0, 1):
            idx = np.where(ser.y == cls)[0]
            rng.shuffle(idx)
            for k, i in enumerate(idx):
                folds[i] = k % n_folds

        fold_metrics: Dict[str, List[Dict[str, object]]] = {
            "wordification_n1": [],
            "wordification_n2": [],
            "propstar_bow": [],
            "sqrt_full": [],
        }

        for f in range(n_folds):
            te = np.where(folds == f)[0]
            rest = np.where(folds != f)[0]
            # Carve ~20% of rest as val for early stopping
            va_fold = (f + 1) % n_folds
            va = np.where(folds == va_fold)[0]
            tr = np.where((folds != f) & (folds != va_fold))[0]
            if len(tr) < 4:
                tr, va = rest, te

            fold_metrics["wordification_n1"].append(
                run_wordification_beam_sd(ds, rest, te, word_att_length=1)
            )
            fold_metrics["wordification_n2"].append(
                run_wordification_beam_sd(ds, rest, te, word_att_length=2)
            )
            fold_metrics["propstar_bow"].append(
                run_propstar_bow_baseline(ser, tr, va, te, epochs=50, seed=seed + f)
            )
            fold_metrics["sqrt_full"].append(
                train_and_evaluate_sqrt(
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
                        dropout=0.15,
                    ),
                    TrainConfig(
                        objective="wracc",
                        epochs=epochs,
                        batch_size=32,
                        lr=2e-3,
                        bce_weight=0.15,
                        entropy_weight=0.01,
                        seed=seed + f,
                    ),
                    tr,
                    va,
                    te,
                )["metrics"]
            )

        summary = {}
        for mname, mlist in fold_metrics.items():
            summary[mname] = {
                "wracc_mean": round(float(np.mean([m["test_wracc"] for m in mlist])), 4),
                "wracc_std": round(float(np.std([m["test_wracc"] for m in mlist])), 4),
                "auroc_mean": round(float(np.mean([m["test_auroc"] for m in mlist])), 4),
                "auroc_std": round(float(np.std([m["test_auroc"] for m in mlist])), 4),
                "sample_rule": mlist[0].get("extracted_rule", "N/A"),
            }
        results[name] = summary
        print(
            f"[{name:<15}] "
            f"W(n=1) WRAcc={summary['wordification_n1']['wracc_mean']:.3f} | "
            f"W(n=2) WRAcc={summary['wordification_n2']['wracc_mean']:.3f} | "
            f"PropStar WRAcc={summary['propstar_bow']['wracc_mean']:.3f} (AUC={summary['propstar_bow']['auroc_mean']:.3f}) | "
            f"SQRT WRAcc={summary['sqrt_full']['wracc_mean']:.3f} (AUC={summary['sqrt_full']['auroc_mean']:.3f})"
        )
        print(f"    Sample SQRT rule: {summary['sqrt_full']['sample_rule']}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--classic-dir", type=Path, default=Path("data/classic"))
    parser.add_argument("--output", type=Path, default=Path("results/pilot_results.json"))
    parser.add_argument("--suite", choices=("all", "synthetic", "classic"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=70)
    args = parser.parse_args()

    out: Dict[str, object] = {}
    if args.suite in ("all", "synthetic"):
        out["synthetic"] = run_synthetic_suite(args.synthetic_dir, seed=args.seed, epochs=args.epochs)
    if args.suite in ("all", "classic"):
        out["classic"] = run_classic_suite(args.classic_dir, seed=args.seed, epochs=args.epochs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved experiment results to {args.output}")


if __name__ == "__main__":
    main()
