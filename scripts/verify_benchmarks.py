#!/usr/bin/env python3
"""Verify statistical guardrails and zero-marginal-leakage properties across all generated benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset, wordification_feature_matrix
from sqrt_sd.metrics.subgroup import (
    emm_slope_summary,
    fit_l2_logistic_cv,
    normalized_mutual_info,
    wracc,
)


def _check(name: str, condition: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, condition, detail))
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}: {detail}")


def verify_coreference(ds_dir: Path, results: List[Tuple[str, bool, str]]) -> None:
    ds = RelationalDataset.load(ds_dir)
    ser = SerializedDataset.load(ds_dir / "serialized")
    depth = ds.schema.ground_truth["depth"]
    print(f"\n=== Sim 3: Co-Reference Binding (depth={depth}) ===")

    # Guardrail 1: Unigram bag-of-witems (Wordification n=1 / PropStar limit) must have ~0.50 AUROC & ~0.00 WRAcc
    X_uni = ser.to_unigram_count_matrix()
    cv_uni = fit_l2_logistic_cv(X_uni, ser.y, n_folds=5, l2_reg=1.0, seed=0)
    _check(
        f"coref_d{depth}_unigram_no_leakage_auroc",
        abs(cv_uni["cv_auroc"] - 0.50) < 0.05,
        f"Unigram LogReg CV AUROC = {cv_uni['cv_auroc']:.4f} (expected ~0.50)",
        results,
    )
    _check(
        f"coref_d{depth}_unigram_no_leakage_wracc",
        abs(cv_uni["cv_wracc"]) < 0.02,
        f"Unigram LogReg CV WRAcc = {cv_uni['cv_wracc']:.4f} (expected ~0.00)",
        results,
    )

    # Guardrail 2: Intra-row Wordification n=2 solves d=1, but FAILS at d=2 and d=3 (cross-table joins!)
    X_n2, vocab_n2 = wordification_feature_matrix(ds, word_att_length=2, max_hops=3)
    cv_n2 = fit_l2_logistic_cv(X_n2, ser.y, n_folds=5, l2_reg=1.0, seed=0)
    if depth == 1:
        _check(
            "coref_d1_wordification_n2_solves_intrarow",
            cv_n2["cv_auroc"] > 0.98,
            f"Wordification(n=2) CV AUROC = {cv_n2['cv_auroc']:.4f} (dim={len(vocab_n2)}, expected >0.98)",
            results,
        )
    else:
        _check(
            f"coref_d{depth}_wordification_n2_fails_cross_table",
            abs(cv_n2["cv_auroc"] - 0.50) < 0.05,
            f"Wordification(n=2) CV AUROC = {cv_n2['cv_auroc']:.4f} (dim={len(vocab_n2)}, expected ~0.50)",
            results,
        )


def verify_crosscutting(ds_dir: Path, results: List[Tuple[str, bool, str]]) -> None:
    ds = RelationalDataset.load(ds_dir)
    ser = SerializedDataset.load(ds_dir / "serialized")
    print("\n=== Sim 1: Cross-Cutting Zoo (Nuisance-Orthogonal) ===")

    elephants = ds.tables["elephants"]
    s_star = elephants["is_subgroup"].to_numpy(dtype=bool)
    y = elephants["y"].to_numpy(dtype=np.float64)

    # Guardrail 1: S* is independent of every nuisance Z_k (NMI ~ 0)
    for col in ds.schema.nuisance_columns:
        nmi = normalized_mutual_info(s_star.astype(int), elephants[col].to_numpy())
        _check(
            f"crosscutting_independence_{col}",
            nmi < 0.01,
            f"NMI(S*, {col}) = {nmi:.5f} (expected <0.01)",
            results,
        )

    # Guardrail 2: Loud nuisance subgroup beats S* on raw WRAcc (proving why naive SD latches onto Z)
    z_loud = (elephants["sex"].to_numpy() == 1) & (elephants["age_group"].to_numpy() == 1)
    wracc_z_raw = wracc(y, z_loud.astype(np.float64))
    wracc_s_raw = wracc(y, s_star.astype(np.float64))
    _check(
        "crosscutting_nuisance_hijacks_raw_wracc",
        wracc_z_raw > wracc_s_raw * 1.4,
        f"Raw WRAcc(male & adult) = {wracc_z_raw:.4f} >> Raw WRAcc(S*) = {wracc_s_raw:.4f}",
        results,
    )

    # Guardrail 3: Residualizing y against M_0(y | Z) zeroes out nuisance WRAcc while preserving S*
    strata = elephants["sex"] * 4 + elephants["age_group"] * 2 + elephants["enclosure_batch"]
    y_hat_z = np.zeros_like(y)
    for sv in range(8):
        m = (strata == sv).to_numpy()
        y_hat_z[m] = y[m].mean()
    y_resid = y - y_hat_z
    wracc_z_resid = wracc(y_resid, z_loud.astype(np.float64))
    wracc_s_resid = wracc(y_resid, s_star.astype(np.float64))
    _check(
        "crosscutting_residual_exposes_S_star",
        abs(wracc_z_resid) < 1e-6 and wracc_s_resid > 0.04,
        f"Residual WRAcc(Z_loud) = {wracc_z_resid:.6f}, Residual WRAcc(S*) = {wracc_s_resid:.4f}",
        results,
    )


def verify_actionable(ds_dir: Path, regime: str, results: List[Tuple[str, bool, str]]) -> None:
    ds = RelationalDataset.load(ds_dir)
    print(f"\n=== Sim 2: Actionable vs. Passenger (regime={regime}) ===")

    patients = ds.tables["patients"]
    events = ds.tables["molecular_events"]
    y = patients["y"].to_numpy(dtype=np.float64)

    def marker_wracc(marker_name: str) -> float:
        sub = events[(events["marker"] == marker_name) & (events["state"] == "active")]
        active_ids = set(sub["patient_id"].tolist())
        mask = patients["patient_id"].isin(active_ids).to_numpy(dtype=np.float64)
        return wracc(y, mask)

    w_act = marker_wracc("TF_driver_A")
    w_pass = [marker_wracc(m) for m in ds.schema.ground_truth["passenger_markers"]]
    w_surp = marker_wracc("LOC_unchar_U")

    if regime == "aligned":
        _check(
            "actionable_aligned_passengers_beat_raw_wracc",
            max(w_pass) > w_act > 0.10,
            f"Raw WRAcc: actionable A={w_act:.4f}, max passenger P={max(w_pass):.4f} "
            f"(passengers slightly stronger raw SNR, requiring soft cost prior)",
            results,
        )
    else:
        _check(
            "actionable_surprise_unchar_dominates_weak_proxy",
            w_surp > w_act + 0.08,
            f"Raw WRAcc: weak actionable proxy A={w_act:.4f}, true unchar U={w_surp:.4f} "
            f"(soft bias must override prior)",
            results,
        )


def verify_perturbation(ds_dir: Path, results: List[Tuple[str, bool, str]]) -> None:
    ds = RelationalDataset.load(ds_dir)
    ser = SerializedDataset.load(ds_dir / "serialized")
    print("\n=== Sim 4: Perturbation EMM (Heterogeneous Causal Slope) ===")

    cells = ds.tables["cells"]
    summary = emm_slope_summary(
        y=cells["y"].to_numpy(),
        treatment=cells["treatment"].to_numpy(),
        subgroup_mask=cells["is_subgroup"].to_numpy(dtype=bool),
        nuisance=cells["donor_batch"].to_numpy(),
    )

    _check(
        "perturbation_zero_mean_shift",
        abs(summary["mean_diff"]) < 0.15 and abs(summary["wracc_on_y"]) < 0.04,
        f"E[Y|S*]={summary['mean_in']:.4f}, E[Y|~S*]={summary['mean_out']:.4f}, "
        f"WRAcc(Y)={summary['wracc_on_y']:.4f} (expected ~0.00)",
        results,
    )
    _check(
        "perturbation_strong_slope_divergence",
        summary["slope_diff"] > 1.7,
        f"Slope(T->Y | S*)={summary['slope_in']:.4f}, Slope(T->Y | ~S*)={summary['slope_out']:.4f}, "
        f"Delta={summary['slope_diff']:.4f} (true Delta=2.0)",
        results,
    )
    # Also verify unigram bag-of-witems has zero marginal leakage wrt S*
    X_uni = ser.to_unigram_count_matrix()
    cv_uni = fit_l2_logistic_cv(X_uni, ser.subgroup_mask.astype(np.int64), n_folds=5, l2_reg=1.0, seed=0)
    _check(
        "perturbation_unigram_no_leakage_S_star",
        abs(cv_uni["cv_auroc"] - 0.50) < 0.05,
        f"Unigram LogReg CV AUROC for S* = {cv_uni['cv_auroc']:.4f} (expected ~0.50)",
        results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    args = parser.parse_args()

    results: List[Tuple[str, bool, str]] = []
    for d in (1, 2, 3):
        verify_coreference(args.data_dir / f"coreference_d{d}", results)
    verify_crosscutting(args.data_dir / "crosscutting_zoo", results)
    verify_actionable(args.data_dir / "actionable_aligned", "aligned", results)
    verify_actionable(args.data_dir / "actionable_surprise", "surprise", results)
    verify_perturbation(args.data_dir / "perturbation_emm", results)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_total = len(results)
    print(f"\nSummary: {n_pass}/{n_total} guardrails passed.")
    if n_pass != n_total:
        sys.exit(1)


if __name__ == "__main__":
    main()
